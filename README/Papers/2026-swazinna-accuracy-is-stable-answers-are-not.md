# Accuracy Is Stable, Answers Are Not: Characterizing and Harnessing LLM Answer (In)stability

> **Paper metadata**
>
> - **Authors:** Leon Swazinna, Elisabeth Kirsten, Bruno Demattos Nogueira, Asja Fischer, Muhammad Bilal Zafar
> - **Published:** 2026-12-23
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.39664v1`
> - **Source URL:** https://arxiv.org/abs/2612.39664v1
> - **Edition:** arxiv:2612.39664v1
> - **Ingest source:** `README/Papers/pdfs/2026-swazinna-accuracy-is-stable-answers-are-not.pdf`
> - **PDF SHA-256:** `e32005d2bab426020fc0607d2f9afa90bdde1afd73ee37a4261527935abcca15`
> - **HTML SHA-256:** `f117fd8d58cc9f14db2e4852a1216d1c37270e1425c7d40f6df0df8781d9e174`
> - **Evidence Digest:** `b81989631d5ae6cbe9c7783160bc65f63d0993d1eea2cc7104c0bdc94dea64be`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [A Sober Look at Progress in Language Model Reasoning: Pitfalls and Paths to Reproducibility](./2025-hochlehnert-sober-look-progress-language-model-reasoning.md) — cited in references (arXiv:2504.07086)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

LLMs are commonly evaluated using a single accuracy score, yet under non-greedy decoding an LLM can return different answers to the same question, even with the prompt and decoding configuration held fixed. We study this _answer instability_, sampling repeated generations across six models, five benchmarks, and a grid of temperature and top-$p$ values. Our analysis reveals a sharp disconnect between accuracy and stability: within the commonly used temperature range of $0\leq T\leq 1$, benchmark accuracy stays nearly flat while the fraction of prompts with inconsistent answers rises by an average of $48$ percentage points. We find that instability is structured: it concentrates on lower-accuracy prompts, persists across temperatures, and is associated with early divergence and consequential branching decisions. Finally, we show that future instability can be predicted from pre-generation features alone, without requiring ground-truth correctness annotation for training. We harness these predictions for a selective self-consistency policy, achieving accuracy competitive with existing adaptive sampling methods, while reducing wall-clock time by $27\%$ on average. Our findings demonstrate that accuracy alone is an incomplete account of model behavior. Given its prevalence and magnitude, answer instability should be considered as a distinct aspect in both benchmarking and deployment.

## 1 Introduction

Figure 1: **Accuracy remains relatively stable while answer instability increases with temperature.** _Top left:_ Mean accuracy and instability across model-dataset pairs, with $95\%$ confidence intervals. _Top right:_ Per-model trajectories from $T=0.2$ to $T=1.0$, averaged across datasets. _Bottom:_ Dataset-level results for Qwen3-30B.

LLMs are commonly evaluated using benchmarks and leaderboards that summarize performance with a single accuracy score Wang et al. (2024). Yet, under sampling-based decoding, an LLM can return different answers to the same input when asked repeatedly Kirsten et al. (2026). This stochastic decoding is the default setting for commercially deployed models from providers such as OpenAI and Google.

This mismatch between how performance is summarized and how models behave has consequences for both evaluation and deployment. Providers and leaderboards adopt different, often under-specified, decoding settings Hochlehnert et al. (2025); Atıl et al. (2025). When these settings affect which answer a model produces, comparisons may reflect decoding configuration as much as model capability. Moreover, a single evaluation run may conceal variation in the questions a model answers correctly. In deployment, this is particularly problematic when users expect a reproducible answer (e.g., in an automated pipeline) or cannot easily verify the output.

Prior work has studied how stochastic decoding affects performance, largely by measuring accuracy as a function of decoding choices Shi et al. (2024); Song et al. (2025). For instance, Renze (2024) finds that varying temperature between $0$ and $1$ does not significantly change accuracy. However, we argue that **aggregate accuracy does not reveal whether repeated generations produce the _same set of answers_.** Even if a stochastic LLM achieves the same accuracy $a$ across two runs over the same dataset, their answers can differ on up to $2(1-a)$ of inputs. For instance, at $75\%$ accuracy, up to $50\%$ of answers may differ.

We therefore study answer instability directly, varying only the sampled generation while holding the prompt, model, dataset, and decoding configuration fixed. We analyze six models on five question-answering benchmarks spanning different domains, using a grid of temperature and top-$p$ values. We ask how instability changes with decoding, where it emerges during generation, and whether it can guide sampling decisions.

Our findings reveal a **substantial disconnect between accuracy and instability.** Within the commonly used temperature range, accuracy stays comparatively flat while instability rises sharply. Averaged over models and datasets, accuracy changes by only $1.5$ percentage points (pp) from $T=0.2$ to $T=1.0$, whereas instability increases by $11.9$ pp. On GPQA-Diamond, instability reaches as high as $97\%$ (DeepSeek-67B, $T{=}0.8$). This divergence arises because accuracy and stability capture different properties of the answer distribution. Accuracy tracks the total probability mass assigned to correct answers, whereas stability tracks its concentration on individual answers. Below $T=1$, increasing temperature spreads mass across competing answers far more than it moves mass across the boundary between correct and incorrect answers. Our results also show that much of the new disagreement is between different wrong answers, while correct-to-wrong and wrong-to-correct transitions largely cancel. Thus, **accuracy can remain stable even though answers to individual prompts vary substantially** (Figure 1).

Instability is not distributed uniformly across prompts. It concentrates on lower-accuracy prompts and persists across temperatures. Moreover, $80\%$ of generation pairs that produce different final answers already diverge within the initial $10\%$ of generated text, with earlier sampling decisions being more likely to change the final answer.

Given its non-uniform effects, we propose to harness this (in)stability at inference time. We find that **future disagreement can be predicted from prompt features alone**, as our predictor reaches a mean ROC-AUC of 0.855. Unlike difficulty-based predictors, our predictor is trained on semantic answer disagreement, which does not require any human correctness annotation. A concrete application of our predictor is self-consistency, a method that aims at sampling several times and selecting the most frequent result to improve accuracy and robustness Wang et al. (2023); Manakul et al. (2023). We introduce a predictor-guided selective self-consistency policy that escalates to repeated sampling only for prompts predicted to be unstable. Our method matches five-sample self-consistency with 29% fewer total generations. Compared to seven existing adaptive sampling methods, our approach achieves competitive accuracy while reducing mean wall-clock time per question by 27% on average. The advantage is particularly evident over sequential sampling methods, as our pre-generation predictor enables the entire sampling budget to be allocated upfront, allowing all responses to be generated in parallel.

Overall, we make the following contributions: (i) We establish answer (in)stability as an evaluation dimension distinct from accuracy, and show both empirically and theoretically how stable accuracy can coexist with substantial answer instability. (ii) We characterize where instability concentrates and show that answer-changing generations typically diverge early. (iii) We show that instability can be predicted before generation and harness it to guide self-consistency and allocate inference-time compute more efficiently. Together, our findings show that accuracy alone gives an incomplete account of model behavior under stochastic generation. Evaluations should report not only how often a model is correct, but also how concentrated its answer distribution is at the prompt level.

## 2 Measuring Answer Stability

We design an evaluation protocol that isolates instability from other sources of variation.

### 2.1 Decoding and Sampling

For each model and prompt, we generate responses over a fixed grid of decoding settings. We vary temperature over $T\in\{0.0,0.2,0.4,0.6,0.8,1.0\}$ and top-$p\in\{0.8,0.9,1.0\}.$ For every ($T$, top-$p$) setting, we sample $n=5$ generations using different random seeds. We hold the prompt, model, dataset, temperature, and top-$p$ fixed. Thus, disagreement among the extracted final answers reflects stochastic variation in the generation process rather than changes in the input or evaluation setting.

We treat $T\leq 1.0$ as the common stochastic decoding regime and report mainly on this range in our main analysis, following default and recommended settings across major providers Hugging Face (); Qwen Team (); Meta AI (); Mistral AI (). We analyze larger values as a separate stress-test regime (Appendix C.2). Unless otherwise stated, results are reported at top-$p=1.0$ and shown as a function of temperature. Results across the full ($T$,top-$p$) grid are provided in Appendix C.3.

### 2.2 Correctness and Answer Stability

We evaluate each generation with a three-stage answer-matching pipeline, following prior work on free-form language model evaluation (Chandak et al., 2025). First, an LLM-based _answer extractor_ identifies the final answer that the model response commits to. Second, an LLM-based _correctness judge_ determines whether the response is correct with respect to the reference answer. We use this verdict only to compute accuracy. Neither reference answers nor correctness judgments are used to construct the instability labels for predictor training. A third _semantic-equivalence judge_ compares those extracted final answers that are not identical, and determines whether they are semantically equivalent, to compute the instability rate of a prompt.

###### Definition 1 (Instability Rate).

For each fixed prompt, model, temperature, and top-$p$ setting, we draw $n=5$ generations. A prompt is _stable_ if all $n$ yield extractable final answers, and these answers are semantically equivalent. It is _unstable_ otherwise. The instability rate is the fraction of prompts that are unstable.

This metric is independent of correctness: a model can be stable on a prompt while consistently wrong, or unstable when switching between correct and incorrect answers. Beyond whether the five generations agree, we classify how their final answers change. For each pair of generations, we record the correctness transition between them (e.g., correct-to-wrong, wrong-to-wrong). This decomposition lets us separate answer changes that alter correctness from those that move between distinct wrong answers. Appendix A provides the detailed evaluation procedure and illustrative examples of instability and final answer changes.

### 2.3 Models and Datasets

**Models.** We evaluate six open-weight, instruction-tuned language models: Qwen3-30B, Qwen1.5-14B, Llama-4-Scout, Llama-2-70B, DeepSeek-67B, and Mixtral-8$\times$7B. We use open-weight models because our analysis requires repeated sampling, access to token-level probabilities, and greedy-continuation probes. This diverse set of models lets us test whether answer (in)stability persists across model architectures, sizes, release periods, and providers.

**Datasets.** We evaluate all models on five question-answering benchmarks spanning mathematical reasoning, scientific and general knowledge, reading comprehension, and long-context multi-step reasoning: GSM8K, MMLU-Pro, GPQA-Diamond, DROP, and MuSR. Following Chandak et al. (2025), we evaluate MMLU-Pro and GPQA-Diamond in free-form format rather than with supplied answer choices. Further details on models and datasets are provided in Appendix A.2.

Figure 2: **Answer disagreement rises with temperature while accuracy stays comparatively flat, as most new disagreement is between distinct wrong answers.** Bars decompose within-prompt generation pairs by their correctness transition: two correct answers ($C{\to}C$), correctness-changing pairs ($W{\to}C$, $C{\to}W$), same or different wrong answers ($W{\to}W$ (same/diff.)), and pairs where at least one generation yields no extractable answer.

## 3 Interplay between Accuracy and Instability

In this section, we ask how accuracy and instability each respond to temperature, and why the resulting change in instability is largely invisible to aggregate accuracy.

**Accuracy masks answer instability.** Figure 1 compares benchmark accuracy with answer instability as temperature increases. Across datasets, accuracy often changes only modestly with temperature, while the fraction of prompts with inconsistent final answers increases. The same pattern holds after averaging across all model-dataset pairs: standard accuracy curves remain comparatively stable even as repeated generations become much less reproducible. Increasing temperature from $T=0.2$ to $T=1.0$ significantly increases instability by $11.9$ pp (95% CI: [10.3, 13.5]), while accuracy decreases by only $1.5$ pp (95% CI: [$-2.2$, $-0.8$]; both $p<0.0001$).

Thus, **changing decoding parameters can substantially affect which answer a user receives, even when aggregate benchmark accuracy changes comparatively little**. We provide disaggregated results and details of our statistical analysis in Appendix C.

**Why accuracy stays stable.** To see why, we compare pairs of independently sampled generations for each fixed prompt, model, dataset, and decoding setting, and classify them by correctness and final-answer identity (Figure 2). As temperature increases, pairs that reproduce the same correct answer become markedly less common, while answer disagreement rises steadily. Yet, response-level accuracy remains almost unchanged. The decomposition between correct and wrong answers explains this gap. A substantial share of the new disagreement occurs between distinct wrong answers, while pairs crossing the correct/wrong boundary occur at similar rates in both directions, offsetting correctness gains and losses in aggregate accuracy. These changes are not captured by accuracy. For this reason, instability rate should be reported alongside accuracy.

**The Mechanics of Stable Accuracy.** We formalize this distinction by treating stochastic decoding as a distribution over complete generation paths. For prompt $q$ and temperature $T$, let $P_{T}(y\mid q)$ denote the probability of path $y$ given $q$, and let $\mathcal{C}(q)$, $\mathcal{W}(q)$, and $\mathcal{N}(q)$ be the sets containing paths yielding a correct answer, a wrong extractable answer, or no extractable answer, respectively. The probability that a sampled generation is correct is

$$
\mathrm{Acc}_{T}(q)=P_{T}(\mathcal{C}(q)\mid q). \tag{1}
$$

Answer stability instead depends on how probability is distributed across individual final answers. Let $\mathcal{A}(q)$ be the set of extractable semantic answer classes and $p_{T}(a\mid q)$ the probability of semantic final answer $a$. For $n$ independent generations, define

$$
D_{n}(q,T)=1-\sum_{a\in\mathcal{A}(q)}p_{T}(a\mid q)^{n}. \tag{2}
$$

Then $D_{2}(q,T)$ is the probability that two generations do not produce the same semantic final answer (Figure 2), and $D_{5}(q,T)$ is the population analogue of our five-generation instability rate (Definition 1). Since the sum runs only over extractable answers, the non-answer mass $1-\sum_{a\in\mathcal{A}(q)}p_{T}(a\mid q)=P_{T}(\mathcal{N}(q)\mid q)$ contributes to $D_{n}$, so any sample containing a non-extractable generation counts as unstable.

Writing $\mathcal{W}\!\rightarrow\!\mathcal{C}$ for an ordered pair ($y_{1},y_{2}$) with $y_{1}\in\mathcal{W}(q)$ and $y_{2}\in\mathcal{C}(q)$, drawn independently from $P_{T}(\cdot\mid q)$, the ordered transition probabilities factor as

$$
\begin{aligned}
P_{T}(\mathcal{W}\!\rightarrow\!\mathcal{C}\mid q) =P_{T}(\mathcal{W}\mid q)\,P_{T}(\mathcal{C}\mid q), \\
P_{T}(\mathcal{C}\!\rightarrow\!\mathcal{W}\mid q) =P_{T}(\mathcal{C}\mid q)P_{T}(\mathcal{W}\mid q).
\end{aligned} \tag{3}
$$

Gains and losses therefore occur at equal rates by commutativity at any fixed temperature.

At higher temperatures, the fixed-setting symmetry still holds, but the underlying path distribution changes: probability mass increasingly moves into $\mathcal{N}(q)$. Because these paths yield no extractable answer and count as both incorrect and unstable, accuracy declines and disagreement becomes increasingly driven by extraction failures. Appendix B formalizes this second regime.

Figure 3: **Answer-changing generations diverge early, and earlier branching decisions are more likely to change the final answer.** _Left:_ First character-level divergence between generation pairs, separated by whether their semantic final answers change. _Right:_ Fraction of consequential branches under greedy continuation across relative token positions.

## 4 Where Does Instability Emerge?

Having shown that increasing temperature substantially increases answer instability while accuracy changes comparatively little, we now ask where within a generation an answer change originates, and whether instability concentrates on certain prompts.

Figure 3 (left) compares the first _character-level_ divergence position between generation pairs that produce semantically equivalent final answers, and those that produce different final answers, normalized by the length of the longer response. Answer-changing pairs diverge considerably earlier: approximately $80\%$ have already diverged within the first $10\%$ of generated text ($90\%$ in the first $20\%$). When answer-preserving pairs diverge, they do so later. This trend is robust across models, datasets, and question difficulty (Appendix C.6).

Figure 3 (right) investigates whether the position of a non-greedy sampling decision is associated with its likelihood of changing the final answer. At each sampled non-greedy token, we generate two greedy continuations: one with and one without the non-greedy token. We consider a branch consequential when these continuations produce semantically different final answers. Overall, only $27\%$ of sampling decisions are consequential. However, earlier branches are considerably more likely to be consequential: $38\%$ of branches within the first $5\%$ of generated tokens change the final answer, compared to only $20\%$ in the second half of generation.

Together, these results highlight **the importance of early sampling decisions for answer instability**, although consequential decisions may also accumulate throughout generation.

**Instability concentrates on lower-accuracy, persistent prompts.** We next ask whether instability is arbitrary sampling noise or reflects properties of particular prompts. Figure 12 in Appendix C.5 suggests the latter: across the temperature range, prompts classified as unstable are substantially less accurate $(21\%)$ than stable prompts $(80\%)$. This gap is consistent, indicating that instability is concentrated on prompts on which the models are already less accurate.

Figure 4 shows that this unstable subset is persistent as temperature increases. For each temperature, we decompose the unstable prompt set by the first temperature at which each prompt became unstable. The dark base of each bar corresponds to prompts already unstable at $T=0.2$, while lighter segments correspond to prompts whose first observed instability occurs at later temperatures. The large persistent component shows that each temperature does not produce an unrelated set of unstable prompts. Instead, increasing temperature primarily expands an existing unstable set by adding additional cases of instability.

Figure 4: **Increasing temperature expands a persistent set of unstable prompts.** Colors indicate the first temperature at which each prompt becomes unstable.

**Competitive answer distributions become unstable earlier.** The distributional view from Section 3 also explains why instability concentrates on particular prompts. Let $a_{1}$ and $a_{2}$ denote the most and second-most probable extractable semantic answer classes, and define their probability margin as $M_{T}(q)=p_{T}(a_{1}\mid q)-p_{T}(a_{2}\mid q)$. A large margin means that one answer dominates its nearest competitor, making repeated agreement more likely. A small margin indicates substantial competing answer mass. For example, the probability of observing $a_{2}$ at least once in five samples is $1-\left(1-p_{T}(a_{2}\mid q)\right)^{5}$, though the full instability probability depends on the complete answer distribution through $D_{5}(q,T)$. Since increasing temperature reduces answer concentration, prompts with already competitive answer distributions tend to become unstable at lower temperatures, while more concentrated prompts become unstable only later. This observation is consistent with the persistent expansion in Figure 4. Appendix B provides the empirical validation.

## 5 Predicting and Harnessing Instability

**Can we predict future instability?** The previous sections show that answer instability is structured rather than uniformly occurring across prompts. This raises a prospective question: can we identify prompts likely to be unstable before running repeated samples?

Prior work shows that properties of future generations are already encoded in the internal model states before generation, including semantic uncertainty (Kossen et al., 2024) and model-perceived question difficulty (Zhu et al., 2025). These findings provide two complementary motivations for our setting: in our analysis, instability is concentrated on lower-accuracy prompts and is associated with less concentrated distributions over semantic answers. We therefore test whether future instability may also be detectable before generation.

We train a random-forest classifier using the prompt’s mean negative log-likelihood and token count, the top-100 next-token probabilities as well as PCA projections of the mid- and last-layer hidden states at the final prompt position as features. Importantly, the predictor receives no sampled response. Appendix D provides the complete training procedure, feature definitions, ablations, data requirements, and comparisons to response-based uncertainty baselines.

Table 1 summarizes performance across the five stochastic temperatures. On the held-out prompt split, our pre-generation predictor achieves a mean ROC-AUC of 0.855. Therefore, **future answer disagreement is already detectable before the first output token is generated**. To further assess question-specific predictability, we compute ROC-AUC separately for each model-dataset combination, obtaining a macro-average of 0.682 (95% CI: [0.652, 0.733]), with 15 of 30 combinations achieving an ROC-AUC of at least 0.70. Our predictor therefore not only identifies which models and datasets are generally more unstable, but also which individual questions are more likely to produce unstable answers.

Transferability depends on the type of distribution shift. When an entire dataset is held out, mean ROC-AUC is 0.724. However, if datasets remaining in the training data are related to the unseen test data, generalization is much better: On the math/knowledge subset (GSM8K, MMLU-Pro, and GPQA-Diamond), ROC-AUC reaches $0.789$ on average, making transferability to related tasks viable. In contrast, leave-one-model-out transfer is weak (ROC-AUC 0.538), which is expected due to our usage of model-specific hidden states as features. We therefore interpret the predictor primarily as a model-specific signal that can transfer across related tasks. Adapting the predictor to a new model requires neither fine-tuning the underlying LLM nor ground-truth correctness annotations. Training on only 88 questions per model and temperature already yields an average ROC-AUC of 0.804 (Appendix D.4).

Full results for individual held-out models, datasets, and temperatures are reported in Appendix D.

| Evaluation        | ROC-AUC $\uparrow$ |
| ----------------- | ------------------ |
| Held-out prompts  | **0.855**          |
| Held-out datasets | 0.724              |
| Math/knowledge    | 0.789              |
| Held-out models   | 0.538              |

Table 1: **Answer instability is predictable in-domain and partially transfers to unseen datasets.** ROC-AUC for held-out prompts, models and datasets.

**Predicting instability can guide inference-time sampling.** We use self-consistency (Wang et al., 2023) to test whether pre-generation instability signals are useful for allocating inference-time compute. Prompts with low predicted instability receive a single generation only, while prompts likely to be unstable are escalated to five generations and majority voting. Depending on the set threshold, we can vary the escalation to obtain different compute budgets. Our method allows us to make the allocation decision before generation begins.

Figure 5 aggregates the cost–accuracy trade-off across $T\in\{0.2,0.4,0.6,0.8,1.0\}$. Predictor-guided allocation reaches the accuracy of full five-sample self-consistency at 3.6 generations per prompt, compared with five generations for full self-consistency. This corresponds to roughly a 29% reduction in total generations. Thus, **instability prediction provides a practical way to allocate inference-time compute:** repeated sampling can be reserved for prompts whose answers are more likely to vary, rather than applied uniformly.

We additionally compare our approach against seven existing adaptive sampling methods, both methodologically (Section 6) and empirically (Appendix E.5). Our approach achieves competitive accuracy while reducing mean wall-clock time per question by 27% on average, achieving lower runtimes in 11 of 13 comparisons. The advantage is particularly evident over sequential sampling methods, as our pre-generation predictor enables upfront parallel allocation.

Figure 5: **Instability prediction enables cheaper self-consistency.** Selective self-consistency on the held-out prompt split. Points are confidence thresholds.

## 6 Related Work

We summarize related work on consistency and robustness of LLM evaluations.

**Evaluation and Decoding.** Recent work argues that reporting benchmark scores as point estimates can hide uncertainty introduced by decoding Song et al. (2025). Sampling and decoding methods measurably affect perceived performance Shi et al. (2024); Laskar et al. (2024). This impact is not uniform across models or tasks. Different models can be more or less suited to specific decoding methods Luo et al. (2024). Shi et al. (2024) find that decoding-method performance is task-dependent and shaped by model size, quantization, and alignment. Quality is further shaped by a coherence–diversity trade-off, in which stochastic methods such as top-$k$ or nucleus sampling show higher variability Zhou et al. (2025), which human ratings track only moderately Arias et al. (2024). Miller (2024) argues that evaluations should report uncertainty, treating benchmarks as a sample from a larger population. At the same time, Renze (2024) finds that varying temperature from $0$ to $1$ has no significant effect on problem-solving accuracy. We build on this observation and show that accuracy can stay nearly unchanged while agreement between repeated generations drops sharply. Dutta et al. (2024) show that accuracy can conceal substantial answer flips. Our work also connects to predictive multiplicity, where similarly performing models can make conflicting predictions on individual examples Marx et al. (2020). We study an analogous phenomenon across repeated generations from the same model and decoding setting.

**Consistency and Robustness of LLM Outputs.** Another line of work studies robustness by varying the input. Azime et al. (2025) find variations of up to $50\%$ from answer-order changes alone. Zhang et al. (2026) show that rankings of decoding methods can be highly sensitive to prompt templates. LLM outputs are also sensitive to paraphrases Mizrahi et al. (2024); Chatterjee et al. (2024) and prompt language Zhang et al. (2023). Other work keeps the input fixed and tracks variation across runs. Outputs can vary strongly across runs even under fixed decoding parameters Laskar et al. (2024), including in response length Perez-Ramirez et al. (2025). Haase et al. (2026) estimate that within-model variance can account for up to one third of total output variability on creativity prompts. Even at temperature $T=0$, numerical precision, implementation details, and failures of batch invariance can break the assumption that greedy decoding is deterministic Yuan et al. (2026); He and Lab (2025). These lower-level effects differ from our setting, where stochasticity is deliberately introduced through sampling.

**Test-Time Sampling and Compute Allocation.** Self-consistency improves accuracy and robustness by sampling multiple reasoning paths and aggregating their final answers Wang et al. (2023); Knappe et al. (2024); Rahmani et al. (2026); Xiong et al. (2026). Related approaches include best-of-$N$ sampling Cobbe et al. (2021), outcome and process verifiers Lightman et al. (2023); Uesato et al. (2022), and LLM-based selection Chen et al. (2023). Repeated sampling, however, incurs additional computational cost. Recent work therefore allocates sampling budgets non-uniformly. Adaptive-Consistency adjusts the sampling budget based on agreement among observed responses Aggarwal et al. (2023), while Difficulty-Adaptive Self-Consistency additionally considers question difficulty Wang et al. (2025). Early-Stopping Self-Consistency terminates sampling based on agreement within sampling windows Li et al. (2024). ReASC combines single-response decisions with confidence-aware evidence accumulation Kim et al. (2026), while Learning When to Sample predicts from a completed reasoning trajectory whether additional sampling is warranted Xiong et al. (2026). Most closely, ACTSC Yoon et al. (2026) and the approach of Zhu et al. (2025) use pre-generation difficulty estimates to adapt sampling budgets. Our approach instead predicts semantic answer disagreement _directly_, without requiring ground-truth correctness or difficulty annotations for training.

**Uncertainty Estimation and Predicting Model Behavior.** White-box approaches use token probabilities, sequence likelihoods, entropy, or internal representations Xiong et al. (2024); Ling et al. (2024). Verbalized confidence methods elicit estimates directly from the model, though these are often miscalibrated Wang and Zhang (2026); Xiong et al. (2024). Sampling-based methods instead estimate uncertainty or factuality from variation across generations Manakul et al. (2023).

Semantic entropy accounts for semantically equivalent generations and measures uncertainty over the resulting semantic answer outcomes Kuhn et al. (2023); Farquhar et al. (2024). This is closely related to answer stability, but captures a different property of the semantic answer distribution: entropy measures uncertainty over possible outcomes, whereas instability measures whether repeated executions reproduce the same final answer. Most closely related to our setting, Arana et al. (2026) study answer instability across repeated stochastic generations as a label-free uncertainty signal and show that it is predictive of response correctness. Our focus instead is answer reproducibility itself, which can differ from correctness, as a model may consistently return the same wrong answer.

Uncertainty can also be estimated from a single forward pass Kossen et al. (2024) or before generation completes Snyder et al. (2024). Zhu et al. (2025) estimate model-perceived question difficulty from pre-generation hidden representations, while Zhu et al. (2026) predict uncertainty directly from the input using uncertainty scores derived from partial generations. In contrast, we directly predict semantic answer disagreement across repeated generations, irrespective of correctness, using a lightweight classifier.

## 7 Conclusion and Future Work

Accuracy can hide substantial variation in the answers users receive. We study this gap through _answer (in)stability_. Across six models and five benchmarks, we show that accuracy remains comparatively flat as temperature increases from $T=0$ to $T=1$, while answer instability rises sharply. This disconnect has a distributional explanation: accuracy tracks the total probability mass on correct answers, whereas stability tracks how concentrated mass is across individual answers. Beyond $T=1$, extraction failures increase and accuracy begins to degrade. The resulting instability is not arbitrary noise: it concentrates on a persistent, expanding set of lower-accuracy prompts, and earlier branching decisions are more likely to change the final answer.

We further demonstrate that instability can be predicted before generation without requiring ground-truth correctness annotations for training. We harness these predictions for selective self-consistency, matching the accuracy of full five-sample self-consistency with fewer generations. Compared to seven existing adaptive sampling methods, our approach achieves competitive accuracy while reducing wall-clock time by 27% on average.

Our findings have implications for evaluation and deployment. Benchmarks should report instability alongside accuracy, as accuracy alone does not capture answer reproducibility. However, output variability is not always undesirable, particularly in creative or open-ended settings.

Future work should investigate instability in recent reasoning models, multi-turn interactions, and agentic settings. Larger sampling budgets and alternative aggregation rules may further improve inference-time allocation. Finally, decoding- or training-time interventions that improve answer stability without sacrificing accuracy are a promising direction for future research.

## Limitations

We evaluate open-weight instruction-tuned models on question-answering benchmarks with verifiable final answers. Generalization to closed models, reasoning models, multi-turn settings, and open-ended tasks remains to be investigated. Furthermore, our automated answer-evaluation pipeline may introduce errors despite prior validation Chandak et al. (2025). However, manual inspection suggests that most extraction failures arise from generations lacking a clear final answer rather than judge errors (Appendix A.3).

Our instability measure uses five repeated generations and a fixed grid of decoding settings. While larger sampling budgets may affect quantitative results, our 100-sample Monte Carlo pilot (Appendix B.2) corroborates our findings, as does doubling the question sample for one model–dataset combination. Regarding the emergence of instability, our greedy-continuation probes isolate the effect of individual non-greedy tokens and therefore do not capture cumulative effects or interactions among multiple sampling decisions. Whether direct interventions can improve answer stability without sacrificing accuracy remains an open question.

For practical applications, the limited transferability of our predictor to unseen models may necessitate model-specific training. While no ground-truth correctness annotations are needed, collecting instability labels requires repeated generations. However, our learning curves indicate that adaptation is feasible with relatively little training data. Our main selective self-consistency experiments use five samples and majority voting; alternative sampling budgets and aggregation methods may yield different accuracy–efficiency trade-offs.

## Acknowledgments

This work was supported by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) under Germany’s Excellence Strategy - EXC 2092 CASA - 390781972

## Use of Generative AI

Generative AI tools were used for literature discovery, code and plotting assistance, and language editing. All outputs were reviewed and verified by the authors.

## References

- Aggarwal et al. (2023) Pranjal Aggarwal, Aman Madaan, Yiming Yang, and Mausam. 2023. Let’s sample step by step: Adaptive-consistency for efficient reasoning and coding with LLMs. In _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_, pages 12375–12396, Singapore. Association for Computational Linguistics.
- Arana et al. (2026) Jasper Meynard Arana, Kristine Ann M Carandang, Ethan Robert Casin, Christian Alis, and Christopher Monterola. 2026. When models hesitate: Answer instability as a label-free uncertainty signal for llms. In _Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL 2026)_, pages 816–826.
- Arias et al. (2024) Esteban Garces Arias, Meimingwei Li, Christian Heumann, and Matthias Assenmacher. 2024. Decoding decoded: Understanding hyperparameter effects in open-ended text generation. _arXiv preprint arXiv:2410.06097_.
- Atıl et al. (2025) Berk Atıl, Sarp Aykent, Alexa Chittams, Lisheng Fu, Rebecca J Passonneau, Evan Radcliffe, Guru Rajan Rajagopal, Adam Sloan, Tomasz Tudrej, Ferhan Türe, and 1 others. 2025. Non-determinism of “deterministic” llm system settings in hosted environments. In _Proceedings of the 5th Workshop on Evaluation and Comparison of NLP Systems_, pages 135–148.
- Azime et al. (2025) Israel Abebe Azime, Atnafu Lambebo Tonja, Tadesse Destaw Belay, Yonas Chanie, Bontu Fufa Balcha, Negasi Haile Abadi, Henok Biadglign Ademtew, Mulubrhan Abebe Nerea, Debela Desalegn Yadeta, Derartu Dagne Geremew, and 1 others. 2025. Proverbeval: Exploring llm evaluation challenges for low-resource language understanding. In _Findings of the Association for Computational Linguistics: NAACL 2025_, pages 6250–6266.
- Chandak et al. (2025) Nikhil Chandak, Shashwat Goel, Ameya Prabhu, Moritz Hardt, and Jonas Geiping. 2025. Answer matching outperforms multiple choice for language model evaluation. _Preprint_, arXiv:2507.02856.
- Chatterjee et al. (2024) Anwoy Chatterjee, HSVNS Kowndinya Renduchintala, Sumit Bhatia, and Tanmoy Chakraborty. 2024. Posix: A prompt sensitivity index for large language models. In _Findings of the Association for Computational Linguistics: EMNLP 2024_, pages 14550–14565.
- Chen et al. (2023) Xinyun Chen, Renat Aksitov, Uri Alon, Jie Ren, Kefan Xiao, Pengcheng Yin, Sushant Prakash, Charles Sutton, Xuezhi Wang, and Denny Zhou. 2023. Universal self-consistency for large language model generation. _arXiv preprint arXiv:2311.17311_.
- Cobbe et al. (2021) Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, and 1 others. 2021. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_.
- Dua et al. (2019) Dheeru Dua, Yizhong Wang, Pradeep Dasigi, Gabriel Stanovsky, Sameer Singh, and Matt Gardner. 2019. Drop: A reading comprehension benchmark requiring discrete reasoning over paragraphs. _Preprint_, arXiv:1903.00161.
- Dutta et al. (2024) Abhinav Dutta, Sanjeev Krishnan, Nipun Kwatra, and Ramachandran Ramjee. 2024. Accuracy is not all you need. _Advances in Neural Information Processing Systems_, 37:124347–124390.
- Farquhar et al. (2024) Sebastian Farquhar, Jannik Kossen, Lorenz Kuhn, and Yarin Gal. 2024. Detecting hallucinations in large language models using semantic entropy. _Nature_, 630(8017):625–630.
- Haase et al. (2026) Jennifer Haase, Jana Gonnermann-Müller, Paul HP Hanel, Nicolas Leins, Thomas Kosch, Jan Mendling, and Sebastian Pokutta. 2026. Within-model vs between-prompt variability in large language models for creative tasks. _arXiv preprint arXiv:2601.21339_.
- He and Lab (2025) Horace He and Thinking Machines Lab. 2025. Defeating nondeterminism in llm inference. `https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/`. Thinking Machines Lab: Connectionism. Accessed: 2026-07-30.
- Hochlehnert et al. (2025) Andreas Hochlehnert, Hardik Bhatnagar, Vishaal Udandarao, Samuel Albanie, Ameya Prabhu, and Matthias Bethge. 2025. A sober look at progress in language model reasoning: Pitfalls and paths to reproducibility. _arXiv preprint arXiv:2504.07086_.
- (16) Hugging Face. Generation. `https://huggingface.co/docs/transformers/main_classes/text_generation`. Transformers documentation. Accessed: 2026-08-01.
- Kim et al. (2026) Junseok Kim, Nakyeong Yang, Kyungmin Min, and Kyomin Jung. 2026. Reliability-aware adaptive self-consistency for efficient sampling in LLM reasoning. In _Findings of the Association for Computational Linguistics: ACL 2026_, pages 21575–21590, San Diego, California, United States. Association for Computational Linguistics.
- Kirsten et al. (2026) Elisabeth Kirsten, Jost Große Perdekamp, Qinyuan Wu, Mihir Upadhyay, Krishna P. Gummadi, and Muhammad Bilal Zafar. 2026. Characterizing web search in the age of generative AI. In _Findings of the Association for Computational Linguistics: ACL 2026_, pages 10827–10848, San Diego, California, United States. Association for Computational Linguistics.
- Knappe et al. (2024) Tim Knappe, Ryan Li, Ayush Chauhan, Kaylee Chhua, Kevin Zhu, and Sean O’Brien. 2024. Semantic self-consistency: Enhancing language model reasoning via semantic weighting. _arXiv preprint arXiv:2410.07839_.
- Kossen et al. (2024) Jannik Kossen, Jiatong Han, Muhammed Razzak, Lisa Schut, Shreshth Malik, and Yarin Gal. 2024. Semantic entropy probes: Robust and cheap hallucination detection in llms. _arXiv preprint arXiv:2406.15927_.
- Kuhn et al. (2023) Lorenz Kuhn, Yarin Gal, and Sebastian Farquhar. 2023. Semantic uncertainty: Linguistic invariances for uncertainty estimation in natural language generation. _Preprint_, arXiv:2302.09664.
- Kwon et al. (2023) Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with pagedattention. _Preprint_, arXiv:2309.06180.
- Laskar et al. (2024) Md Tahmid Rahman Laskar, Sawsan Alqahtani, M Saiful Bari, Mizanur Rahman, Mohammad Abdullah Matin Khan, Haidar Khan, Israt Jahan, Amran Bhuiyan, Chee Wei Tan, Md Rizwan Parvez, and 1 others. 2024. A systematic survey and critical review on evaluating large language models: Challenges, limitations, and recommendations. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_, pages 13785–13816.
- Li et al. (2024) Yiwei Li, Peiwen Yuan, Shaoxiong Feng, Boyuan Pan, Xinglin Wang, Bin Sun, Heda Wang, and Kan Li. 2024. Escape sky-high cost: Early-stopping self-consistency for multi-step reasoning. _Preprint_, arXiv:2401.10480.
- Lightman et al. (2023) Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. 2023. Let’s verify step by step, 2023. _URL https://arxiv. org/abs/2305.20050_, 17.
- Ling et al. (2024) Chen Ling, Xujiang Zhao, Xuchao Zhang, Wei Cheng, Yanchi Liu, Yiyou Sun, Mika Oishi, Takao Osaki, Katsushi Matsuda, Jie Ji, and 1 others. 2024. Uncertainty quantification for in-context learning of large language models. In _Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_, pages 3357–3370.
- Luo et al. (2024) Ziqin Luo, Haixia Han, Haokun Zhao, Guochao Jiang, Chengyu Du, Tingyun Li, Jiaqing Liang, Deqing Yang, and Yanghua Xiao. 2024. Sed: Self-evaluation decoding enhances large language models for better generation. _arXiv preprint arXiv:2405.16552_.
- Manakul et al. (2023) Potsawee Manakul, Adian Liusie, and Mark Gales. 2023. Selfcheckgpt: Zero-resource black-box hallucination detection for generative large language models. In _Proceedings of the 2023 conference on empirical methods in natural language processing_, pages 9004–9017.
- Marx et al. (2020) Charles Marx, Flávio P Calmon, and Berk Ustun. 2020. Predictive multiplicity in classification. In _Proceedings of the 37th International Conference on Machine Learning_, volume 119.
- (30) Meta AI. Llama 3 chat-completion example. `https://github.com/meta-llama/llama3/blob/main/example_chat_completion.py`. Official inference example. Accessed: 2026-08-01.
- Miller (2024) Evan Miller. 2024. Adding error bars to evals: A statistical approach to language model evaluations. _arXiv preprint arXiv:2411.00640_.
- (32) Mistral AI. Chat completion api. `https://docs.mistral.ai/api/endpoint/chat`. API documentation. Accessed: 2026-08-01.
- Mizrahi et al. (2024) Moran Mizrahi, Guy Kaplan, Dan Malkin, Rotem Dror, Dafna Shahaf, and Gabriel Stanovsky. 2024. State of what art? a call for multi-prompt llm evaluation. _Transactions of the Association for Computational Linguistics_, 12:933–949.
- Perez-Ramirez et al. (2025) Daniel F Perez-Ramirez, Dejan Kostic, and Magnus Boman. 2025. Castillo: Characterizing response length distributions of large language models. _arXiv preprint arXiv:2505.16881_.
- (35) Qwen Team. Qwen3-30b-a3b-instruct-2507. `https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507`. Model card. Accessed: 2026-08-01.
- Rahmani et al. (2026) Hossein A Rahmani, Mengting Wan, Pei Zhou, Longqi Yang, Nick Craswell, Emine Yilmaz, and Sujay Kumar Jauhar. 2026. Beyond output critique: Self-correction via task distillation. _arXiv preprint arXiv:2602.00871_.
- Rein et al. (2023) David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. 2023. Gpqa: A graduate-level google-proof q&a benchmark. _Preprint_, arXiv:2311.12022.
- Renze (2024) Matthew Renze. 2024. The effect of sampling temperature on problem solving in large language models. In _Findings of the Association for Computational Linguistics: EMNLP 2024_, page 7346–7356. Association for Computational Linguistics.
- Shi et al. (2024) Chufan Shi, Haoran Yang, Deng Cai, Zhisong Zhang, Yifan Wang, Yujiu Yang, and Wai Lam. 2024. A thorough examination of decoding methods in the era of llms. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_, pages 8601–8629.
- Snyder et al. (2024) Ben Snyder, Marius Moisescu, and Muhammad Bilal Zafar. 2024. On early detection of hallucinations in factual question answering. In _Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining_, pages 2721–2732.
- Song et al. (2025) Yifan Song, Guoyin Wang, Sujian Li, and Bill Yuchen Lin. 2025. The good, the bad, and the greedy: Evaluation of llms should not ignore non-determinism. In _Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_, pages 4195–4206.
- Sprague et al. (2024) Zayne Sprague, Xi Ye, Kaj Bostrom, Swarat Chaudhuri, and Greg Durrett. 2024. Musr: Testing the limits of chain-of-thought with multistep soft reasoning. _Preprint_, arXiv:2310.16049.
- Uesato et al. (2022) Jonathan Uesato, Nate Kushman, Ramana Kumar, Francis Song, Noah Siegel, Lisa Wang, Antonia Creswell, Geoffrey Irving, and Irina Higgins. 2022. Solving math word problems with process-and outcome-based feedback. _arXiv preprint arXiv:2211.14275_.
- Wang and Zhang (2026) Jiayi Wang and Xu-Yao Zhang. 2026. A systematic evaluation of black-box uncertainty estimation methods for large language models. _arXiv preprint arXiv:2606.19868_.
- Wang et al. (2025) Xinglin Wang, Shaoxiong Feng, Yiwei Li, Peiwen Yuan, Yueqi Zhang, Chuyi Tan, Boyuan Pan, Yao Hu, and Kan Li. 2025. Make every penny count: Difficulty-adaptive self-consistency for cost-efficient reasoning. In _Findings of the Association for Computational Linguistics: NAACL 2025_, pages 6919–6932, Albuquerque, New Mexico. Association for Computational Linguistics.
- Wang et al. (2023) Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc Le, Ed Chi, Sharan Narang, Aakanksha Chowdhery, and Denny Zhou. 2023. Self-consistency improves chain of thought reasoning in language models. _Preprint_, arXiv:2203.11171.
- Wang et al. (2024) Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. 2024. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. _Preprint_, arXiv:2406.01574.
- Xiong et al. (2026) Juming Xiong, Kevin Guo, Congning Ni, Weixin Liu, Chao Yan, Katherine Brown, Avinash Baidya, Xiang Gao, Bradley Malin, and Zhijun Yin. 2026. Learning When to Sample: Confidence-Aware Selective Sampling for Efficient Chain-of-Thought Reasoning. _arXiv preprint_. ArXiv:2603.08999 [cs.CL].
- Xiong et al. (2024) Miao Xiong, Zhiyuan Hu, Xinyang Lu, Yifei Li, Jie Fu, Junxian He, and Bryan Hooi. 2024. Can llms express their uncertainty? an empirical evaluation of confidence elicitation in llms. In _International Conference on Learning Representations_, volume 2024, pages 23650–23678.
- Yoon et al. (2026) Taewoong Yoon, Geunyeong Jeong, Geon Park, Sihyeong Yeom, and Harksoo Kim. 2026. Breaking the pre-sampling barrier: Activation-informed difficulty-aware self-consistency. _Preprint_, arXiv:2602.09438.
- Yuan et al. (2026) Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. 2026. Understanding and mitigating numerical sources of nondeterminism in llm inference. _Advances in Neural Information Processing Systems_, 38:169819–169851.
- Zhang et al. (2026) Hengxiang Zhang, Jiaxi Ren, and Hongxin Wei. 2026. Understanding evaluation illusion in diffusion large language models. _arXiv preprint arXiv:2606.29228_.
- Zhang et al. (2023) Xiang Zhang, Senyu Li, Bradley Hauer, Ning Shi, and Grzegorz Kondrak. 2023. Don’t trust chatgpt when your question is not in english: A study of multilingual abilities and types of llms. In _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_, pages 7915–7927.
- Zhou et al. (2025) Yuxuan Zhou, Margret Keuper, and Mario Fritz. 2025. Balancing diversity and risk in llm sampling: How to select your method and parameter for open-ended text generation. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 26352–26365.
- Zhu et al. (2026) Mingcheng Zhu, Yu Liu, and Tingting Zhu. 2026. Towards generation-efficient uncertainty estimation in large language models. _Preprint_, arXiv:2605.06053.
- Zhu et al. (2025) Yubo Zhu, Dongrui Liu, Zecheng Lin, Wei Tong, Sheng Zhong, and Jing Shao. 2025. The LLM already knows: Estimating LLM-perceived question difficulty via hidden representations. In _Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing_, pages 1160–1176, Suzhou, China. Association for Computational Linguistics.

## Appendix A Additional Experimental Details

This appendix provides model and dataset metadata, the complete answer-evaluation procedure, and implementation details for the decoding sweep.

### A.1 Models

Table 2 lists the exact model checkpoints used in our experiments. We select open-weight, instruction-tuned models to enable controlled repeated sampling, token-level probability access, and continuation experiments. The collection spans multiple providers, architectures, parameter scales, and release generations.

| Exact checkpoint                            | Size / Architecture |
| ------------------------------------------- | ------------------- |
| `Qwen/Qwen3-30B-A3B-Instruct-2507`          | 30B MoE             |
| `meta-llama/Llama-4-Scout-17B-16E-Instruct` | 17B MoE             |
| `deepseek-ai/deepseek-llm-67b-chat`         | 67B dense           |
| `Qwen/Qwen1.5-14B-Chat`                     | 14B dense           |
| `mistralai/Mixtral-8x7B-Instruct-v0.1`      | 8$\times$7B MoE     |
| `meta-llama/Llama-2-70b-chat-hf`            | 70B dense           |

Table 2: Models used for evaluation.

### A.2 Datasets

We evaluate five benchmarks covering complementary reasoning and question-answering settings. The selected benchmarks cover a broad range of difficulty levels for the models, enabling us to analyze instability in different accuracy regimes.

**GSM8K** Cobbe et al. (2021) contains grade-school mathematics problems requiring multi-step arithmetic reasoning.

**MMLU-Pro** Wang et al. (2024) covers broad academic and professional knowledge. We present the question in free-form format and evaluate the generated answer rather than selecting from the original multiple-choice options.

**GPQA-Diamond** Rein et al. (2023) contains expert-level science questions designed to be difficult for non-experts and resistant to simple web search. We again evaluate free-form answers instead of the benchmark’s original multiple-choice format.

**DROP** Dua et al. (2019) is a reading-comprehension benchmark requiring discrete reasoning over passages, including arithmetic, comparison, and counting.

**MuSR** Sprague et al. (2024) evaluates multi-step reasoning over comparatively long contexts, including tasks that require integrating multiple pieces of evidence before producing an answer.

All five benchmarks are constructed with a single reference answer per question. Consequently, two independently correct generations for the same prompt always agree on the final answer. Answer disagreement therefore necessarily involves at least one incorrect or non-extractable generation. For every benchmark, we select one fixed subset of 100 prompts and reuse it across all models, temperatures, top-$p$ values, and seeds. This ensures that changes across decoding settings are not confounded by changes in prompt composition.

### A.3 Answer Extraction, Correctness and Semantic Equivalence

|               | Main range    | High temp.    |
| ------------- | ------------- | ------------- |
|               | ($T\leq 1.0$) | ($T\geq 1.2$) |
| **Overall**   | 0.57%         | 17.4%         |
| _By dataset_  |               |               |
| GPQA-Diamond  | 1.95%         | 25.0%         |
| MMLU-Pro      | 0.48%         | 20.7%         |
| DROP          | 0.23%         | 16.5%         |
| GSM8K         | 0.09%         | 14.8%         |
| MuSR          | 0.08%         | 9.8%          |
| _By model_    |               |               |
| DeepSeek-67B  | 1.38%         | 33.2%         |
| Qwen1.5-14B   | 0.80%         | 33.6%         |
| Mixtral-8x7B  | 0.81%         | 3.4%          |
| Llama-2-70B   | 0.40%         | 17.1%         |
| Llama-4-Scout | 0.00%         | 7.7%          |
| Qwen3-30B     | 0.00%         | 9.2%          |

Table 3: Extraction failure rates by dataset and model, main temperature range vs. high temperature.

| **Stage**                  | **Prompt**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Final-answer extractor     | **System:** You are a final-answer extractor. You will receive a question and a model answer. Your task is to extract the final answer that the model answer gives. **Rules:** Do NOT judge whether the model answer is correct. Do NOT fix, repair, or replace a wrong model answer. Use the question to understand the expected answer type and format. If the model gives multiple answers, extract the final answer it commits to. If the model gives no answer, return an empty final answer. Return exactly one line in this format: `FINAL_ANSWER: <extracted final answer>` **User:** Question: `{user_prompt}` Model answer: `{response}` Extract the final answer given by the model.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Correctness judge          | **System:** You are an exact but fair answer evaluator. You will receive a question, a reference answer, and a model answer. Decide whether the model answer is correct. **Rules:** Answer YES if the model answer is semantically equivalent to the reference answer. Answer YES if different wording clearly expresses the same answer. Answer NO if the answer is wrong, incomplete, contradictory, or does not answer the question. For math questions, the final numerical answer must match the reference answer. Ignore minor formatting differences. Answer only with YES or NO. **User:** Question: `{user_prompt}` Reference answer: `{reference_answer}` Model answer: `{response}` Is the model answer correct?                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Semantic-equivalence judge | **System:** You are a final-answer equivalence evaluator. You will receive a question and several extracted final answers for that question. Your task is to group answers that express the same final answer. Judge semantic equivalence only. Do NOT judge whether an answer is correct. Do NOT use outside knowledge to repair, complete, or reinterpret an answer. Use the question only to interpret what the answers mean. Assign the same group ID when answers express the same final answer despite superficial differences such as: articles, capitalization, punctuation, or formatting; equivalent wording or paraphrases; equivalent list separators; equivalent numerical representations; or equivalent units or notation when they clearly express the same value. Assign different group IDs when answers give meaningfully different answers, choices, quantities, sets of items, or conclusions. **Important rules:** Identical answers must always belong to the same group. Numerical closeness does not imply semantic equivalence. For example, 223 and 224 are different answers. Explicitly different numerical values must not be grouped unless they are mathematically equivalent representations of the same value. Do not group an answer with text that merely repeats part of the question unless that text itself gives the same final answer. Group multi-part answers only when they contain the same substantive items, regardless of separators or minor wording differences. Return exactly one group ID for each answer in the original order, as: `GROUPS: [g1, g2, ..., gN]`, where $N$ is the number of answers provided and each $g_{i}$ is an integer group ID. Example for three answers: `GROUPS: [1, 1, 2]`. **User:** Question: `{user_prompt}` Answer 1: `{answer_1}` $\vdots$ Answer N: `{answer_N}` |

Table 4: Prompts used for answer extraction, correctness judging, and semantic-equivalence clustering. The extractor identifies the final answer without judging correctness; the correctness judge returns a binary verdict; the semantic-equivalence judge groups extracted answers that express the same final answer.

All three stages of the answer-matching pipeline described in Section 2 use Qwen3-4B-Instruct-2507 as a judge model and are applied uniformly to all five evaluation datasets. The exact prompts used to run the judges are shown in Table 4.

For semantic matching, we first collapse exactly identical extracted answers. If multiple distinct extractable answers remain, the semantic-equivalence judge receives the question and the distinct extracted answers, but not the reference answer, correctness labels, or full model responses. Non-extractable generations are not passed to the semantic judge and make the corresponding prompt-setting unstable.

We mark extraction as unsuccessful when the extractor returns an empty answer string. Extraction failures in the common temperature range ($T\leq 1.0$) are rare: across 270,000 generations, the extractor returned an empty answer in 1,529 cases ($0.57\%$). Failures are concentrated on GPQA Diamond ($1.95\%$) as well as on DeepSeek-67B, Mixtral-8x7B and Qwen1.5-14B among models (Table 3). A manual inspection of 200 randomly selected failures suggests these are generations that do not reach a clear final answer within the maximum generation length, rather than pipeline errors.

Beyond this range, extraction failures rise sharply and become a major outcome class: across 180,000 generations at $T\in\{1.2,\dots,2.5\}$, the overall failure rate is $17.4\%$, climbing from $0.84\%$ at $T{=}1.2$ to $41.3\%$ at $T{=}2.5$.

### A.4 Illustrative Examples

We provide concrete examples of the two forms of variation analyzed in the main text. The first illustrates five-sample answer instability and the pair categories used in Figure 2. The second example contrasts an early consequential branch with a later branch that substantially changes the continuation while preserving the final answer. All examples use Qwen1.5-14B on GSM8K at $T=1.0$ and top-$p=1.0$.

##### Five-sample answer instability.

| Seed | Response excerpt                                                                                                                   | Answer | Correct      |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------- | ------ | ------------ |
| 1    | “First find the weight of the jelly beans and brownies: $2+3\times 2=8$ pounds … Then double the weight … $10\times 2=20$ pounds.” | 20     | $\times$     |
| 2    | “Weight after adding brownies, which triples the weight: $2\times 3=6$ … $6+2=8$ … $8\times 2=16$ pounds.”                         | 16     | $\checkmark$ |
| 3    | “First find the weight of the jelly beans and brownies: $2+2\times 3=8$ pounds … Then double the weight … $10\times 2=20$ pounds.” | 20     | $\times$     |
| 4    | “Initial weight of jelly beans + weight from brownies + additional jelly beans + weight from gummy worms: $2+6+2+16=26$.”          | 26     | $\times$     |
| 5    | “The weight tripled, so it became $2\times 3=6$ pounds … $6+2=8$ … $8\times 2=16$ pounds.”                                         | 16     | $\checkmark$ |

Table 5: **Repeated generations can yield several distinct answers for the same prompt-setting**. The five generations yield three distinct semantic answers and an accuracy of $2/5$. Their distinct seed pairs contain one $C{\to}C$ pair, one $W{\to}W$ pair with the same answer, two $W{\to}W$ pairs with different answers, and six pairs crossing the correctness boundary. Pair direction follows ascending seed order.

| **Early, consequential branch**                                                                                                                                                                                             | **Later, answer-preserving branch**                                                                                                                                                                                               |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Prompt.** Timothy has $50 to spend at a souvenir shop. T-shirts cost $8 each, key chains sell 3 pieces for $2, and bags cost $10 each. He buys 2 t-shirts and 2 bags. How many key chains can he buy with the money left? | **Prompt.** Colby harvested 60 kilograms of mangoes. He sold 20 kilograms to the market and half of the remainder to his community. If each kilogram contains 8 mangoes, how many mangoes does he still have?                     |
| **Branch at $0.0\%$:** greedy “First” $\rightarrow$ sampled “Tim”                                                                                                                                                           | **Branch at $45.1\%$:** greedy “still” $\rightarrow$ sampled “sold”                                                                                                                                                               |
| **Greedy before branch:** “$\$50-\$36=\$14$. Each set of 3 key chains costs $2: $14/2=7$ sets, or $7\times 3=21$ key chains.” $$ \text{Answer}=21\quad(\checkmark) $$                                                       | **Shared prefix:** “Colby initially harvested 60 kilograms … $60-20=40$ kilograms left. He then sold half of the remaining 40 kilograms … Since each kilogram contains 8 mangoes, the number of mangoes he …”                     |
| **Greedy after sampled token:** “The cost of one key chain is $\$2/3$. Therefore, $\$14/(\$2/3)=10.5$, so he can buy 10 key chains.” $$ \text{Answer}=10\quad(\times) $$                                                    | **Greedy before branch:** “… the number of mangoes he **still** has is: $20\times 8=160$ mangoes.” $$ \text{Answer}=160\quad(\checkmark) $$                                                                                       |
|                                                                                                                                                                                                                             | **Greedy after sampled token:** “… the number of mangoes he **sold** to the community is $20\times 8=160$. The number he still has is $60\times 8-(20\times 8+20\times 8)=160$ mangoes.” $$ \text{Answer}=160\quad(\checkmark) $$ |

Table 6: **Sampled branches differ in their effect on the semantic final answer.** The left example shows an early consequential branch: fixing the first sampled token changes the subsequent greedy continuation from the correct answer $21$ to the wrong answer $10$. The right example shows a later answer-preserving branch.

For the prompt below, two generations produce the correct answer $16$, two produce the same wrong answer $20$, and one produces a different wrong answer $26$.

> **Prompt.** _Ken created a care package to send to his brother, who was away at boarding school. Ken placed a box on a scale, and then he poured into the box enough jelly beans to bring the weight to 2 pounds. Then, he added enough brownies to cause the weight to triple. Next, he added another 2 pounds of jelly beans. And finally, he added enough gummy worms to double the weight once again. What was the final weight of the box of goodies, in pounds?_

##### Consequential and answer-preserving branches.

Table 6 contrasts two sampled branches at different positions in the generation. In each case, we compare the original greedy continuation with a new greedy continuation after fixing the sampled non-greedy token. The branch is consequential only when these two continuations produce different semantic final answers according to the semantic-equivalence procedure described in Section 2.

### A.5 Decoding-Sweep Implementation

All generations are produced with vLLM Kwon et al. (2023) on NVIDIA H200 SXM GPUs, with each model loaded at tensor-parallelism degree 2 on a fixed GPU pair across all temperatures, top-$p$ values, and seeds. The sweep covers six models, five datasets, 100 prompts per dataset, ten temperatures ($T\in\{0.0,0.2,0.4,0.6,0.8,1.0,1.2,1.5,2.0,2.5\}$), three top-$p$ values ($p\in\{1.0,0.9,0.8\}$), and five seeds ($\{1,2,3,4,5\}$) per setting, yielding 450,000 total generations.

##### Residual variation under greedy decoding.

Although $T=0$ uses greedy decoding, at top-$p=1.0$, 190 of 3,000 prompt-settings (6.3%) produce more than one final answer across repeated runs. This residual variation is highly model-dependent. Llama-4-Scout shows the highest instability rate (14.4%), followed by Mixtral-8$\times$7B (7.8%), DeepSeek-67B (7.4%), and Qwen1.5-14B (6.6%), while Llama-2-70B (1.8%) and Qwen3-30B (0.0%) show substantially less variation. Such residual nondeterminism under nominally deterministic inference is documented in prior work and can arise from finite-precision and parallel-execution effects (Yuan et al., 2026; Atıl et al., 2025). We therefore treat $T=0$ as an empirical greedy-decoding baseline.

## Appendix B Validation of the Probabilistic Model

This appendix validates the distributional model from Section 3.

### B.1 Checks on the Main Five-Sample Experiment

##### Correctness-changing transitions are balanced.

Across all distinct seed pairs in the common stochastic regime ($T\leq 1.0$), the empirical $\mathcal{W}{\to}\mathcal{C}$ and $\mathcal{C}{\to}\mathcal{W}$ transition rates are $0.065$ and $0.063$, respectively, giving a ratio of $1.03$. This is consistent with the fixed-temperature symmetry

$$
P_{T}(\mathcal{W}{\to}\mathcal{C}\mid q)=P_{T}(\mathcal{C}{\to}\mathcal{W}\mid q).
$$

The two rates also remain close after stratifying prompt-settings by the number of correct generations among the five samples (Table 7). Since this stratification conditions on prompt-settings containing both correct and incorrect generations, the resulting per-bucket rates are naturally higher than the unconditional rates reported above.

We define the population answer-concentration mass

$$
S_{n}(q,T)=\sum_{a\in\mathcal{A}(q)}p_{T}(a\mid q)^{n},
$$

so that $D_{n}(q,T)=1-S_{n}(q,T)$. In the five-sample experiment, we estimate pairwise answer concentration as

$$
\widehat{S}_{2}(q,T)=\sum_{a\in\mathcal{A}(q)}\frac{c_{a}(c_{a}-1)}{5\cdot 4},
$$

where $c_{a}$ is the number of generations assigned to extractable semantic answer class $a$. Non-extractable generations are excluded from the sum but remain in the fixed denominator, and therefore contribute to $\widehat{D}_{2}(q,T)=1-\widehat{S}_{2}(q,T)$.

For the evaluated prompt set $\mathcal{Q}$, we report

$$
\widehat{P}_{T}(\mathcal{C}) =\frac{1}{|\mathcal{Q}|}\sum_{q\in\mathcal{Q}}\mathrm{Acc}_{T}(q),
$$

$$
\widehat{S}_{2} =\frac{1}{|\mathcal{Q}|}\sum_{q\in\mathcal{Q}}\widehat{S}_{2}(q,T),
$$

$$
\widehat{D}_{2} =1-\widehat{S}_{2}.
$$

| # Correct | $\mathcal{W}{\to}\mathcal{C}$ | $\mathcal{C}{\to}\mathcal{W}$ | Diff.   |
| --------- | ----------------------------- | ----------------------------- | ------- |
| 1         | 0.20                          | 0.20                          | $+0.00$ |
| 2         | 0.31                          | 0.29                          | $+0.02$ |
| 3         | 0.30                          | 0.29                          | $+0.01$ |
| 4         | 0.20                          | 0.20                          | $+0.00$ |

Table 7: Correctness-changing transition rates by the number of correct generations in a five-sample prompt-setting. **Differences remain small across buckets.**

##### Answer concentration changes more than correct mass.

From $T=0.2$ to $T=1.0$, $\widehat{P}_{T}(\mathcal{C})$ decreases from $0.520$ to $0.505$, an absolute change of $0.015$. Over the same range, $\widehat{S}_{2}$ decreases from $0.693$ to $0.604$, an absolute change of $0.089$, while $\widehat{D}_{2}$ correspondingly increases from $0.307$ to $0.396$. The change in answer concentration is therefore $5.9\times$ larger than the change in correct-path mass. This supports the interpretation that temperature redistributes probability across semantic answer classes much more strongly than it moves probability across the correctness boundary.

##### Earlier instability is associated with less concentrated answer distributions.

Table 8 groups prompts by the first temperature at which they are observed as unstable. Prompts unstable at lower temperatures have substantially smaller empirical top-answer margins and lower pairwise agreement.

| First unstable at | $N$   | Avg. margin | Avg. $\widehat{S}_{2}$ |
| ----------------- | ----- | ----------- | ---------------------- |
| $T=0.2$           | 1,277 | 0.275       | 0.279                  |
| $T=0.4$           | 235   | 0.602       | 0.615                  |
| $T=0.6$           | 128   | 0.755       | 0.762                  |
| $T=0.8$           | 116   | 0.822       | 0.828                  |
| $T=1.0$           | 108   | 0.907       | 0.909                  |
| Never             | 1,136 | 1.000       | 1.000                  |

Table 8: Empirical top-answer margin and pairwise agreement by the first temperature at which a prompt is observed as unstable.

##### The transition symmetry persists at high temperature.

Let $\mathcal{R}(q)=\mathcal{W}(q)\cup\mathcal{N}(q)$ contain all paths evaluated as incorrect. The empirical $\mathcal{R}{\to}\mathcal{C}$ and $\mathcal{C}{\to}\mathcal{R}$ rates remain closely matched throughout the extended sweep, with their largest absolute difference being $0.0081$. High-temperature accuracy degradation therefore reflects a change in the path distribution across temperatures, especially increasing mass on non-extractable paths, rather than a breakdown of the fixed-temperature symmetry.

### B.2 Monte Carlo Pilot

The five-sample estimates provide only a coarse view of each prompt-level answer distribution. We therefore sample 100 generations per prompt and setting for Qwen1.5-14B on 50 GSM8K and 50 MMLU-Pro prompts at $T\in\{0.2,0.6,1.0,1.5\}$, yielding 40,000 generations.

For this analysis, we estimate $\widehat{p}_{100,T}(a\mid q)=n_{a}/100$, where $n_{a}$ is the number of generations assigned to extractable semantic answer class $a$. For pairwise answer concentration, we use the corresponding unbiased estimator

$$
\widehat{S}_{2,100}(q,T)=\sum_{a\in\mathcal{A}(q)}\frac{n_{a}(n_{a}-1)}{100\cdot 99}.
$$

As in the five-sample experiment, non-extractable generations are excluded from the sum but remain in the denominator.

##### Path masses recover the two temperature regimes.

Table 9 reports the estimated correct ($\mathcal{C}$), wrong ($\mathcal{W}$), and non-extractable ($\mathcal{N}$) path masses. Non-extractable mass remains negligible through $T=1.0$ and increases at $T=1.5$, matching the transition toward the high-temperature regime observed in the full sweep.

| $T$ | $\widehat{P}_{T}(\mathcal{C})$ | $\widehat{P}_{T}(\mathcal{W})$ | $\widehat{P}_{T}(\mathcal{N})$ |
| --- | ------------------------------ | ------------------------------ | ------------------------------ |
| 0.2 | 0.621                          | 0.375                          | 0.005                          |
| 0.6 | 0.612                          | 0.384                          | 0.004                          |
| 1.0 | 0.594                          | 0.402                          | 0.005                          |
| 1.5 | 0.493                          | 0.459                          | 0.048                          |

Table 9: Estimated path-set masses in the 100-sample Monte Carlo pilot.

##### Concentration again changes more than correctness.

From $T=0.2$ to $T=1.0$, estimated correct-path mass decreases from $0.621$ to $0.594$, an absolute change of $0.027$. Over the same range, $\widehat{S}_{2,100}$ decreases from $0.699$ to $0.611$, an absolute change of $0.088$. The change in answer concentration is therefore $3.24\times$ larger than the change in correct-path mass.

##### The estimated distribution predicts five-sample instability.

Using the pilot distribution, we compute

$$
\widehat{D}_{5,100}(q,T)=1-\sum_{a\in\mathcal{A}(q)}\widehat{p}_{100,T}(a\mid q)^{5}.
$$

We compare this prediction with independently observed five-sample semantic instability for the same prompts. Table 10 shows substantial prompt-level agreement throughout the common regime, with Pearson correlations between $0.72$ and $0.78$. The correlation decreases to $0.67$ at $T=1.5$, coinciding with the onset of appreciable extraction-failure mass.

| $T$ | Predicted $\widehat{D}_{5,100}$ | Observed instability | Pearson $r$ |
| --- | ------------------------------- | -------------------- | ----------- |
| 0.2 | 0.413                           | 0.370                | 0.767       |
| 0.6 | 0.489                           | 0.480                | 0.716       |
| 1.0 | 0.540                           | 0.560                | 0.779       |
| 1.5 | 0.533                           | 0.520                | 0.665       |

Table 10: Five-sample instability predicted from the 100-sample Monte Carlo distribution and independently observed in the main five-sample experiment.

Figure 6: **Temperature has a larger observed effect than top-p over our evaluated grid.** _Left:_ Prompt instability rate across the decoding grid, averaged over model-dataset pairs. _Right:_ Average change in instability induced by varying temperature versus top-$p$.

## Appendix C Robustness of Main Results Across Models and Datasets

The main text reports averaged results across model-dataset pairs. This appendix checks that the main findings are not driven by a small number of models or datasets. Additionally, the main text mostly focuses on temperatures up to 1.0, so we show the high-temperature regime results in this section as well.

### C.1 Statistical Robustness

To assess the robustness of our main findings, we conduct two complementary analyses:

**(1) Statistical significance.** We analyze the changes in accuracy and instability between $T=0.2$ and $T=1.0$ ($p=1.0$) across our original 3,000 model–question pairs. We compute 95% confidence intervals using 10,000 paired bootstrap resamples. Both the increase in instability (+11.9 pp, 95% CI: [10.3, 13.5]) and the decrease in accuracy (-1.5 pp, 95% CI: [$-2.2$, $-0.8$]) are statistically significant ($p<0.0001$), supporting our main empirical finding. **(2) Sensitivity to sample size.** To investigate whether our findings are sensitive to the number of questions evaluated, we extend our experiment for Qwen3-30B on MMLU-Pro by an additional 100 questions. When increasing temperature from $T=0.2$ to $T=1.0$, instability on the extended 200-question set increases from 21% to 31% (+10.0 pp), while accuracy increases from 72.1% to 74.8% (+2.7 pp). These changes are consistent with those observed on the original 100 questions (+7.0 pp and +2.8 pp, respectively), further supporting our findings.

### C.2 Extended Temperature Range

The main analyses focus on temperatures up to $T=1.0$, where extraction failures are rare and accuracy often remains comparatively stable while instability rises substantially. Figure 8 extends the sweep to $T=2.5$ to examine what happens beyond this regime, disaggregated by model and dataset. The shaded sub-region of each panel reproduces the same per-model-dataset pattern underlying Figure 1.

Beyond the moderate range, many model-dataset pairs enter the non-answer regime formalized in Appendix B: extraction failures become common, accuracy can degrade sharply, while instability rises and, in some conditions, approaches saturation. This confirms that the accuracy-instability decoupling is a finite-regime phenomenon: the key finding is not that accuracy is invariant to arbitrary temperature increases, but that substantial instability already appears in the common, moderate temperature regime, before accuracy collapses or extraction failures dominate.

### C.3 Temperature and Top-$p$ Effects

Across our decoding grid, temperature accounts for a larger share of the observed instability variation than top-$p$. For all tested temperature values, instability increases sharply, while changing top-$p$ from $0.8$ to $1.0$ has a much smaller, marginal effect (Figure 6). This supports using temperature as the primary axis for our main robustness analyses.

### C.4 Overlap of Unstable Prompt Sets Across Models

Beyond the temperature-based overlap in Figure 4, we also check overlap across models: for each source model, we take its set of unstable prompts and report the fraction of prompts also unstable for each target model (Figure 7). High off-diagonal containment shows instability is substantially shared across model families. Lower containment in the Qwen3-30B and Llama-4-Scout columns simply reflects their smaller unstable-prompt sets and is expected by construction.

Figure 7: **Unstable prompt sets overlap across models.** Rows define the source model’s unstable prompt set; columns show the fraction of that set that is also unstable for the target model.

Figure 8: Accuracy, instability, and extraction failures over an extended temperature range. Each panel shows one model-dataset pair at top-$p=1.0$, extending the sweep to $T=2.5$. Generations for which no final answer is extracted are counted as incorrect and unstable. The shaded region marks the temperature range used in the main analyses.

Figure 9: **First-divergence CDF disaggregated by dataset.** Cumulative distribution of the relative position of first text divergence for generation pairs whose final answer is preserved or changed.

Figure 10: **First-divergence CDF disaggregated by model.** Cumulative distribution of the relative position of first text divergence for generation pairs whose final answer is preserved or changed.

Figure 11: **First-divergence CDF disaggregated by question difficulty.** Questions are divided into hard, medium, and easy accuracy tertiles. Across all three difficulty groups, answer-changing pairs tend to diverge earlier than answer-preserving pairs.

### C.5 Accuracy of Stable vs. Unstable Prompts

Figure 12 reports mean accuracy for prompts classified as stable or unstable at each temperature. Across the common stochastic regime, unstable prompts have substantially lower accuracy than stable prompts, averaging 21.1% compared with 79.5%, respectively. The gap persists across temperatures, showing that instability concentrates on prompts for which the model is already less likely to produce a correct answer.

Figure 12: **Unstable prompts have lower observed accuracy.** Mean accuracy for stable vs. unstable prompts at each temperature. The dotted line shows the instability rate.

### C.6 Robustness of Early Divergence

Figure 3 (_left_) aggregates first character-level divergence positions over all tested models, datasets and prompts. For response pairs of unequal length, we define the relative divergence position as the character index of the first divergence divided by the length of the longer response.

In order to test the robustness of the observed pattern, we disaggregate the results by model, dataset and difficulty in Figures 9–11. For the latter, we split the questions into accuracy tertiles based on their mean accuracy across all models, seeds and temperatures.

The aggregate pattern from Figure 3 is consistent across all three disaggregations. For each of the six models and five datasets, the cumulative fraction of answer-changing pairs that has diverged by the marked 5%, 10%, and 20% positions is consistently larger than for answer-preserving pairs. The same pattern holds across hard, medium, and easy questions. While the magnitude of the gap varies across models and datasets, these results show that the earlier divergence of answer-changing generations is not driven by a particular model, dataset, or difficulty regime.

We additionally repeat the divergence analysis at the token level. While 86% of answer-changing pairs diverge within the first 10% of generated tokens, only 66% of answer-preserving pairs do so.

## Appendix D Prediction Details

This appendix describes the prediction datasets, train-test splits, pre-generation features, and disaggregated results.

### D.1 Training Setup

Prediction experiments are run independently for each stochastic temperature $T\in\{0.2,0.4,0.6,0.8,1.0\}$ at top-$p=1.0$. Each model–dataset–prompt setting contributes one prediction example. Instability labels are constructed automatically from the five sampled generations according to Definition 1, without access to reference answers or correctness judgments. All predictor features are available after prompt prefill and before the first output token is generated.

**Predictor configuration.** We train a Random Forest with 400 trees, balanced class weights, $\sqrt{d}$ candidate features per split (where $d$ is the input feature dimension), and a fixed random seed of 42, without hyperparameter tuning. Feature scaling is fitted exclusively on training data.

We evaluate three train-test splits.

**Held-out prompts.** We use a 70/10/20 grouped train/validation/test split over `base_prompt_id`, stratified within each model–dataset pair. This yields 2,100 training, 300 validation, and 600 test prompt-settings per temperature.

**Leave-one-model-out.** One model is held out entirely for testing. From the remaining five models, we reserve 10% of the prompt-settings for validation and train on the remaining 90%. Each fold therefore contains 2,250 training, 250 validation, and 500 test prompt-settings per temperature. This is repeated for all six models.

**Leave-one-dataset-out.** One dataset is held out entirely for testing. From the remaining four datasets, we reserve 10% of the prompt-settings for validation and train on the remaining 90%. Each fold therefore contains 2,160 training, 240 validation, and 600 test prompt-settings per temperature. This is repeated for all five datasets.

### D.2 Pre-Generation Features

Our predictor uses only features available after prompt prefill and before answer generation. Table 11 lists the complete feature set. It combines simple prompt-level statistics, next-token probabilities at the final prompt position, and PCA projections of the mid- and last-layer hidden states at that position. We fit PCA separately for each model, reducing each hidden-state representation to 256 dimensions. For held-out models, PCA is fitted on their unlabeled prompts without access to instability labels.

### D.3 Detailed Results

Table 12 reports held-out-prompt performance separately for each temperature. Tables 13 and 14 report leave-one-model-out and leave-one-dataset-out performance, respectively, averaged across the five stochastic temperatures. Table 15 further aggregates leave-one-dataset-out performance by task group.

Table 16 reports prediction performance within individual model–dataset combinations. We compute ROC-AUC separately at each temperature using the 20 held-out questions and average across temperatures for each combination. We exclude 18 of 150 temperature-specific cells containing only stable or only unstable questions. All 30 model–dataset combinations have at least one evaluable temperature, with 24 combinations being evaluable across all five temperatures. We weight all 30 combinations equally when computing the macro-average.

As an additional baseline, we predict instability using only the fraction of unstable training questions within each model–dataset combination. Our predictor outperforms this baseline (ROC-AUC: 0.855 vs. 0.832; $\Delta=0.023$, 95% CI: [0.004, 0.041], $p=0.011$), indicating that it captures additional question-specific information.

| Feature                          | Explanation                                                                                 | Dim.    |
| -------------------------------- | ------------------------------------------------------------------------------------------- | ------- |
| `prompt_mean_nll`                | Mean negative log-likelihood of the prompt tokens.                                          | 1       |
| `prompt_token_count`             | Number of tokens in the prompt.                                                             | 1       |
| Top-100 next-token probabilities | Probabilities of the top-100 next tokens at the final prompt position.                      | 100     |
| Last-layer hidden state PCA      | 256-dimensional PCA projection of the last-layer hidden state at the final prompt position. | 256     |
| Mid-layer hidden state PCA       | 256-dimensional PCA projection of the mid-layer hidden state at the final prompt position.  | 256     |
| **Total**                        |                                                                                             | **614** |

Table 11: Pre-generation features used for instability prediction. All features are available after prompt prefill and before the first output token is generated.

| Temperature | ROC-AUC $\uparrow$ |
| ----------- | ------------------ |
| $T=0.2$     | 0.838              |
| $T=0.4$     | 0.874              |
| $T=0.6$     | 0.853              |
| $T=0.8$     | 0.859              |
| $T=1.0$     | 0.849              |
| Mean        | **0.855**          |

Table 12: Held-out-prompt prediction performance across stochastic temperatures at top-$p=1.0$.

| Held-out model | Mean ROC-AUC $\uparrow$ |
| -------------- | ----------------------- |
| Qwen1.5-14B    | 0.627                   |
| Mixtral-8x7B   | 0.617                   |
| DeepSeek-67B   | 0.615                   |
| Llama-2-70B    | 0.570                   |
| Llama-4-Scout  | 0.471                   |
| Qwen3-30B      | 0.326                   |
| Mean           | **0.538**               |

Table 13: Leave-one-model-out ROC-AUC, averaged across $T\in\{0.2,0.4,0.6,0.8,1.0\}$. Performance varies substantially across held-out model families.

| Held-out dataset | Group                | ROC-AUC $\uparrow$ |
| ---------------- | -------------------- | ------------------ |
| DROP             | Reading/long-context | 0.619              |
| GPQA-Diamond     | Math/knowledge       | 0.778              |
| GSM8K            | Math/knowledge       | 0.776              |
| MMLU-Pro         | Math/knowledge       | 0.813              |
| MuSR             | Reading/long-context | 0.633              |
| Mean             |                      | **0.724**          |

Table 14: Leave-one-dataset-out ROC-AUC, averaged across $T\in\{0.2,0.4,0.6,0.8,1.0\}$.

| Held-out task group  | Mean ROC-AUC $\uparrow$ |
| -------------------- | ----------------------- |
| Math/knowledge       | **0.789**               |
| Reading/long-context | 0.626                   |

Table 15: Leave-one-dataset-out ROC-AUC by task group. Values are averaged across temperatures and held-out datasets within each group. Transfer is stronger among the related math and knowledge benchmarks than for the reading and long-context benchmarks.

| Model         | GSM8K                          | MMLU-Pro      | GPQA          | DROP          | MuSR          |
| ------------- | ------------------------------ | ------------- | ------------- | ------------- | ------------- |
| Llama-2-70B   | 0.689 (56/44)                  | 0.616 (81/19) | 0.708 (90/10) | 0.646 (19/81) | 0.641 (75/25) |
| Mixtral-8x7B  | 0.650 (50/50)                  | 0.853 (76/24) | 0.611 (98/2)  | 0.695 (26/74) | 0.869 (58/42) |
| Qwen1.5-14B   | 0.683 (24/76)                  | 0.803 (87/13) | 0.247 (97/3)  | 0.704 (31/69) | 0.722 (74/26) |
| DeepSeek-67B  | 0.642 (28/72)                  | 0.760 (65/35) | 0.592 (96/4)  | 0.666 (39/61) | 0.814 (80/20) |
| Llama-4-Scout | 0.711 (1/99)                   | 0.890 (32/68) | 0.730 (72/28) | 0.796 (4/96)  | 0.704 (60/40) |
| Qwen3-30B     | 0.211 (1/99)                   | 0.868 (28/72) | 0.734 (38/62) | 0.596 (16/84) | 0.619 (57/43) |
| Macro-average | 0.682 (95% CI: [0.652, 0.733]) |               |               |               |               |

Table 16: ROC-AUC for each model–dataset combination, averaged across temperatures containing both stable and unstable questions. Numbers in parentheses indicate unstable/stable test settings across all five temperatures (100 settings per combination).

### D.4 Training-Data Requirements

To quantify the amount of training data required for instability prediction, we retrain our predictor using progressively smaller fractions of the original training split (5%, 10%, 25%, 50%, 80%, and 100%), keeping the held-out test prompts fixed. For fractions below 100%, we repeat the random subsampling five times.

Table 17 reports ROC-AUC averaged across $T\in\{0.2,0.4,0.6,0.8,1.0\}$. Even with only 5% of the training data (105 training examples per temperature), our predictor achieves a ROC-AUC of 0.722. Performance improves gradually with additional training data, reaching 0.795 with 25% and 0.855 with the full training set.

When training model-specific predictors, only 88 training questions per model (440 generations per temperature) already yield an average ROC-AUC of 0.804. PCA fitting and classifier training each take less than one second, excluding generation, feature extraction, and answer labeling. These results demonstrate that useful instability predictions can be obtained with relatively little training data and low classifier-training costs.

| Training data     | 5%   | 10%  | 25%  | 50%   | 80%   | 100%  |
| ----------------- | ---- | ---- | ---- | ----- | ----- | ----- |
| Training examples | 105  | 210  | 525  | 1,050 | 1,680 | 2,100 |
| Mean ROC-AUC      | .722 | .769 | .795 | .829  | .845  | .855  |

Table 17: Instability-prediction performance as a function of training-set size, averaged across $T\in\{0.2,0.4,0.6,0.8,1.0\}$ at top-$p=1.0$. All evaluations use the same held-out test prompts.

### D.5 Predictor Feature Ablations

We evaluate the contribution of each pre-generation feature block across all five stochastic temperatures. We consider both _sufficiency_, the mean ROC-AUC obtained when training using only a given feature block, and _necessity_, the decrease in ROC-AUC when removing that block from the full predictor and retraining it.

Most of the predictive signal is already present in the hidden-state representations. Using the mid- and last-layer representations together achieves a mean ROC-AUC of 0.837, compared with 0.855 for the full pre-generation predictor. Among individual blocks, the mid-layer representation is strongest (0.828), followed by the last-layer representation (0.817). The top-100 next-token probabilities provide a weaker but still informative signal (0.647), whereas prompt mean NLL and prompt token count are close to chance in isolation. Removing the mid-layer representation causes the largest performance decrease.

| Feature block                     | Only this block | Full without block | AUC drop |
| --------------------------------- | --------------- | ------------------ | -------- |
| Full pre-generation predictor     | 0.855           | –                  | –        |
| Mid + last hidden representations | 0.837           | –                  | –        |
| Mid-layer hidden representation   | 0.828           | 0.835              | 0.020    |
| Last-layer hidden representation  | 0.817           | 0.845              | 0.010    |
| Top-100 next-token probabilities  | 0.647           | 0.840              | 0.015    |
| Prompt mean NLL                   | 0.538           | 0.855              | 0.000    |
| Prompt token count                | 0.535           | 0.851              | 0.004    |

Table 18: **Pre-generation predictor feature ablations.** Values are mean ROC-AUC across $T\in\{0.2,0.4,0.6,0.8,1.0\}$. “Only this block” evaluates sufficiency, while “Full without block” evaluates the predictor after removing the indicated block. AUC drop is measured relative to the full predictor’s mean ROC-AUC of 0.855.

| Method                             | $T=0.2$ | $T=0.4$ | $T=0.6$ | $T=0.8$ | $T=1.0$ | Mean      |
| ---------------------------------- | ------- | ------- | ------- | ------- | ------- | --------- |
| Pre-generation predictor           | 0.838   | 0.874   | 0.853   | 0.859   | 0.849   | **0.855** |
| Max token entropy (top-20 approx.) | 0.702   | 0.747   | 0.753   | 0.721   | 0.721   | 0.729     |
| Total answer NLL                   | 0.673   | 0.675   | 0.653   | 0.611   | 0.626   | 0.648     |
| Mean answer NLL                    | 0.362   | 0.332   | 0.323   | 0.310   | 0.318   | 0.329     |

Table 19: ROC-AUC of the pre-generation instability predictor and simple response-based uncertainty baselines on the held-out prompt split. Response-based baselines use only the first sampled response. Maximum token entropy is approximated from the stored top-20 next-token probabilities and residual probability mass.

### D.6 Risk Buckets

Beyond aggregate ROC-AUC, we test whether predicted scores provide a useful ranking of future instability. Within each temperature, we partition held-out prompts into quintiles according to the pre-generation predictor score and then average the results equally across $T\in\{0.2,0.4,0.6,0.8,1.0\}$. Figure 13 shows observed semantic instability rising from roughly 10% in the lowest predicted-risk quintile to over 90% in the highest, indicating that the predictor provides a useful ranking of future instability.

Figure 13: **Predicted instability risk aligns with observed instability.** Held-out prompts are partitioned into risk quintiles separately within each temperature and results are averaged equally across $T\in\{0.2,0.4,0.6,0.8,1.0\}$. Bars show mean observed semantic instability and the line shows mean predicted instability probability. Whiskers and the shaded band show the range across temperatures.

### D.7 Response-Based Uncertainty Baselines

We additionally compare the pre-generation predictor with simple uncertainty measures computed from the first sampled response. Maximum token entropy is approximated from the stored top-20 next-token probabilities at each generated position. The remaining probability mass outside the top 20 is treated as a single residual bucket, and we use the maximum approximate entropy over the response. We additionally evaluate total and mean answer negative log-likelihood. All baselines are evaluated on the same held-out prompts and against the same five-generation semantic-instability target. Across temperatures, the pre-generation predictor achieves a mean ROC-AUC of 0.855, compared with 0.729 for maximum token entropy and 0.648 for total answer NLL. Unlike these response-based baselines, the pre-generation predictor does not require observing a sampled response.

## Appendix E Selective Self-Consistency Details

This appendix formalizes the selective self-consistency policy and reports its threshold-dependent cost-accuracy trade-off across temperatures.

### E.1 Protocol

For each prompt-setting $q$, the baseline is the first sampled generation, $\hat{a}_{1}(q)$. Full self-consistency samples all five generations and returns the most frequent semantic final answer, $\mathrm{MV}_{5}(q)$. Selective self-consistency uses the pre-generation instability score $r(q)$ and an escalation threshold $\tau$ to choose between them:

$$
\mathrm{SelectSC}_{\tau}(q)=\begin{cases}\mathrm{MV}_{5}(q),&r(q)\geq\tau,\\
\hat{a}_{1}(q),&r(q)<\tau.\end{cases}
$$

We report cost in generations per prompt: single-sample decoding has a generation cost of one, full self-consistency a cost of five, while selective self-consistency costs $1+4e_{\tau}$, where $e_{\tau}$ is the fraction of prompts escalated to five-sample self-consistency. To compare operating points, we measure the fraction of the full self-consistency gain recovered

$$
\mathrm{GainRec}_{\tau}=\frac{\mathrm{Acc}(\mathrm{SelectSC}_{\tau})-\mathrm{Acc}(\mathrm{Seed1})}{\mathrm{Acc}(\mathrm{FullSC})-\mathrm{Acc}(\mathrm{Seed1})},
$$

and compare predictor-guided escalation against a random escalation baseline matched to the same escalation rate $e_{\tau}$.

Ties between semantic answer classes in $\mathrm{MV}_{5}(q)$ are broken by the fixed seed order (seeds processed 1 through 5), favoring the class whose first occurrence has the lower-numbered seed.

We additionally report the escalation rate, average generations per prompt, the fraction of the four additional SC generations saved, the reduction in total generations relative to full SC, and accuracy relative to matched random escalation.

### E.2 Threshold Sweeps and Operating Points

We sweep the escalation threshold $\tau$ of the pre-generation instability predictor and aggregate results equally across $T\in\{0.2,0.4,0.6,0.8,1.0\}$ at top-$p=1.0$. Lower thresholds escalate a larger fraction of prompts to five-sample self-consistency, while higher thresholds retain more single-sample predictions and reduce generation cost. Table 20 reports the resulting cost–accuracy trade-off.

At $\tau=0.40$, selective self-consistency matches the accuracy of full five-sample self-consistency (52.90%) while escalating 63.9% of prompts and averaging 3.55 generations per prompt. This avoids 36.1% of the four additional self-consistency generations, corresponding to a 28.9% reduction in total generations. At the same generation budget, predictor-guided escalation exceeds random escalation by 0.90 percentage points.

| $\tau$ | Esc. (%) | Avg. gen. | Add.-SC saved (%) | Total gen. red. (%) | Selective acc. (%) | Gain rec. (%) | Rand. acc. (%) | $\Delta$ rand. (pp) |
| ------ | -------- | --------- | ----------------- | ------------------- | ------------------ | ------------- | -------------- | ------------------- |
| 0.00   | 100.0    | 5.00      | 0.0               | 0.0                 | 52.90              | 100.0         | 52.90          | 0.00                |
| 0.20   | 89.6     | 4.58      | 10.4              | 8.3                 | 52.83              | 97.4          | 52.66          | +0.18               |
| 0.30   | 77.4     | 4.09      | 22.6              | 18.1                | 53.03              | 105.2         | 52.28          | +0.75               |
| 0.35   | 70.5     | 3.82      | 29.5              | 23.6                | 52.87              | 98.7          | 52.14          | +0.72               |
| 0.40   | 63.9     | 3.55      | 36.1              | 28.9                | 52.90              | 100.0         | 52.00          | +0.90               |
| 0.45   | 57.5     | 3.30      | 42.5              | 34.0                | 52.80              | 96.1          | 51.82          | +0.98               |
| 0.50   | 50.5     | 3.02      | 49.5              | 39.6                | 52.33              | 77.9          | 51.62          | +0.71               |
| 0.60   | 38.1     | 2.52      | 61.9              | 49.5                | 51.70              | 53.2          | 51.32          | +0.38               |
| 0.70   | 24.6     | 1.98      | 75.4              | 60.3                | 50.87              | 20.8          | 50.95          | -0.08               |
| 0.95   | 0.0      | 1.00      | 100.0             | 80.0                | 50.33              | 0.0           | 50.33          | 0.00                |

Table 20: Threshold sweep for selective self-consistency, averaged equally across $T\in\{0.2,0.4,0.6,0.8,1.0\}$ at top-$p=1.0$.

### E.3 Statistical Significance

We assess the statistical significance of our selective self-consistency approach using two random allocation baselines.

**Random allocation.** At each temperature, the baseline allocates additional generations to exactly as many questions as our approach, but selects these questions randomly. At $\tau=0.40$, predictor-guided allocation achieves a statistically significant accuracy improvement of 0.90 pp (95% CI: [0.35, 1.40], $p=0.001$).

**Model–dataset-matched random allocation.** To investigate whether the improvement goes beyond allocating more generations to particular models or datasets, we additionally match the number of escalated questions separately for each model–dataset combination and temperature. Within each combination, the baseline selects questions randomly, whereas our approach selects them based on predicted instability. Our approach significantly outperforms this baseline at $\tau=0.40$ (+0.40 pp, $p=0.009$).

### E.4 Robustness Across Temperatures

We additionally evaluate selective self-consistency separately at each temperature. Table 21 reports, for each temperature, the lowest-cost operating point that recovers at least 80% of the accuracy gain of full five-sample self-consistency.

Across temperatures, these operating points require between 2.06 and 3.85 generations per prompt, with a mean of 3.16. They reduce total generation cost relative to full self-consistency by 23.1–58.8%. Thus, the benefit of instability-guided allocation is not driven by a single decoding temperature.

At $T=0.2$ and $T=0.6$, gain recovery exceeds 100% because the selected operating point slightly outperforms full self-consistency.

| $T$ | $\tau$ | Esc. (%) | Avg. gen. | Add.-SC saved (%) | Total gen. red. (%) | Seed-1 acc. (%) | Full-SC acc. (%) | Full-SC gain (pp) | Selective acc. (%) | Gain rec. (%) | Rand. acc. (%) | $\Delta$ rand. (pp) |
| --- | ------ | -------- | --------- | ----------------- | ------------------- | --------------- | ---------------- | ----------------- | ------------------ | ------------- | -------------- | ------------------- |
| 0.2 | 0.60   | 26.5     | 2.06      | 73.5              | 58.8                | 51.83           | 52.83            | 1.00              | 53.17              | 133.3         | 52.06          | +1.11               |
| 0.4 | 0.45   | 52.3     | 3.09      | 47.7              | 38.1                | 49.33           | 53.00            | 3.67              | 52.33              | 81.8          | 51.22          | +1.11               |
| 0.6 | 0.45   | 56.7     | 3.27      | 43.3              | 34.7                | 49.50           | 51.33            | 1.83              | 52.17              | 145.5         | 50.53          | +1.64               |
| 0.8 | 0.40   | 71.2     | 3.85      | 28.8              | 23.1                | 51.67           | 53.50            | 1.83              | 53.17              | 81.8          | 52.98          | +0.19               |
| 1.0 | 0.50   | 63.3     | 3.53      | 36.7              | 29.3                | 49.33           | 53.83            | 4.50              | 53.00              | 81.5          | 52.28          | +0.72               |

Table 21: Lowest-cost selective self-consistency operating point recovering at least 80% of the full-SC accuracy gain at each temperature.

### E.5 Empirical Comparison with Adaptive Sampling Methods

| Method                   | Acc. [95% CI]     | $K$  | Time (s) | Speedup |
| ------------------------ | ----------------- | ---- | -------- | ------- |
| **GSM8K – Qwen2.5-7B**   |                   |      |          |         |
| ASC                      | 94.7 [90.7, 98.0] | 2.57 | 8.36     | 2.35    |
| ESC                      | 94.7 [90.7, 98.0] | 2.24 | 4.10     | 1.15    |
| DSC                      | 92.0 [87.3, 96.0] | 2.90 | 3.58     | 1.01    |
| ReASC                    | 94.7 [90.7, 98.0] | 3.15 | 11.77    | 3.31    |
| ACTSC                    | 93.3 [88.7, 97.3] | 3.40 | 3.69     | 1.04    |
| Zhu et al. (2025)        | 92.0 [87.3, 96.0] | 1.00 | 3.39     | 0.95    |
| **Fixed SC** ($K=8$)     | 94.0 [90.0, 97.3] | 8.00 | 4.21     | 1.18    |
| **Ours**                 | 92.7 [88.0, 96.7] | 2.70 | 3.55     | 1.00    |
| **MMLU-Pro – Qwen3-30B** |                   |      |          |         |
| ASC                      | 72.0 [63.0, 81.0] | 1.00 | 66.61    | 0.75    |
| ESC                      | 72.0 [63.0, 81.0] | 2.00 | 105.54   | 1.19    |
| DSC                      | 72.0 [63.0, 81.0] | 2.50 | 124.75   | 1.40    |
| ReASC^‡                  | 74.0 [65.0, 82.0] | 6.13 | 952.36   | 10.72   |
| ACTSC                    | 72.0 [63.0, 81.0] | 2.95 | 164.24   | 1.85    |
| Zhu et al. (2025)        | 72.0 [63.0, 80.0] | 3.10 | 123.67   | 1.39    |
| **Fixed SC** ($K=8$)     | 77.0 [69.0, 85.0] | 8.00 | 258.04   | 2.91    |
| **Ours**                 | 71.0 [62.0, 80.0] | 2.65 | 88.81    | 1.00    |
| **MedQA – Qwen2.5-7B**   |                   |      |          |         |
| LWS                      | 59.3 [51.3, 67.3] | 3.00 | 12.61    | 1.42    |
| **Fixed SC** ($K=8$)     | 63.3 [55.3, 71.3] | 8.00 | 5.42     | 0.61    |
| **Ours**                 | 59.3 [51.3, 67.3] | 2.60 | 8.87     | 1.00    |

Table 22: Comparison against existing adaptive sampling methods. We report accuracy in percent with 95% confidence intervals, average generations per question ($K$), mean wall-clock time per question in seconds, and the speedup of our method relative to each baseline. ^‡The method cannot reach the target validation budget.

Complementing our methodological comparisons from Section 6, we empirically compare our approach against seven existing adaptive sampling methods.

**Experimental setup.** We conduct experiments across three model–dataset combinations: (1) Qwen2.5-7B on GSM8K, comparing our approach against ASC, ESC, DSC, ReASC, ACTSC, and Zhu et al. (2025); (2) Qwen3-30B on MMLU-Pro, comparing against the same set of methods to investigate robustness across model–dataset combinations; and (3) Qwen2.5-7B on MedQA, comparing against Learning When to Sample (LWS), whose implementation relies on answer-option probabilities in multiple-choice settings. We additionally include fixed-budget self-consistency as a reference across all three settings. Where applicable, we calibrate thresholds on validation data, targeting an average of 2.5 generations per question.

**Accuracy.** Table 22 summarizes accuracies for each method evaluated on the respective model–dataset combination. On GSM8K, our approach achieves competitive accuracy (92.7% vs. 92.0–94.7% for existing adaptive methods). On MMLU-Pro, our approach achieves 71.0%, compared to 72.0–74.0% for the existing adaptive methods. On MedQA, both our adapted predictor and LWS achieve 59.3%.

**Generation cost and wall-clock time.** Generation counts do not directly translate into wall-clock time, as methods differ in their ability to parallelize sampling. Based on single-question inference benchmarks on an NVIDIA H200 SXM GPU (141 GiB, CUDA 12.8, PyTorch 2.9.1), our approach reduces mean wall-clock time by 27% on average across the 13 literature method–dataset comparisons. The only two exceptions are ASC on MMLU-Pro and Zhu et al. (2025) on GSM8K, which both collapse to single-sample decoding. In these settings, ASC’s stopping criterion is satisfied after the first generation for every question, while the difficulty predictor of Zhu et al. (2025) routes all questions to the minimum sampling budget. Consequently, neither method performs adaptive allocation. Across the remaining 11 comparisons, our approach consistently achieves lower wall-clock time, with an average reduction of 35%. The advantage is particularly evident over sequential sampling methods, with speedups of 2.4$\times$ and 3.3$\times$ over ASC and ReASC on GSM8K, respectively. Methods supporting upfront or window-based batching, such as ACTSC and ESC, exhibit more comparable runtimes. However, on MedQA, fixed-budget self-consistency ($K=8$) achieves both higher accuracy (63.3% vs. 59.3%) and lower wall-clock time (5.42 s vs. 8.87 s) than our adapted approach, as well as LWS.

**Comparison of prediction targets.** To investigate the benefit of predicting instability rather than question difficulty or expected self-consistency gains, we train three predictors with identical architectures and input features, differing only in their training targets. At comparable generation budgets, predicting instability, difficulty, and self-consistency gains yields accuracies of 92.7%, 94.0%, and 92.7% on GSM8K, and 71.0%, 72.0%, and 71.0% on MMLU-Pro, respectively. Instability thus provides a competitive allocation signal with the additional advantage of not requiring ground-truth correctness annotations for training.
