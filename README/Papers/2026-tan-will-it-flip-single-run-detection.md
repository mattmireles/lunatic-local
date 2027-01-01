# Will It Flip? Single-Run Detection of Answer Flips in Greedy LLM Inference

> **Paper metadata**
>
> - **Authors:** Qitao Tan, KL Navaneet, Joymallya Chakraborty, Kushal Kumar, Nicolas Dormont, Abhishek Dan, Vidit Bansal
> - **Published:** 2026-12-25
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.41823v1`
> - **Source URL:** https://arxiv.org/abs/2612.41823v1
> - **Edition:** arxiv:2612.41823v1
> - **Ingest source:** `README/Papers/pdfs/2026-tan-will-it-flip-single-run-detection.pdf`
> - **PDF SHA-256:** `f7eb11c4dfc6d84c765da1de9acdb83095e5be14dec09bfd70cddbecee4100ed`
> - **HTML SHA-256:** `297aba070f2ffdfafc1084695e1be712536f7378d79ea48772e99efe941c48ef`
> - **Evidence Digest:** `a6c9b9cba3da11df21fd7481d7ed8257059d52d41e1e32d0dbebb0595c5fdf6e`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [LLM-42: Enabling Determinism in LLM Inference with Verified Speculation](./llm-42-enabling-determinism-in-llm-inference-with-verified-speculation.md) — cited in references (arXiv:2601.17768)
- **Papers:** [RepDL: Bit-level Reproducible Deep Learning Training and Inference](./2025-xie-repdl-bit-level-reproducible-deep-learning.md) — cited in references (arXiv:2510.09180)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Repeated greedy inference with a large language model need not return the same answer. Dynamic batching changes the order of non-associative floating-point reductions, and when the leading token candidates are nearly tied, the resulting perturbation can send a generation down a different path to a different final answer. This _answer flipping_ is well documented but nearly invisible in aggregate accuracy, and the standard remedy, batch-invariant inference, must be applied to every query and slows all of them down. We introduce single-run flip detection, the task of identifying from one inference run the answers that would change if the query were run again. We measure each question’s _flip probability_, the chance that two independent executions disagree. Likely causes of flipping, such as question ambiguity, question difficulty and low model confidence, each explain it only partly. We therefore compare single-run predictors that draw on the prompt, the reasoning trace and the model’s hidden states. A simple probe on the final hidden state predicts flip probability best on average across four models and six benchmarks with discrete final answers, suggesting that a single run carries useful signal about which answers will change. Detection makes inference cheaper and more accurate, and evaluation more reliable. Among the $10\%$ of questions the probe scores highest, flips are $3.5$ times as frequent as in the full benchmark. On MMLU, re-running only the highest-scored questions with batch-invariant kernels halves the mean flip probability at $17\%$ added latency, and giving them a $20\%$ self-consistency budget recovers $47\%$ of the oracle accuracy gain.

## 1 Introduction

Figure 1: Detecting answer flips from a single execution. (a) In different co-batches, floating-point sums are reduced in a different order; a small hidden-state change can reverse a near-tie between next-token candidates and change the final answer. (b) Answers of Qwen3-4B-Instruct to $40$ random MMLU test questions over $100$ executions: accuracy barely changes ($78.7\pm 0.1\%$), yet individual questions change answer. A flip probe reads the final hidden state of one execution (outlined) and predicts each question’s flip probability $\widehat{\pi}$; sorting by $\widehat{\pi}$ moves unstable questions to the top. (c) Acting on the flagged questions, those with the highest $\widehat{\pi}$ (Qwen3-4B-Instruct on MMLU, §4). _Efficiency:_ re-running only them with batch-invariant kernels (BIK) halves the mean flip probability at $17\%$ added latency, whereas BIK on every query costs $72\%$. _Accuracy:_ a self-consistency vote on them can replace an unstable wrong answer; a $20\%$ budget recovers $47\%$ of the oracle gain. _Reliability:_ their per-question results, such as errors, mined hard examples and model differences, may change in another run.

Large language models (LLMs) are increasingly used in conversational assistants, automated coding tools, and healthcare agents, where their outputs may guide real-world actions. Average accuracy does not capture whether a model gives the same answer to the same question under the same conditions (Song et al., 2025). Greedy decoding, which selects the highest-probability token at every step (temperature 0), is commonly assumed to guarantee this repeatability because, with sampling disabled, each token is selected deterministically in exact arithmetic.

In practice, however, this guarantee does not always hold. Even when the model weights, prompt, and decoding configuration are fixed, dynamic batching and scheduling can change the realized serving context. Because floating-point addition is non-associative, these changes can alter reduction order and slightly perturb token logits (Yuan et al., 2025; He et al., 2025a; Messina and Scotta, 2026). As illustrated in Figure 1(a), when the leading token candidates are nearly tied, such perturbations can change the selected token. The two generations may then follow different reasoning paths and produce different final answers. We study tasks whose responses end in a discrete, automatically extractable final answer (an option letter, a number or an expression), so that two executions either agree or disagree. We call this phenomenon _answer flipping_.

This non-determinism is well documented. Prior work has measured it through run-to-run variation in benchmark accuracy and through per-question agreement across runs (Atıl et al., 2025; Wang and Wang, 2025; Nicholson, 2026) and traced it to batch-dependent floating-point reduction order (Yuan et al., 2025; He et al., 2025a). Aggregate scores hide much of this instability: across $100$ runs of Qwen3-4B-Thinking on HellaSwag, accuracy has a standard deviation of only $0.26\%$, yet $49.7\%$ of questions change answer; Figure 1(b) shows the same pattern for Qwen3-4B-Instruct on MMLU. These studies characterize instability after the fact, by re-running the same inputs. They do not show which questions will be affected without re-executing them. In deployment, a system usually produces one answer per query and cannot tell whether a different co-batch would have changed it. Batch-invariant kernels fix the reduction order regardless of how requests are batched, so repeated executions become bitwise identical (He et al., 2025a). Because the unstable answers are not known in advance, such kernels must be applied to every query, so every request pays their cost; in our setting, decoding with them is $72\%$ slower (§4.1). They also require replacing core serving operations and guarantee repeatability only for a fixed software and hardware stack. Knowing which questions are flip-prone would let a system pay this cost only when necessary.

We characterize each sample by its _flip probability_: the probability that two independent executions return different final answers. The more common binary label records whether a sample produced more than one answer. Its value depends on how many executions were observed and can only increase as more are added (§2.2). Flip probability instead has an unbiased estimate from any two or more executions. It also separates questions that disagree only occasionally from those that change often. We use this quantity, measured with $100$ executions per question, as the label that a single-run detector must predict.

Directly identifying a sample’s flip probability requires executing it repeatedly and comparing its answers, multiplying inference cost and revealing instability only retrospectively. We therefore ask: _does a single inference run contain enough signal to estimate a sample’s flip probability?_ The answer is not visible in the model’s output probabilities alone. The final answer comes at the end of a reasoning trace, so it reflects the path that trace took rather than one uncertain decision. An execution can state its answer with high confidence and still flip, because a near-tie earlier in the trace sends another execution down a different path that ends just as confidently in a different answer. In our data, next-token entropy at the end of the prompt and the model’s stated confidence, P(True), are nearly uncorrelated with flip probability (average Spearman $0.00$ and $0.08$ over the $24$ model–dataset pairs). We approach this question by testing the reasons a particular question might flip, each through the information that a single run exposes. The candidate reasons are ambiguity in the question, gaps in the model’s knowledge (approximated by question difficulty), and uncertainty in the model’s output; the sources of information are the input prompt, the reasoning trace, the model’s stated or implied confidence, and its internal hidden states. Each of these carries some signal, but none is enough on its own. On MMLU, difficulty and stated confidence correlate only weakly with flip probability (Spearman $0.31$ and $0.26$), and we find no evidence that disambiguating a question reduces its flip rate. A simple probe on the final hidden state of the same run, which we call the flip probe, is the strongest of these predictors on average (Spearman $0.48$ averaged over $24$ model–dataset pairs, against $0.44$ for reasoning length and $0.36$ for Self-Certainty). Simple methods can therefore identify many flip-prone questions from a single run, and richer predictors are likely to improve on them. An average flip rate describes how unstable a model is. Deciding which answers to re-run, check or discount requires an estimate for each question. We demonstrate three uses of this signal: in serving, re-executing only the highest-scored questions with batch-invariant kernels makes answers repeatable at a fraction of the cost (§4.1); at test time, it directs self-consistency samples to unstable questions (§4.2); and in evaluation, it marks which per-question results of a single run, such as errors used in error analysis or questions on which one model beats another, would change in another run (§4.3). The same signal could also flag unstable answers for abstention or human review, which we leave to future work.

The summary of our contributions is as follows:

- •

We introduce single-run flip detection, the task of identifying from one inference run which answers would change if the query were run again. With a detector, only those answers need to be made repeatable, instead of slowing every query with batch-invariant kernels. To study this task, we measure flip probability from $100$ executions per question for four models on six benchmarks, and find that per-question instability is common even when aggregate accuracy is stable.

- •

We show that simple methods already solve this task to a good extent. A probe on the final hidden state predicts flipping better on average than signals from the prompt, the reasoning trace, or the model’s confidence. Among the $10\%$ of questions the probe scores highest, flips are $3.5$ times as frequent as in the full benchmark.

- •

We show that detection is useful in practice. Re-running only the highest-scored questions with batch-invariant kernels halves the mean flip probability at less than half the latency of random selection. The same scores also direct self-consistency samples to improve accuracy, and mark which per-question evaluation results depend on the run.

## 2 Answer Flipping under Greedy Decoding

### 2.1 Mechanism and Definition

Under greedy decoding, changes in batching and scheduling can alter floating-point reduction order and slightly perturb token logits (Yuan et al., 2025; He et al., 2025a). When competing tokens are nearly tied, a perturbation can change a token decision and propagate through subsequent generation, producing a different final answer (Figure 1). We formalize this sample-level susceptibility through the distribution of answers induced by repeated executions. Appendix A discusses related work.

##### Definition.

For a sample $i$, repeated inference under a fixed model, prompt, and decoding configuration induces an unknown distribution over final answers. Let

$$
q_{i}(a)=\Pr(Y_{i}=a), \tag{1}
$$

where the probability is over run-time numerical perturbations. We define the sample’s _flip probability_ as the probability that two independent executions produce different final answers:

$$
\pi_{i}^{\mathrm{flip}}=\Pr\!\left(Y_{i}^{(1)}\neq Y_{i}^{(2)}\right)=1-\sum_{a}q_{i}(a)^{2}. \tag{2}
$$

This latent probability is a property of the answer distribution for a given sample under the fixed inference configuration and does not depend on how many times it is measured. It ranges from $0$ for a sample that always returns the same answer to $1-1/K$ for a sample spread uniformly over $K$ answers, so on a two-choice task such as WinoGrande it cannot exceed $0.5$. Averaging over the $M$ samples of a benchmark gives the _mean flip probability_

$$
\bar{\pi}=\frac{1}{M}\sum_{i=1}^{M}\pi_{i}^{\mathrm{flip}}, \tag{3}
$$

the probability that a randomly drawn question receives different answers on two executions; it is the system-level quantity that mitigation in §4.1 reduces. With gold answer $g_{i}$, let $X_{i}=\mathbf{1}[Y_{i}=g_{i}]$ and $p_{i}=\Pr(Y_{i}=g_{i})=\mathrm{E}[X_{i}]$. If $\pi_{i}^{\mathrm{flip}}=0$, the answer distribution is degenerate and therefore $p_{i}\in\{0,1\}$: a perfectly stable sample is either always right or always wrong, so only samples with nonzero flip probability can make a benchmark score run-dependent.

##### Why a continuous quantity.

The probability of observing at least two distinct answers among $N$ executions is

$$
\Pr\!\left(\widehat{F}_{i}^{(N)}=1\right)=1-\sum_{a}q_{i}(a)^{N}, \tag{4}
$$

which increases with $N$ and tends to one whenever $\pi_{i}^{\mathrm{flip}}>0$. Binary flip rates measured with different budgets are therefore not directly comparable. Flip probability distinguishes samples by how often their answers change and admits an unbiased estimate from any $N\geq 2$.

##### Empirical measurement.

Because $q_{i}$ is unknown, we estimate it from repeated inference. If answer $a$ occurs $n_{ia}$ times among the $N_{i}$ executions of sample $i$ whose final answer could be extracted, the pairwise-disagreement estimator is

$$
\widehat{\pi}_{i}^{\mathrm{flip}}=1-\sum_{a}\frac{n_{ia}(n_{ia}-1)}{N_{i}(N_{i}-1)}. \tag{5}
$$

It is the fraction of ordered pairs of distinct executions that disagree, and it is unbiased for $\pi_{i}^{\mathrm{flip}}$ at every $N_{i}\geq 2$ (Appendix C.1). We use a target budget of $N=100$ executions per question. Unparsable responses count as incorrect for accuracy and are excluded from the answer counts $n_{ia}$. Where a binary label is needed, we threshold the estimate,

$$
\widehat{F}_{i,\tau}=\mathbf{1}\!\left[\widehat{\pi}_{i}^{\mathrm{flip}}>\tau\right], \tag{6}
$$

with $\tau=0$ recovering the observed flip indicator (at least two distinct answers among the $100$ executions) and $\tau=0.2$ marking _severe_ flipping, where two executions disagree more than one time in five. The observed flip rate over $M$ samples is $M^{-1}\sum_{i}\widehat{F}_{i,0}$.

### 2.2 Prevalence and Severity of Answer Flipping

##### Experimental Setup.

We execute each question $N=100$ times with vLLM (Kwon et al., 2023) in bfloat16 on locally hosted NVIDIA A100 GPUs under greedy decoding, holding the model weights, prompt, and decoding configuration fixed while shuffling requests to vary co-batching. We evaluate four models from three model families: Qwen3-4B-Instruct (Yang et al., 2025), Qwen3-4B-Thinking (Yang et al., 2025), Gemma-4-E4B-It (Gemma Team, 2026), and Ministral-3-8B-Reasoning (Liu et al., 2026), and six datasets: MMLU (Hendrycks et al., 2021a), MMLU-Pro (Wang et al., 2024), HellaSwag (Zellers et al., 2019), WinoGrande (Sakaguchi et al., 2021), GSM8K (Cobbe et al., 2021), and MATH (Hendrycks et al., 2021b). Each dataset is split once into train and test halves, reused by every trained predictor. Execution settings, generation budgets, and answer-extraction rules are provided in Appendix B.1.

Table 1: Aggregate accuracy barely changes across runs, yet many questions return more than one answer. The run-to-run standard deviation is at most $0.5$ pp in every cell, while the observed flip rate ranges from $2.5\%$ to $54.8\%$. Observed flip rate counts questions with at least two distinct answers; $\bar{\pi}$ estimates pairwise answer disagreement for a randomly drawn question. Bootstrap 95% half-widths over questions are at most $1.0$ pp for accuracy, $1.4$ pp for the flip rate and $0.6$ pp for $\bar{\pi}$, except WinoG ($2.5$, $2.5$ and $0.7$ pp).

|                                                                | **MMLU**      | **MMLU-Pro**  | **HSwag**     | **WinoG**     | **GSM8K**     | **MATH**      | **Avg.**      |
| -------------------------------------------------------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- |
| _Questions_                                                    | 14,042        | 12,032        | 10,042        | 1,267         | 8,792         | 5,000         | –             |
| **Accuracy $\pm$ run-to-run std (%)**                          |               |               |               |               |               |               |               |
| Qwen3-4B-Instruct                                              | 78.7$\pm$0.12 | 71.2$\pm$0.16 | 77.7$\pm$0.15 | 78.1$\pm$0.50 | 94.0$\pm$0.09 | 90.2$\pm$0.21 | 81.7$\pm$0.21 |
| Qwen3-4B-Thinking                                              | 80.7$\pm$0.12 | 74.4$\pm$0.20 | 72.9$\pm$0.26 | 82.5$\pm$0.49 | 95.7$\pm$0.08 | 93.3$\pm$0.13 | 83.3$\pm$0.21 |
| Gemma-4-E4B-It                                                 | 80.0$\pm$0.13 | 69.0$\pm$0.21 | 57.8$\pm$0.21 | 77.8$\pm$0.44 | 92.2$\pm$0.10 | 82.1$\pm$0.29 | 76.5$\pm$0.23 |
| Ministral-3-8B-Reasoning                                       | 76.6$\pm$0.13 | 63.4$\pm$0.19 | 82.1$\pm$0.05 | 64.2$\pm$0.38 | 94.9$\pm$0.06 | 86.2$\pm$0.22 | 77.9$\pm$0.17 |
| **Observed flip rate / mean flip probability $\bar{\pi}$ (%)** |               |               |               |               |               |               |               |
| Qwen3-4B-Instruct                                              | 17.0 / 4.5    | 32.4 / 10.6   | 23.8 / 6.2    | 21.5 / 5.3    | 5.2 / 1.3     | 16.5 / 4.7    | 19.4 / 5.4    |
| Qwen3-4B-Thinking                                              | 22.2 / 5.6    | 34.0 / 10.7   | 49.7 / 13.7   | 29.3 / 6.3    | 5.6 / 1.4     | 8.4 / 1.8     | 24.9 / 6.6    |
| Gemma-4-E4B-It                                                 | 21.6 / 5.8    | 40.1 / 13.5   | 54.8 / 16.8   | 23.4 / 5.9    | 7.4 / 2.1     | 34.1 / 10.8   | 30.2 / 9.2    |
| Ministral-3-8B-Reasoning                                       | 20.6 / 5.8    | 39.4 / 13.2   | 2.5 / 0.6     | 12.9 / 3.2    | 3.6 / 1.0     | 22.9 / 8.0    | 17.0 / 5.3    |

##### Prevalence Across Models and Datasets.

Table 1 reports accuracy, the run-to-run standard deviation of accuracy, the observed flip rate, and the mean flip probability. Observed flip rates range from $2.5\%$ to $54.8\%$. On GSM8K, where Qwen3-4B-Instruct, Qwen3-4B-Thinking and Ministral-3-8B-Reasoning exceed $93\%$ accuracy, $3.6$–$5.6\%$ of questions still produce different answers across runs. Yet the standard deviation of the aggregate score never exceeds $0.50\%$, because changes from correct to incorrect and incorrect to correct largely cancel in the average. Every model–dataset pair therefore contains flip-prone questions that a stable aggregate score does not reveal.

Figure 2: Flipping questions are over-represented among errors ($N=100$). Bars give the share of questions observed to flip (dataset share) and the share of the first execution’s errors on those questions (error share); labels give their ratio. Appendix Figure 5 shows the other two models.

Figure 3: Flipping is concentrated in a minority of questions: in $23$ of $24$ cells the median question never flips, while a tail exceeds the severe threshold. Share of questions whose estimated flip probability exceeds a threshold $\tau$ ($N=100$, log scale). The value at $\tau=0$ is the observed flip rate; the dotted line marks the severe threshold $\tau=0.2$. Two-choice WinoGrande is bounded at $0.5$. Appendix Figure 6 shows the other two models.

##### Most flipping is graded, not binary.

The estimated flip probability is zero-inflated and long-tailed (Figure 3; Appendix Figure 6). Its median is zero in $23$ of the $24$ combinations of models and datasets, and its mean is between $0.6\%$ and $16.8\%$, several times smaller than the observed flip rate. Among the questions observed to flip, $42$–$66\%$ are severe ($\widehat{\pi}_{i}^{\mathrm{flip}}>0.2$) and the rest disagree only occasionally. On HellaSwag, $49.7\%$ of Qwen3-4B-Thinking’s questions flip, $28.1\%$ are severe, and $16.6\%$ exceed $0.4$, close to the $0.5$ of a question split evenly between two answers, yet a binary flip label assigns all of them the same value.

##### The binary flip rate depends on the budget.

Appendix Table 5 measures the same questions with the first $20$ and with all $100$ executions. The observed flip rate rises in every cell, by a factor between $1.21$ and $1.72$: on MMLU, Qwen3-4B-Instruct goes from $12.8\%$ to $17.0\%$, and on HellaSwag, Qwen3-4B-Thinking goes from $37.9\%$ to $49.7\%$. Equation 4 predicts this rise. A question that gives its minority answer once in a hundred executions ($\pi_{i}^{\mathrm{flip}}\approx 0.02$) shows more than one answer within $20$ executions with probability $0.18$, and within $100$ with probability $0.63$. Flip rates reported at different $N$ are therefore not comparable, whereas $\bar{\pi}$ estimates the same quantity at any $N$.

##### Label reliability.

We use split-half reliability to assess the precision of the measured $\widehat{\pi}_{i}^{\mathrm{flip}}$ used to evaluate predictors. We split each question’s executions into two disjoint halves, estimate $\widehat{\pi}_{i}^{\mathrm{flip}}$ on each, and correlate the halves across questions, with the Spearman–Brown correction to the full budget. With $100$ executions the reliability is $0.91$–$0.97$ across models and datasets; with $20$ it is $0.86$–$0.92$ (Appendix Table 5). Reliabilities this close to $1$ mean that the measured label is precise enough for the predictor comparisons in §3.3.

### 2.3 Implications for Model Errors and Reproducibility

##### Flipping samples account for a disproportionate share of errors.

This makes them a useful target for detection. As shown in Figure 2 (Appendix Figure 5 for Qwen3-4B-Thinking and Gemma-4-E4B-It), we compare the fraction of questions that flip with the fraction of the model’s errors, in its first execution, attributable to those questions. On MMLU, $16.9\%$ of the questions account for $44.8\%$ of Qwen3-4B-Instruct’s errors, a $2.7\times$ over-representation. This over-representation appears for all evaluated models and datasets. It is strongest on GSM8K, where $5.2\%$ of questions account for $44.9\%$ of Qwen3-4B-Instruct’s errors ($8.6\times$), $5.6\%$ for $58.3\%$ of Qwen3-4B-Thinking’s ($10.4\times$), and $3.6\%$ for $37.0\%$ of Ministral-3-8B-Reasoning’s ($10.4\times$). These answer changes also make accuracy vary across runs. On MMLU, Qwen3-4B-Instruct answers $78.7\%$ of questions correctly in a typical execution, yet $86.5\%$ are answered correctly in at least one of the $100$ executions and only $69.5\%$ in all of them (Appendix Table 4).

### 2.4 Potential Explanatory Factors for Answer Flipping

To determine whether flipping can be identified from readily interpretable properties, we examine question difficulty and model confidence on MMLU and question ambiguity on AmbigQA. Difficulty is strongly associated with flipping at the aggregate level but only weakly at the individual-question level. We find no evidence that disambiguating AmbigQA questions reduces their observed flip rate. P(True) correlates only weakly with flip probability (Spearman $0.26$), although it separates correct from incorrect answers (ROC-AUC $0.65$). These results motivate examining signals from the computation observed during a single inference run. Appendix C.3 provides the full analyses, figures, and tables; all three analyses use $100$ executions per question.

## 3 Predicting Flip Probability from a Single Inference Run

The analyses in §2.4 suggest that question difficulty, ambiguity, and model confidence do not reliably identify flipping. We therefore ask whether flip susceptibility can instead be predicted from the computation observed during a single inference run under greedy decoding. Unlike the repeated evaluations used to construct flip-probability labels, such a predictor can be applied online without generating additional responses.

### 3.1 Prediction Task and Baselines

Given one response to sample $i$, the task is to predict its flip probability $\pi_{i}^{\mathrm{flip}}$, supervised by the estimate $\widehat{\pi}_{i}^{\mathrm{flip}}$ of Equation 5. For each sample, we select one execution uniformly at random as the observed run and extract all predictor inputs exclusively from that run. The label is estimated from the remaining $99$ executions only, so inputs and label never share an execution. We compare predictors with progressively richer access to the computation: the prompt, surface properties of the generated reasoning trace, and the hidden states produced during generation. Trained predictors are fitted on each dataset’s training split over five random seeds and evaluated on its held-out test split.

##### Metrics.

Our primary metric is test-set Spearman correlation $\rho$ with $\widehat{\pi}_{i}^{\mathrm{flip}}$, whose measurement precision is given by the label reliability (§2.2). We also report PR-AUC for severe flipping ($\widehat{F}_{i,0.2}$) and, as a direct detection measure, precision at the top $10\%$: the share of the test questions ranked most flip-prone that actually flip. Random-score baselines are $\rho=0$ and the severe-sample share, respectively.

##### Baselines.

Prompt-based signals are next-token entropy at the prompt endpoint (_logit entropy_) and a trained _prompt-state probe_ (Alain and Bengio, 2016). Trace-based signals are reasoning length, the count of hesitation and self-correction expressions, and mean token entropy. Confidence-based signals are Self-Certainty (Kang et al., 2025), computed from the token distributions of the observed response, and P(True) (Kadavath et al., 2022), the model’s probability that its own answer is correct.

### 3.2 Hidden-State Flip Probe

The _flip probe_ uses the final-layer representation of the last generated token to predict flip probability from the endpoint of the computation. We standardize this representation, project it to $512$ dimensions, and train a small MLP to regress $\widehat{\pi}_{i}^{\mathrm{flip}}$. We write the resulting flip-susceptibility score for sample $i$ as $\widehat{r}_{i}$. Training the probe on the continuous label makes $\widehat{r}_{i}$ an estimate of flip probability. The applications in §4 use this estimate directly. The scaler, projection, and predictor are fitted only on the training split. Appendix B.3 gives the complete architectural and optimization details.

### 3.3 Results

Table 2 reports every predictor across the six datasets for Qwen3-4B-Instruct and Ministral-3-8B-Reasoning. Appendix Table 8 gives the same comparison for Gemma-4-E4B-It and Qwen3-4B-Thinking, and Appendix Table 9 reports PR-AUC for severe flipping. Other baselines are untrained.

Table 2: The flip probe is the strongest single-run predictor of flip probability on average, and reasoning length, which needs only the text, is close behind. Entries are Spearman correlations between each predictor’s score and the flip probability $\widehat{\pi}_{i}^{\mathrm{flip}}$ estimated from the $99$ executions other than the observed one, on the test split. Probes: mean over five seeds. **Bold**: best predictor. Subscripts: 95% bootstrap half-width. ^_†_: the best value’s lead over the runner-up is not significant (paired bootstrap).

| **Family**                   | **Predictor**      | **MMLU**          | **MMLU-Pro**      | **HSwag**                           | **WinoG**                           | **GSM8K**         | **MATH**                            |
| ---------------------------- | ------------------ | ----------------- | ----------------- | ----------------------------------- | ----------------------------------- | ----------------- | ----------------------------------- |
| **Qwen3-4B-Instruct**        |                    |                   |                   |                                     |                                     |                   |                                     |
| Prompt-only                  | Logit entropy      | 0.145__±.021_     | 0.094__±.025_     | 0.065__±.027_                       | 0.055__±.074_                       | 0.074__±.028_     | 0.045__±.032_                       |
|                              | Prompt-state probe | 0.380__±.019_     | 0.488__±.020_     | 0.292__±.024_                       | 0.073__±.072_                       | 0.218__±.025_     | 0.443__±.030_                       |
| Reasoning-based              | Reasoning length   | 0.432__±.019_     | 0.584__±.017_     | 0.254__±.028_                       | 0.498__±.062_                       | 0.255__±.027_     | 0.532__±.027_                       |
|                              | Hesitation words   | 0.470__±.023_     | 0.562__±.020_     | 0.252__±.029_                       | 0.480__±.087_                       | **0.342__±.058_** | **0.548${}^{\dagger}_{{\pm.039}}$** |
|                              | Token entropy      | 0.478__±.016_     | 0.413__±.020_     | 0.403__±.022_                       | 0.506__±.056_                       | 0.265__±.027_     | 0.452__±.030_                       |
| Hidden-state                 | **Flip probe**     | **0.532__±.015_** | **0.662__±.014_** | **0.567__±.017_**                   | 0.467__±.052_                       | 0.285__±.025_     | 0.511__±.029_                       |
| Confidence                   | Self-Certainty     | 0.458__±.017_     | 0.429__±.020_     | 0.325__±.024_                       | **0.512${}^{\dagger}_{{\pm.056}}$** | 0.255__±.028_     | 0.459__±.031_                       |
|                              | P(True)            | 0.264__±.019_     | 0.154__±.023_     | 0.354__±.025_                       | 0.280__±.069_                       | 0.055__±.027_     | 0.071__±.034_                       |
| **Ministral-3-8B-Reasoning** |                    |                   |                   |                                     |                                     |                   |                                     |
| Prompt-only                  | Logit entropy      | $-$0.116__±.023_  | $-$0.125__±.025_  | 0.018__±.029_                       | $-$0.045__±.072_                    | $-$0.064__±.028_  | $-$0.298__±.036_                    |
|                              | Prompt-state probe | 0.344__±.020_     | 0.459__±.019_     | 0.062__±.026_                       | $-$0.004__±.075_                    | 0.159__±.029_     | 0.480__±.030_                       |
| Reasoning-based              | Reasoning length   | 0.338__±.021_     | 0.480__±.020_     | 0.043__±.031_                       | **0.163${}^{\dagger}_{{\pm.079}}$** | 0.215__±.030_     | **0.587${}^{\dagger}_{{\pm.026}}$** |
|                              | Hesitation words   | 0.303__±.027_     | 0.423__±.024_     | 0.025__±.038_                       | 0.041__±.099_                       | **0.440__±.072_** | 0.481__±.036_                       |
|                              | Token entropy      | 0.123__±.022_     | 0.025__±.025_     | **0.121${}^{\dagger}_{{\pm.023}}$** | 0.115__±.079_                       | 0.200__±.027_     | 0.263__±.036_                       |
| Hidden-state                 | **Flip probe**     | **0.464__±.016_** | **0.608__±.016_** | 0.118__±.023_                       | 0.087__±.045_                       | 0.205__±.027_     | 0.575__±.026_                       |
| Confidence                   | Self-Certainty     | 0.106__±.022_     | 0.002__±.025_     | 0.035__±.027_                       | 0.075__±.080_                       | 0.157__±.026_     | 0.268__±.034_                       |
|                              | P(True)            | 0.023__±.025_     | $-$0.014__±.026_  | 0.080__±.024_                       | 0.029__±.077_                       | 0.055__±.027_     | 0.033__±.040_                       |

Prompt-based signals are generally weaker than trace-based features, while the flip probe is strongest on average ($\rho=0.504$ for Qwen3-4B-Instruct and $0.343$ for Ministral-3-8B-Reasoning). The relative strengths of hidden-state and trace-based signals vary across datasets. Reasoning length needs only the generated text, yet it comes close to the flip probe on average (Spearman $0.44$ vs. $0.48$ over the $24$ model–dataset pairs), and trace-based signals are the strongest predictor in several cells. Flip-prone questions tend to receive longer reasoning, so a useful detector is available even without access to hidden states. Retraining on $10$ random train/test splits changes each model’s flip-probe average by at most $0.006$ (Appendix Table 11).

On MMLU, for example, the flip probe reaches $\rho=0.532$, compared with $0.478$ for the strongest trace-based baseline (token entropy) and $0.380$ for the prompt-state probe.

##### Detecting flip-prone questions.

Ranking by the flip probe concentrates flipping questions at the top (Appendix Table 10). Among the $10\%$ of test questions it ranks most flip-prone, $67$–$83\%$ flip on MMLU (base rate $17$–$22\%$), $92$–$99\%$ on MMLU-Pro (base $32$–$40\%$), and $49$–$96\%$ on MATH (base $8$–$34\%$); on these three datasets $24$–$88\%$ of them are severe. Across the $24$ model–dataset pairs, the top $10\%$ flip $1.8$–$6.9$ times as often as a random question (median $3.5$). For severe flipping, the probe’s top-$10\%$ precision exceeds the best other predictor in $13$ of $24$ pairs (paired bootstrap, 95%) and is never significantly below it. Precision is lowest where few questions flip at all: Ministral-3-8B-Reasoning on HellaSwag and WinoGrande ($8\%$ and $24\%$, against base rates of $3\%$ and $13\%$).

## 4 Reliability-Aware Inference and Evaluation

We study reliability-aware inference and evaluation in three settings: reducing the system-level flip probability (§4.1), improving accuracy through selective self-consistency (§4.2), and marking which per-question evaluation results would change in another run (§4.3). Each uses the flip-susceptibility score $\widehat{r}_{i}$ computed by the flip probe from the answer’s own run (§3.2).

### 4.1 Reducing the System Flip Probability

##### Selective batch-invariant mitigation.

Batch-invariant kernels (BIK) make inference bitwise reproducible (He et al., 2025a; SGLang Team, 2025; Xie et al., 2025), but applying them to every request increases latency. Our pipeline first completes ordinary inference for every sample and computes its flip-probe score from that run. Only the samples ranked most susceptible are then routed through BIK for a second inference. A routed sample returns the same answer on every repetition, so routing a set $\mathcal{S}$ of samples leaves the residual mean flip probability

$$
\bar{\pi}(\mathcal{S})=\frac{1}{M}\sum_{i\notin\mathcal{S}}\pi_{i}^{\mathrm{flip}}, \tag{7}
$$

which we evaluate with the measured $\widehat{\pi}_{i}^{\mathrm{flip}}$. Unlike the residual observed flip rate, $\bar{\pi}(\mathcal{S})$ credits a method more for removing a sample that disagrees half the time than one that disagrees once in $100$.

##### Result.

Figure 4 compares residual mean flip probability against latency, taking decoding with BIK to be $72\%$ slower than ordinary decoding, so routing every question corresponds to a relative latency of $1.72$. On MMLU with Qwen3-4B-Instruct, the flip probe halves $\bar{\pi}$ for $17.1\%$ additional latency, versus $36.0\%$ for random routing and $7.5\%$ for ranking by measured $\widehat{\pi}$. The trade-off varies with the routing fraction: random routing selects before decoding, while probe-based routing adds a decoding pass.

Figure 4: Routing only the questions the flip probe scores highest to batch-invariant kernels halves the mean flip probability $\bar{\pi}$ at $17\%$ added latency, against $36\%$ for random routing (MMLU test split, Qwen3-4B-Instruct). The oracle ranks questions by their measured $\widehat{\pi}$. Appendix Figure 8: Ministral.

### 4.2 Improving Accuracy via Selective Self-Consistency

Self-consistency (SC) improves accuracy by aggregating multiple sampled responses (Wang et al., 2023). Samples with higher flip probability are more likely to produce alternative answers across repeated inference, making flip susceptibility a natural signal for allocating an SC budget. We compare the probe with Self-Certainty (Kang et al., 2025), P(True) (Kadavath et al., 2022) and random choice.

##### Setup.

A budget $b$ selects the top-$b$ fraction by each method’s score; selected samples are answered by majority vote over $20$ samples at $T=0.7$, while the rest keep their single greedy answer. Here, the oracle ranks samples by their measured benefit from SC. Unselected samples use their expected greedy accuracy over $100$ executions.

##### Result.

Appendix Table 12 reports the fraction of oracle gain recovered at each budget, and Appendix D.2 the absolute accuracies. On MMLU with Qwen3-4B-Instruct, applying self-consistency to every question raises accuracy from $79.48\%$ to $81.34\%$. At a $20\%$ budget, the flip probe recovers $47.4\%$ of the attainable gain for Qwen3-4B-Instruct and $26.8\%$ for Ministral-3-8B-Reasoning, exceeding all compared selection baselines at this budget.

### 4.3 Identifying Run-Dependent Evaluation Results

Aggregate scores are stable across runs, but many uses of an evaluation read individual outcomes from a single run. Error analysis, model comparison and hard-example mining all start from the questions a model gets right or wrong in one run. Each treats one run’s per-question outcome as fixed. Table 3 tests this assumption. Most correctness labels repeat across runs, but the outcomes these analyses focus on are less stable. Of the questions on which one model is right and another is wrong, $29\%$ lose that difference on a fresh pair of runs. The $10\%$ of questions the flip probe scores highest hold about four times as many of these changing outcomes as a random $10\%$, and more than the top $10\%$ by Self-Certainty (Table 3). Reporting the probe’s score next to per-question results marks which conclusions depend on the run.

Table 3: Single-run evaluation outcomes that change in another run (_Changes_), and the share of these changes among the $10\%$ of questions each method scores highest. Means over $24$ model–dataset pairs (%).

|                   |         | Share in top $10\%$ |         |        |
| ----------------- | ------- | ------------------- | ------- | ------ |
| Outcome           | Changes | Probe               | Self-C. | Random |
| Correctness label | 5.0     | **42**              | 31      | 10     |
| Model comparison  | 29      | **36**              | 28      | 10     |

Flip probabilities also bound a benchmark score’s run-to-run spread (Appendix D.3).

## 5 Conclusion

Repeated greedy inference can change individual answers. We introduced single-run flip detection: identifying from one run the answers that would change on re-execution. Ambiguity, difficulty and model confidence each explain flipping only partly, but a simple probe on the final hidden state predicts flip probability best on average across four models and six benchmarks, and its scores make repeatable serving cheaper, direct self-consistency samples, and mark run-dependent evaluation results. Stronger detectors, for example ones that combine hidden-state and trace signals or transfer across models, are a natural next step.

## Limitations

##### Models and serving setup.

Our experiments cover four compact models and six benchmarks on an A100-based vLLM deployment. Other model scales, hardware platforms and serving implementations may show different flip-probability distributions and latency trade-offs. Resource constraints kept us from measuring flip probability on substantially larger open-weight models, since each label requires $100$ executions per question.

##### Black-box models.

We do not evaluate models served through APIs, which include most current state-of-the-art systems. The flip probe, the prompt-state probe and the confidence-based baselines require hidden states or token-level probabilities, which such APIs do not expose or expose only partially. Text-only predictors such as reasoning length and hesitation counts could be applied to these models, but we have no flip-probability labels for them.

##### Labels for each model and task.

The trained predictors, including the flip probe, are fitted separately for each model and dataset. Applying them to a new model or task therefore first requires repeated executions of a set of training questions to obtain labels, and we do not evaluate whether a trained probe transfers across models or datasets.

##### LLM judges.

When the evaluator is itself an LLM, its verdict is a discrete final answer that could flip in the same way. Whether LLM judges flip at comparable rates, and whether single-run detection transfers to them, is left to future work.

## References

- Alain and Bengio (2016) Guillaume Alain and Yoshua Bengio. 2016. Understanding intermediate layers using linear classifier probes. _arXiv preprint arXiv:1610.01644_.
- Atıl et al. (2025) Berk Atıl, Sarp Aykent, Alexa Chittams, Lisheng Fu, Rebecca J. Passonneau, Evan Radcliffe, Guru Rajan Rajagopal, Adam Sloan, Tomasz Tudrej, Ferhan Ture, Zhe Wu, Lixinyu Xu, and Breck Baldwin. 2025. Non-determinism of “deterministic” LLM system settings in hosted environments. In _Proceedings of the 5th Workshop on Evaluation and Comparison of NLP Systems_, pages 135–148.
- Azaria and Mitchell (2023) Amos Azaria and Tom Mitchell. 2023. The internal state of an LLM knows when it’s lying. In _Findings of the Association for Computational Linguistics: EMNLP 2023_, pages 967–976.
- Chen et al. (2026) Jinkun Chen, Fengxiang Cheng, Sijia Han, and Vlado Keselj. 2026. " i may not have articulated myself clearly": Diagnosing dynamic instability in llm reasoning at inference time. _arXiv preprint arXiv:2602.02863_.
- Cobbe et al. (2021) Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_.
- Dutta et al. (2024) Abhinav Dutta, Sanjeev Krishnan, Nipun Kwatra, and Ramachandran Ramjee. 2024. Accuracy is not all you need. In _Advances in Neural Information Processing Systems_, volume 37.
- Farquhar et al. (2024) Sebastian Farquhar, Jannik Kossen, Lorenz Kuhn, and Yarin Gal. 2024. Detecting hallucinations in large language models using semantic entropy. _Nature_, 630(8017):625–630.
- Fu et al. (2026) Tairan Fu, Gonzalo Martínez, Javier Conde, Carlos Arriaga, Pedro Reviriego, Xiuyuan Qi, and Shanshan Liu. 2026. Beyond reproducibility: Token probabilities expose large language model nondeterminism. _IEEE Transactions on Computers_.
- Gemma Team (2026) Gemma Team. 2026. Gemma 4 technical report. _arXiv preprint arXiv:2607.02770_.
- Gond et al. (2026) Raja Gond, Aditya K Kamath, Ramachandran Ramjee, and Ashish Panwar. 2026. Llm-42: Enabling determinism in llm inference with verified speculation. _arXiv preprint arXiv:2601.17768_.
- He et al. (2025a) Horace He et al. 2025a. Defeating nondeterminism in LLM inference. Thinking Machines Lab: Connectionism.
- He et al. (2025b) Jiahang He, Rishi Ramachandran, Neel Ramachandran, Aryan Katakam, Kevin Zhu, Sunishchal Dev, Ashwinee Panda, and Aryan Shrivastava. 2025b. Modeling and predicting multi-turn answer instability in large language models. _arXiv preprint arXiv:2511.10688_.
- Hendrycks et al. (2021a) Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. 2021a. Measuring massive multitask language understanding. In _International Conference on Learning Representations_.
- Hendrycks et al. (2021b) Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. 2021b. Measuring mathematical problem solving with the MATH dataset. In _Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks_.
- Kadavath et al. (2022) Saurav Kadavath, Tom Conerly, Amanda Askell, Tom Henighan, Dawn Drain, Ethan Perez, Nicholas Schiefer, Zac Hatfield-Dodds, Nova DasSarma, Eli Tran-Johnson, et al. 2022. Language models (mostly) know what they know. _arXiv preprint arXiv:2207.05221_.
- Kang et al. (2025) Zhewei Kang, Xuandong Zhao, and Dawn Song. 2025. Scalable best-of-N selection for large language models via self-certainty. In _Advances in Neural Information Processing Systems_, volume 38.
- Kossen et al. (2024) Jannik Kossen, Jiatong Han, Muhammed Razzak, Lisa Schut, Shreshth Malik, and Yarin Gal. 2024. Semantic entropy probes: Robust and cheap hallucination detection in LLMs. _arXiv preprint arXiv:2406.15927_.
- Kuhn et al. (2023) Lorenz Kuhn, Yarin Gal, and Sebastian Farquhar. 2023. Semantic uncertainty: Linguistic invariances for uncertainty estimation in natural language generation. In _International Conference on Learning Representations_.
- Kwon et al. (2023) Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles_, pages 611–626.
- Laban et al. (2023) Philippe Laban, Lidiya Murakhovs’ka, Caiming Xiong, and Chien-Sheng Wu. 2023. Are you sure? challenging LLMs leads to performance drops in the FlipFlop experiment. _arXiv preprint arXiv:2311.08596_.
- Liu et al. (2026) Alexander H Liu, Kartik Khandelwal, Sandeep Subramanian, Victor Jouault, Abhinav Rastogi, Adrien Sadé, Alan Jeffares, Albert Jiang, Alexandre Cahill, Alexandre Gavaudan, et al. 2026. Ministral 3. _arXiv preprint arXiv:2601.08584_.
- Liu et al. (2025) Xiaoou Liu, Tiejin Chen, Longchao Da, Chacha Chen, Zhen Lin, and Hua Wei. 2025. Uncertainty quantification and confidence calibration in large language models: A survey. In _Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 2_, pages 6107–6117.
- Madaan et al. (2024) Lovish Madaan, Aaditya K. Singh, Rylan Schaeffer, Andrew Poulton, Sanmi Koyejo, Pontus Stenetorp, Sharan Narang, and Dieuwke Hupkes. 2024. Quantifying variance in evaluation benchmarks. _arXiv preprint arXiv:2406.10229_.
- Messina and Scotta (2026) Alberto Messina and Stefano Scotta. 2026. Introducing background temperature to characterise hidden randomness in large language models. _Transactions on Machine Learning Research_.
- Min et al. (2020) Sewon Min, Julian Michael, Hannaneh Hajishirzi, and Luke Zettlemoyer. 2020. AmbigQA: Answering ambiguous open-domain questions. In _Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, pages 5783–5797.
- Nicholson (2026) Claire Nicholson. 2026. Quantifying non deterministic drift in large language models. _arXiv preprint arXiv:2601.19934_.
- Ouyang et al. (2025) Shuyin Ouyang, Jie M. Zhang, Mark Harman, and Meng Wang. 2025. An empirical study of the non-determinism of ChatGPT in code generation. _ACM Transactions on Software Engineering and Methodology_.
- Sakaguchi et al. (2021) Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. 2021. Winogrande: An adversarial winograd schema challenge at scale. _Communications of the ACM_, 64(9):99–106.
- SGLang Team (2025) SGLang Team. 2025. Towards deterministic inference in SGLang and reproducible RL training. LMSYS Org Blog.
- Song et al. (2025) Yifan Song, Guoyin Wang, Sujian Li, and Bill Yuchen Lin. 2025. The good, the bad, and the greedy: Evaluation of LLMs should not ignore non-determinism. In _Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_, pages 4195–4206.
- Wang and Wang (2025) Julian Junyan Wang and Victor Xiaoqi Wang. 2025. Assessing consistency and reproducibility in the outputs of large language models: Evidence across diverse finance and accounting tasks. _arXiv preprint arXiv:2503.16974_.
- Wang et al. (2023) Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc V. Le, Ed H. Chi, Sharan Narang, Aakanksha Chowdhery, and Denny Zhou. 2023. Self-consistency improves chain of thought reasoning in language models. In _International Conference on Learning Representations_.
- Wang et al. (2024) Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. 2024. MMLU-Pro: A more robust and challenging multi-task language understanding benchmark. In _Advances in Neural Information Processing Systems_, volume 37, pages 95266–95290.
- Xie et al. (2025) Peichen Xie, Xian Zhang, and Shuo Chen. 2025. Repdl: Bit-level reproducible deep learning training and inference. _arXiv preprint arXiv:2510.09180_.
- Yang et al. (2025) An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. 2025. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_.
- Yuan et al. (2025) Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. 2025. Understanding and mitigating numerical sources of nondeterminism in LLM inference. In _Advances in Neural Information Processing Systems_, volume 38.
- Zellers et al. (2019) Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. 2019. HellaSwag: Can a machine really finish your sentence? In _Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics_, pages 4791–4800.
- Zhu et al. (2025) Yongfu Zhu, Lin Sun, Guangxiang Zhao, Weihong Lin, and Xiangzheng Zhang. 2025. Uncertainty under the curve: A sequence-level entropy area metric for reasoning llm. _arXiv preprint arXiv:2508.20384_.

The appendices are organized as follows. Appendix A reviews related work on non-determinism in LLM inference and on uncertainty estimation. Appendix B describes the experimental setup: how questions are executed and their answers extracted (B.1), the criteria for reporting a model–dataset cell (B.2), the flip-probe implementation (B.3), and all prompts and templates (B.4). Appendix C covers the flip-probability measurement: properties of the estimator (C.1), full results for every cell (C.2), and the analyses of question difficulty, ambiguity and model confidence summarized in §2.4 (C.3). Appendix D gives additional prediction results, namely the remaining models, PR-AUC for severe flipping, precision among the top-ranked $10\%$ of questions, and robustness to the train/test split (D.1), followed by full self-consistency results (D.2) and the benchmark-score variability bound and its single-run estimate (D.3).

## Appendix A Related Work

### A.1 Non-determinism in LLM Inference

Repeated greedy inference can change both benchmark scores and individual outputs (Song et al., 2025; Atıl et al., 2025; Nicholson, 2026; Wang and Wang, 2025; Ouyang et al., 2025). One main source is the interaction between non-associative floating-point reductions and changing batch configurations (Yuan et al., 2025; He et al., 2025a). The resulting variation has also been described as a “background temperature” at nominal temperature zero (Messina and Scotta, 2026). Small numerical perturbations can alter uncertain token decisions and propagate through a reasoning chain (Fu et al., 2026; Liu et al., 2025). In a different setting, model compression, matching aggregate accuracy has been shown to hide many per-question answer changes (Dutta et al., 2024). The term _flip_ is also used for answer changes when a user challenges the model’s answer (Laban et al., 2023); we study changes under identical, repeated queries. We study the consequence at the question level: how often will the final answer change, and can that rate be predicted from one inference run?

Deterministic execution can be achieved through batch-invariant operators, verified speculative decoding, or bit-reproducible libraries (SGLang Team, 2025; Gond et al., 2026; Xie et al., 2025). Their per-request cost motivates our selective approach, which routes questions with high predicted flip susceptibility through deterministic inference.

### A.2 Uncertainty Estimation

Confidence estimators assess answer correctness through elicited probabilities, as in P(True) (Kadavath et al., 2022), or through internal logits, as in Self-Certainty (Kang et al., 2025). Self-consistency uses a majority vote over sampled reasoning paths to improve accuracy (Wang et al., 2023). Semantic entropy instead groups generations by meaning (Kuhn et al., 2023; Farquhar et al., 2024), and hidden-state probes can approximate it from a single generation (Kossen et al., 2024), and similar probes predict whether a generated statement is true (Azaria and Mitchell, 2023). These approaches address correctness or semantic uncertainty. Neither quantity directly captures whether repeated greedy executions return the same answer: a question may be stably wrong or alternate between wrong answers.

Other studies examine entropy along reasoning traces (Zhu et al., 2025), instability within reasoning chains (Chen et al., 2026), and answer inconsistency across conversational turns (He et al., 2025b). Our setting fixes the prompt and decoding configuration, then predicts a question’s flip probability from one greedy execution.

## Appendix B Experimental and Implementation Details

### B.1 Execution and Answer-Extraction Details

We execute every question of each benchmark $N=100$ times with vLLM in bfloat16 precision on NVIDIA A100 GPUs, with temperature $0$ and prefix caching disabled. The $100$ executions of a group of questions are submitted to the engine together in shuffled order, so each execution is co-batched with a different mix of requests while the model weights, prompt, and decoding configuration remain fixed. A group holds $40$ questions ($4{,}000$ executions); part of the Qwen3-4B-Thinking runs used groups of $10$ to bound host memory. All executions of a question run on the same GPU. The generation budget is $2{,}048$ tokens for the instruct models and $8{,}192$ for the reasoning models; in cells where responses reached this budget, the affected questions were re-executed with a larger budget. Final answers are read from each response’s `\boxed{}` field; when no box is present, we use a leading option letter or the answer stated in the response’s concluding sentences. MATH answers are compared with the standard answer normalization of Hendrycks et al. (2021b), which ignores spacing, units, and equivalent fraction notation. A response that reaches the token budget has no final answer and is counted as unparsable. The main measurement comprises about $20.5$M executions across the four models and six benchmarks.

### B.2 Reporting Criteria

We report a cell only if (i) every question is present in readable output and (ii) no final answer could be extracted from at most $5\%$ of responses, counting responses that reach the token budget as having no answer. All $24$ model–dataset cells meet both conditions. For Qwen3-4B-Thinking on MATH, $1.8\%$ of questions have between $94$ and $99$ executions instead of $100$.

### B.3 Hidden-State Flip Probe: Implementation Details

The input is the final-layer hidden state at the last response token, used as a representative signal of the computation in a single inference run. Dimensions are standardised and projected to $512$, and the predictor is a three-layer MLP ($512\!\rightarrow\!256\!\rightarrow\!64\!\rightarrow\!1$) with batch normalisation, GELU and dropout $0.4/0.3$, trained with a squared-error loss against the $100$-execution flip probability $\widehat{\pi}_{i}^{\mathrm{flip}}$. We use AdamW (learning rate $5\times 10^{-4}$, weight decay $0.01$, cosine schedule, batch size $256$), hold out $15\%$ of the train split for early stopping on validation Spearman correlation, and repeat over five seeds. The scaler, projection, and predictor are fitted on the train split only.

### B.4 Prompts and Templates

Each execution sends a system message and a user message, formatted by the evaluated model’s own chat template. The prompt text is the same for all four models.

##### System prompts.

⬇

`MMLU``:``You``are``a``helpful``assistant``.``For``multiple``choice``questions``,``reason``through``the``problem``step``by``step``,``then``end``your``response``with``your``final``answer``in``\``boxed``{``X``}``where``X``is``A``,``B``,``C``,``or``D``.``Be``concise``.`

`MMLU``-``Pro``:``You``are``a``helpful``assistant``.``For``multiple``choice``questions``,``reason``through``the``problem``step``by``step``,``then``end``your``response``with``your``final``answer``in``\``boxed``{``X``}``where``X``is``a``single``letter``(``A``through``J``).``Be``concise``.`

`HellaSwag``:``Below``is``an``instruction``that``describes``a``task``.``Write``a``response``that``appropriately``completes``the``request``.``Put``your``final``answer``as``a``single``letter``in``\``boxed``{}.`

`WinoGrande``:``Below``is``an``instruction``that``describes``a``task``.``Write``a``response``that``appropriately``completes``the``request``.``Put``your``final``answer``(1``or``2)``in``\``boxed``{}.`

`GSM8K``:``Below``is``an``instruction``that``describes``a``task``.``Write``a``response``that``appropriately``completes``the``request``.``Put``your``final``numerical``answer``in``\``boxed``{}.`

`MATH``:``Solve``the``following``math``problem``step``by``step``.``Put``your``final``answer``in``\``boxed``{}.`

`AmbigQA``:``Answer``the``following``question``concisely``.``Put``your``final``answer``in``\``boxed``{}.`

##### User messages.

Each option is written on its own line as `{letter}. {text}`. ⬇ `MMLU``,``MMLU``-``Pro``:``{``question``}` `A``.``{``option``A``}` `...` `HellaSwag``:``{``context``}` `A``.``{``ending``A``}` `...` `Which``ending``best``completes``the``text``above``?` `WinoGrande``:``{``sentence``}` `Option1``:``{``option1``}` `Option2``:``{``option2``}` `Which``option``(1``or``2)``best``fills``the``blank``?` `GSM8K``,``MATH``,``AmbigQA``:``{``question``}`

##### P(True).

The evaluated model scores its own observed answer with the prompt below, given as raw text without a chat template. P(True) is the sigmoid of the logit difference between the tokens `A` and `B` at the last position. `{answer}` is the parsed final answer of the observed run; for multiple-choice datasets it is the option letter followed by the option text. ⬇ `Question``:``{``question``as``in``the``user``message``}` `Proposed``Answer``:``{``answer``}` `Is``the``proposed``answer``:` `(``A``)``True` `(``B``)``False` `The``proposed``answer``is``(`

##### Self-Certainty and hesitation words.

Self-Certainty (Kang et al., 2025) is computed from the token distributions of the observed response and needs no additional prompt. The hesitation-word count is the number of case-insensitive occurrences in the response of: _wait, actually, no, (with comma), no —, hmm, let me reconsider, i made an error, that’s wrong, let me re, hold on, but wait, however, on second thought, i was wrong, let me think again, not correct, mistake_.

##### Question difficulty.

Claude Sonnet 4.5 rates each MMLU question once at temperature $0$, with the following single user message: ⬇ `You``are``evaluating``the``difficulty``of``a``multiple``-``choice``question``.` `Rate``how``difficult``this``question``would``be``for``a``knowledgeable``undergraduate``student``.` `Consider``:` `-``How``specialized``is``the``knowledge``required``?` `-``How``much``reasoning``/``computation``is``needed``?` `-``How``tricky``or``ambiguous``are``the``answer``choices``?` `-``Would``most``students``get``this``right``,``or``only``experts``?` `Output``a``single``JSON``object``with``:` `-``"``difficulty_score``":``an``integer``from``1``to``10``(1``=``trivial``,``10``=``extremely``difficult``)` `-``"``reasoning``":``a``brief``explanation``(1-2``sentences``)``of``why``you``gave``this``score` `<``question``>` `{``question``}` `</``question``>` `<``choices``>` `{``choices``}` `</``choices``>` `Output``ONLY``the``JSON``object``,``no``other``text``.`

## Appendix C Flip-Probability Measurement and Analysis

### C.1 Properties of the Flip-Probability Estimator

##### Unbiasedness.

Conditional on $N_{i}$ parsed executions, the answer counts $(n_{ia})_{a}$ are multinomial with probabilities $q_{i}(a)$, so $\mathrm{E}[n_{ia}(n_{ia}-1)]=N_{i}(N_{i}-1)\,q_{i}(a)^{2}$. Substituting into Equation 5 gives $\mathrm{E}[\widehat{\pi}_{i}^{\mathrm{flip}}]=1-\sum_{a}q_{i}(a)^{2}=\pi_{i}^{\mathrm{flip}}$ for every $N_{i}\geq 2$.

##### Reliability.

The estimator’s variance falls with $N_{i}$, which is what the split-half reliability of Appendix Table 5 measures. For each question we draw a random permutation of its parsed executions, estimate $\widehat{\pi}_{i}^{\mathrm{flip}}$ separately on the first and second half, compute the Spearman correlation of the two estimates across questions, average over ten permutations, and apply the Spearman–Brown correction $2r/(1+r)$ to obtain the reliability at the full budget. The $N=20$ value uses two halves of $10$ executions drawn from the same $100$.

### C.2 Full $N=100$ Results

Figure 5: Flipping questions are over-represented among errors for the remaining two models ($N=100$); bars and labels as in Figure 2.

Figure 6: Share of questions whose estimated flip probability exceeds a threshold $\tau$ for the remaining two models ($N=100$); axes and markers as in Figure 3.

Tables 4 and 5 give every metric we compute for each reported model–dataset cell.

Table 4: Accuracy, headroom, and error concentration for every reported cell ($N=100$). _Maj._ is majority-vote accuracy over the $100$ executions; _Worst_/_Best_ count a question correct only if all/any executions are correct. _Std bound_ is $\frac{1}{M}\sqrt{\sum_{i}\widehat{\pi}_{i}^{\mathrm{flip}}/2}$ from Equation 8. _Flip share_ is the share of questions observed to flip and _Err. share_ the share of the first execution’s errors that fall on them; _Enrich._ is their ratio.

| **Model**                | **Dataset** | **Acc.** | **Maj.** | **Worst** | **Best** | **Std** | **Std bound** | **Flip share** | **Err. share** | **Enrich.**  | **Unpars.** |
| ------------------------ | ----------- | -------- | -------- | --------- | -------- | ------- | ------------- | -------------- | -------------- | ------------ | ----------- |
| Qwen3-4B-Instruct        | MMLU        | 78.7     | 80.3     | 69.5      | 86.5     | 0.12    | 0.13          | 16.9           | 44.8           | 2.7$\times$  | 2.6         |
| Qwen3-4B-Instruct        | MMLU-Pro    | 71.2     | 72.7     | 57.1      | 83.8     | 0.16    | 0.21          | 32.4           | 65.7           | 2.0$\times$  | 0.8         |
| Qwen3-4B-Instruct        | HSwag       | 77.7     | 78.2     | 65.5      | 87.0     | 0.15    | 0.18          | 23.8           | 52.3           | 2.2$\times$  | 0.1         |
| Qwen3-4B-Instruct        | WinoG       | 78.1     | 79.1     | 65.1      | 86.8     | 0.50    | 0.46          | 21.5           | 42.8           | 2.0$\times$  | 0.2         |
| Qwen3-4B-Instruct        | GSM8K       | 94.0     | 94.7     | 90.9      | 96.2     | 0.09    | 0.09          | 5.2            | 44.9           | 8.6$\times$  | 0.8         |
| Qwen3-4B-Instruct        | MATH        | 90.2     | 91.9     | 78.7      | 95.0     | 0.21    | 0.22          | 16.5           | 63.6           | 3.9$\times$  | 0.8         |
| Qwen3-4B-Thinking        | MMLU        | 80.7     | 81.8     | 68.7      | 89.9     | 0.12    | 0.14          | 22.1           | 60.7           | 2.7$\times$  | 1.6         |
| Qwen3-4B-Thinking        | MMLU-Pro    | 74.4     | 75.7     | 59.1      | 86.9     | 0.20    | 0.21          | 34.0           | 73.8           | 2.2$\times$  | 0.1         |
| Qwen3-4B-Thinking        | HSwag       | 72.9     | 75.0     | 45.0      | 92.1     | 0.26    | 0.26          | 49.7           | 84.2           | 1.7$\times$  | 1.3         |
| Qwen3-4B-Thinking        | WinoG       | 82.5     | 83.0     | 64.2      | 94.2     | 0.49    | 0.50          | 29.3           | 67.1           | 2.3$\times$  | 0.5         |
| Qwen3-4B-Thinking        | GSM8K       | 95.7     | 96.1     | 92.3      | 97.7     | 0.08    | 0.09          | 5.6            | 58.3           | 10.4$\times$ | 0.3         |
| Qwen3-4B-Thinking        | MATH        | 93.3     | 94.0     | 85.6      | 95.8     | 0.13    | 0.14          | 8.4            | 49.6           | 5.9$\times$  | 0.6         |
| Gemma-4-E4B-It           | MMLU        | 80.0     | 81.0     | 68.4      | 89.0     | 0.13    | 0.14          | 21.6           | 56.5           | 2.6$\times$  | 0.9         |
| Gemma-4-E4B-It           | MMLU-Pro    | 69.0     | 71.4     | 48.0      | 85.6     | 0.21    | 0.24          | 40.1           | 74.0           | 1.8$\times$  | 1.6         |
| Gemma-4-E4B-It           | HSwag       | 57.8     | 58.6     | 34.5      | 83.6     | 0.21    | 0.29          | 54.8           | 76.6           | 1.4$\times$  | 0.4         |
| Gemma-4-E4B-It           | WinoG       | 77.8     | 77.4     | 65.2      | 88.6     | 0.44    | 0.48          | 23.4           | 47.6           | 2.0$\times$  | 0.0         |
| Gemma-4-E4B-It           | GSM8K       | 92.2     | 92.6     | 88.4      | 94.9     | 0.10    | 0.11          | 7.4            | 47.8           | 6.4$\times$  | 0.1         |
| Gemma-4-E4B-It           | MATH        | 82.1     | 84.7     | 61.9      | 91.9     | 0.29    | 0.33          | 34.1           | 77.6           | 2.3$\times$  | 0.1         |
| Ministral-3-8B-Reasoning | MMLU        | 76.6     | 77.8     | 66.2      | 85.7     | 0.13    | 0.14          | 20.5           | 49.5           | 2.4$\times$  | 1.8         |
| Ministral-3-8B-Reasoning | MMLU-Pro    | 63.4     | 65.1     | 47.8      | 79.5     | 0.19    | 0.23          | 39.3           | 68.5           | 1.7$\times$  | 2.3         |
| Ministral-3-8B-Reasoning | HSwag       | 82.1     | 82.1     | 81.0      | 83.1     | 0.05    | 0.06          | 2.5            | 8.0            | 3.2$\times$  | 0.0         |
| Ministral-3-8B-Reasoning | WinoG       | 64.2     | 64.2     | 56.9      | 69.9     | 0.38    | 0.35          | 12.9           | 16.0           | 1.2$\times$  | 0.0         |
| Ministral-3-8B-Reasoning | GSM8K       | 94.9     | 95.0     | 93.1      | 96.2     | 0.06    | 0.07          | 3.6            | 37.0           | 10.4$\times$ | 0.1         |
| Ministral-3-8B-Reasoning | MATH        | 86.2     | 89.0     | 71.7      | 93.4     | 0.22    | 0.28          | 22.9           | 70.0           | 3.1$\times$  | 1.2         |

Table 5: Distribution of the estimated flip probability $\widehat{\pi}_{i}^{\mathrm{flip}}$ ($N=100$) for every reported cell. $F_{20}$ and $F_{100}$ are observed flip rates using the first $20$ and all $100$ executions; $\bar{\pi}$ is the mean flip probability; the next five columns give the share of questions with $\widehat{\pi}^{\mathrm{flip}}$ equal to zero or above the stated threshold; $q_{90}$ and $q_{99}$ are quantiles; $\rho_{20}$ and $\rho_{100}$ are Spearman–Brown-corrected split-half reliabilities. All values except quantiles and reliabilities are percentages.

| **Model**                | **Dataset** | $F_{20}$ | $F_{100}$ | $\bar{\pi}$ | $=0$ | $>.05$ | $>.1$ | $>.2$ | $>.4$ | $q_{90}$ | $q_{99}$ | $\rho_{20}$ | $\rho_{100}$ |
| ------------------------ | ----------- | -------- | --------- | ----------- | ---- | ------ | ----- | ----- | ----- | -------- | -------- | ----------- | ------------ |
| Qwen3-4B-Instruct        | MMLU        | 12.8     | 17.0      | 4.5         | 83.0 | 13.9   | 11.9  | 9.4   | 5.3   | 0.18     | 0.55     | 0.90        | 0.95         |
| Qwen3-4B-Instruct        | MMLU-Pro    | 24.1     | 32.4      | 10.6        | 67.6 | 27.7   | 24.3  | 20.5  | 13.4  | 0.48     | 0.75     | 0.92        | 0.96         |
| Qwen3-4B-Instruct        | HSwag       | 18.2     | 23.8      | 6.2         | 76.2 | 19.5   | 16.5  | 12.9  | 7.3   | 0.30     | 0.56     | 0.89        | 0.96         |
| Qwen3-4B-Instruct        | WinoG       | 15.5     | 21.5      | 5.3         | 78.5 | 17.0   | 14.5  | 11.4  | 5.6   | 0.24     | 0.50     | 0.89        | 0.95         |
| Qwen3-4B-Instruct        | GSM8K       | 3.8      | 5.2       | 1.3         | 94.8 | 4.4    | 3.7   | 2.8   | 1.3   | 0.00     | 0.45     | 0.89        | 0.95         |
| Qwen3-4B-Instruct        | MATH        | 10.2     | 16.5      | 4.7         | 83.5 | 12.8   | 10.7  | 8.7   | 5.4   | 0.13     | 0.73     | 0.90        | 0.93         |
| Qwen3-4B-Thinking        | MMLU        | 12.9     | 22.2      | 5.6         | 77.8 | 17.7   | 15.1  | 11.6  | 6.4   | 0.26     | 0.55     | 0.89        | 0.94         |
| Qwen3-4B-Thinking        | MMLU-Pro    | 25.1     | 34.0      | 10.7        | 66.0 | 28.8   | 24.8  | 20.8  | 13.2  | 0.47     | 0.74     | 0.92        | 0.97         |
| Qwen3-4B-Thinking        | HSwag       | 37.9     | 49.7      | 13.7        | 50.3 | 40.7   | 34.8  | 28.1  | 16.6  | 0.48     | 0.66     | 0.89        | 0.94         |
| Qwen3-4B-Thinking        | WinoG       | 20.6     | 29.3      | 6.3         | 70.7 | 22.3   | 17.9  | 13.6  | 6.2   | 0.30     | 0.50     | 0.86        | 0.92         |
| Qwen3-4B-Thinking        | GSM8K       | 4.0      | 5.6       | 1.4         | 94.4 | 4.4    | 3.6   | 2.9   | 1.7   | 0.00     | 0.48     | 0.89        | 0.93         |
| Qwen3-4B-Thinking        | MATH        | 5.1      | 8.4       | 1.8         | 91.6 | 5.9    | 4.7   | 3.5   | 1.9   | 0.00     | 0.49     | 0.87        | 0.91         |
| Gemma-4-E4B-It           | MMLU        | 16.6     | 21.6      | 5.8         | 78.4 | 17.9   | 15.2  | 12.2  | 7.0   | 0.29     | 0.59     | 0.90        | 0.96         |
| Gemma-4-E4B-It           | MMLU-Pro    | 33.1     | 40.1      | 13.5        | 59.9 | 34.6   | 30.7  | 25.9  | 17.2  | 0.51     | 0.76     | 0.92        | 0.97         |
| Gemma-4-E4B-It           | HSwag       | 45.1     | 54.8      | 16.8        | 45.2 | 47.6   | 41.5  | 34.4  | 21.0  | 0.51     | 0.67     | 0.90        | 0.97         |
| Gemma-4-E4B-It           | WinoG       | 18.1     | 23.4      | 5.9         | 76.6 | 19.0   | 16.5  | 13.1  | 6.7   | 0.29     | 0.50     | 0.89        | 0.96         |
| Gemma-4-E4B-It           | GSM8K       | 5.9      | 7.4       | 2.1         | 92.6 | 6.2    | 5.3   | 4.3   | 2.5   | 0.00     | 0.51     | 0.90        | 0.95         |
| Gemma-4-E4B-It           | MATH        | 26.3     | 34.1      | 10.8        | 65.9 | 28.4   | 23.8  | 19.3  | 12.7  | 0.48     | 0.84     | 0.90        | 0.96         |
| Ministral-3-8B-Reasoning | MMLU        | 16.0     | 20.6      | 5.8         | 79.4 | 17.5   | 15.0  | 12.1  | 7.0   | 0.30     | 0.57     | 0.91        | 0.96         |
| Ministral-3-8B-Reasoning | MMLU-Pro    | 31.8     | 39.4      | 13.2        | 60.6 | 34.2   | 30.4  | 25.8  | 16.8  | 0.50     | 0.74     | 0.92        | 0.97         |
| Ministral-3-8B-Reasoning | HSwag       | 2.0      | 2.5       | 0.6         | 97.5 | 2.1    | 1.8   | 1.5   | 0.6   | 0.00     | 0.31     | 0.90        | 0.96         |
| Ministral-3-8B-Reasoning | WinoG       | 8.4      | 12.9      | 3.2         | 87.1 | 9.9    | 8.8   | 6.6   | 3.8   | 0.04     | 0.50     | 0.90        | 0.94         |
| Ministral-3-8B-Reasoning | GSM8K       | 2.8      | 3.6       | 1.0         | 96.4 | 3.0    | 2.6   | 1.9   | 1.1   | 0.00     | 0.43     | 0.90        | 0.95         |
| Ministral-3-8B-Reasoning | MATH        | 17.6     | 22.9      | 8.0         | 77.1 | 18.7   | 16.5  | 13.3  | 9.1   | 0.35     | 0.88     | 0.91        | 0.93         |

### C.3 Potential Explanatory Factors for Answer Flipping

All three analyses use the $100$-execution measurement.

##### Question difficulty.

We compare difficulty ratings ($1$–$10$) assigned to each MMLU question by Claude Sonnet 4.5 with the measured flip probability. The association is monotone and strong at the aggregate level (Figure 7): for Qwen3-4B-Instruct the mean flip probability rises from $1.4\%$ in the easiest bin to $14.0\%$ in the hardest, and the observed flip rate from $6.0\%$ to $47.4\%$ (Table 6). Per question it is weak (Spearman $0.31$): among the $1{,}620$ hardest questions, $852$ show no answer change in $100$ executions, while $67.4\%$ of observed flipping questions come from the easy and moderate bins.

Figure 7: Mean flip probability by question-difficulty bin on MMLU ($N=100$). Error bars denote standard errors.

Table 6: Flip rate rises with rated difficulty, but $67.4\%$ of flipping questions are rated easy or moderate. Flipping across question-difficulty bins on MMLU for Qwen3-4B-Instruct ($N=100$). _Flip_ counts questions with at least two distinct answers among the $100$ executions; $\bar{\pi}$ is the mean flip probability and _Severe_ the share with $\widehat{\pi}^{\mathrm{flip}}>0.2$.

| **Difficulty**    | **N**  | **Flip** | **Flip rate** | $\bar{\pi}$ | **Severe** |
| ----------------- | ------ | -------- | ------------- | ----------- | ---------- |
| 1-$-$2 (easy)     | 2,434  | 147      | 6.0%          | 1.4%        | 2.8%       |
| 3-$-$6 (moderate) | 9,880  | 1,442    | 14.6%         | 3.7%        | 7.8%       |
| 7+ (hard)         | 1,620  | 768      | 47.4%         | 14.0%       | 29.3%      |
| All               | 13,934 | 2,357    | 16.9%         | 4.5%        | 9.4%       |

##### Question ambiguity.

If flipping came from genuine under-specification of the question, resolving that under-specification should remove it. We test this with Qwen3-4B-Instruct on paired examples from AmbigQA (Min et al., 2020), which provides each ambiguous raw question with a disambiguated rewrite that fixes the intended reading. With $100$ executions per question, the observed flip rate is $46.1\%$ for the raw questions and $46.0\%$ for their disambiguated rewrites, and the mean flip probability is $0.183$ and $0.181$ (difference $-0.002$, $95\%$ CI $[-0.010,0.006]$; Table 7). Disambiguation moves questions in both directions almost equally: $1{,}126$ become unstable and $1{,}127$ become stable. We therefore find no evidence that resolving ambiguity reduces flipping in this setting. In one instance, “When was the NIV version of the Bible written?” always yields “1978”, while the disambiguated “… written and published in Portuguese?” splits $93$/$7$ between two years.

Table 7: Disambiguation makes about as many questions unstable as it makes stable ($1{,}126$ vs. $1{,}127$). Transitions between observed flipping states for raw and disambiguated AmbigQA questions (Qwen3-4B-Instruct, $100$ executions per question). Lengths are mean response tokens, with ratios to the raw questions in parentheses.

| **Transition**            | **N**     | **Raw len** | **Disamb. len**        |
| ------------------------- | --------- | ----------- | ---------------------- |
| Stable $\rightarrow$ Flip | 1,126     | 92          | 263 (2.85$\times$)     |
| Flip $\rightarrow$ Stable | 1,127     | 208         | 97 (0.47$\times$)      |
| Both flip                 | 1,554     | 289         | 285 (0.99$\times$)     |
| Both stable               | 2,013     | 72          | 67 (0.93$\times$)      |
| **All**                   | **5,820** | **160**     | **169** (1.05$\times$) |

##### Model confidence.

The third candidate is the model’s own confidence. We measure it with P(True) (Kadavath et al., 2022), the same model’s reported probability that its answer is correct. For Qwen3-4B-Instruct on the $6{,}873$ MMLU test questions with a P(True) score, it reaches PR-AUC $0.155$ for severe flipping against a no-skill baseline of $0.089$, where the flip probe of §3.2 reaches $0.489$, and its Spearman correlation with $\widehat{\pi}_{i}^{\mathrm{flip}}$ is $0.26$. For context, P(True) achieves a correctness ROC-AUC of $0.65$ on this model.

## Appendix D Additional Prediction and Application Results

### D.1 Additional Prediction Results

Table 8 repeats the comparison of Table 2 for Gemma-4-E4B-It and Qwen3-4B-Thinking. Table 9 reports PR-AUC for the severe label $\widehat{\pi}_{i}^{\mathrm{flip}}>0.2$ for all four models. Table 10 reports, for every model–dataset pair, how many of the $10\%$ of test questions ranked most flip-prone by the flip probe actually flip.

Table 8: Flip-probability prediction for the remaining models: Spearman correlation between each predictor’s score and the flip probability $\widehat{\pi}_{i}^{\mathrm{flip}}$ estimated from the $99$ executions other than the observed one, on the test split. Trained probes report the mean over five seeds. **Bold**: best predictor. Subscripts: half-width of the 95% bootstrap interval ($2{,}000$ resamples of the test questions). ^_†_: the best value’s lead over the runner-up is not significant (paired bootstrap).

| **Family**            | **Predictor**      | **MMLU**          | **MMLU-Pro**      | **HSwag**         | **WinoG**                           | **GSM8K**                           | **MATH**                            |
| --------------------- | ------------------ | ----------------- | ----------------- | ----------------- | ----------------------------------- | ----------------------------------- | ----------------------------------- |
| **Gemma-4-E4B-It**    |                    |                   |                   |                   |                                     |                                     |                                     |
| Prompt-only           | Logit entropy      | $-$0.077__±.024_  | $-$0.008__±.026_  | 0.080__±.029_     | 0.042__±.076_                       | 0.174__±.027_                       | 0.036__±.040_                       |
|                       | Prompt-state probe | 0.392__±.019_     | 0.524__±.019_     | 0.459__±.022_     | 0.164__±.069_                       | 0.255__±.025_                       | 0.485__±.029_                       |
| Reasoning-based       | Reasoning length   | 0.460__±.019_     | 0.632__±.016_     | 0.575__±.019_     | **0.580${}^{\dagger}_{{\pm.052}}$** | 0.367__±.023_                       | 0.566__±.028_                       |
|                       | Hesitation words   | 0.403__±.026_     | 0.467__±.024_     | 0.438__±.024_     | 0.569__±.073_                       | **0.411${}^{\dagger}_{{\pm.055}}$** | 0.460__±.038_                       |
|                       | Token entropy      | 0.448__±.019_     | 0.369__±.021_     | 0.486__±.021_     | 0.527__±.055_                       | 0.365__±.025_                       | 0.460__±.033_                       |
| Hidden-state          | **Flip probe**     | **0.570__±.015_** | **0.711__±.012_** | **0.662__±.016_** | 0.489__±.059_                       | 0.353__±.025_                       | **0.609__±.025_**                   |
| Confidence            | Self-Certainty     | 0.473__±.017_     | 0.536__±.018_     | 0.454__±.022_     | 0.514__±.055_                       | 0.319__±.029_                       | 0.502__±.030_                       |
|                       | P(True)            | 0.047__±.024_     | 0.056__±.026_     | 0.023__±.028_     | $-$0.028__±.075_                    | 0.015__±.028_                       | 0.040__±.039_                       |
| **Qwen3-4B-Thinking** |                    |                   |                   |                   |                                     |                                     |                                     |
| Prompt-only           | Logit entropy      | 0.029__±.023_     | 0.071__±.026_     | $-$0.066__±.027_  | $-$0.071__±.075_                    | 0.163__±.027_                       | $-$0.145__±.037_                    |
|                       | Prompt-state probe | 0.430__±.017_     | 0.517__±.018_     | 0.345__±.024_     | 0.077__±.075_                       | 0.218__±.025_                       | 0.268__±.034_                       |
| Reasoning-based       | Reasoning length   | 0.546__±.015_     | 0.608__±.015_     | 0.573__±.020_     | **0.573__±.052_**                   | 0.337__±.025_                       | 0.297__±.036_                       |
|                       | Hesitation words   | 0.355__±.020_     | 0.318__±.025_     | 0.497__±.022_     | 0.510__±.059_                       | **0.340${}^{\dagger}_{{\pm.024}}$** | 0.269__±.037_                       |
|                       | Token entropy      | 0.434__±.016_     | 0.418__±.020_     | 0.371__±.024_     | 0.406__±.060_                       | 0.328__±.023_                       | 0.192__±.037_                       |
| Hidden-state          | **Flip probe**     | **0.594__±.013_** | **0.693__±.012_** | **0.697__±.014_** | 0.462__±.055_                       | 0.320__±.025_                       | **0.334${}^{\dagger}_{{\pm.032}}$** |
| Confidence            | Self-Certainty     | 0.552__±.014_     | 0.597__±.015_     | 0.520__±.020_     | 0.524__±.055_                       | 0.337__±.023_                       | 0.268__±.036_                       |
|                       | P(True)            | 0.078__±.022_     | 0.046__±.025_     | 0.101__±.028_     | 0.166__±.079_                       | 0.053__±.028_                       | 0.015__±.037_                       |

Table 9: PR-AUC for the severe label $\widehat{\pi}_{i}^{\mathrm{flip}}>0.2$ on the test split. The no-skill baseline is the share of severe questions, given in the first row. Trained probes use their seed-averaged score. Subscripts: half-width of the 95% bootstrap interval ($2{,}000$ resamples of the test questions). ^_†_: the best value’s lead over the runner-up is not significant (paired bootstrap).

| **Family**                   | **Predictor**           | **MMLU**          | **MMLU-Pro**      | **HSwag**                           | **WinoG**                           | **GSM8K**                           | **MATH**                            |
| ---------------------------- | ----------------------- | ----------------- | ----------------- | ----------------------------------- | ----------------------------------- | ----------------------------------- | ----------------------------------- |
| **Qwen3-4B-Instruct**        |                         |                   |                   |                                     |                                     |                                     |                                     |
| _Reference_                  | Severe share (no skill) | 0.094             | 0.205             | 0.128                               | 0.114                               | 0.028                               | 0.086                               |
| Prompt-only                  | Logit entropy           | 0.127__±.014_     | 0.238__±.018_     | 0.151__±.018_                       | 0.111__±.033_                       | 0.042__±.018_                       | 0.086__±.013_                       |
|                              | Prompt-state probe      | 0.315__±.036_     | 0.549__±.028_     | 0.280__±.033_                       | 0.154__±.057_                       | 0.117__±.040_                       | 0.451__±.070_                       |
| Reasoning-based              | Reasoning length        | 0.353__±.036_     | 0.612__±.030_     | 0.290__±.035_                       | 0.425__±.118_                       | 0.239__±.073_                       | 0.580__±.069_                       |
|                              | Hesitation words        | 0.281__±.029_     | 0.516__±.030_     | 0.223__±.026_                       | 0.303__±.101_                       | 0.130__±.056_                       | 0.402__±.069_                       |
|                              | Token entropy           | 0.396__±.039_     | 0.412__±.028_     | 0.330__±.034_                       | **0.495${}^{\dagger}_{{\pm.116}}$** | 0.225__±.064_                       | 0.350__±.062_                       |
| Hidden-state                 | **Flip probe**          | **0.487__±.041_** | **0.713__±.026_** | **0.516__±.041_**                   | 0.451__±.116_                       | **0.273${}^{\dagger}_{{\pm.074}}$** | **0.622${}^{\dagger}_{{\pm.064}}$** |
| Confidence                   | Self-Certainty          | 0.394__±.040_     | 0.435__±.028_     | 0.282__±.031_                       | 0.475__±.118_                       | 0.235__±.072_                       | 0.426__±.066_                       |
|                              | P(True)                 | 0.155__±.018_     | 0.239__±.016_     | 0.293__±.033_                       | 0.211__±.068_                       | 0.029__±.007_                       | 0.094__±.017_                       |
| **Ministral-3-8B-Reasoning** |                         |                   |                   |                                     |                                     |                                     |                                     |
| _Reference_                  | Severe share (no skill) | 0.121             | 0.258             | 0.015                               | 0.066                               | 0.019                               | 0.133                               |
| Prompt-only                  | Logit entropy           | 0.103__±.010_     | 0.230__±.015_     | 0.017__±.005_                       | 0.066__±.027_                       | 0.017__±.009_                       | 0.089__±.010_                       |
|                              | Prompt-state probe      | 0.304__±.032_     | 0.548__±.026_     | 0.030__±.020_                       | 0.061__±.022_                       | 0.122__±.064_                       | 0.528__±.057_                       |
| Reasoning-based              | Reasoning length        | 0.307__±.031_     | 0.545__±.027_     | **0.087${}^{\dagger}_{{\pm.058}}$** | 0.116__±.066_                       | **0.339${}^{\dagger}_{{\pm.107}}$** | 0.655__±.050_                       |
|                              | Hesitation words        | 0.220__±.022_     | 0.434__±.023_     | 0.016__±.005_                       | 0.070__±.027_                       | 0.258__±.099_                       | 0.422__±.051_                       |
|                              | Token entropy           | 0.151__±.014_     | 0.267__±.017_     | 0.035__±.015_                       | **0.166__±.097_**                   | 0.102__±.053_                       | 0.246__±.038_                       |
| Hidden-state                 | **Flip probe**          | **0.404__±.034_** | **0.644__±.027_** | 0.053__±.029_                       | 0.093__±.050_                       | 0.287__±.097_                       | **0.694__±.049_**                   |
| Confidence                   | Self-Certainty          | 0.147__±.014_     | 0.259__±.016_     | 0.019__±.007_                       | 0.117__±.065_                       | 0.042__±.014_                       | 0.213__±.027_                       |
|                              | P(True)                 | 0.131__±.012_     | 0.245__±.015_     | 0.030__±.025_                       | 0.078__±.038_                       | 0.025__±.012_                       | 0.147__±.023_                       |
| **Gemma-4-E4B-It**           |                         |                   |                   |                                     |                                     |                                     |                                     |
| _Reference_                  | Severe share (no skill) | 0.122             | 0.259             | 0.344                               | 0.129                               | 0.043                               | 0.193                               |
| Prompt-only                  | Logit entropy           | 0.127__±.015_     | 0.276__±.019_     | 0.354__±.018_                       | 0.148__±.052_                       | 0.105__±.032_                       | 0.198__±.022_                       |
|                              | Prompt-state probe      | 0.323__±.031_     | 0.609__±.025_     | 0.585__±.025_                       | 0.212__±.067_                       | 0.178__±.045_                       | 0.502__±.046_                       |
| Reasoning-based              | Reasoning length        | 0.443__±.035_     | 0.686__±.024_     | 0.663__±.024_                       | **0.571${}^{\dagger}_{{\pm.108}}$** | 0.463__±.076_                       | 0.607__±.041_                       |
|                              | Hesitation words        | 0.295__±.028_     | 0.454__±.024_     | 0.500__±.022_                       | 0.380__±.097_                       | 0.199__±.053_                       | 0.389__±.041_                       |
|                              | Token entropy           | 0.422__±.034_     | 0.453__±.026_     | 0.591__±.025_                       | 0.435__±.106_                       | 0.468__±.074_                       | 0.489__±.045_                       |
| Hidden-state                 | **Flip probe**          | **0.547__±.035_** | **0.758__±.022_** | **0.719__±.021_**                   | 0.528__±.112_                       | **0.526__±.074_**                   | **0.674__±.041_**                   |
| Confidence                   | Self-Certainty          | 0.382__±.033_     | 0.535__±.027_     | 0.545__±.025_                       | 0.415__±.103_                       | 0.388__±.074_                       | 0.513__±.045_                       |
|                              | P(True)                 | 0.145__±.016_     | 0.277__±.017_     | 0.355__±.019_                       | 0.123__±.032_                       | 0.051__±.014_                       | 0.205__±.024_                       |
| **Qwen3-4B-Thinking**        |                         |                   |                   |                                     |                                     |                                     |                                     |
| _Reference_                  | Severe share (no skill) | 0.115             | 0.207             | 0.280                               | 0.136                               | 0.030                               | 0.035                               |
| Prompt-only                  | Logit entropy           | 0.118__±.010_     | 0.226__±.016_     | 0.265__±.016_                       | 0.120__±.029_                       | 0.068__±.024_                       | 0.030__±.007_                       |
|                              | Prompt-state probe      | 0.306__±.030_     | 0.520__±.030_     | 0.479__±.026_                       | 0.155__±.045_                       | 0.161__±.056_                       | 0.189__±.074_                       |
| Reasoning-based              | Reasoning length        | 0.438__±.035_     | 0.584__±.030_     | 0.598__±.028_                       | **0.475${}^{\dagger}_{{\pm.109}}$** | 0.416__±.087_                       | 0.160__±.067_                       |
|                              | Hesitation words        | 0.267__±.027_     | 0.413__±.030_     | 0.536__±.029_                       | 0.383__±.097_                       | 0.326__±.076_                       | 0.147__±.067_                       |
|                              | Token entropy           | 0.246__±.023_     | 0.360__±.024_     | 0.418__±.024_                       | 0.238__±.064_                       | 0.222__±.061_                       | 0.087__±.036_                       |
| Hidden-state                 | **Flip probe**          | **0.490__±.035_** | **0.703__±.027_** | **0.722__±.024_**                   | 0.466__±.111_                       | **0.418${}^{\dagger}_{{\pm.093}}$** | **0.270__±.082_**                   |
| Confidence                   | Self-Certainty          | 0.407__±.034_     | 0.515__±.029_     | 0.562__±.028_                       | 0.388__±.103_                       | 0.321__±.078_                       | 0.140__±.060_                       |
|                              | P(True)                 | 0.127__±.012_     | 0.217__±.015_     | 0.310__±.020_                       | 0.226__±.069_                       | 0.034__±.010_                       | 0.038__±.011_                       |

Table 10: Precision at the top $10\%$ (%): the share of the $10\%$ of test questions ranked most flip-prone by the flip probe that flip (at least two distinct answers among the $100$ executions) or flip severely ($\widehat{\pi}_{i}^{\mathrm{flip}}>0.2$). _Flip rate_ and _Severe rate_ are the base rates on the test split. _Best other_ is the highest top-$10\%$ severe precision among the other predictors. _Diff._ is the flip probe minus the best other predictor, with a $95\%$ paired bootstrap interval; bold marks a significant lead.

| **Model**                | **Dataset** | **Flip rate** | **Top-10% flip** | **Severe rate** | **Top-10% severe** | **Best other (severe)** | **Diff. (95% CI)** |
| ------------------------ | ----------- | ------------- | ---------------- | --------------- | ------------------ | ----------------------- | ------------------ |
| Qwen3-4B-Instruct        | MMLU        | 17            | 75               | 9               | **48**             | 41 (Token entropy)      | +7 [+3, +10]       |
| Qwen3-4B-Instruct        | MMLU-Pro    | 32            | 94               | 21              | **79**             | 71 (Reasoning length)   | +7 [+5, +11]       |
| Qwen3-4B-Instruct        | HSwag       | 24            | 84               | 13              | **56**             | 37 (Token entropy)      | +19 [+14, +22]     |
| Qwen3-4B-Instruct        | WinoG       | 22            | 76               | 11              | 49                 | 51 (Reasoning length)   | $-$2 [$-$11, +8]   |
| Qwen3-4B-Instruct        | GSM8K       | 5             | 34               | 3               | 20                 | 18 (Self-Certainty)     | +2 [-0, +5]        |
| Qwen3-4B-Instruct        | MATH        | 16            | 77               | 9               | 54                 | 53 (Reasoning length)   | +1 [-2, +6]        |
| Ministral-3-8B-Reasoning | MMLU        | 21            | 67               | 12              | **46**             | 38 (Reasoning length)   | +8 [+5, +12]       |
| Ministral-3-8B-Reasoning | MMLU-Pro    | 39            | 92               | 26              | **75**             | 69 (Reasoning length)   | +6 [+2, +10]       |
| Ministral-3-8B-Reasoning | HSwag       | 3             | 8                | 2               | 5                  | 4 (Reasoning length)    | +1 [-1, +2]        |
| Ministral-3-8B-Reasoning | WinoG       | 13            | 24               | 7               | 10                 | 17 (Reasoning length)   | $-$8 [$-$17, +5]   |
| Ministral-3-8B-Reasoning | GSM8K       | 4             | 22               | 2               | 12                 | 13 (Reasoning length)   | $-$1 [$-$3, +1]    |
| Ministral-3-8B-Reasoning | MATH        | 23            | 90               | 13              | 72                 | 68 (Reasoning length)   | +4 [-1, +10]       |
| Gemma-4-E4B-It           | MMLU        | 22            | 83               | 12              | **56**             | 49 (Reasoning length)   | +7 [+4, +10]       |
| Gemma-4-E4B-It           | MMLU-Pro    | 40            | 99               | 26              | **88**             | 80 (Reasoning length)   | +7 [+4, +10]       |
| Gemma-4-E4B-It           | HSwag       | 55            | 99               | 34              | **85**             | 79 (Reasoning length)   | +6 [+2, +9]        |
| Gemma-4-E4B-It           | WinoG       | 23            | 83               | 13              | 56                 | 59 (Reasoning length)   | $-$3 [$-$14, +6]   |
| Gemma-4-E4B-It           | GSM8K       | 7             | 50               | 4               | 32                 | 33 (Token entropy)      | $-$1 [$-$3, +1]    |
| Gemma-4-E4B-It           | MATH        | 34            | 96               | 19              | **79**             | 71 (Reasoning length)   | +8 [+2, +12]       |
| Qwen3-4B-Thinking        | MMLU        | 22            | 82               | 12              | **53**             | 47 (Reasoning length)   | +6 [+3, +10]       |
| Qwen3-4B-Thinking        | MMLU-Pro    | 34            | 94               | 21              | **78**             | 67 (Reasoning length)   | +11 [+7, +15]      |
| Qwen3-4B-Thinking        | HSwag       | 50            | 98               | 28              | **81**             | 72 (Reasoning length)   | +10 [+6, +14]      |
| Qwen3-4B-Thinking        | WinoG       | 29            | 79               | 14              | 57                 | 52 (Reasoning length)   | +5 [-3, +13]       |
| Qwen3-4B-Thinking        | GSM8K       | 6             | 39               | 3               | 24                 | 25 (Reasoning length)   | $-$2 [$-$3, +0]    |
| Qwen3-4B-Thinking        | MATH        | 8             | 49               | 4               | **24**             | 16 (Prompt-state probe) | +9 [+4, +12]       |

Table 11 repeats the Spearman comparison over $10$ random 50/50 splits, retraining both probes (the flip probe and the prompt-state probe) on each split, and reports the mean and standard deviation across splits.

Table 11: Robustness to the train/test split: Spearman correlation with $\widehat{\pi}_{i}^{\mathrm{flip}}$, mean over $10$ random severity-stratified 50/50 splits (one of them the split used in Tables 2 and 8); both probes are retrained on every split with five seeds. Subscripts: standard deviation across the $10$ splits. Avg.: mean over the six datasets. **Bold**: highest mean.

| **Predictor**                | **MMLU**          | **MMLU-Pro**      | **HSwag**         | **WinoG**         | **GSM8K**         | **MATH**          | **Avg.**          |
| ---------------------------- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- |
| **Qwen3-4B-Instruct**        |                   |                   |                   |                   |                   |                   |                   |
| Logit entropy                | 0.136__±.009_     | 0.087__±.006_     | 0.062__±.009_     | 0.044__±.025_     | 0.069__±.005_     | 0.045__±.010_     | 0.074__±.005_     |
| Prompt-state probe           | 0.377__±.006_     | 0.500__±.009_     | 0.300__±.007_     | 0.056__±.031_     | 0.209__±.006_     | 0.448__±.007_     | 0.315__±.005_     |
| Reasoning length             | 0.422__±.006_     | 0.579__±.007_     | 0.257__±.006_     | 0.486__±.021_     | 0.255__±.010_     | 0.531__±.007_     | 0.422__±.005_     |
| Hesitation words             | 0.463__±.008_     | 0.556__±.009_     | 0.246__±.012_     | 0.413__±.036_     | **0.354__±.021_** | **0.541__±.012_** | 0.429__±.009_     |
| Token entropy                | 0.478__±.004_     | 0.411__±.006_     | 0.402__±.009_     | **0.497__±.015_** | 0.271__±.008_     | 0.450__±.008_     | 0.418__±.003_     |
| **Flip probe**               | **0.530__±.005_** | **0.668__±.009_** | **0.562__±.008_** | 0.448__±.017_     | 0.283__±.007_     | 0.513__±.011_     | **0.501__±.004_** |
| Self-Certainty               | 0.458__±.005_     | 0.429__±.005_     | 0.325__±.009_     | 0.487__±.018_     | 0.262__±.009_     | 0.460__±.011_     | 0.403__±.004_     |
| P(True)                      | 0.264__±.005_     | 0.163__±.008_     | 0.337__±.013_     | 0.323__±.032_     | 0.071__±.009_     | 0.037__±.015_     | 0.199__±.004_     |
| **Ministral-3-8B-Reasoning** |                   |                   |                   |                   |                   |                   |                   |
| Logit entropy                | $-$0.124__±.007_  | $-$0.124__±.008_  | 0.014__±.009_     | $-$0.060__±.015_  | $-$0.059__±.012_  | $-$0.292__±.010_  | $-$0.108__±.003_  |
| Prompt-state probe           | 0.332__±.007_     | 0.446__±.007_     | 0.065__±.006_     | 0.003__±.014_     | 0.156__±.008_     | 0.484__±.008_     | 0.248__±.002_     |
| Reasoning length             | 0.329__±.007_     | 0.478__±.006_     | 0.051__±.011_     | **0.167__±.025_** | 0.227__±.009_     | **0.591__±.005_** | 0.307__±.005_     |
| Hesitation words             | 0.303__±.010_     | 0.426__±.009_     | 0.020__±.011_     | 0.077__±.024_     | **0.416__±.021_** | 0.487__±.011_     | 0.288__±.006_     |
| Token entropy                | 0.119__±.006_     | 0.026__±.005_     | 0.120__±.005_     | 0.078__±.027_     | 0.197__±.007_     | 0.285__±.014_     | 0.137__±.006_     |
| **Flip probe**               | **0.466__±.005_** | **0.600__±.006_** | **0.133__±.007_** | 0.049__±.026_     | 0.213__±.014_     | 0.582__±.007_     | **0.340__±.005_** |
| Self-Certainty               | 0.102__±.006_     | 0.001__±.004_     | 0.046__±.010_     | 0.020__±.031_     | 0.147__±.010_     | 0.273__±.013_     | 0.098__±.006_     |
| P(True)                      | 0.015__±.007_     | $-$0.020__±.011_  | 0.074__±.007_     | 0.053__±.035_     | 0.058__±.007_     | 0.031__±.015_     | 0.035__±.007_     |
| **Gemma-4-E4B-It**           |                   |                   |                   |                   |                   |                   |                   |
| Logit entropy                | $-$0.089__±.008_  | $-$0.004__±.011_  | 0.077__±.010_     | 0.044__±.029_     | 0.161__±.012_     | 0.026__±.011_     | 0.036__±.008_     |
| Prompt-state probe           | 0.391__±.005_     | 0.522__±.008_     | 0.450__±.007_     | 0.131__±.026_     | 0.253__±.008_     | 0.474__±.008_     | 0.370__±.006_     |
| Reasoning length             | 0.468__±.007_     | 0.641__±.006_     | 0.571__±.005_     | **0.573__±.016_** | 0.359__±.006_     | 0.562__±.007_     | 0.529__±.002_     |
| Hesitation words             | 0.421__±.011_     | 0.477__±.009_     | 0.435__±.007_     | 0.565__±.027_     | **0.369__±.025_** | 0.450__±.015_     | 0.453__±.006_     |
| Token entropy                | 0.446__±.008_     | 0.377__±.009_     | 0.492__±.007_     | 0.547__±.018_     | 0.367__±.006_     | 0.472__±.016_     | 0.450__±.005_     |
| **Flip probe**               | **0.576__±.005_** | **0.721__±.006_** | **0.667__±.004_** | 0.510__±.022_     | 0.356__±.012_     | **0.598__±.009_** | **0.571__±.004_** |
| Self-Certainty               | 0.478__±.006_     | 0.538__±.007_     | 0.446__±.008_     | 0.526__±.019_     | 0.321__±.008_     | 0.506__±.012_     | 0.469__±.005_     |
| P(True)                      | 0.054__±.011_     | 0.079__±.010_     | 0.035__±.010_     | $-$0.009__±.038_  | 0.000__±.013_     | 0.023__±.013_     | 0.030__±.006_     |
| **Qwen3-4B-Thinking**        |                   |                   |                   |                   |                   |                   |                   |
| Logit entropy                | 0.031__±.004_     | 0.069__±.009_     | $-$0.086__±.013_  | $-$0.070__±.026_  | 0.161__±.010_     | $-$0.126__±.019_  | $-$0.004__±.005_  |
| Prompt-state probe           | 0.432__±.005_     | 0.517__±.006_     | 0.332__±.010_     | 0.122__±.023_     | 0.205__±.011_     | 0.270__±.015_     | 0.313__±.006_     |
| Reasoning length             | 0.547__±.004_     | 0.614__±.006_     | 0.582__±.005_     | **0.557__±.010_** | **0.339__±.005_** | 0.285__±.014_     | 0.487__±.003_     |
| Hesitation words             | 0.353__±.005_     | 0.317__±.010_     | 0.500__±.006_     | 0.505__±.012_     | 0.337__±.005_     | 0.263__±.013_     | 0.379__±.003_     |
| Token entropy                | 0.430__±.005_     | 0.425__±.005_     | 0.371__±.006_     | 0.415__±.020_     | 0.328__±.004_     | 0.194__±.011_     | 0.361__±.004_     |
| **Flip probe**               | **0.592__±.004_** | **0.698__±.004_** | **0.700__±.004_** | 0.457__±.015_     | 0.320__±.010_     | **0.346__±.011_** | **0.519__±.005_** |
| Self-Certainty               | 0.550__±.004_     | 0.602__±.005_     | 0.522__±.007_     | 0.525__±.011_     | **0.339__±.004_** | 0.260__±.010_     | 0.466__±.003_     |
| P(True)                      | 0.083__±.007_     | 0.055__±.011_     | 0.106__±.008_     | 0.193__±.024_     | 0.051__±.011_     | 0.014__±.014_     | 0.084__±.006_     |

Figure 8: Residual mean flip probability versus relative inference latency for Ministral-3-8B-Reasoning on MMLU; methods and axes as in Figure 4.

### D.2 Selective Self-Consistency: Full Results

Table 12 gives the share of the oracle accuracy gain recovered at each budget, and Table 13 the absolute accuracies, including the oracle.

Table 12: Percentage of the oracle accuracy gain recovered by selective self-consistency (MMLU test split; probe trained on $N=100$ labels). The oracle ranks questions by their measured gain from self-consistency. Subscripts: half-width of the 95% bootstrap interval ($2{,}000$ resamples of the test questions). The flip probe’s lead over Self-Certainty is significant at every budget for both models (paired bootstrap).

| **Budget**                   | **Flip probe**  | **Self-C.** | **P(True)** | **Random**  |
| ---------------------------- | --------------- | ----------- | ----------- | ----------- |
| **Qwen3-4B-Instruct**        |                 |             |             |             |
| 10%                          | **33.9__±6.3_** | 20.7__±6.1_ | 9.5__±4.7_  | 7.4__±3.5_  |
| 20%                          | **47.4__±6.9_** | 31.1__±6.8_ | 15.2__±6.2_ | 13.2__±4.9_ |
| 30%                          | **49.0__±7.5_** | 36.4__±7.5_ | 16.9__±7.1_ | 19.2__±5.7_ |
| 50%                          | **54.1__±7.7_** | 39.2__±8.3_ | 26.3__±8.0_ | 28.8__±6.9_ |
| **Ministral-3-8B-Reasoning** |                 |             |             |             |
| 10%                          | **17.3__±4.8_** | 9.6__±3.0_  | 6.6__±3.4_  | 4.2__±3.1_  |
| 20%                          | **26.8__±5.5_** | 16.3__±4.2_ | 10.1__±4.2_ | 10.3__±3.9_ |
| 30%                          | **38.0__±5.9_** | 21.2__±5.0_ | 16.6__±4.8_ | 15.1__±4.7_ |
| 50%                          | **49.8__±6.1_** | 35.4__±5.8_ | 27.4__±5.5_ | 29.9__±5.6_ |

Table 13: Absolute MMLU accuracy (%) under selective self-consistency at each budget. The last column gives accuracy with no self-consistency (expected accuracy of the greedy answer over the $100$ executions) and with self-consistency on every question.

| **Budget**                 | **Flip probe** | **Self-C.** | **P(True)** | **Random** | **Oracle** | **None / All** |
| -------------------------- | -------------- | ----------- | ----------- | ---------- | ---------- | -------------- |
| _Qwen3-4B-Instruct_        |                |             |             |            |            |                |
| 10%                        | 80.64          | 80.19       | 79.80       | 79.73      | 82.91      | 79.48 / 81.34  |
| 20%                        | 81.11          | 80.55       | 80.00       | 79.93      | 82.93      | 79.48 / 81.34  |
| 30%                        | 81.17          | 80.73       | 80.06       | 80.14      | 82.93      | 79.48 / 81.34  |
| 50%                        | 81.34          | 80.83       | 80.39       | 80.47      | 82.93      | 79.48 / 81.34  |
| _Ministral-3-8B-Reasoning_ |                |             |             |            |            |                |
| 10%                        | 77.74          | 77.24       | 77.05       | 76.89      | 83.08      | 76.62 / 80.51  |
| 20%                        | 78.43          | 77.72       | 77.30       | 77.31      | 83.34      | 76.62 / 80.51  |
| 30%                        | 79.18          | 78.05       | 77.74       | 77.64      | 83.34      | 76.62 / 80.51  |
| 50%                        | 79.97          | 79.00       | 78.47       | 78.63      | 83.34      | 76.62 / 80.51  |

### D.3 Benchmark-Score Variability: Estimation Details

Scores also vary across training seeds (Madaan et al., 2024); here only the execution changes.

##### The flip probability bounds the score variance.

Two executions that differ in correctness necessarily differ in their answers, so $\Pr(X_{i}^{(1)}\neq X_{i}^{(2)})=2p_{i}(1-p_{i})\leq\pi_{i}^{\mathrm{flip}}$, and therefore

$$
\mathrm{Std}(S)\;\leq\;\frac{1}{M}\sqrt{\textstyle\sum_{i}\pi_{i}^{\mathrm{flip}}/2}\;=\;\sqrt{\frac{\bar{\pi}}{2M}}. \tag{8}
$$

The bound is attained when every answer change also changes correctness, as on a two-choice task; transitions between wrong answers contribute to the gap between the bound and the score’s standard deviation. Our measurements are consistent with this bound (below). A flip probability for every sample therefore determines an upper bound on the score’s run-to-run spread, and a predicted flip probability yields an estimate of it from a single run.

##### Single-run estimate.

We evaluate a calibrated variance estimate from $\widehat{r}_{i}$ and an uncalibrated plug-in bound obtained by substituting $\widehat{r}_{i}$ for $\pi_{i}^{\mathrm{flip}}$ in Equation 8. Calibration and evaluation details follow.

##### Results.

Figure 9 compares predicted and empirical run-to-run standard deviations across random benchmark subsets. On MMLU with Qwen3-4B-Instruct at $n=100$, the calibrated flip probe reaches a Spearman correlation of $0.49$ with the empirical standard deviation, against $0.35$ for Self-Certainty and $0.19$ for P(True); the uncalibrated plug-in bound reaches $0.49$. Using the measured per-question correctness rates themselves gives $0.89$, providing an empirical reference for the single-run estimates. Directly measuring run-to-run standard deviation requires repeated full-benchmark evaluations.

Figure 9: The flip probe predicts which benchmark subsets vary most across runs. Each point is the Spearman correlation between the predicted and the measured ($100$-execution) run-to-run standard deviation of random subsets of size $n$, averaged over datasets. The probe outperforms Self-Certainty and P(True) at every subset size for both models, and its plug-in bound gives almost the same correlation.

##### Score variance.

With $X_{i}$ and $p_{i}$ defined in §2.1, the reported score $S=\frac{1}{M}\sum_{i}X_{i}$ has

$$
\begin{aligned}
\mathrm{Std}(S) =\frac{1}{M}\sqrt{\textstyle\sum_{i}\mathrm{Var}(X_{i})}, \\
\mathrm{Var}(X_{i}) =p_{i}(1-p_{i}),
\end{aligned} \tag{9}
$$

in which a sample with zero latent flip probability contributes zero.

##### Validation of the score-variance bound.

The bound of Equation 8 provides an independent check. It holds within sampling error in every reported cell. Across the $24$ reported cells, the measured run-to-run standard deviation over $100$ executions is between $0.74$ and $1.09$ times the bound computed from $\widehat{\pi}_{i}^{\mathrm{flip}}$, and the four WinoGrande cells, where equality is expected, lie between $0.92$ and $1.09$, consistent with the roughly $7\%$ sampling error of a standard deviation estimated from $100$ runs (Appendix Table 4).

##### Estimation.

We map $\widehat{r}_{i}$ to $\widehat{\mathrm{Var}}(X_{i})$ with isotonic regression fitted on one half of the test split and evaluated on the other half, and vice versa, applying the same procedure to Self-Certainty and P(True). We also evaluate the plug-in bound of Equation 8 with $\widehat{r}_{i}$ in place of $\pi_{i}^{\mathrm{flip}}$, which needs no calibration.

##### Evaluation.

For each subset size $n$, we draw $3{,}000$ random benchmark subsets and compare their predicted and empirical run-to-run standard deviations, the latter measured over $100$ executions (Figure 9).
