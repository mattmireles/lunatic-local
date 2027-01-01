# Improving the Validity and Practical Usefulness of AI/ML Evaluations Using an Estimands Framework

> **Paper metadata**
>
> - **Authors:** Olivier Binette, Jerome P. Reiter
> - **Published:** 2024-06-14
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2406.10366v1`
> - **Source URL:** https://arxiv.org/abs/2406.10366v1
> - **Edition:** arxiv:2406.10366v1
> - **Ingest source:** `README/Papers/pdfs/2024-binette-improving-validity-practical-usefulness-ai-ml.pdf`
> - **PDF SHA-256:** `aa44db931ad0d9f35ceef036d109ece543823d7021c1dd7375d4f970aa3154ca`
> - **HTML SHA-256:** `4cd48efae1fd6f750b158788afb447bbffa62276773df31b5db935c9faa49c03`
> - **Evidence Digest:** `f2879702403cae1a35f4f3086ab074749916adb6dd86e0ad74ecf6eee21a2ade`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Commonly, AI or machine learning (ML) models are evaluated on benchmark datasets. This practice supports innovative methodological research, but benchmark performance can be poorly correlated with performance in real-world applications—a construct validity issue. To improve the validity and practical usefulness of evaluations, we propose using an estimands framework adapted from international clinical trials guidelines. This framework provides a systematic structure for inference and reporting in evaluations, emphasizing the importance of a well-defined estimation target. We illustrate our proposal on examples of commonly used evaluation methodologies—involving cross-validation, clustering evaluation, and LLM benchmarking—that can lead to incorrect rankings of competing models (rank reversals) with high probability, even when performance differences are large. We demonstrate how the estimands framework can help uncover underlying issues, their causes, and potential solutions. Ultimately, we believe this framework can improve the validity of evaluations through better-aligned inference, and help decision-makers and model users interpret reported results more effectively.

## 1 Introduction

Evaluating AI or machine learning (ML) models is critical at all stages of ML projects, influencing both development and deployment phases (Cohen and Howe, 1989; Reich and Barai, 1999; Schelter et al., 2015). It facilitates comparisons among algorithms, guides feature selection and training, and allows for iterative refinements while ensuring robust performance in production settings.

Commonly, models are evaluated by measuring performance on benchmark or test datasets (Liao et al., 2021). The practice has many limitations despite being a key contributor to methodological progress in the field (Dehghani et al., 2021). In many disciplines, benchmark performance metrics often do not generalize well to real-world capability (Liao et al., 2021; Wang et al., 2022). Ferrari Dacrema et al. (2019) and Hutson (2020) documented “phantom progress,” where inappropriate use of benchmark datasets and baseline methods leads to misleading performance estimates and an illusion of progress. Oakden-Rayner et al. (2020) showed how “hidden stratification,” where meaningful subgroups are not identified in benchmark datasets, can lead to hidden failure modes that performance metrics fail to represent. More broadly, Hutchinson et al. (2022) observed that the “idealized breadth of evaluation concerns” is not reflected in common benchmark-based evaluation practices. These types of issues are sometimes referred to as construct validity issues, i.e., a misalignment between theoretical goals and practical measurement or inferential methods (Sjøberg and Bergersen, 2022; Biderman et al., 2024).

To help address these issues, we propose adapting the _estimands framework_ from international clinical trials guidelines (ICH, 2019; Phillips and Clark, 2021) to ML evaluation. The goal of the framework is to better align evaluation objectives with the design of evaluations (e.g., how to acquire data and what measurements to make) and the data analysis (e.g., how to summarize results and how to make inferences). It achieves this by emphasizing the importance of having well-defined targets of estimation, the estimands, to enable aligned and efficient evaluations. Without well-defined estimands, evaluation stops at taking measurements and cannot make meaningful generalizations or inferences, or cannot clearly report results that a broad community of users.

> _“Incorrect choice of estimand and unclear definitions for estimands lead to problems in relation to trial design, conduct and analysis and introduce potential for inconsistencies in inference and decision making.” (ICH Steering Committee, 2014)_

The estimands framework formalizes essential best practices for experimental design, providing key steps to accurately describe the estimation target (the estimand) and emphasizing the subtler considerations that contribute to a meaningful definition. It is quite simple and straightforward, but nonetheless an important reminder and standardized structure for key components that must be considered in applications. Figure 1 provides an overview of the framework adapted to ML evaluation, illustrating the components of an estimand and its relationship with an evaluation objective and data analysis. More details are given in Section 4.

Figure 1: Estimands framework adapted from ICH (2019) for ML model evaluation, as described in Section 4. An evaluation objective is translated to an estimand. An estimand is characterized by (A) a metric or choice of measurement, (B) a specific scope (a population) to contextualize the metric, (C) a data acquisition strategy (including how missing data, data annotation inconsistencies, and other data issues are handled), and (D) an aggregation/summarization of the metric values over the given scope/population. Next, a main estimator is chosen to provide a sufficiently accurate estimate at minimal cost. Uncertainty regarding the estimation procedure can be separately or jointly estimated, accounting for sensitivity to the choice of the main estimator and its underlying assumptions.

To support our proposal, we consider three examples that demonstrate failures of commonly used evaluation methodologies, and how the estimands framework reveals causes and solutions. The examples are related to a fundamental evaluation problem: the accurate ranking of ML models according to a chosen dimension of performance. We define a performance rank reversal as occurring when a model is wrongly deemed superior to another, despite the opposite being true (see Section 3.1).

Our examples show that rank reversals can occur using common evaluation methodologies in simple applications, despite substantial performance differences between models. They are based on practices commonly found in the literature, but are simplified to demonstrate that problems can arise even in the straightforward scenarios. The three examples are:

**Cross-Validation Example (Section 3.2):**

Unbiased cross-validation estimators (Stone, 1974; Bates et al., 2023) are widely used for model selection. We show in a simple regression example how cross-validation can lead to the selection of the worse model with high probability.

**Clustering Evaluation Example (Section 3.3):**

Evaluating clustering models for entity resolution applications (Christophides et al., 2021), such as identity clustering based on face images (Shi et al., 2018), often relies on computing an F-score on a small benchmark dataset (Shi et al., 2018; Yin et al., 2020). We show how the resulting F-score can be biased and unreliable for ranking models.

**LLM Benchmarking Example (Section 3.4):**

We show how the composition of LLM benchmark datasets (Srivastava et al., 2022) along unmeasured dimensions can affect the relative performance of LLMs, making it difficult for rankings to generalize.

We apply the framework to each example, in order to show its practical use in reviewing and developing evaluations. We also discuss some of the subtler issues involved in the definition of an estimand. Specifically, the application to the cross-validation example shows the importance of considering context and population for valid inferences. We use the clustering evaluation example to emphasize the impact of data acquisition issues on the definition of an estimand, and we use the LLM benchmarking example to discuss the potential of multi-criteria decision-making methods.

In summary, by using the estimands framework as scaffolding, we can ensure that ML evaluations are well aligned with key goals, that they produce valid inferences, and that their results are meaningful for applications and model users.

The rest of the paper is organized as follows. In Section 2, we provide background on ML evaluation and the approach of our paper by describing the importance of measurement, inference, and reporting in evaluations. Section 3 describes our three examples. We introduce our examples before the estimands framework to show how certain evaluation problems can be unexpected or surprising when they are not properly contextualized through the framework. Section 4 introduces the estimands framework and applies it to each example. Section 5 summarizes our findings and discusses broader potential for the estimands framework to improve ML evaluations.

## 2 Background

In Section 2.1, we define “models” and “evaluation,” and discuss common ML evaluation practices and their goals. In Section 2.2, we discuss our approach to ML evaluation.

### 2.1 Definitions and Related Work

We use **model** as an umbrella term for trained and untrained models, ML algorithms, and ML/AI systems. The scope is broad since we focus on statistical evaluation rather than any particular ML subfield. The statistical evaluation principles we discuss are widely used in applied statistics and other domains, such as clinical trials biostatistics. Therefore, we believe they are also useful for a wide range of ML applications.

We define **evaluation** as a study with the goal of making _value judgments_ to guide _action, decision, or change_. See Wanzer (2021) for relevant discussion. We emphasize the scientific components of evaluation, and its goal of providing judgments that have practical consequences. The importance of judgemental evaluation is emphasized in Mathison (2005), and the importance of action-oriented outcomes is emphasized in Tong et al. (1987). For example, clinical trials aim to determine the efficacy, safety, and other characteristics of medical treatments, with a direct impact on clinical practice. Evaluation may be focused on developing cost-effective methods. For instance, adaptive designs are developed to reduce costs, improve accuracy, and improve patient outcomes in clinical trials.

There are three core components to evaluation: **measurement**, **testing/inference**, and **reporting**. Measurement captures a given characteristic of an object or state of the world. For example, in LLM evaluation, measurements are the scoring of responses on evaluation items. A large literature investigates techniques to efficiently and reliably score responses using human judges or automated methods (Liu et al., 2023; Zhang et al., 2023; Zheng et al., 2024). Testing/inference involves checking assumptions and expectations, often probabilistically, to determine if we are likely right or wrong. In ML evaluation, inference might translate measurements from a training dataset to an expected generalization error. Statistical testing can assess the significance of performance differences between models (Dehghani et al., 2021). Reporting involves summarizing and communicating evaluation results, addressing the needs of its consumers. It bridges scientific insights and real-world change, requiring sufficient effort in summarization, communication, and analysis to support actions or change.

Too often, ML evaluations stop at measurement, only computing scores on a benchmark dataset (Post, 2018; Dehghani et al., 2021; Colombo et al., 2022; Srivastava et al., 2022). In these cases, there is often no uncertainty regarding the target of estimation and no direct consideration of how performance might generalize beyond the benchmark.

Even when inferences are made, say by estimating generalization performance through cross-validation, the process may not align with evaluation objectives. For instance, it is known that cross-validation estimators are often only weakly correlated, or even negatively correlated, with the generalization performance of a given model (Hastie et al., 2009; Bates et al., 2023). Whether or not a cross-validation estimate is representative of the generalization performance of a given trained model must be checked. This example is discussed in more detail in Section 4.2.1.

On the reporting front, standardized approaches like data cards and model cards are widely used (Mitchell et al., 2019; Pushkarna et al., 2022). But interpreting benchmarking results and performance evaluations can be difficult. Complex or unmeasured characteristics of a benchmark dataset impede understanding of what it represents and how results translate into practice (Dehghani et al., 2021). Another problem is the lack of reporting of disaggregated metrics or item-level performance (Burnell et al., 2023). Furthermore, relatively little attention has been given to aggregating or reporting scores from multiple tasks (Colombo et al., 2022). Even with a clear evaluation objective, determining the adequacy of the evaluation methodology can be challenging. As shown in our examples (Section 3), many evaluation methodologies lead to rank reversals with high probability.

### 2.2 ML Evaluation as a Discipline

We treat ML evaluation as a dedicated discipline, focusing on applied performance estimation rather than model development. While evaluation is often tightly coupled with model development, it should also be considered as a separate topic to (1) ensure the robustness and efficiency of evaluations, (2) avoid conflicts of interest or misaligned incentives in high-risk applications, as emphasized in Board of Governors of the Federal Reserve System (2011), and (3) ensure that evaluation results are useful to decision-makers or model users. This separation is particularly important given the increased usage of general-purpose and pre-trained ML models across a wide range of software systems. In this context, evaluation is a separate activity closely tied to an application area rather than the development or refinement of a model. The large number of ML models used in many organizations motivates the development of efficient methodologies and systematic evaluation processes applicable across multiple domains.

## 3 Three Examples Leading to Rank Reversals

In this section, we define rank reversals and describe three examples where commonly used evaluation methods have high probability of rank reversal.

The examples provide motivation for the estimands framework, which is introduced next in Section 4. We delay explaining the cause for evaluation problems until Section 4, where we revisit each example to show how the framework provides the necessary scaffolding to follow best practices and resolve issues. Our examples are intentionally simplified to highlight common evaluation problems, not best practices.

### 3.1 Defining Performance Rank Reversals

Consider two models, $A$ and $B$, that we want to rank by a performance metric $\varphi$ such as generalization accuracy. These models may be pre-trained and fixed, or viewed as random to account for variability in the training process or training data. We denote by $\varphi(A)$ and $\varphi(B)$ the scores of the two models under $\varphi$. A statistical evaluation methodology provides two corresponding estimators $\hat{\varphi}(A)$ and $\hat{\varphi}(B)$. Although estimating $\varphi$ directly can be challenging in some situations, the ranking of alternatives generated by $\hat{\varphi}$ should reflect the ranking produced by $\varphi$, with sufficient probability. If not, the estimators are said to cause a rank reversal.

We formalize the general notion of rank reversals in Definition 1 below.

###### Definition 1 (Rank Reversals).

_Let $\varphi$ be a performance metric of interest, and let $A$, $B$ be two given models. The probability of rank reversal for the estimators $\hat{\varphi}(A)$ and $\hat{\varphi}(B)$ is defined as_

$$
\mathbb{P}\Big(\text{rank}\left\{\hat{\varphi}(A),\hat{\varphi}(B)\right\}\neq\text{rank}\left\{\varphi(A),\varphi(B)\right\}\Big), \tag{1}
$$

_where the probability taken with respect to the joint distribution of the estimators and the models $A$ and $B$._

Note that the underlying probability space varies by context. In our cross-validation example of Section 3.2, we analyze properties of estimators from the perspective of hypothetical resampling of a training dataset and the following model training. In our clustering evaluation example of Section 3.3, we consider two fixed, pre-trained models, and randomness is introduced by labeling a sample of the data. In our LLM example of Section 3.4, everything is fixed and the probability of a rank reversal is either $0$ or $1$.

Rank reversals have significant consequences and costs in applications, beyond the direct impact of performance loss. For example, in the early stages of model development, rank reversals can lead to discarding useful features or modalities, thereby hindering future performance (Wang et al., 2022). These effects can compound throughout model development, leading to high costs.

### 3.2 Rank Reversals With Cross-Validation

#### 3.2.1 Background on Cross-Validation

Consider a supervised learning problem with independent and identically distributed data points $(X_{i},Y_{i})\in\mathcal{X}\times\mathcal{Y}$ for $i\in\mathbb{N}$. A training algorithm $\mathcal{A}$ maps a set of examples $\mathcal{D}$ to a model represented by a function $\hat{f}_{\mathcal{D}}:\mathcal{X}\rightarrow\mathcal{Y}$. Given a loss function $\ell(\hat{y},y)\geq 0$ and $n$ examples $\mathcal{D}_{n}=\{(X_{1},Y_{i})\}_{i=1}^{n}$, the training algorithm aims to learn a function $\hat{f}_{\mathcal{D}_{n}}$ that minimizes the expected generalization error

$$
\text{Err}_{\text{gen}}(\hat{f}_{\mathcal{D}_{n}})=\mathbb{E}\left[\ell\left(\hat{f}_{\mathcal{D}_{n}}(X_{n+1}),Y_{n+1}\right)\mid\mathcal{D}_{n}\right]. \tag{2}
$$

This generalization error cannot be computed exactly without knowledge of the distribution of $(Y_{i},X_{i})$. However, it is commonly estimated using cross-validation. For example, with leave-one-out cross-validation, we consider a point $(X,Y)\in\mathcal{D}_{n}$ sampled at random, a function $\hat{f}_{\mathcal{D}^{_}}$ learned from $\mathcal{D}^{_}=\mathcal{D}_{n}\backslash\{(X,Y)\}$, and we compute

$$
\text{CV}_{\text{loo}}(\hat{f}_{\mathcal{D}_{n}})=\mathbb{E}\left[\ell\left(\hat{f}_{\mathcal{D}^{*}}(X),Y\right)\mid\mathcal{D}_{n}\right]=\frac{1}{n}\sum_{i=1}^{n}\ell\left(\hat{f}_{\mathcal{D}_{n}\backslash\{(X_{i},Y_{i})\}}(X_{i}),Y_{i})\right). \tag{3}
$$

The cross-validation estimator is considered “unbiased” in the sense that

$$
\mathbb{E}\left[\text{Err}_{\text{gen}}(\hat{f}_{\mathcal{D}_{n}})-\text{CV}_{\text{loo}}(\hat{f}_{\mathcal{D}_{n}})\right]=0. \tag{4}
$$

###### _Remark 1_ _._

It is well known that the cross-validation estimator $\text{CV}_{\text{loo}}(\hat{f}_{\mathcal{D}_{n}})$ is better at estimating the unconditional generalization error $\mathbb{E}\left[\text{Err}_{\text{gen}}(\hat{f}_{\mathcal{D}_{n}})\right]$ than the conditional generalization error $\text{Err}_{\text{gen}}(\hat{f}_{\mathcal{D}_{n}})$ (Hastie et al., 2009; Bates et al., 2023). However, in practice, the conditional generalization error is the target metric of interest since we care about the performance of a realized model. The key observations of Section 3.2.2 below do not change based on the choice of conditional or unconditional generalization error as a target metric. Rank reversals occur with high probability for both choices of target metrics.

#### 3.2.2 Example: The California Housing Dataset

Unfortunately, cross-validation estimators can lead to a high probability of rank reversal, even in simple examples with large performance differences between two models.

We illustrate this problem in a simple, standard example. Consider the California Housing Dataset, which contains information on house attributes in $N=20,640$ California _block groups_ from the 1990 U.S. Census. For a given Census block group $i$, the response variable $Y_{i}$ is the Census block group’s median house value. The feature vector $X_{i}$ has $8$ numerical dimensions. The goal is to learn a predictive function for the median house value that minimizes the generalization performance, using a mean squared error loss function. We consider a training dataset $\mathcal{D}_{n}$ of $n=2,000$ examples, randomly selected with replacement from the set of California Census block groups, and two training algorithms: (A) a simple linear regression, and (B) a decision tree model with a maximum depth of $5$, using default scikit-learn parameters for their implementation. These training algorithms were chosen for simplicity, rather than for accuracy or effectiveness. The true difference in performance between the two models is rather substantial. The root mean squared error of the linear model is around $\$200,000$, versus $\$74,000$ for the decision tree (the median house price ranges from $\$30,000$ to $\$500,000$).

|                                            | **Linear Model** | **Decision Tree** |
| ------------------------------------------ | ---------------- | ----------------- |
| **Avg. of generalization MSE $(\varphi)$** | 4.02             | 0.553             |
| **Avg. of CV estimates**                   | 4.00             | 0.553             |
| **Probability of rank reversal**           | 75.3%            |                   |

Table 1: Summary of our cross-validation experiment. Decision trees are generally better at predicting median house price than linear models as seen by their lower average mean squared error (MSE). Furthermore, the average of the cross-validation (CV) estimates are close to the average MSE, showing that that CV estimates are nearly unbiased. However, in the majority of the replications (around $75\%$ of them), the worst-performing model is selected.

Next, we compute the rank reversal probability for the leave-one-out cross-validation estimator $\text{CV}_{\text{loo}}$ with respect to models resulting from sampling a training dataset $\mathcal{D}_{n}$ and the following target performance metric:

- $\varphi$:

the expected generalization error $\text{Err}_{\text{gen}}$ defined in (2), computed over all $N=20,640$ California Census block groups.

We estimate the probability of rank reversal using $50,000$ replications of sampling a training dataset of size $n=2,000$, fitting each model, and comparing their leave-one-out cross-validation performance estimate to their true generalization performance.

The results of the experiment are summarized in Table 1, showing that the cross-validation estimator leads to a rank reversal with a probability of $75.3\%$. (Footnote 1: When choosing the unconditional generalization error $\mathbb{E}\left[\text{Err}_{\text{gen}}(\hat{f}_{\mathcal{D}_{n}})\right]$ as the target metric rather than the conditional generalization error, the probability of rank reversal is slightly lower at $66\%$.) Given this high probability of rank reversal, the cross-validation is not appropriate for choosing between linear and decision tree models in this application.

### 3.3 Rank Reversals in Clustering Evaluation

#### 3.3.1 Background on Clustering Evaluation

Consider a clustering problem, where each element $r$ of a set $\mathcal{R}$ belongs to a cluster $c(r)\subset\mathcal{R}$, and where the resulting set of clusters $\mathcal{C}$ partitions $\mathcal{R}$ (each element $r$ belongs to a single cluster $c(r)\in\mathcal{C}$). The goal is to predict $\hat{c}(r)\subset\mathcal{R}$ for the cluster to which each element $r$ belongs, under the same constraint that the resulting set of predicted clusters $\hat{\mathcal{C}}$ partitions $\mathcal{R}$.

This can be equivalently formulated as a classification problem, where the goal is to predict whether two elements $r,r^{\prime}\in\mathcal{R}$ belong to the same cluster under a transitivity constraint. Thus, classification evaluation metrics such as precision $P$, recall $R$, and the F-score $F$ are commonly used to evaluate clustering models. Denoting by $\mathcal{P}$ the set of pairs of elements predicted to belong to the same cluster and by $\mathcal{T}$ the set of pairs that truly belong to the same cluster, these metrics are defined as

$$
P=\frac{\lvert\mathcal{T}\cap\mathcal{P}\rvert}{\lvert\mathcal{P}\rvert},\quad R=\frac{\lvert\mathcal{T}\cap\mathcal{P}\rvert}{\lvert\mathcal{T}\rvert},\quad F=\left(\frac{P^{-1}+R^{-1}}{2}\right)^{-1}. \tag{5}
$$

Since the true clustering is unknown, these metrics can only be computed for labeled benchmark datasets or labeled subsets of the data. A common practice in the literature is to compare clustering models based on the F-score computed on a benchmark dataset (Xie et al., 2013; Yin et al., 2020; Wang et al., 2022). In the context of our framework defined in Section 3.1, our target metric is $\varphi=F$, with the estimator $\hat{\varphi}$ being F-score computed on a benchmark dataset or a labeled data subset, and the clustering models considered to be pre-trained.

#### 3.3.2 Example: Identity Clustering Based on Face Images

Unfortunately, the F-score tends to degrade with dataset size in a nonlinear manner, depending on specific characteristics of the clustering models. Thus, a clustering model $A$ may outperform model $B$ on small subsets of the data, but model $B$ may outperform model $A$ on the full dataset because it is less affected by performance degradation as dataset size increases (Binette et al., 2023). If performance on a labeled data subset is used to select a model for clustering the full data, this causes a rank reversal: model $A$ is chosen, even though model $B$ performs better on the full dataset.

To illustrate this problem, we consider an identity clustering task related to facial recognition. Specifically, we use the Olivetti Faces dataset (Footnote 2: The Olivetti Faces dataset was created at AT&T Lab Cambridge and obtained online from scikit-learn 1.3.) which contains 400 face pictures of 40 individuals, with 10 images per person. The goal is to cluster the images by individual identity. To solve this task, we use k-means clustering on pre-trained FaceNet embeddings (Schroff et al., 2015; Esler, 2023). Model $A$ uses $k=30$ clusters and model $B$ uses $k=60$ clusters. The true F-score, which would be unknown in practice, can only be computed using the cluster membership of all 400 face pictures. It is estimated by computing the $F$-score on a benchmark dataset of $10$ randomly selected individuals for whom the true clusters have been resolved. Table 2 shows the $F$-scores of the two models on the full dataset, the average $F$-score estimates, and the probability of rank reversal in $20,000$ simulations of sampling 10 individuals to estimate the F-score. There is a $66\%$ probability of rank reversal: the F-score estimator selects model $B$ $66\%$ of the time, even though model $A$ performs better on the full dataset.

|                                  | **Model $A$** | **Model $B$** |
| -------------------------------- | ------------- | ------------- |
| **True F-score**                 | **0.87**      | 0.73          |
| **Avg. of F-score estimates**    | 0.87          | **0.90**      |
| **Probability of rank reversal** | 66%           |               |

Table 2: Summary of the clustering evaluation experiment. Model $A$ is better than model $B$ in terms of F-score computed on the entire dataset (0.87 versus 0.73). However, the F-score estimator (computing the F-score on a random subset of 10 labeled clusters) is highly biased, leading to the worst model being selected around $66\%$ of the time.

### 3.4 Rank Reversals in LLM Benchmarking

#### 3.4.1 Background on Benchmarking Large Language Models

Methodological research on large language models (LLMs), like in other ML fields, relies on common benchmark datasets to evaluate models and track progress (Liao et al., 2021; Dehghani et al., 2021; Lin et al., 2021; Srivastava et al., 2022; Colombo et al., 2022; Zhou et al., 2023; Chang et al., 2023; Guo et al., 2023). Benchmark datasets are organized by task, topic, and other characteristics, with corresponding evaluation items. For example, the Format-Following benchmark dataset (Xia et al., 2024) tasks an LLM to follow formatting guidelines specified in a prompt. This benchmark dataset contains $494$ evaluation items across $10$ application domains, $50$ subdomains, and $248$ format types. Each evaluation item instructs the LLM to format data in a specified way. Success in format-following can be assessed by human annotators and/or a judging model.

The objective is to determine how well a given LLM should perform on tasks similar to the ones in the benchmark dataset. That is, the target metric $\varphi$ is the generalization performance for a given task description, and the estimator $\hat{\varphi}$ is observed performance on the task’s benchmark.

There are two main challenges in evaluating LLMs. First, the open-endedness of expected answers. There is not always a single correct answer to a given evaluation item. In such cases, correctness is determined by a separate judge. Second, LLMs are evaluated for broad humanlike capabilities rather than for precisely defined quantitative objective.

In practice, these challenges are addressed by comparing LLMs to humans, effectively anthropomorphizing LLM capabilities (Chollet, 2019; Chang et al., 2023). LLMs are evaluated similarly to humans and are compared to humans to contextualize their performance (Srivastava et al., 2022; Chang et al., 2023). Consequently, many implicit assumptions related to educational and psychological measurement are applied to LLMs to facilitate the interpretation of results. For example, statistical models used to quantify human performance typically assume a latent trait, such as ’mathematical reasoning ability,’ estimated based on item responses. The scale of that latent variable may be ignored, as long as a well-defined population of reference can be used for z-scores. Through these latent traits, we can generalize to expected performance on similar tasks. For example, a human or LLM that performs better than others on a mathematical exam might be expected to perform better than others on similar mathematical tasks.

In this line of thinking, Hernández-Orallo (2017); Chollet (2019); Martínez-Plumed et al. (2019); Wang et al. (2023) proposed the use of psychometric methods for evaluating ML systems. For instance, item response theory (Cai et al., 2016; Lalor et al., 2024) is one way to formalize the estimation of latent traits from evaluation items. Note that there are limitations to traditional psychometric-based approaches, such as the reliance on a reference population, for which promising alternatives have been proposed (Hernández-Orallo et al., 2022; Burnell et al., 2022; Burden et al., 2023; Burden et al., 2024). In common practice, the use of LLM benchmarks is typically quite simple, only measuring the average performance on evaluation items. These performance averages are sometimes disaggregated by topic or by other characteristics.

#### 3.4.2 Example: The Format-Following Benchmark Dataset

Unfortunately, current LLMs do not always behave like humans (see e.g., Efrat et al. (2022); Wang et al. (2023)), leading to unexpected performance rank reversals in some applications. LLM rankings for a given task’s benchmark dataset may not be maintained when considering other similar tasks, due to unmeasured confounders that would not be expected to impact human rankings to the same extent.

For instance, LLM rankings on the Format-Following benchmark are not always stable across different difficulty levels (see table 3). An LLM may outperform another on difficult questions but perform worse on easy questions, or vice versa. Similar rank reversals can be observed in Mehrbakhsh et al. (2023) in the context of image recognition. As another example, Srivastava et al. (2022); Mizrahi et al. (2023) observed a class of LLMs being given different relative rankings based on a choice between semantically equivalent prompting templates. For a fluent English speaker, the prompt templates appear to be roughly equally straightforward, providing no reason to believe that performance ranks should differ based on template choice. In short, unknown characteristics of LLMs or benchmark datasets can affect their relative performance in unpredictable ways.

In our example, the scope of the “format-following” task is not well-defined. Even if it were, the unexpected sensitivity of rankings to certain characteristics of the benchmark dataset means that rank reversals are likely when these characteristics are not accounted for. Ideally, we would have a clear scope for the task and account for uncertainties associated with the selection of evaluation items, variability in evaluator scores, variability in model responses, and so forth.

|                              | **Success Rate** |                |
| ---------------------------- | ---------------- | -------------- |
|                              | Easy questions   | Hard questions |
| **Llama 2 7b**               | **88%**          | 36%            |
| **Mistral 7b instruct v0.1** | 80%              | **45%**        |

Table 3: Example of a rank reversal between two models on the Format-Following benchmark dataset. We estimated question difficulty based on the average performance of a class of LLMs, leading to the following equally sized categories of questions: easy, hard, and expert. We ignore the expert category as the performance of open-source models is very low for these questions.

## 4 Our Proposal: Better-Defined Targets of Estimation Through the Estimands Framework

We now describe the estimands framework adapted from ICH (2019) to improve the quality of inference and reporting in ML evaluations. The framework provides a structure for ML evaluations that emphasizes and clearly defines the target of estimation, i.e., the estimand. As we will see, precisely defining an estimand is a multi-step process that is more subtle than might appear at first glance. For instance, the counterfactual or potential outcome frameworks in causal inference are centered around defining the causal estimand (Höfler, 2005). ICH (2019) discusses many considerations that affect the treatment effect estimand in clinical trials, from the definition of the target population, to the handling of intercurrent events (Footnote 3: Intercurrent events are “events during the study that may complicate the definition and estimation of the treatment effect estimand, such as premature discontinuation of randomized treatment, taking rescue medication, or death” (Darken et al., 2020)). We discuss analogous issues in ML evaluation.

### 4.1 The Estimands Framework

We describe our proposed estimands framework as a series of steps to take in evaluations. Example applications are given next in Section 4.2.

#### 4.1.1 Define the Evaluation Objective and Subject

The first step is to identify an evaluation objective and the subject of evaluation. The evaluation objective is the purpose of the evaluation, and the subject of evaluation can be one or more training algorithms, trained models, or machine learning systems.

#### 4.1.2 Define the Estimand

The second step is to translate the evaluation objective into a precisely defined estimand. Defining an estimand requires a description of the following characteristics (see Figure 1):

1. (A)

The **scope or population** of interest that the evaluation aims to cover, i.e. the context of application of an ML model. Clearly defining a scope or population of interest can be challenging. We discuss this further in Section 4.2.3 in application to LLM evaluation. 2. (B)

A **data acquisition/handling** strategy, describing how evaluation data is obtained and how data issues are handled. For example, if data annotators are employed, how are inconsistencies in labeling or missing labels handled? How reliable are the labels and are labeling errors addressed? How are dependencies between data points (e.g., temporal dependencies) accounted for? How representative is the evaluation data for the give population? Choices in the acquisition or handling of evaluation data impact what is being estimated and, consequently, how evaluation results should be interpreted and applied for decision-making. We discuss an example of the impact of these considerations in Section 4.2.2 in application to clustering evaluation. 3. (C)

A choice of **metric** (or metrics) to measure elements of the scope/population, such as squared error for regression problems. 4. (D)

A choice of **aggregation** method to summarize the behavior of the metric (A) over its scope (B), such as an arithmetic or geometric mean. When considering multiple metrics or measurements, the choice of aggregation procedure also concerns how they should be combined into an overall summary.

#### 4.1.3 Choose Estimation Methodology

The third step is to choose an estimation methodology (in short, a main estimator) for the task at hand. As we show next in Section 4.2, the appropriateness of a given estimation methodology depends on characteristics of the estimand and of evaluation data. Given evaluation data, the main estimator produces a **main estimate**, e.g., a numerical value that summarizes a model’s performance.

#### 4.1.4 Choose Uncertainty Estimation Methodology

The fourth step is to choose a method to estimate uncertainty (in short, an uncertainty estimator to provide a confidence interval) regarding the estimand. The goal is to account for uncertainty in the numerical value of the estimate that can be due to small sample sizes, variability in the evaluation data, labeling uncertainty, or uncertainty regarding assumptions that underlie the choice of evaluation methodology. In some cases, the main estimate and its uncertainty can be jointly estimated. In other cases, uncertainty may need to be characterized based on sensitivity analyses or other techniques. For example, one can account for sensitivity to estimation methods by reporting the range of estimates from different methodologies.

#### 4.1.5 Reporting Standard

Given an evaluation that follows these steps, an external observer should be able to investigate whether or not the choice of estimand aligns with the evaluation objective, and whether the estimation methodology is adequate. They should also understand the scope of applicability of the evaluation’s results and the extent to which results can transfer to other applications. For this, the components of the estimands framework should be put forward rather than relegated to footnotes and caveats.

### 4.2 Application of the Estimands Framework to Rank Reversal Examples

In this section, we walk through each of our rank reversal examples and apply our estimands framework from Section 4 to describe the target of estimation. Then, we show how the estimands framework helps explain the cause of the observed rank reversals and suggest better or alternative evaluation approaches. We discuss incorporating data acquisition and handling issues in the definition of an estimand in Section 4.2.2. In Section 4.2.3, we discuss the use of multi-criteria decision-making methods (MCDM) to aggregate multiple scores into one and to help report on nuanced evaluation results.

Importantly, note that the contributions of this section are not the solutions and best practices that we mention. Rather, our goal is to show how the estimands framework can be used to systematically guide the practice and review of ML evaluations.

#### 4.2.1 California Housing Dataset

Here are the components of the estimands framework given in the California Housing Dataset example of Section 3.2.2.

The evaluation objective is to estimate the expected generalization error of two models, with the ultimate goal of selecting the better model. We consider as subjects of evaluation a linear model and a decision tree model trained on a given dataset $\mathcal{D}_{n}$, $n=2,000$.

The estimand is defined as follows. Our target population is all California Census block groups. The evaluation data is the training dataset, and other data acquisition/handling issues are ignored. The metric is the squared error, and we aggregate over the population using the mean.

As an estimator, we consider a leave-one-out cross-validation with no uncertainty quantification.

##### Cause of the Rank Reversals

We can identify the cause for the high probability of rank reversal by walking through the characteristics of the estimand and the models.

Regarding the target population, we have access to features for all California Census block groups. This can be used to verify that the evaluation data is representative of all block groups, or assess problems that can arise in predictions related to unrepresented subgroups. Figure 2 compares the distribution of features in an evaluation dataset to the full California dataset. We can see that many features have heavy-tailed distributions, and that block groups with outlying average occupation are not represented in the evaluation data. This is a problem given that the squared error metric and mean aggregation are both sensitive to extreme values.

Figure 2: Comparing the distribution of features between the full California Housing Dataset and a training dataset of $2,000$ random examples. Notice the four heavy-tailed features: the average number of rooms, the average number of bedrooms, the block group population, and the average occupation. Census block groups with outlying average occupation numbers are not represented in the training dataset.

Thinking about the models under consideration, we cannot expect a linear model to generalize well to outlying out-of-sample block groups, unless the linearity assumption was thoroughly justified and checked. In fact, in our example, we have median house price predictions in the _negative_ millions for some block groups that are not in the training data. These extremely inaccurate predictions are not reflected in cross-validation estimates of the linear model, leading to a high probability of rank reversal.

In short, we see that the cross-validation estimator is not suitable for the given estimand, given unrepresented outlying districts from the target population, the squared error metric, and the mean aggregation.

##### Potential Solutions to the Rank Reversals

There are multiple ways to address the rank reversal problem that we can identify by walking through the steps of the estimands framework and making appropriate changes.

First, we can question whether the choice of estimand is appropriate for the evaluation objective. This is highly application-specific but, given the heavy-tailed distribution of some block group features, we may prefer an estimand that provides more detailed insight into the behavior of models. For instance, we could separate city block groups from suburban and rural block groups, and aim to separately estimate generalization performance for each of these subgroups. If appropriate for a given application, alternative metrics and aggregations can be selected.

Second, assuming we keep our original estimand, we can question whether the training dataset was suitably selected to represent our target population. Given the existence of block groups with outlying features, a weighted sampling or stratified sampling scheme may be preferable to random sampling.

Third, we can rethink our estimation methodology. Given our model selection goal, we should complement any performance estimator with additional considerations that help inform an appropriate model selection decision. We can question the validity of assumptions that underlie our models, such as the linearity assumption. We can also check the validity of predictions on outlying block groups that are not in the training data. Specifically, we know that median house prices are positive and we should be able to provide a plausible upper-bound based on subject-matter expertise. This can be used to check whether a model is generalizing properly to the full population of Census block groups. Alternatives to the cross-validation estimator may also be considered, such as confidence-based performance estimation (Białek et al., 2024), direct loss estimation (NannyML, 2024), or performance estimation through assessor models (Hernández-Orallo et al., 2022). These methods rely on features of the entire population, not just on features of the training dataset.

Finally, we may want to quantify uncertainty regarding cross-validation estimates in order to better understand the informativeness of these estimates for model selection. Unfortunately, methods that only rely on a training dataset (such as the cross-validation confidence interval method of Bates et al. (2023)) are not suitable here. Information about block groups with outlying features needs to be accounted for in order to detect the extrapolation problem associated with the linear regression model. Sensitivity analyses and simulation studies would be useful to characterize the accuracy of the cross-validation estimators in this example.

#### 4.2.2 Clustering Evaluation

Here are the estimands framework components for the clustering evaluation example of Section 3.3.

The evaluation objective is to determine which of two models performs better to cluster a set of 400 face images that belong to 40 individuals. The metric is a binary indicator of whether a pair of two images represent the same individual or not, i.e., whether they match or not. That is, for two images $i$ and $j$, we write $c_{i,j}=1$ when $i$ and $j$ are a match and $c_{i,j}=0$ otherwise, and we write $\hat{c}_{i,j}$ for the model prediction. This is then aggregated into an F-score, the harmonic mean of precision and recall. The scope or population of interest is the set of all ${400\choose 2}$ image pairs $(i,j)$. Formally, the F-score that we want to estimate can be written as

$$
F=\frac{\sum_{i,j}c_{i,j}\hat{c}_{i,j}}{\left(\sum_{i,j}c_{i,j}+\sum_{i,j}\hat{c}_{i,j}\right)/2}. \tag{6}
$$

The data acquisition strategy is to sample 10 clusters at random and to obtain the matching status of all pairs among them. We discuss practical data acquisition issues in more detail in a subsection below.

##### Cause for Rank Reversals

Going through the components of the estimands framework, the cause for rank reversals quickly becomes apparent.

Considering the target population (the full dataset), when sampling 10 clusters at random, the ratio of matching to non-matching pairs in the evaluation data is not representative of the full dataset. Indeed, in the full dataset of 400 images, there are ${10\choose 2}=45$ matching pairs for each of the 40 individuals, and $78,000$ non-matching pairs in total, resulting in a match to non-match ratio of $1,800/78,000\approx 2.3\%$. In a sample of 10 random clusters, there are $450$ matching pairs, and $4500$ non-matching pairs, resulting in a matching ratio of $10\%$.

The difference in the distribution of classes creates a bias in precision estimates, but not in recall estimates. As such, rank reversals in for the aggregate F-score can occur when comparing models that do not have the same recall. The problem is studied extensively in Foxcroft et al. (2024).

##### Solution to the Rank Reversals

A solution from Binette et al. (2023); Binette et al. (2024) is to change how the estimand is described in order to facilitate its estimation from a cluster sample. To do so, the F-score is expressed as a function of cluster metrics rather than pairwise errors, and this representation is then used to derive an estimator that is unbiased for random cluster sampling. That is, we consider the population of clusters, rather than the population of pairs of images, and we change the metric and aggregation to still obtain the same F-score as a result. A random sample of clusters is then representative of the population and accurate estimates can be obtained from the estimators described in Binette et al. (2024).

##### Practical Data Acquisition and Handling Issues

In practice, we often need data annotators to label data, here to identify “ground truth” clusters. This is a difficult task when true cluster membership cannot be verified exactly. As such, biases, inaccuracies, and inconsistencies in the data labeling, and how they are handled, affect what is being estimated.

For example, in Binette et al. (2023), we evaluated a large-scale identity clustering system for patent inventors based on a probabilistic random sample of 400 ground truth clusters identified by a team of data annotators. In order to facilitate the process, data annotators could access the system’s current clustering predictions and use them as a starting point of the labeling, obtaining true clusters by cleaning and merging predicted clusters as needed. This approach created a bias towards current predictions, since they were used as a default.

In other words, we were not estimating the “true” F-score of the system. We were estimating the difference (summarized by a F-score) between current predictions and a manually corrected version of these predictions, where only sufficiently obvious errors were accounted for. This estimand that should have been directly stated, instead of mentioning biases as a potential caveat of the estimation methodology. This estimand that accounts for data acquisition issues is clear, unambiguous, and still perfectly relevant to the objective of improving predictions.

In short, we believe that an estimand needs to account for data acquisition and handling issues in order to be well-defined. Even though we would ideally want to estimate $\varphi$, if data acquisition and handling issues cause us to estimate $\varphi^{\prime}$, then the latter needs to be stated as the estimand. This way, the results of an evaluation can be properly interpreted without having to analyze in detail the estimation methodology, its assumptions, and its caveats.

#### 4.2.3 LLM Evaluation

Here are the components of the estimands framework given in the example of Section 3.4. Our goal is to determine which of two LLMs is better at following a wide range of formatting instructions. Our metric is a binary indicator of success on evaluation items, and this is aggregated into an unweighted average success rate. The scope of formatting instructions is implicitly defined through the Format-Following benchmark dataset. Data acquisition and handling issues are ignored.

##### Cause of Rank Reversals

The estimand is too vaguely defined for the evaluation objective, since it depends on important but unmeasured characteristics of the benchmark dataset. Relatively small variations in the composition of the benchmark dataset can lead to unexpected rank reversals, due to the fact that the mean aggregation does not account for characteristics of the data. Without doing an in-depth analysis of the benchmark dataset, we don’t know what the rankings represent, and we don’t know to what kind of format-following tasks they would generalize.

##### What Is a Solution?

A solution is to better define the estimand through the specification of a clear scope for the format-following task. For instance, a probability distribution of format-following prompts can be specified through prompt templates or a generative prompt model. This can clarify the composition of the benchmark dataset at a high level and help understand the applicability of evaluation results. This aligns with the following recommendation from Davis (2023):

> “Benchmark sets should be constructed using a well-defined and replicable methodology. If one considers the process of running some AI system $S$ on benchmark $B$ to be an experiment testing a hypothesis, then the hypothesis ‘System $S$ achieves performance $P$ over problems with characteristics $X$, $Y$, $Z$,’ is a considerably more meaningful and cogent statement than ‘System $S$ achieves performance $P$ on the specific benchmark $B$.’ If $B$ can be claimed to be a representative or a random selection of problems with characteristics $S$, $Y$, $Z$ then there is some support for the stronger statement. If there is only the benchmark set $B$ constructed catch-as-catch-can, then it is hard to know how these results will generalize. In practice, this is rare, except for benchmarks created using automatic synthesis."

Now, it could be difficult to define a single scope that is representative a broad range of applications. Instead, we can evaluate on multiple narrow scopes, and then aggregate the results through multi-criteria decision-making (MCDM) methods (see next section). For example, we can separately evaluate performance for different format types (e.g. JSON, markdown), for different prompting templates, at different difficulty levels, and so forth. If a single model performs best across all tasks, it can be declared best. Otherwise, we can use MCDM methods to help provide a single score aggregate and detailed evaluation results that are useful for a variety of applications.

More refined approaches to the definition of an estimand might use pyschometric methods. For instance, Burden et al. (2024) introduces “measurement layouts,” a framework to characterize system performance through the relationship between system capabilities and the characteristics of evaluation items (Burden et al., 2024). Key in this framework is the estimation of clearly scoped capabilities through the use of evaluation item characteristics. The estimated capability characteristics of a system can then be used to predict performance on new items.

##### Multi-Criteria Decision-Making and the Pareto Frontier

Multi-criteria decision-making (MCDM) (Triantaphyllou et al., 1998; Greco et al., 2016) is the task of identifying an optimal solution to a problem given multiple criteria that can conflict with one another. For example, we may want to choose an LLM that balances performance across many different tasks. Often, no single solution is better than alternatives for all criteria, resulting in a set of non-dominated solutions called the Pareto frontier (see Martínez-Plumed et al. (2018); Raji and Buolamwini (2024) for the use the Pareto Frontier in AI evaluation).

The Pareto frontier can be easily visualized when two or three criteria are considered. When more criteria are considered, dimensionality reduction and data visualization techniques can be used to summarize the behavior of alternatives across criteria (Ibrahim et al., 2016).

Another focus of MCDM is the translation of subjective preferences into an acceptable decision. For instance, the Analytic Hierarchy Process (AHP) (Saaty, 2003) translates pairwise relative preferences between criteria into a weighting scheme for computing a weighted average. There is never a single “true” or “best” solution to a choice of score aggregation. This is always a subjective process. The key is for the process to be transparent and for useful information to be provided.

## 5 Discussion

We highlighted current issues in the evaluation of ML models: (1) validity issues due to a lack of consideration of inference and reporting as key components of evaluation, beyond merely computing metrics, and (2) a high probability of rank reversals in specific cross-validation, clustering evaluation, and LLM evaluation applications. To address these problems, we proposed emphasizing the role of estimands (the targets of estimation) in ML evaluation, applying the estimands framework from clinical trials biostatistics that formalizes essential components of experimental design. We showcased how defining estimands through four key components helps identify methodological problems, highlight appropriate estimation methodologies, and properly interpret evaluation results.

Using an estimands framework to clearly define targets of estimation and to structure evaluations unlocks a number of key benefits. First, estimands enable the use of more sophisticated statistical methodologies to reduce the cost of evaluations. For instance, scoring LLMs on a large set of questions can be expensive. Through an estimand that specifies a clear population of questions, we can efficiently sample a subset that provides a sufficiently accurate performance estimate at a lower cost. Second, well-defined estimands enable uncertainty quantification. Without an estimand, we are simply computing metrics for which there is no context for uncertainty. An estimand provides a meaningful target of inference regarding which probability statements can be made. Finally, requirements for the definition of an estimand and for the structure of evaluations can be used in AI governance and AI auditing to help verify the quality and relevance of evaluations.

## Acknowledgements

The authors would like to thank David Banks, Giri Gopalan, Santiago Viquez, and José Hernández-Orallo for sharing useful comments and perspectives. The authors would like to acknowledge the US Department of Energy, National Nuclear Security Administration’s Office of Defense Nuclear Nonproliferation Research and Development (NA-22) for supporting this work. Paper approved for public release. LA-UR-24-25563.

## References

- Bates et al. (2023) Bates, S., T. Hastie, and R. Tibshirani (2023). Cross-validation: what does it estimate and how well does it do it? _Journal of the American Statistical Association_, 1–12.
- Białek et al. (2024) Białek, J., W. Kuberski, and N. Perrakis (2024). We don’t need no labels: Estimating post-deployment model performance under covariate shift without ground truth. _arXiv preprint arXiv:2401.08348_.
- Biderman et al. (2024) Biderman, S., H. Schoelkopf, L. Sutawika, L. Gao, J. Tow, B. Abbasi, A. F. Aji, P. S. Ammanamanchi, S. Black, J. Clive, et al. (2024). Lessons from the trenches on reproducible evaluation of language models. _arXiv preprint arXiv:2405.14782_.
- Binette et al. (2024) Binette, O., Y. Baek, S. Engineer, C. Jones, A. Dasylva, and J. P. Reiter (2024). How to evaluate entity resolution systems: An entity-centric framework with application to inventor name disambiguation. _arXiv preprint arXiv:2404.05622_.
- Binette et al. (2023) Binette, O., S. A. York, E. Hickerson, Y. Baek, S. Madhavan, and C. Jones (2023). Estimating the performance of entity resolution algorithms: Lessons learned through patentsview.org. _The American Statistician_ _77_(4), 370–380.
- Board of Governors of the Federal Reserve System (2011) Board of Governors of the Federal Reserve System (2011). Supervision and regulation letter 11-7. Federal Reserve Board. Guidance on Model Risk Management.
- Burden et al. (2024) Burden, J., L. Cheke, J. Hernández-Orallo, M. Tešić, and K. Voudouris (2024). Measurement layouts for capability-oriented AI evaluation. AAAI: Tutorial.
- Burden et al. (2023) Burden, J., K. Voudouris, R. Burnell, D. Rutar, L. Cheke, and J. Hernández-Orallo (2023). Inferring capabilities from task performance with bayesian triangulation. _arXiv preprint arXiv:2309.11975_.
- Burnell et al. (2022) Burnell, R., J. Burden, D. Rutar, K. Voudouris, L. Cheke, and J. Hernández-Orallo (2022). Not a number: Identifying instance features for capability-oriented evaluation. In _International Joint Conference on Artificial Intelligence_, pp. 2827–2835.
- Burnell et al. (2023) Burnell, R., W. Schellaert, J. Burden, T. D. Ullman, F. Martinez-Plumed, J. B. Tenenbaum, D. Rutar, L. G. Cheke, J. Sohl-Dickstein, M. Mitchell, D. Kiela, M. Shanahan, E. M. Voorhees, A. G. Cohn, J. Z. Leibo, and J. Hernandez-Orallo (2023). Rethink reporting of evaluation results in ai. _Science_ _380_(6641), 136–138.
- Cai et al. (2016) Cai, L., K. Choi, M. Hansen, and L. Harrell (2016). Item response theory. _Annual Review of Statistics and Its Application_ _3_, 297–321.
- Chang et al. (2023) Chang, Y., X. Wang, J. Wang, Y. Wu, L. Yang, K. Zhu, H. Chen, X. Yi, C. Wang, Y. Wang, et al. (2023). A survey on evaluation of large language models. _ACM Transactions on Intelligent Systems and Technology_.
- Chollet (2019) Chollet, F. (2019). On the measure of intelligence. _arXiv preprint arXiv:1911.01547_.
- Christophides et al. (2021) Christophides, V., V. Efthymiou, T. Palpanas, G. Papadakis, and K. Stefanidis (2021). An overview of end-to-end entity resolution for big data. _ACM Computing Surveys_ _53_(6), 1–2.
- Cohen and Howe (1989) Cohen, P. R. and A. E. Howe (1989). Toward ai research methodology: Three case studies in evaluation. _IEEE Transactions on Systems, Man, and Cybernetics_ _19_(3), 634–646.
- Colombo et al. (2022) Colombo, P., N. Noiry, E. Irurozki, and S. Clémençon (2022). What are the best systems? new perspectives on NLP benchmarking. _Advances in Neural Information Processing Systems_ _35_, 26915–26932.
- Darken et al. (2020) Darken, P., J. Nyberg, S. Ballal, and D. Wright (2020). The attributable estimand: A new approach to account for intercurrent events. _Pharmaceutical Statistics_ _19_(5), 626–635.
- Davis (2023) Davis, E. (2023). Benchmarks for automated commonsense reasoning: A survey. _ACM Computing Surveys_ _56_(4), 1–41.
- Dehghani et al. (2021) Dehghani, M., Y. Tay, A. A. Gritsenko, Z. Zhao, N. Houlsby, F. Diaz, D. Metzler, and O. Vinyals (2021). The benchmark lottery. _arXiv preprint arXiv:2107.07002_.
- Efrat et al. (2022) Efrat, A., O. Honovich, and O. Levy (2022). Lmentry: A language model benchmark of elementary language tasks. _arXiv preprint arXiv:2211.02069_.
- Esler (2023) Esler, T. (2023). facenet-pytorch. `https://github.com/timesler/facenet-pytorch`.
- Ferrari Dacrema et al. (2019) Ferrari Dacrema, M., P. Cremonesi, and D. Jannach (2019). Are we really making much progress? A worrying analysis of recent neural recommendation approaches. In _Proceedings of the 13th ACM Conference on Recommender Systems_, pp. 101–109.
- Foxcroft et al. (2024) Foxcroft, J., P. Christen, and L. Antonie (2024). Class ratio and its implications for reproducibility and performance in record linkage. In _Pacific-Asia Conference on Knowledge Discovery and Data Mining_, pp. 194–205. Springer.
- Greco et al. (2016) Greco, S., J. Figueira, and M. Ehrgott (2016). _Multiple criteria decision analysis_ (2 ed.). Springer.
- Guo et al. (2023) Guo, Z., R. Jin, C. Liu, Y. Huang, D. Shi, L. Yu, Y. Liu, J. Li, B. Xiong, D. Xiong, et al. (2023). Evaluating large language models: A comprehensive survey. _arXiv preprint arXiv:2310.19736_.
- Hastie et al. (2009) Hastie, T., R. Tibshirani, J. H. Friedman, and J. H. Friedman (2009). _The elements of statistical learning: data mining, inference, and prediction_, Volume 2. Springer.
- Hernández-Orallo (2017) Hernández-Orallo, J. (2017). Evaluation in artificial intelligence: from task-oriented to ability-oriented measurement. _Artificial Intelligence Review_ _48_, 397–447.
- Hernández-Orallo et al. (2022) Hernández-Orallo, J., W. Schellaert, and F. Martínez-Plumed (2022). Training on the test set: Mapping the system-problem space in AI. In _Proceedings of the AAAI conference on artificial intelligence_, Volume 36, pp. 12256–12261.
- Höfler (2005) Höfler, M. (2005). Causal inference based on counterfactuals. _BMC Medical Research Methodology_ _5_, 1–12.
- Hutchinson et al. (2022) Hutchinson, B., N. Rostamzadeh, C. Greer, K. Heller, and V. Prabhakaran (2022). Evaluation gaps in machine learning practice. In _2022 ACM Conference on Fairness, Accountability, and Transparency_, pp. 1859–1876.
- Hutson (2020) Hutson, M. (2020). Core progress in AI has stalled in some fields. _Science_ _368_(6494), 927.
- Ibrahim et al. (2016) Ibrahim, A., S. Rahnamayan, M. V. Martin, and K. Deb (2016). 3D-RadVis: Visualization of pareto front in many-objective optimization. In _IEEE Congress on Evolutionary Computation_, pp. 736–745. IEEE.
- ICH (2019) ICH (2019). Addendum on estimands and sensitivity analysis in clinical trials to the guideline on statistical principles for clinical trials. ICH harmonised guideline, International Council for Harmonisation of Technical Requirements for Pharmaceuticals for Human Use (ICH).
- ICH Steering Committee (2014) ICH Steering Committee (2014). Final concept paper E9 (R1): Addendum to statistical principles for clinical trials on choosing appropriate estimands and defining sensitivity analyses in clinical trials dated 22 October 2014 endorsed by the ICH Steering Committee on 23 October 2014.
- Lalor et al. (2024) Lalor, J. P., P. Rodriguez, J. Sedoc, and J. Hernandez-Orallo (2024, March). Item response theory for natural language processing. In M. Mesgar and S. Loáiciga (Eds.), _Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics: Tutorial Abstracts_, St. Julian’s, Malta, pp. 9–13. Association for Computational Linguistics.
- Liao et al. (2021) Liao, T., R. Taori, I. D. Raji, and L. Schmidt (2021). Are we learning yet? A meta review of evaluation failures across machine learning. In _Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track_.
- Lin et al. (2021) Lin, S., J. Hilton, and O. Evans (2021). Truthfulqa: Measuring how models mimic human falsehoods. _arXiv preprint arXiv:2109.07958_.
- Liu et al. (2023) Liu, Y., D. Iter, Y. Xu, S. Wang, R. Xu, and C. Zhu (2023). G-Eval: NLG evaluation using GPT-4 with better human alignment. _arXiv preprint arXiv:2303.16634_.
- Martínez-Plumed et al. (2018) Martínez-Plumed, F., S. Avin, M. Brundage, A. Dafoe, S. Ó. hÉigeartaigh, and J. Hernández-Orallo (2018). Between progress and potential impact of ai: the neglected dimensions. _arXiv preprint arXiv:1806.00610_.
- Martínez-Plumed et al. (2019) Martínez-Plumed, F., R. B. Prudêncio, A. Martínez-Usó, and J. Hernández-Orallo (2019). Item response theory in AI: Analysing machine learning classifiers at the instance level. _Artificial Intelligence_ _271_, 18–42.
- Mathison (2005) Mathison, S. (2005). Evaluation. In S. Mathison (Ed.), _Encyclopedia of Evaluation_, pp. 140. Thousand Oaks, CA: Sage Publications, Inc.
- Mehrbakhsh et al. (2023) Mehrbakhsh, B., F. Martínez-Plumed, and J. Hernández-Orallo (2023). Adversarial benchmark evaluation rectified by controlling for difficulty. In _ECAI 2023_, pp. 1696–1703. IOS Press.
- Mitchell et al. (2019) Mitchell, M., S. Wu, A. Zaldivar, P. Barnes, L. Vasserman, B. Hutchinson, E. Spitzer, I. D. Raji, and T. Gebru (2019). Model cards for model reporting. In _Proceedings of the Conference on Fairness, Accountability, and Transparency_, pp. 220–229.
- Mizrahi et al. (2023) Mizrahi, M., G. Kaplan, D. Malkin, R. Dror, D. Shahaf, and G. Stanovsky (2023). State of what art? A call for multi-prompt LLM evaluation. _arXiv preprint arXiv:2401.00595_.
- NannyML (2024) NannyML (2024). Estimation of performance of the monitored model. `https://github.com/NannyML/nannyml/blob/da33807cf7498ab9f8b8b924d2dba5814c2cf180/docs/how_it_works/performance_estimation.rst`, Accessed May 22, 2024.
- Oakden-Rayner et al. (2020) Oakden-Rayner, L., J. Dunnmon, G. Carneiro, and C. Ré (2020). Hidden stratification causes clinically meaningful failures in machine learning for medical imaging. In _Proceedings of the ACM Conference on Health, Inference, and Learning_, pp. 151–159.
- Phillips and Clark (2021) Phillips, A. and T. Clark (2021). Estimands in practice: bridging the gap between study objectives and statistical analysis. _Pharmaceutical Statistics_ _20_(1), 68–76.
- Post (2018) Post, M. (2018). A call for clarity in reporting bleu scores. _arXiv preprint arXiv:1804.08771_.
- Pushkarna et al. (2022) Pushkarna, M., A. Zaldivar, and O. Kjartansson (2022). Data cards: Purposeful and transparent dataset documentation for responsible AI. In _Proceedings of the 2022 ACM Conference on Fairness, Accountability, and Transparency_, pp. 1776–1826.
- Raji and Buolamwini (2024) Raji, I. D. and J. Buolamwini (2024). Ai leaderboards are no longer useful. `https://www.aisnakeoil.com/p/ai-leaderboards-are-no-longer-useful`. Accessed: 2024-05-31.
- Reich and Barai (1999) Reich, Y. and S. Barai (1999). Evaluating machine learning models for engineering problems. _Artificial Intelligence in Engineering_ _13_(3), 257–272.
- Saaty (2003) Saaty, T. L. (2003). Decision-making with the AHP: Why is the principal eigenvector necessary. _European journal of operational research_ _145_(1), 85–91.
- Schelter et al. (2015) Schelter, S., F. Biessmann, T. Januschowski, D. Salinas, S. Seufert, and G. Szarvas (2015). On challenges in machine learning model management. _IEEE Data Engineering Bulletin_.
- Schroff et al. (2015) Schroff, F., D. Kalenichenko, and J. Philbin (2015). Facenet: A unified embedding for face recognition and clustering. In _Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition_, pp. 815–823.
- Shi et al. (2018) Shi, Y., C. Otto, and A. K. Jain (2018). Face clustering: Representation and pairwise constraints. _IEEE Transactions on Information Forensics and Security_ _13_(7), 1626–1640.
- Sjøberg and Bergersen (2022) Sjøberg, D. I. and G. R. Bergersen (2022). Construct validity in software engineering. _IEEE Transactions on Software Engineering_ _49_(3), 1374–1396.
- Srivastava et al. (2022) Srivastava, A., A. Rastogi, A. Rao, A. A. M. Shoeb, A. Abid, A. Fisch, A. R. Brown, A. Santoro, A. Gupta, A. Garriga-Alonso, et al. (2022). Beyond the imitation game: Quantifying and extrapolating the capabilities of language models. _arXiv preprint arXiv:2206.04615_.
- Stone (1974) Stone, M. (1974). Cross-validatory choice and assessment of statistical predictions. _Journal of the Royal Statistical Society: Series B_ _36_(2), 111–133.
- Tong et al. (1987) Tong, R. M., N. D. Newman, G. Berg-Cross, and F. Rook (1987). Performance evaluation of artificial intelligence systems. Technical report.
- Triantaphyllou et al. (1998) Triantaphyllou, E., B. Shu, S. N. Sanchez, and T. Ray (1998). Multi-criteria decision making: An operations research approach. _Encyclopedia of Electrical and Electronics Engineering_ _15_(1998), 175–186.
- Wang et al. (2022) Wang, T., H. Lin, C. Fu, X. Han, L. Sun, F. Xiong, H. Chen, M. Lu, and X. Zhu (2022). Bridging the gap between reality and ideality of entity matching: A revisiting and benchmark re-construction. arxiv:2205.05889.
- Wang et al. (2023) Wang, X., L. Jiang, J. Hernandez-Orallo, L. Sun, D. Stillwell, F. Luo, and X. Xie (2023). Evaluating general-purpose AI with psychometrics. _arXiv preprint arXiv:2310.16379_.
- Wanzer (2021) Wanzer, D. L. (2021). What is evaluation?: Perspectives of how evaluation differs (or not) from research. _American Journal of Evaluation_ _42_(1), 28–46.
- Xia et al. (2024) Xia, C., C. Xing, J. Du, X. Yang, Y. Feng, R. Xu, W. Yin, and C. Xiong (2024). FOFO: A benchmark to evaluate LLMs’ format-following capability. _arXiv preprint arXiv:2402.18667_.
- Xie et al. (2013) Xie, J., S. Kelley, and B. K. Szymanski (2013). Overlapping community detection in networks: The state-of-the-art and comparative study. _ACM Computing Surveys_ _45_(4), 1–35.
- Yin et al. (2020) Yin, D., K. Motohashi, and J. Dang (2020). Large-scale name disambiguation of Chinese patent inventors (1985–2016). _Scientometrics_ _122_(2), 765–790.
- Zhang et al. (2023) Zhang, X., B. Yu, H. Yu, Y. Lv, T. Liu, F. Huang, H. Xu, and Y. Li (2023). Wider and deeper LLM networks are fairer LLM evaluators. _arXiv preprint arXiv:2308.01862_.
- Zheng et al. (2024) Zheng, L., W.-L. Chiang, Y. Sheng, S. Zhuang, Z. Wu, Y. Zhuang, Z. Lin, Z. Li, D. Li, E. Xing, et al. (2024). Judging LLM-as-a-judge with mt-bench and chatbot arena. _Advances in Neural Information Processing Systems_ _36_.
- Zhou et al. (2023) Zhou, K., Y. Zhu, Z. Chen, W. Chen, W. X. Zhao, X. Chen, Y. Lin, J.-R. Wen, and J. Han (2023). Don’t make your LLM an evaluation benchmark cheater. _arXiv preprint arXiv:2311.01964_.
