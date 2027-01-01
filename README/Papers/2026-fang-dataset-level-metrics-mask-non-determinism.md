# Dataset-Level Metrics Mask Non-Determinism: A Fine-Grained Non-Determinism Evaluation in Diffusion Language Models

> **Paper metadata**
>
> - **Authors:** Zhengyu Fang, Zhimeng Jiang, Huiyuan Chen, Xiaoge Zhang, Tianyi Li, Kaiyu Tang, Xiao Li, Jing Li
> - **Published:** 2026-04-15
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2604.13413v2`
> - **Source URL:** https://arxiv.org/abs/2604.13413v2
> - **Edition:** arxiv:2604.13413v2
> - **Ingest source:** `README/Papers/pdfs/2026-fang-dataset-level-metrics-mask-non-determinism.pdf`
> - **PDF SHA-256:** `e19fa2cd2d179e807161e9c7147c9197fe960834daed7da7775e5e76e0cbb1ac`
> - **HTML SHA-256:** `18de28eebcb392fc4b76be6efbf2abe5b3f81c5f331c8352ab2c94c15016baaf`
> - **Evidence Digest:** `aaa73d2c21d8d06fd37258134348912ed4ab76ab502b3fa8d1e9ffcaebbb9e5e`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Diffusion language models (DLMs) have emerged as a promising paradigm for large language models (LLMs), yet the non-deterministic behavior of DLMs remains poorly understood. Existing non-determinism evaluations for LLMs predominantly rely on dataset-level metrics under fixed inference configurations, providing limited insight into how model behavior varies across runs and evaluation conditions. In this work, we show that dataset-level metrics systematically **mask non-determinism** in LLaDA-family DLMs by _aggregating sample-level prediction quality_ across different runs: configurations with similar aggregate performance can behave substantially differently on individual inputs. Distinguishing strict (fixed-protocol) non-determinism from system-induced and decoding-induced non-determinism, we conduct a fine-grained evaluation based on **sample-level prediction differences** across model-related factors (guidance scale, diffusion steps, Monte Carlo sampling), system-related factors (batch size, hardware, numerical precision), and fixed-protocol repetitions. Our analysis of two LLaDA-family checkpoints reveals that configuration-induced non-determinism is pervasive and structured, with code generation exhibiting markedly higher sensitivity to configuration changes than question answering. To characterize how non-determinism is distributed across factors, we introduce Factor Variance Attribution (FVA), an ANOVA-based diagnostic that contrasts between-factor and within-factor variation on the evaluated configuration grid. Our findings highlight the need for fine-grained, factor-aware evaluation to enable reliable non-determinism assessment of DLMs.

## 1 Introduction

Non-determinism has become an increasingly important concern in the evaluation of large language models Yuan et al. (2026); He and Lab (2025): repeated evaluations under the same conditions can yield inconsistent predictions, raising questions about reliability, robustness, and reproducibility. While prior work has examined non-determinism primarily through variability in dataset-level performance metrics, such analyses offer only a coarse view of model non-determinism behavior and provide limited insight into non-determinism measurement. We use non-determinism as an umbrella term and distinguish three sources: (i) _strict non-determinism_, i.e., fixed-protocol run-to-run stochasticity, where the model, decoding configuration, system, and seed policy are held fixed; (ii) _system-induced non-determinism_, where hardware, numerical precision, or execution order changes while decoding is fixed; and (iii) _decoding-induced non-determinism_, where choices such as guidance scale, diffusion steps, or the Monte Carlo budget are deliberately changed. We refer to (ii) and (iii) jointly as _configuration-induced non-determinism_.

This challenge is particularly acute for diffusion language models (DLMs) Austin et al. (2021a); Nie et al. (2026); Zhu et al. (2026); Ye et al. (2025). Unlike autoregressive decoding, diffusion-based generation is inherently stochastic and proceeds through multiple inference steps, introducing additional degrees of freedom at inference time, including sampling strategies, guidance scales, diffusion steps, and numerical execution details Li et al. (2025). As a result, DLMs can exhibit pronounced configuration-induced non-determinism even when evaluated under seemingly minor configuration changes. Crucially, different inference configurations can achieve nearly identical dataset-level metrics, such as accuracy or pass@k Chen et al. (2021); Liang et al. (2022); Touvron et al. (2023), while producing substantially different predictions for the same individual inputs.

We argue that this phenomenon exposes a fundamental limitation of existing evaluation practices. Dataset-level metrics aggregate sample-level prediction quality across inputs in different runs, thereby masking non-determinism by reducing sensitivity to input-conditional variability. When correctness systematically flips for individual samples across configurations (e.g., one wrong-to-right flip and one right-to-wrong), these changes are averaged out, obscuring which inputs are affected, how error modes differ, and whether observed variability arises from specific inference factors or from instability within fixed settings Sculley et al. (2015). Consequently, evaluation based solely on aggregate quality metrics can give a misleading impression of stability and reproducibility, particularly for diffusion-based generation.

In this work, we propose a fine-grained, cross-factor evaluation framework for characterizing non-determinism in diffusion language models beyond dataset-level metrics. **First**, we adopt a sample-level evaluation perspective that explicitly measures how prediction outcomes for the same input vary across inference-time configurations, enabling the identification of correctness flips that are invisible to dataset-level metrics. **Second**, we systematically study non-determinism induced by both _model-related factors_, which directly affect diffusion dynamics (decoding-induced), and _system-related factors_, which arise from execution, hardware, and numerical choices (system-induced), without any performance-driven tuning or hyperparameter optimization. We complement these one-factor-at-a-time sweeps with fixed-protocol repetitions that directly assess strict non-determinism. **Third**, we introduce _Factor Variance Attribution (FVA)_, which combines standard one-way ANOVA mean squares, rather than a new estimator, into a single contrast between non-determinism arising from the choice of evaluation factors and sensitivity to specific settings within each factor, enabling an analysis of task-dependent evaluation non-determinism beyond dataset-level metrics. Because each factor is varied around a reference configuration, FVA summarizes reference-conditional first-order sensitivity on the evaluated grid; it is a descriptive diagnostic rather than a causal or population-level attribution.

Our empirical analysis of two checkpoints from the LLaDA model family reveals that configuration-induced non-determinism is pervasive and highly structured. In particular, code generation tasks exhibit substantially greater sensitivity to configuration changes than question answering, and the dominant sources of variability differ across tasks and evaluation regimes. Under a fixed protocol with identical random streams, repeated runs were exactly reproducible, whereas changing only the evaluation seed altered PIQA predictions but not HumanEval outputs. Together, these findings demonstrate that dataset-level metrics alone provide an incomplete picture of non-determinism and highlight the need for fine-grained, cross-factor evaluation to support reliable non-determinism assessment of diffusion language models.

| Question                                                                                                                                                                                                         | Answer Options                                                                                    | INT8 | BF16 | FP16 | Ground Truth |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ---- | ---- | ---- | ------------ |
| In regions where prevailing winds blow from the oceans to the shore, which of these is most likely to occur?                                                                                                     | A: heavier rainfall B: dryer conditions C: cold temperatures D: frequent hurricanes               | D    | C    | C    | A            |
| Matt is a tall, eleven-year-old boy. He has a scar on his right cheek. He is intelligent and an excellent drummer. Which of his traits did he most likely inherit?                                               | A: his height B: his scar on his right cheek C: his intelligence D: his ability to play the drums | B    | C    | C    | A            |
| Two bicyclists were riding their bikes at a rate of 20 kilometers per hour (km/h). During the next half hour, they observed that they had increased their speed to 26 km/h. What was their average acceleration? | A: 0.2 km/h^2 B: 3.0 km/h^2 C: 6.0 km/h^2 D: 12.0 km/h^2                                          | A    | C    | C    | D            |

Table 1: Examples of sample-level prediction disagreements induced by numerical precision (LLaDA). All configurations contribute identically at the dataset level, yet produce different answers for the same inputs, exposing distinct error modes that are obscured by aggregate metrics. Additional qualitative examples are provided in Appendix D.

(a) Batch size.

(b) CFG scale.

(c) Monte Carlo samples.

Figure 1: Sample-level prediction flip rates across inference-time configurations. Each panel varies one inference factor while holding all other factors fixed: **(a)** batch size, **(b)** classifier-free guidance (CFG) scale, and **(c)** number of Monte Carlo (MC) samples. For a given sample $s$, the prediction flip rate is defined as $1-\max_{a}\lvert\{c\in\mathcal{C}:\hat{y}_{s,c}=a\}\rvert/\lvert\mathcal{C}\rvert$, where $\hat{y}_{s,c}$ denotes the predicted label for sample $s$ under configuration $c$, $a$ ranges over all possible predictions, and $\mathcal{C}$ is the set of configurations obtained by varying the selected factor across its settings, with all other factors held fixed. Reported values are averages of the per-sample flip rates over the dataset, with error bars indicating the standard error across samples. Larger flip rates indicate stronger configuration-induced non-determinism at the sample level, even when dataset-level accuracy remains nearly unchanged.

## 2 Related Work

### 2.1 Diffusion Language Models and Evaluation

Diffusion language models (DLMs) have recently emerged as an alternative to autoregressive generation, extending diffusion and denoising paradigms to language modeling and a broad range of generative tasks Li et al. (2025). This line of work now spans continuous-space models Li et al. (2022); Gong et al. (2022); Dieleman et al. (2022); Yuan et al. (2022); Han et al. (2023); Lovelace et al. (2023); Mahabadi et al. (2024); Tae et al. (2025), discrete masked diffusion models Austin et al. (2021a); He et al. (2023); Sahoo et al. (2024); Gat et al. (2024); Ye et al. (2025); Nie et al. (2026); Liu et al. (2026b); Gong et al. (2026); Labs et al. (2025); Zhu et al. (2026); Cheng et al. (2026); Liu et al. (2026a); Liu et al. (2025), and multimodal diffusion language models You et al. (2026); Yang et al. (2026); Li et al. (2026); Yu et al. (2025); Xin et al. (2025). Recent large-scale DLMs have demonstrated competitive performance on tasks such as question answering, reasoning, and code generation, while offering distinct properties such as parallel decoding and flexible inference-time control.

Despite these differences in generation mechanisms, evaluation practices for diffusion language models largely follow those used for autoregressive language models. Performance is typically reported under a fixed inference-time configuration using dataset-level metrics such as accuracy, exact match, or pass@k Chen et al. (2021); Liu et al. (2023); Touvron et al. (2023); Chang et al. (2024); Yuan et al. (2025). While effective for benchmarking overall capability, these metrics emphasize aggregate performance and implicitly treat inference-time choices, such as diffusion steps, guidance strength, sampling strategies, or numerical precision, as incidental to the evaluation, rather than objects of analysis.

### 2.2 Reproducibility and Stability in Generative Models

Reproducibility and stability have long been recognized as challenges in machine learning systems, particularly for models involving stochastic training or inference Sculley et al. (2015). In the context of large language models, prior work has examined sources of non-determinism arising from random seeds, sampling procedures, numerical precision, and hardware execution, showing that such factors can lead to nontrivial variability in model outputs Yu (2023); Yuan et al. (2026); Bui et al. (2025); Klishevich et al. (2025); Ouyang et al. (2025); Wang and Wang (2025); Zeng et al. (2025). Beyond run-to-run variance, several studies have noted that models with similar aggregate metrics can exhibit inconsistent behavior on individual inputs or generations, raising concerns about robustness and reproducibility Ribeiro et al. (2020); Mehrabi et al. (2021). These works highlight that average performance alone may be insufficient to characterize model reliability, especially during stochastic inference.

However, most prior work focuses on output diversity, run-to-run variability, or distributional effects of randomness Zhang et al. (2026), rather than _correctness stability_ at the sample level under different inference-time configurations. Our work complements this literature by providing a sample-level analysis of evaluation non-determinism and by contrasting variability across classes of inference-time factors, bridging reproducibility concerns with configuration-aware evaluation.

## 3 Preliminary Analysis and Fine-Grained Evaluation Paradigm

### 3.1 Preliminary Analysis

Figure 2: This hierarchy underlies our sample-aware and factor-aware evaluation paradigm and is formally instantiated by the definitions in Section 3.2.

##### Dataset-Level Stability Can Mask Substantial Non-Determinism.

Standard evaluation of diffusion language models Li et al. (2025) typically reports dataset-level output quality under a fixed inference-time configuration, implicitly treating the aggregate score as representative of model behavior. However, this practice can obscure substantial variability at the level of individual samples (Footnote 1: Compared to autoregressive models, non-determinism in DLMs has been much less studied. We therefore start from DLMs to highlight this issue and encourage more attention from the community.).

Figure 1 provides a first empirical illustration of this phenomenon. Across multiple benchmarks, we observe nontrivial sample-level prediction flip rates when varying inference-time factors, including batch size, classifier-free guidance (CFG) scale, and the number of Monte Carlo (MC) samples, even though dataset-level accuracy remains largely unchanged. In many cases, the same input yields different predicted answers across configurations, despite all configurations being consistently incorrect. This reveals a form of configuration-induced non-determinism at the level of predicted outputs that is invisible to correctness-based aggregate metrics.

Complementary qualitative examples in Tables 1 and 5 further illustrate this behavior. These examples span both system-related factors, such as numerical precision, and model-related factors, such as Monte Carlo sampling. Although the corresponding configurations are indistinguishable under dataset-level accuracy, they often correspond to different incorrect answers, indicating distinct failure modes for the same input. By collapsing all outcomes into a single scalar, dataset-level metrics discard information about which samples change across configurations and how their errors differ Ribeiro et al. (2020). The consistency of this phenomenon across factors suggests that such non-determinism is not an isolated artifact, but a recurring property of evaluation for the LLaDA-family checkpoints we study.

##### Towards Factor-Aware and Sample-Aware Evaluation.

The preceding observations indicate that evaluation variability in the evaluated diffusion language models cannot be adequately characterized by aggregate metrics alone Ribeiro et al. (2020); Dror et al. (2018). When different inference-time configurations yield identical dataset-level performance yet diverge in their sample-level behavior and error modes, treating configuration choices as mere implementation details becomes insufficient. Instead, configuration choices form an integral part of the evaluation protocol and must be analyzed explicitly.

This motivates an evaluation perspective that distinguishes between two conceptually distinct sources of variability: _factor-level effects_, arising from which dimension of the evaluation protocol is varied (e.g., sampling strategy or numerical precision), and _setting-level effects_, arising from the specific value chosen within a factor (e.g., the number of Monte Carlo samples or the guidance scale). Disentangling these sources is essential for interpreting reported results, assessing robustness, and understanding why seemingly similar evaluations can lead to qualitatively different conclusions Searle et al. (2009); Koo and Li (2016). Accordingly, we adopt a sample-aware and factor-aware evaluation framework that explicitly decomposes evaluation variability along these dimensions.

| Dataset       | Factor           | $\bar{a}$ | $s_{a}$ | $\mathrm{Std}_{x}$ | $V_{\mathrm{item}}$ [95% CI] | $D_{\mathrm{corr}}$ [95% CI] | $D_{\mathrm{out}}$ [95% CI] |
| ------------- | ---------------- | --------- | ------- | ------------------ | ---------------------------- | ---------------------------- | --------------------------- |
| **LLaDA**     |                  |           |         |                    |                              |                              |                             |
| PIQA          | Precision        | 0.7347    | 0.0006  | 0.4381             | 0.0031 [0.0019,0.0044]       | 0.0094 [0.0058,0.0131]       | 0.0094 [0.0058,0.0131]      |
| PIQA          | Batch Size of MC | 0.7383    | 0.0152  | 0.3790             | 0.0497 [0.0458,0.0540]       | 0.1242 [0.1145,0.1349]       | 0.1242 [0.1145,0.1349]      |
| PIQA          | CFG              | 0.7274    | 0.0068  | 0.4148             | 0.0263 [0.0232,0.0296]       | 0.0657 [0.0580,0.0739]       | 0.0657 [0.0580,0.0739]      |
| PIQA          | # of MC          | 0.7087    | 0.0398  | 0.3454             | 0.0872 [0.0829,0.0915]       | 0.2093 [0.1989,0.2195]       | 0.2093 [0.1989,0.2195]      |
| PIQA          | GPUs             | 0.7342    | 0.0012  | 0.4405             | 0.0012 [0.0005,0.0020]       | 0.0049 [0.0022,0.0082]       | 0.0049 [0.0022,0.0082]      |
| WinoGrande    | Precision        | 0.7340    | 0.0014  | 0.4382             | 0.0033 [0.0019,0.0049]       | 0.0100 [0.0058,0.0147]       | 0.0100 [0.0058,0.0147]      |
| WinoGrande    | Batch Size of MC | 0.7291    | 0.0148  | 0.3694             | 0.0611 [0.0562,0.0664]       | 0.1528 [0.1405,0.1659]       | 0.1528 [0.1405,0.1659]      |
| WinoGrande    | CFG              | 0.7263    | 0.0074  | 0.4011             | 0.0380 [0.0337,0.0421]       | 0.0950 [0.0843,0.1053]       | 0.0950 [0.0843,0.1053]      |
| WinoGrande    | # of MC          | 0.7027    | 0.0455  | 0.3190             | 0.1073 [0.1016,0.1131]       | 0.2574 [0.2439,0.2714]       | 0.2574 [0.2439,0.2714]      |
| WinoGrande    | GPUs             | 0.7348    | 0.0000  | 0.4398             | 0.0016 [0.0006,0.0028]       | 0.0063 [0.0024,0.0110]       | 0.0063 [0.0024,0.0110]      |
| ARC-Challenge | Precision        | 0.4480    | 0.0023  | 0.4931             | 0.0044 [0.0027,0.0064]       | 0.0131 [0.0080,0.0193]       | 0.0233 [0.0159,0.0307]      |
| ARC-Challenge | Batch Size of MC | 0.4370    | 0.0082  | 0.4644             | 0.0305 [0.0266,0.0345]       | 0.0763 [0.0665,0.0863]       | 0.1286 [0.1161,0.1412]      |
| ARC-Challenge | CFG              | 0.4369    | 0.0072  | 0.4625             | 0.0323 [0.0281,0.0366]       | 0.0807 [0.0703,0.0915]       | 0.1282 [0.1147,0.1409]      |
| ARC-Challenge | # of MC          | 0.4242    | 0.0233  | 0.4349             | 0.0553 [0.0504,0.0604]       | 0.1327 [0.1210,0.1449]       | 0.2109 [0.1958,0.2256]      |
| ARC-Challenge | GPUs             | 0.4288    | 0.0018  | 0.4927             | 0.0023 [0.0009,0.0038]       | 0.0094 [0.0034,0.0154]       | 0.0128 [0.0068,0.0196]      |
| **LLaDA-1.5** |                  |           |         |                    |                              |                              |                             |
| PIQA          | Precision        | 0.7486    | 0.0005  | 0.4315             | 0.0021 [0.0011,0.0030]       | 0.0062 [0.0033,0.0091]       | 0.0062 [0.0033,0.0091]      |
| PIQA          | Batch Size of MC | 0.7441    | 0.0182  | 0.3760             | 0.0491 [0.0455,0.0534]       | 0.1229 [0.1137,0.1334]       | 0.1229 [0.1137,0.1334]      |
| PIQA          | CFG              | 0.7430    | 0.0045  | 0.4043             | 0.0276 [0.0244,0.0309]       | 0.0689 [0.0610,0.0773]       | 0.0689 [0.0610,0.0773]      |
| PIQA          | # of MC          | 0.7166    | 0.0423  | 0.3364             | 0.0900 [0.0854,0.0946]       | 0.2160 [0.2050,0.2270]       | 0.2160 [0.2050,0.2270]      |
| PIQA          | GPUs             | 0.7489    | 0.0004  | 0.4314             | 0.0020 [0.0011,0.0031]       | 0.0082 [0.0044,0.0125]       | 0.0082 [0.0044,0.0125]      |
| WinoGrande    | Precision        | 0.7203    | 0.0030  | 0.4419             | 0.0063 [0.0044,0.0082]       | 0.0189 [0.0132,0.0247]       | 0.0189 [0.0132,0.0247]      |
| WinoGrande    | Batch Size of MC | 0.7149    | 0.0134  | 0.3734             | 0.0645 [0.0592,0.0696]       | 0.1613 [0.1479,0.1741]       | 0.1613 [0.1479,0.1741]      |
| WinoGrande    | CFG              | 0.7059    | 0.0128  | 0.4127             | 0.0374 [0.0333,0.0417]       | 0.0936 [0.0833,0.1042]       | 0.0936 [0.0833,0.1042]      |
| WinoGrande    | # of MC          | 0.6885    | 0.0366  | 0.3261             | 0.1082 [0.1027,0.1137]       | 0.2597 [0.2466,0.2729]       | 0.2597 [0.2466,0.2729]      |
| WinoGrande    | GPUs             | 0.7245    | 0.0011  | 0.4398             | 0.0063 [0.0041,0.0085]       | 0.0253 [0.0166,0.0339]       | 0.0253 [0.0166,0.0339]      |
| ARC-Challenge | Precision        | 0.5267    | 0.0025  | 0.4963             | 0.0032 [0.0017,0.0049]       | 0.0097 [0.0051,0.0148]       | 0.0165 [0.0108,0.0228]      |
| ARC-Challenge | Batch Size of MC | 0.5329    | 0.0068  | 0.4610             | 0.0366 [0.0319,0.0413]       | 0.0915 [0.0797,0.1032]       | 0.1377 [0.1250,0.1516]      |
| ARC-Challenge | CFG              | 0.5304    | 0.0099  | 0.4703             | 0.0281 [0.0238,0.0322]       | 0.0701 [0.0596,0.0806]       | 0.1095 [0.0972,0.1222]      |
| ARC-Challenge | # of MC          | 0.5095    | 0.0220  | 0.4354             | 0.0605 [0.0553,0.0656]       | 0.1452 [0.1328,0.1574]       | 0.2232 [0.2080,0.2387]      |
| ARC-Challenge | GPUs             | 0.5418    | 0.0024  | 0.4972             | 0.0013 [0.0002,0.0023]       | 0.0051 [0.0009,0.0094]       | 0.0060 [0.0017,0.0102]      |

Table 2: Matched-item evaluation results on question answering datasets for two LLaDA-family checkpoints. For each factor, all statistics are computed on the complete-case matched $N\times C$ grid (Section 3.2). $\bar{a}$ and $s_{a}$ are the mean and sample standard deviation of aggregate accuracy across the $C$ configurations. $\mathrm{Std}_{x}$ is the cross-item sample standard deviation of each item’s configuration-averaged correctness; it reflects heterogeneity across items rather than within-item change across configurations. $V_{\mathrm{item}}$ is the mean within-item correctness variance, and $D_{\mathrm{corr}}$ and $D_{\mathrm{out}}$ are the mean pairwise correctness and predicted-label disagreement across configuration pairs. Brackets give 95% percentile intervals from 1,000 unique-item bootstrap replicates.

| Dataset       | Factor    | $\bar{a}$ | $s_{a}$ | $\mathrm{Std}_{x}$ | $V_{\mathrm{item}}$ [95% CI] | $D_{\mathrm{corr}}$ [95% CI] | $D_{\mathrm{out}}$ [95% CI] |
| ------------- | --------- | --------- | ------- | ------------------ | ---------------------------- | ---------------------------- | --------------------------- |
| **LLaDA**     |           |           |         |                    |                              |                              |                             |
| HumanEval     | Precision | 0.3110    | 0.0061  | 0.4417             | 0.0203 [0.0108,0.0298]       | 0.0610 [0.0325,0.0894]       | 0.4817 [0.4187,0.5386]      |
| HumanEval     | CFG       | 0.2659    | 0.0432  | 0.3490             | 0.0741 [0.0600,0.0888]       | 0.1854 [0.1500,0.2220]       | 0.9311 [0.9018,0.9561]      |
| HumanEval     | Steps     | 0.1537    | 0.1258  | 0.2502             | 0.0678 [0.0532,0.0839]       | 0.1695 [0.1329,0.2098]       | 0.9220 [0.8915,0.9482]      |
| HumanEval     | GPUs      | 0.3323    | 0.0216  | 0.4643             | 0.0076 [0.0015,0.0152]       | 0.0305 [0.0061,0.0610]       | 0.3354 [0.2622,0.4024]      |
| MBPP          | Precision | 0.4007    | 0.0083  | 0.4649             | 0.0244 [0.0182,0.0307]       | 0.0733 [0.0547,0.0920]       | 0.4793 [0.4467,0.5160]      |
| MBPP          | CFG       | 0.2864    | 0.0776  | 0.3358             | 0.0918 [0.0834,0.1000]       | 0.2296 [0.2084,0.2500]       | 0.9878 [0.9822,0.9926]      |
| MBPP          | Steps     | 0.1908    | 0.1534  | 0.2592             | 0.0874 [0.0781,0.0965]       | 0.2184 [0.1952,0.2412]       | 0.9388 [0.9288,0.9486]      |
| MBPP          | GPUs      | 0.3990    | 0.0014  | 0.4783             | 0.0115 [0.0070,0.0160]       | 0.0460 [0.0280,0.0640]       | 0.3380 [0.2980,0.3760]      |
| **LLaDA-1.5** |           |           |         |                    |                              |                              |                             |
| HumanEval     | Precision | 0.4106    | 0.0196  | 0.4621             | 0.0298 [0.0190,0.0420]       | 0.0894 [0.0569,0.1260]       | 0.5203 [0.4553,0.5772]      |
| HumanEval     | CFG       | 0.2646    | 0.1118  | 0.3396             | 0.0800 [0.0649,0.0956]       | 0.2000 [0.1621,0.2391]       | 0.9189 [0.8896,0.9452]      |
| HumanEval     | Steps     | 0.2454    | 0.1418  | 0.3114             | 0.0888 [0.0724,0.1056]       | 0.2368 [0.1931,0.2815]       | 0.8984 [0.8587,0.9350]      |
| HumanEval     | GPUs      | 0.3780    | 0.0259  | 0.4605             | 0.0244 [0.0137,0.0366]       | 0.0976 [0.0547,0.1463]       | 0.5488 [0.4756,0.6280]      |
| MBPP          | Precision | 0.3860    | 0.0087  | 0.4701             | 0.0164 [0.0116,0.0218]       | 0.0493 [0.0347,0.0653]       | 0.3427 [0.3106,0.3787]      |
| MBPP          | CFG       | 0.3052    | 0.0813  | 0.3609             | 0.0821 [0.0736,0.0914]       | 0.2052 [0.1840,0.2284]       | 0.9630 [0.9552,0.9702]      |
| MBPP          | Steps     | 0.2630    | 0.1171  | 0.3458             | 0.0745 [0.0646,0.0839]       | 0.1987 [0.1723,0.2237]       | 0.8880 [0.8683,0.9063]      |
| MBPP          | GPUs      | 0.3960    | 0.0226  | 0.4771             | 0.0120 [0.0075,0.0170]       | 0.0480 [0.0300,0.0680]       | 0.3940 [0.3520,0.4340]      |

Table 3: Matched-item evaluation results on code generation datasets for two LLaDA-family checkpoints. Columns follow Table 2, with pass@1 in place of accuracy. Here $D_{\mathrm{out}}$ compares the exact filtered candidate strings evaluated by the harness; it does not measure functional or semantic equivalence.

### 3.2 Fine-Grained Evaluation Paradigm

##### Sample-Level Evaluation View.

We adopt a sample-level evaluation view, in which evaluation is defined at the level of individual inputs, as shown in Figure 2. Let $\mathcal{D}=\{(x_{i},y_{i})\}_{i=1}^{N}$ denote an evaluation dataset of $N$ samples, where $x_{i}$ is an input and $y_{i}$ is its ground-truth label. Let $c\in\mathcal{C}$ denote an inference-time configuration, where $\mathcal{C}$ indexes all configurations under consideration.

For each sample $x_{i}$ and configuration $c$, we define a binary correctness indicator $z_{i,c}\in\{0,1\}$, where $z_{i,c}=1$ if the model’s prediction under configuration $c$ is correct for sample $x_{i}$, and $z_{i,c}=0$ otherwise. For each factor grid, items are matched across configurations by document hash (falling back to dataset and document ID), and all statistics are computed on the complete-case intersection, so that the matched $N\times C$ matrix $Z=(z_{i,c})$ isolates variability induced by changes in inference-time configurations; all 46 model–dataset–factor grids retain every item. Items, rather than item–configuration pairs, are the sampling units for uncertainty quantification. The dataset-level accuracy under configuration $c$ is given by the empirical mean $\frac{1}{N}\sum_{i=1}^{N}z_{i,c}$. Standard evaluation focuses on this aggregate statistic. Accordingly, dataset-level variability across configurations can be summarized by $\mathrm{Var}_{c}\!\left(\frac{1}{N}\sum_{i=1}^{N}z_{i,c}\right)$, which measures how overall accuracy changes as the configuration varies; we report its mean $\bar{a}$ and sample standard deviation $s_{a}$ (ddof$=1$) across configurations. In contrast, the sample-level view explicitly considers the variability of correctness for individual samples, quantified by $\mathrm{Var}_{c}(z_{i,c})$, and its aggregation across samples. Sample-level non-determinism arises when $\mathrm{Var}_{c}(z_{i,c})$ is large for a substantial fraction of samples, even when $\mathrm{Var}_{c}\!\left(\frac{1}{N}\sum_{i=1}^{N}z_{i,c}\right)$ remains small. This separation clarifies how evaluation can appear stable at the dataset level while masking substantial variability in per-sample behavior, including correctness flips and heterogeneous error modes across configurations.

We report two complementary reductions of $Z$. The direct within-item reduction averages each item’s cross-configuration variance, $V_{\mathrm{item}}=\frac{1}{N}\sum_{i}\mathrm{Var}_{c}(z_{i,c})$, using the population convention (ddof$=0$) because the configurations form the complete evaluated grid. The cross-item reduction first averages over configurations, $\bar{z}_{i}=\frac{1}{C}\sum_{c}z_{i,c}$, and then takes the sample standard deviation across items ($\mathrm{Std}_{x}$, ddof$=1$); it incorporates each item’s cross-configuration outcomes but measures heterogeneity across items. We additionally report the mean fraction of configuration pairs on which an item’s correctness or prediction differs,

$$
D_{\mathrm{corr}} =\tfrac{1}{N\binom{C}{2}}\textstyle\sum_{i}\sum_{c<c^{\prime}}\mathbb{I}[z_{i,c}\neq z_{i,c^{\prime}}],
$$

$$
D_{\mathrm{out}} =\tfrac{1}{N\binom{C}{2}}\textstyle\sum_{i}\sum_{c<c^{\prime}}\mathbb{I}[\hat{y}_{i,c}\neq\hat{y}_{i,c^{\prime}}],
$$

where $\hat{y}_{i,c}$ is the predicted answer label for QA and the exact filtered candidate string for code. Uncertainty is quantified by percentile intervals from 1,000 bootstrap replicates that resample unique items with replacement while holding the configuration grid fixed (Algorithm 1; further diagnostics in Appendix G).

##### Factors vs. Settings.

Evaluation configurations for diffusion language models are naturally organized into two levels. A _factor_ is a dimension of the evaluation protocol being varied (e.g., numerical precision, Monte Carlo sampling, guidance scale, diffusion steps), and a _setting_ is a concrete choice within a factor (e.g., FP16 vs. BF16, or MC$=32$ vs. MC$=128$). We contrast (i) differences _between_ factors with (ii) sensitivity _within_ a factor across its settings.

Let $i\in\{1,\ldots,k\}$ index factors and $j\in\{1,\ldots,n_{i}\}$ index settings within factor $i$. Let $x_{ij}\in\mathbb{R}$ denote the observed aggregate task score (accuracy or pass@1) under setting $j$ of factor $i$; only factors that are varied for the task, and thus have at least two settings, are included. Let $n=\sum_{i=1}^{k}n_{i}$ be the total number of settings across all factors.

Define the factor mean and the grand mean as

$$
\mu_{i}=\frac{1}{n_{i}}\sum_{j=1}^{n_{i}}x_{ij},\qquad\mu=\frac{1}{n}\sum_{i=1}^{k}\sum_{j=1}^{n_{i}}x_{ij}. \tag{1}
$$

We then define the between-factor and within-factor sums of squares:

$$
\begin{aligned}
SSB =\textstyle\sum_{i=1}^{k}n_{i}(\mu_{i}-\mu)^{2}, \\
SSW =\textstyle\sum_{i=1}^{k}\sum_{j=1}^{n_{i}}(x_{ij}-\mu_{i})^{2}.
\end{aligned} \tag{2}
$$

Using the corresponding mean-square estimates,

$$
MS_{B}=\frac{SSB}{k-1},\qquad MS_{W}=\frac{SSW}{n-k}, \tag{3}
$$

we define _Factor Variance Attribution (FVA)_ as

$$
\mathrm{FVA}=\frac{MS_{B}}{MS_{B}+MS_{W}}. \tag{4}
$$

FVA close to $1$ indicates that variability is dominated by _between-factor_ differences, whereas FVA close to $0$ indicates dominance of _within-factor_ sensitivity. When $MS_{B}+MS_{W}>0$, FVA lies in $[0,1]$; equal mean squares give $0.5$ rather than $0$. Under a common affine rescaling $x^{\prime}=ax+b$ ($a\neq 0$), both sums of squares scale by $a^{2}$ and FVA is unchanged, whereas factor-specific or nonlinear transformations can change it. With unequal $n_{i}$, the grand mean weights settings rather than factors. FVA therefore depends on the included factors, their ranges and numbers of settings, and the reference configuration; it is a finite-grid descriptive contrast rather than a population variance share. Because $x_{ij}$ is an aggregate score, FVA describes aggregate-score sensitivity on the evaluated grid and complements the matched-item measures above.

## 4 Single-Factor Analysis of Non-Determinism

### 4.1 Model Backbone

We base our analysis on LLaDA Nie et al. (2026) and its updated variant LLaDA-1.5 Zhu et al. (2026), two checkpoints from the same LLaDA model family Li et al. (2025) trained under a masked denoising formulation. Unlike autoregressive models Brown et al. (2020); Touvron et al. (2023); Bi et al. (2024); Bai et al. (2023), LLaDA generates text through an iterative diffusion process, predicting masked tokens in parallel at each step. Its multi-step and stochastic inference process makes model behavior inherently sensitive to inference-time configurations, providing a suitable setting for studying configuration-induced variability and sample-level non-determinism. Throughout this work, we use the publicly released 8B versions of LLaDA and LLaDA-1.5. We focus on DLMs to encourage broader attention to non-determinism evaluation in diffusion-based generation, while additional results on autoregressive models (Qwen2.5-7B and LLaMA-2-7B) are provided in Appendix E as cross-paradigm context.

### 4.2 Tasks and Datasets

We evaluate DLMs on QA and code generation benchmarks to study variability across different task structures. For QA, we use PIQA Bisk et al. (2020), WinoGrande Sakaguchi et al. (2021), and ARC-Challenge Clark et al. (2018); for code generation, we use HumanEval Chen et al. (2021) and MBPP Austin et al. (2021b), where correctness is assessed by execution-based tests. Additional dataset details are in Appendix A. Code is available at: `https://github.com/fangzy96/FVA`.

### 4.3 Factors and Configurations

We study evaluation non-determinism by varying a set of inference-time configuration factors, covering both _model-related_ and _system-related_ sources of variability. Our goal is not performance tuning, but to characterize how sensitive evaluation outcomes are to different configuration choices.

**Model-related factors.** These factors directly affect diffusion inference, including classifier-free guidance (CFG), diffusion steps, and Monte Carlo (MC) sampling. They influence stochastic generation dynamics and can induce variability even when dataset-level accuracy is similar. Since factor relevance differs across tasks, we evaluate them using task-appropriate configuration ranges rather than a uniform grid across benchmarks.

**System-related factors.** We also study execution-level factors, including numerical precision, GPU type, and MC batch size. Although often treated as implementation details, these choices can introduce measurable sample-level non-determinism Yuan et al. (2026). For each factor, we vary its settings while holding all others fixed by design to a reference configuration to isolate its contribution to evaluation non-determinism rather than optimize peak accuracy. Details and documented exceptions are provided in Appendix B.

### 4.4 Model-Related Factors

We analyze sample-level non-determinism across two classes of factors: _model-related_ and _system-related_. Figure 3 in Appendix C shows dataset-level and cross-item Std for each factor across datasets and backbones. Matched-item disagreement (Tables 2 and 3) shows that, for both factor classes, configuration changes alter the outcomes of a non-negligible fraction of items even when dataset-level accuracy remains nearly unchanged. Model-related factors, including guidance strength, sampling dynamics, and convergence behavior, show pronounced sample-level non-determinism across tasks.

**Obs. 1.** On QA, aggregate accuracy varies little across CFG and Monte Carlo settings ($s_{a}$ between $0.0045$ and $0.0455$; Table 2), suggesting apparent robustness under conventional evaluation. In contrast, matched-item measures reveal substantial changes: $D_{\mathrm{corr}}$ ranges from $0.0657$ to $0.2597$ for these factors; for example, LLaDA on PIQA under CFG has $s_{a}=0.0068$ but $D_{\mathrm{corr}}=0.0657$. On code generation, CFG and diffusion steps change both aggregate pass@1 and matched-item correctness ($s_{a}$ up to $0.1534$, $D_{\mathrm{corr}}$ between $0.1695$ and $0.2368$; Table 3). This indicates that different model-related settings often lead to divergent predictions on the same inputs, even when their aggregate accuracy is nearly identical.

**Obs. 2.** Monte Carlo sampling is commonly used to reduce randomness by averaging over multiple stochastic trajectories. However, changing the number of samples still alters many item-level outcomes. Across the evaluated MC budgets, matched-item disagreement remains the highest among QA factors ($D_{\mathrm{corr}}$ between $0.1327$ and $0.2597$; Table 2). This suggests that variability is driven not only by stochastic noise, but also by systematic differences in how individual inputs are resolved under different sampling configurations.

### 4.5 System-Related Factors

System-related factors arise from implementation and execution choices, such as numerical precision, GPU type, and batch size. Although often treated as secondary details, these factors also have measurable effects on sample-level behavior.

**Obs. 1.** Across numerical precision, GPU type, and batch size, dataset-level accuracy again appears highly stable, with negligible standard deviation across configurations. Yet matched-item disagreement is nonzero: MC batch size yields $D_{\mathrm{corr}}$ between $0.0763$ and $0.1613$, comparable to CFG, whereas numerical precision and GPU type yield smaller but nonzero disagreement ($D_{\mathrm{corr}}$ between $0.0049$ and $0.0253$ on QA and between $0.0305$ and $0.0976$ on code). This demonstrates that sample-level non-determinism is not limited to changes in model logic, but also arises under system-induced changes during inference.

**Obs. 2.** All 95% bootstrap intervals for $D_{\mathrm{corr}}$ exclude zero, so these matched-item differences are unlikely to be an artifact of item sampling. The intervals quantify uncertainty over evaluation items only; whether repeated runs under an identical protocol reproduce the same outputs is a separate question that requires fixed-protocol repetitions. Together, these results suggest that configuration-induced sample-level non-determinism is a structural property of inference in the evaluated LLaDA-family checkpoints, rather than a consequence of isolated factors or random fluctuations.

### 4.6 Fixed-Protocol Repetitions

The sweeps above deliberately change configurations. To assess strict non-determinism, we ran LLaDA-1.5 ten times per mode on PIQA and HumanEval under a frozen protocol (Appendix H): _identical_ launches reuse the evaluation seed, and _seed-only_ launches change only the seed. Identical launches were exactly reproducible on both tasks. Changing only the seed left HumanEval outputs unchanged (pass@1 $0.4146$) but altered PIQA predictions (label disagreement $0.1212$ [0.1129, 0.1305]; score SD $0.0082$) without a clear shift in mean accuracy ($0.0016$ [$-$0.0105, 0.0134]). Thus, with the seed fixed, no strict non-determinism was observed across the ten launches, whereas sensitivity to the seed value is task-dependent (Table 15).

## 5 Cross-Factor Variance Decomposition

Building on the factor–setting distinction introduced earlier, we use FVA to contrast factor identity with setting-level sensitivity on the evaluated grid. Unless otherwise specified, we use the same factors and settings as in the sample-level analysis. This section reports FVA results across datasets and backbones to describe how aggregate-score variation is distributed across the evaluated factors (reference-conditional first-order sensitivity, not causal attribution).

### 5.1 Factor-Level Variance Analysis

| Dataset       | $MS_{B}$ | $MS_{W}$ | FVA [95% CI]        | $\eta^{2}$ |
| ------------- | -------- | -------- | ------------------- | ---------- |
| **LLaDA**     |          |          |                     |            |
| PIQA          | 0.000728 | 0.000565 | 0.563 [0.421,0.672] | 0.244      |
| WinoGrande    | 0.000835 | 0.000716 | 0.538 [0.337,0.684] | 0.226      |
| ARC-Challenge | 0.000325 | 0.000200 | 0.619 [0.421,0.753] | 0.289      |
| HumanEval     | 0.024057 | 0.006485 | 0.788 [0.734,0.823] | 0.503      |
| MBPP          | 0.036562 | 0.010764 | 0.773 [0.744,0.795] | 0.481      |
| **LLaDA-1.5** |          |          |                     |            |
| PIQA          | 0.000902 | 0.000647 | 0.583 [0.437,0.677] | 0.259      |
| WinoGrande    | 0.000880 | 0.000505 | 0.635 [0.465,0.740] | 0.304      |
| ARC-Challenge | 0.000616 | 0.000189 | 0.765 [0.596,0.846] | 0.449      |
| HumanEval     | 0.022138 | 0.011179 | 0.664 [0.589,0.722] | 0.373      |
| MBPP          | 0.012849 | 0.006823 | 0.653 [0.589,0.698] | 0.361      |

Table 4: Factor Variance Attribution (FVA) across datasets for two LLaDA-family checkpoints. For each dataset, only factors varied for that task enter the grid. We report the between- and within-factor mean squares ($MS_{B}$, $MS_{W}$), FVA with a 95% unique-item bootstrap interval (1,000 replicates sharing item draws across all cells), and the observed-grid $\eta^{2}$. All values are conditional on the evaluated factors, settings, setting weights, and reference configuration.

Aggregating across all datasets, we obtain $MS_{B}=0.3157$, $MS_{W}=0.0302$, and $\mathrm{FVA}=0.913$ for LLaDA, and $MS_{B}=0.2153$, $MS_{W}=0.0241$, and $\mathrm{FVA}=0.899$ for LLaDA-1.5. Because the applicable factors differ between QA and code generation (e.g., diffusion steps are varied only for code), this pooled contrast partly reflects task composition and should not be read as the share of variability attributable to factor identity.

**Obs. 1.** Within every dataset, $MS_{B}$ exceeds $MS_{W}$ for both backbones (FVA between $0.538$ and $0.788$; Table 4). Nevertheless, within-factor sensitivity remains non-trivial, which is consistent with the large aggregate-score spread of diffusion steps and CFG on code generation ($s_{a}$ up to $0.1534$; Table 3).

**Obs. 2.** Table 4 shows a task dependency that differs across backbones: for LLaDA, the contrast is higher on code generation ($0.788$, $0.773$) than on QA ($0.538$–$0.619$), whereas for LLaDA-1.5, ARC-Challenge has the highest value ($0.765$). Given the overlapping LLaDA-1.5 intervals and design sensitivity (Appendix F), we do not interpret this relative contrast as an intrinsic task property.

**Obs. 3.** Backbone differences do not remove matched-item instability: the MC grids show similar $D_{\mathrm{corr}}$ for LLaDA ($0.1327$–$0.2574$) and LLaDA-1.5 ($0.1452$–$0.2597$; Table 2), and diffusion steps remain highly sensitive for both.

These results suggest that stability-oriented evaluation should be both _task-aware_ and _factor-aware_. On the factors varied for both task types (CFG, precision, and GPU type), code generation shows larger matched-item disagreement than QA and, except for LLaDA on MBPP under GPU type, larger aggregate-score spread (Tables 2 and 3). Moving from LLaDA to LLaDA-1.5 does not eliminate evaluation non-determinism. Appendix E reports aggregate-score variation for autoregressive models as cross-paradigm context.

### 5.2 Interaction and Remasking Checks

One-factor-at-a-time sweeps cannot capture interactions. On a $3\times 3$ CFG ($0,1,2$) $\times$ Steps ($128,256,512$) grid for LLaDA-1.5 on HumanEval (Table 16), the marginal pass@1 ranges are $0.1951$ [0.1484, 0.2419] for CFG and $0.1545$ [0.1118, 0.1972] for Steps, whereas the interaction RMS is $0.0275$ [0.0171, 0.0422] and the largest absolute residual is $0.0447$ [0.0291, 0.0752]. The CFG-minus-Steps range difference, $0.0407$ [$-$0.0061, 0.0874], crosses zero, so we make no global ranking claim; other interactions, such as precision $\times$ hardware, remain untested. Replacing low-confidence remasking with random remasking lowered pass@1 by $0.1159$ at 128 steps and by $0.2073$ at 512 steps (difference-in-differences $-0.0915$ [$-$0.1707, $-$0.0061]; Table 17), so on this grid the policy effect depends on the number of steps. This broadens, but does not exhaust, the evaluated design.

##### Practical recommendations.

We recommend separating fixed-protocol repetitions, system changes, and decoding sweeps; prespecifying the design; and judging material instability on absolute matched-item measures against a prespecified tolerance before localizing it with FVA (Appendix I).

## 6 Conclusion

We showed that dataset-level metrics mask non-determinism in the evaluated LLaDA-family diffusion language models by aggregating sample-level behavior: configurations with similar aggregate performance can produce different predictions for the same inputs. To address this gap, we conducted single-factor analyses of model-related and system-related sources of variability, and introduced Factor Variance Attribution (FVA) as a finite-grid descriptive contrast of between-factor and within-factor variation. Our results show that configuration-induced non-determinism in the evaluated LLaDA-family checkpoints is pervasive and structured, especially for code generation, highlighting the need for fine-grained, factor-aware evaluation beyond dataset-level metrics.

## Limitations

This work focuses on inference-time configuration variability and studies sample-level and factor-level effects on a set of standard benchmarks. Our analysis is scoped to evaluation-time behavior and does not consider training-time randomness or detailed semantic categorization of error types, which are complementary to the perspective developed here.

The proposed evaluation framework naturally extends to several directions. Applying sample-level and factor-level analysis to a broader range of tasks, including long-horizon reasoning and structured prediction, may reveal richer non-determinism patterns. Our interaction analysis covers a single CFG $\times$ Steps grid on LLaDA-1.5/HumanEval, and the fixed-protocol repetitions cover one backbone, two tasks, and ten runs per mode; other interactions, such as precision $\times$ hardware, remain untested. In three historical grids, the harness batch size also varies within the sweep (Appendix B). The empirical DLM evidence covers two checkpoints from the LLaDA family; independently developed DLM families remain to be tested, and the autoregressive results in Appendix E provide only cross-paradigm context. Beyond diffusion language models, the same methodology can be applied to a wider set of model backbones and generative paradigms to assess the generality of configuration-induced variability. Finally, jointly studying training-time and inference-time sources of variability may further improve the robustness and interpretability of evaluation protocols.

## Acknowledgments

This work made use of the High Performance Computing Resource in the Core Facility for Advanced Research Computing at Case Western Reserve University. This work was supported in part by NSF CCF-2200255, NSF CCF-2006780, NSF IIS-2027667, NIH U01AG073323, NIH R01HG009658, NIH 1R01HL159170-01A1, as well as by the Clinical and Translational Science Collaborative of Cleveland, which is funded by the National Institutes of Health, National Center for Advancing Translational Sciences, through the Clinical and Translational Science Award UL1TR002548.

## References

- Arora et al. (2024) Chetan Arora, Ahnaf Ibn Sayeed, Sherlock Licorish, Fanyu Wang, and Christoph Treude. 2024. Optimizing large language model hyperparameters for code generation. _arXiv preprint arXiv:2408.10577_.
- Austin et al. (2021a) Jacob Austin, Daniel D Johnson, Jonathan Ho, Daniel Tarlow, and Rianne Van Den Berg. 2021a. Structured denoising diffusion models in discrete state-spaces. _Advances in neural information processing systems_, 34:17981–17993.
- Austin et al. (2021b) Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, et al. 2021b. Program synthesis with large language models. _arXiv preprint arXiv:2108.07732_.
- Bai et al. (2023) Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, et al. 2023. Qwen technical report. _arXiv preprint arXiv:2309.16609_.
- Bi et al. (2024) Xiao Bi, Deli Chen, Guanting Chen, Shanhuang Chen, Damai Dai, Chengqi Deng, Honghui Ding, Kai Dong, Qiushi Du, Zhe Fu, et al. 2024. Deepseek llm: Scaling open-source language models with longtermism. _arXiv preprint arXiv:2401.02954_.
- Bisk et al. (2020) Yonatan Bisk, Rowan Zellers, Jianfeng Gao, Yejin Choi, et al. 2020. Piqa: Reasoning about physical commonsense in natural language. In _Proceedings of the AAAI conference on artificial intelligence_, volume 34, pages 7432–7439.
- Brown et al. (2020) Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. 2020. Language models are few-shot learners. _Advances in neural information processing systems_, 33:1877–1901.
- Bui et al. (2025) Nghia Tuan Bui, Guergana K Savova, and Lijing Wang. 2025. Assessing the macro and micro effects of random seeds on fine-tuning large language models. In _Proceedings of the 14th International Joint Conference on Natural Language Processing and the 4th Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics_, pages 41–46.
- Chang et al. (2024) Yupeng Chang, Xu Wang, Jindong Wang, Yuan Wu, Linyi Yang, Kaijie Zhu, Hao Chen, Xiaoyuan Yi, Cunxiang Wang, Yidong Wang, et al. 2024. A survey on evaluation of large language models. _ACM transactions on intelligent systems and technology_, 15(3):1–45.
- Chen et al. (2021) Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. 2021. Evaluating large language models trained on code. _arXiv preprint arXiv:2107.03374_.
- Cheng et al. (2026) Shuang Cheng, Yihan Bian, Dawei Liu, Yuhua Jiang, Yihao Liu, Linfeng Zhang, Qian Yao, Zhongbo Tian, Wenhai Wang, Qipeng Guo, et al. 2026. Sdar: A synergistic diffusion-autoregression paradigm for scalable sequence generation. In _Findings of the Association for Computational Linguistics: ACL 2026_, pages 22058–22075.
- Clark et al. (2018) Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. 2018. Think you have solved question answering? try arc, the ai2 reasoning challenge. _arXiv preprint arXiv:1803.05457_.
- Dieleman et al. (2022) Sander Dieleman, Laurent Sartran, Arman Roshannai, Nikolay Savinov, Yaroslav Ganin, Pierre H Richemond, Arnaud Doucet, Robin Strudel, Chris Dyer, Conor Durkan, et al. 2022. Continuous diffusion for categorical data. _arXiv preprint arXiv:2211.15089_.
- Donato et al. (2025) Benedetta Donato, Leonardo Mariani, Daniela Micucci, and Oliviero Riganelli. 2025. Studying how configurations impact code generation in llms: The case of chatgpt. In _2025 IEEE/ACM 33rd International Conference on Program Comprehension (ICPC)_, pages 442–453. IEEE.
- Dror et al. (2018) Rotem Dror, Gili Baumer, Segev Shlomov, and Roi Reichart. 2018. The hitchhiker’s guide to testing statistical significance in natural language processing. In _Proceedings of the 56th annual meeting of the association for computational linguistics (volume 1: Long papers)_, pages 1383–1392.
- Gat et al. (2024) Itai Gat, Tal Remez, Neta Shaul, Felix Kreuk, Ricky TQ Chen, Gabriel Synnaeve, Yossi Adi, and Yaron Lipman. 2024. Discrete flow matching. _Advances in Neural Information Processing Systems_, 37:133345–133385.
- Gong et al. (2022) Shansan Gong, Mukai Li, Jiangtao Feng, Zhiyong Wu, and LingPeng Kong. 2022. Diffuseq: Sequence to sequence text generation with diffusion models. _arXiv preprint arXiv:2210.08933_.
- Gong et al. (2026) Shansan Gong, Ruixiang Zhang, Huangjie Zheng, Jiatao Gu, Navdeep Jaitly, Lingpeng Kong, and Yizhe Zhang. 2026. Diffucoder: Understanding and improving masked diffusion models for code generation. In _International Conference on Learning Representations_, volume 2026, pages 15723–15750.
- Han et al. (2023) Xiaochuang Han, Sachin Kumar, and Yulia Tsvetkov. 2023. Ssd-lm: Semi-autoregressive simplex-based diffusion language model for text generation and modular control. In _Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 11575–11596.
- He and Lab (2025) Horace He and Thinking Machines Lab. 2025. Defeating nondeterminism in llm inference. _Thinking Machines Lab: Connectionism_.
- He et al. (2023) Zhengfu He, Tianxiang Sun, Qiong Tang, Kuanning Wang, Xuan-Jing Huang, and Xipeng Qiu. 2023. Diffusionbert: Improving generative masked language models with diffusion models. In _Proceedings of the 61st annual meeting of the association for computational linguistics (volume 1: Long papers)_, pages 4521–4534.
- Klishevich et al. (2025) Eugene Klishevich, Yegor Denisov-Blanch, Simon Obstbaum, Igor Ciobanu, and Michal Kosinski. 2025. Measuring determinism in large language models for software code review. _arXiv preprint arXiv:2502.20747_.
- Koo and Li (2016) Terry K Koo and Mae Y Li. 2016. A guideline of selecting and reporting intraclass correlation coefficients for reliability research. _Journal of chiropractic medicine_, 15(2):155–163.
- Labs et al. (2025) Inception Labs, Samar Khanna, Siddhant Kharbanda, Shufan Li, Harshit Varma, Eric Wang, Sawyer Birnbaum, Ziyang Luo, Yanis Miraoui, Akash Palrecha, et al. 2025. Mercury: Ultra-fast language models based on diffusion. _arXiv preprint arXiv:2506.17298_.
- Li et al. (2026) Shufan Li, Jiuxiang Gu, Kangning Liu, Zhe Lin, Zijun Wei, Aditya Grover, and Jason Kuen. 2026. Lavida-o: Elastic large masked diffusion models for unified multimodal understanding and generation. In _International Conference on Learning Representations_, volume 2026, pages 50571–50603.
- Li et al. (2025) Tianyi Li, Mingda Chen, Bowei Guo, and Zhiqiang Shen. 2025. A survey on diffusion language models. _arXiv preprint arXiv:2508.10875_.
- Li et al. (2022) Xiang Li, John Thickstun, Ishaan Gulrajani, Percy S Liang, and Tatsunori B Hashimoto. 2022. Diffusion-lm improves controllable text generation. _Advances in neural information processing systems_, 35:4328–4343.
- Liang et al. (2022) Percy Liang, Rishi Bommasani, Tony Lee, Dimitris Tsipras, Dilara Soylu, Michihiro Yasunaga, Yian Zhang, Deepak Narayanan, Yuhuai Wu, Ananya Kumar, et al. 2022. Holistic evaluation of language models. _arXiv preprint arXiv:2211.09110_.
- Liu et al. (2023) Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. 2023. Is your code generated by chatgpt really correct? rigorous evaluation of large language models for code generation. _Advances in neural information processing systems_, 36:21558–21572.
- Liu et al. (2026a) Jingyu Liu, Xin Dong, Zhifan Ye, Rishabh Mehta, Yonggan Fu, Vartika Singh, Ce Zhang, and Pavlo Molchanov. 2026a. Tidar: Think in diffusion, talk in autoregression. _Proceedings of Machine Learning and Systems_, 8:748–762.
- Liu et al. (2026b) Xiaoran Liu, Yuerong Song, Zhigeng Liu, Zengfeng Huang, Qipeng Guo, Ziwei He, and Xipeng Qiu. 2026b. Longllada: Unlocking long context capabilities in diffusion llms. In _Proceedings of the AAAI Conference on Artificial Intelligence_, volume 40, pages 32186–32194.
- Liu et al. (2025) Yangzhou Liu, Yue Cao, Hao Li, Gen Luo, Zhe Chen, Weiyun Wang, Xiaobo Liang, Biqing Qi, Lijun Wu, Changyao Tian, et al. 2025. Sequential diffusion language models. _arXiv preprint arXiv:2509.24007_.
- Lovelace et al. (2023) Justin Lovelace, Varsha Kishore, Chao Wan, Eliot Shekhtman, and Kilian Q Weinberger. 2023. Latent diffusion for language generation. _Advances in Neural Information Processing Systems_, 36:56998–57025.
- Mahabadi et al. (2024) Rabeeh Karimi Mahabadi, Hamish Ivison, Jaesung Tae, James Henderson, Iz Beltagy, Matthew E Peters, and Arman Cohan. 2024. Tess: Text-to-text self-conditioned simplex diffusion. In _Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 2347–2361.
- Mehrabi et al. (2021) Ninareh Mehrabi, Fred Morstatter, Nripsuta Saxena, Kristina Lerman, and Aram Galstyan. 2021. A survey on bias and fairness in machine learning. _ACM computing surveys (CSUR)_, 54(6):1–35.
- Nie et al. (2026) Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, and Chongxuan Li. 2026. Large language diffusion models. _Advances in Neural Information Processing Systems_, 38:50608–50646.
- Ouyang et al. (2025) Shuyin Ouyang, Jie M Zhang, Mark Harman, and Meng Wang. 2025. An empirical study of the non-determinism of chatgpt in code generation. _ACM Transactions on Software Engineering and Methodology_, 34(2):1–28.
- Ribeiro et al. (2020) Marco Tulio Ribeiro, Tongshuang Wu, Carlos Guestrin, and Sameer Singh. 2020. Beyond accuracy: Behavioral testing of nlp models with checklist. In _Proceedings of the 58th annual meeting of the association for computational linguistics_, pages 4902–4912.
- Roziere et al. (2023) Baptiste Roziere, Jonas Gehring, Fabian Gloeckle, Sten Sootla, Itai Gat, Xiaoqing Ellen Tan, Yossi Adi, Jingyu Liu, Romain Sauvestre, Tal Remez, et al. 2023. Code llama: Open foundation models for code. _arXiv preprint arXiv:2308.12950_.
- Sahoo et al. (2024) Subham S Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T Chiu, Alexander Rush, and Volodymyr Kuleshov. 2024. Simple and effective masked diffusion language models. _Advances in Neural Information Processing Systems_, 37:130136–130184.
- Sakaguchi et al. (2021) Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. 2021. Winogrande: An adversarial winograd schema challenge at scale. _Communications of the ACM_, 64(9):99–106.
- Sculley et al. (2015) David Sculley, Gary Holt, Daniel Golovin, Eugene Davydov, Todd Phillips, Dietmar Ebner, Vinay Chaudhary, Michael Young, Jean-Francois Crespo, and Dan Dennison. 2015. Hidden technical debt in machine learning systems. _Advances in neural information processing systems_, 28.
- Searle et al. (2009) Shayle R Searle, George Casella, and Charles E McCulloch. 2009. _Variance components_. John Wiley & Sons.
- Shanmugavelu et al. (2024) Sanjif Shanmugavelu, Mathieu Taillefumier, Christopher Culver, Oscar Hernandez, Mark Coletti, and Ada Sedova. 2024. Impacts of floating-point non-associativity on reproducibility for hpc and deep learning applications. In _SC24-W: Workshops of the International Conference for High Performance Computing, Networking, Storage and Analysis_, pages 170–179. IEEE.
- Tae et al. (2025) Jaesung Tae, Hamish Ivison, Sachin Kumar, and Arman Cohan. 2025. Tess 2: A large-scale generalist diffusion language model. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 21171–21188.
- Touvron et al. (2023) Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. 2023. Llama 2: Open foundation and fine-tuned chat models. _arXiv preprint arXiv:2307.09288_.
- Wang and Wang (2025) Julian Junyan Wang and Victor Xiaoqi Wang. 2025. Assessing consistency and reproducibility in the outputs of large language models: Evidence across diverse finance and accounting tasks. _arXiv preprint arXiv:2503.16974_.
- Xin et al. (2025) Yi Xin, Qi Qin, Siqi Luo, Kaiwen Zhu, Juncheng Yan, Yan Tai, Jiayi Lei, Yuewen Cao, Keqi Wang, Yibin Wang, et al. 2025. Lumina-dimoo: An omni diffusion large language model for multi-modal generation and understanding. _arXiv preprint arXiv:2510.06308_.
- Yang et al. (2024) An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jingren Zhou, Junyang Lin, Kai Dang, and 22 others. 2024. Qwen2.5 technical report. _arXiv preprint arXiv:2412.15115_.
- Yang et al. (2026) Ling Yang, Ye Tian, Bowen Li, Xinchen Zhang, Ke Shen, Yunhai Tong, and Mengdi Wang. 2026. Mmada: Multimodal large diffusion language models. _Advances in Neural Information Processing Systems_, 38:138867–138907.
- Ye et al. (2025) Jiacheng Ye, Zhihui Xie, Lin Zheng, Jiahui Gao, Zirui Wu, Xin Jiang, Zhenguo Li, and Lingpeng Kong. 2025. Dream 7b: Diffusion large language models. _arXiv preprint arXiv:2508.15487_.
- You et al. (2026) Zebin You, Shen Nie, Xiaolu Zhang, Jun Zhou, Zhiwu Lu, Ji-Rong Wen, and Chongxuan Li. 2026. Llada-v: Large language diffusion models with visual instruction tuning. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_, pages 10093–10105.
- Yu (2023) Boyang Yu. 2023. Benchmarking large language model volatility. _arXiv preprint arXiv:2311.15180_.
- Yu et al. (2025) Runpeng Yu, Xinyin Ma, and Xinchao Wang. 2025. Dimple: Discrete diffusion multimodal large language model with parallel decoding. _arXiv preprint arXiv:2505.16990_.
- Yuan et al. (2022) Hongyi Yuan, Zheng Yuan, Chuanqi Tan, Fei Huang, and Songfang Huang. 2022. Seqdiffuseq: Text diffusion with encoder-decoder transformers. _arXiv preprint arXiv:2212.10325_.
- Yuan et al. (2026) Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. 2026. Understanding and mitigating numerical sources of nondeterminism in llm inference. _Advances in Neural Information Processing Systems_, 38:169819–169851.
- Yuan et al. (2025) Jiayi Yuan, Jiamu Zhang, Andrew Wen, and Xia Hu. 2025. The science of evaluating foundation models. _arXiv preprint arXiv:2502.09670_.
- Zeng et al. (2025) Qiuhai Zeng, Claire Jin, Xinyue Wang, Yuhan Zheng, and Qunhua Li. 2025. Airepr: An analyst-inspector framework for evaluating reproducibility of llms in data science. _arXiv preprint arXiv:2502.16395_.
- Zhang et al. (2026) Wenbo Zhang, Hengrui Cai, and Wenyu Chen. 2026. Beyond the singular: Revealing the value of multiple generations in benchmark evaluation. In _Findings of the Association for Computational Linguistics: ACL 2026_, pages 10033–10043.
- Zhu et al. (2026) Fengqi Zhu, Rongzhen Wang, Shen Nie, Xiaolu Zhang, Chunwei Wu, Jun Zhou, Yankai Lin, Ji-Rong Wen, and Chongxuan Li. 2026. Llada 1.5: Variance-reduced preference optimization for large language diffusion models. In _Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 11425–11460.

## Appendix A Detailed Description of Datasets

This section provides detailed descriptions of the datasets used in our experiments.

- •

**PIQA** Bisk et al. (2020) (Footnote 2: `https://huggingface.co/datasets/ybisk/piqa`): A multiple-choice question answering benchmark focused on physical commonsense reasoning. Each instance presents a goal description and two candidate solutions, only one of which is physically plausible.

- •

**WinoGrande** Sakaguchi et al. (2021) (Footnote 3: `https://huggingface.co/datasets/allenai/winogrande`): A large-scale adversarial dataset for commonsense reasoning based on pronoun resolution, constructed to reduce annotation artifacts and spurious correlations.

- •

**ARC-Challenge** Clark et al. (2018) (Footnote 4: `https://huggingface.co/datasets/allenai/ai2_arc`): The more difficult subset of the AI2 Reasoning Challenge, consisting of grade-school science exam questions that typically require multi-step reasoning beyond surface pattern matching.

- •

**HumanEval** Chen et al. (2021) (Footnote 5: `https://huggingface.co/datasets/openai/openai_humaneval`): A code generation benchmark composed of Python programming problems. Model outputs are evaluated based on functional correctness using hidden unit tests.

- •

**MBPP** Austin et al. (2021b) (Footnote 6: `https://huggingface.co/datasets/google-research-datasets/mbpp`): The Mostly Basic Programming Problems dataset, which includes a larger collection of programming tasks with varying difficulty levels. Similar to HumanEval, evaluation is based on execution against unit tests.

## Appendix B Configuration Details

This section provides additional details on the inference-time configurations considered in our experiments, and places them in the context of prior findings on hyperparameter and system-level effects. Previous work has shown that hyperparameters and execution-related choices can substantially influence model behavior, often in ways that are difficult to predict or diagnose Sculley et al. (2015); Arora et al. (2024); Donato et al. (2025). In large-scale models, sources of variability such as random seeds, numerical precision, hardware platforms, and software stacks have been shown to introduce measurable differences in inference outcomes, even when training and evaluation pipelines are otherwise identical Shanmugavelu et al. (2024); Yuan et al. (2026).

Motivated by these observations, our experimental design explicitly varies a set of inference-time configuration factors spanning both model-related and system-related sources of variability. Model-related factors include classifier-free guidance (CFG) scale, diffusion steps, and Monte Carlo (MC) sampling, which directly affect the stochastic diffusion inference process. System-related factors include numerical precision, GPU type, and the batch size used for MC sampling, which influence numerical execution and parallelism during inference.

For each factor, we evaluate multiple concrete settings while holding all other factors fixed by design. This controlled design is intended to isolate the effect of individual factors and to compare variability arising from differences between factors versus sensitivity to specific settings within the same factor. Unlike most prior studies that examine individual configuration choices in isolation or focus on aggregate performance differences across runs, our setup enables a unified, variance-based comparison of multiple configuration classes on the evaluated grid. Detailed lists of factors, settings, and implementation choices are provided below.

##### General Protocol.

All experiments focus on inference-time variability. For each factor under study, we vary its settings while holding all other factors fixed to a common reference configuration by design. This one-factor-at-a-time design is intended to isolate the effect of each factor within a task, rather than enabling direct cross-task comparison across heterogeneous factor sets. No hyperparameter tuning is performed for performance optimization; all configurations are evaluated under the same protocol to assess stability rather than peak accuracy.

### B.1 Model-Related Factors

_Classifier-Free Guidance (CFG)._ We vary the guidance scale applied during diffusion inference, which controls the trade-off between conditional fidelity and generation diversity. All other inference parameters are held fixed by design when varying CFG. We evaluate guidance scales of 0, 0.5, 1.0, 1.5, and 2.0.

_Diffusion Steps._ We vary the total number of denoising steps used during inference. This affects convergence behavior and generation quality but does not alter the model parameters. For code generation datasets, we evaluate step counts of 64, 128, 256, and 512. In addition, for LLaDA we also include 1024 steps, while this setting is not evaluated for LLaDA-1.5, as its original paper does not recommend using more than 512 steps.

_Monte Carlo (MC) Sampling._ MC sampling refers to repeating the diffusion inference process multiple times with different random seeds and aggregating predictions. The MC setting controls the number of independent samples used for aggregation, while the aggregation rule itself is fixed across experiments. For question answering datasets, we evaluate MC sizes of 8, 16, 32, 64, 128, and 256.

### B.2 System-Related Factors

_Numerical Precision._ We evaluate inference under three numerical precision settings (FP16, BF16, and INT8), while keeping model weights and inference logic unchanged. The saved configurations of these sweeps do not jointly record the weight and confidence-computation dtypes for every cell, so we do not retrospectively claim that all softmax computations used FP32; the experiments in Appendix H record both dtypes explicitly.

_GPU Type._ We compare inference results across two GPU architectures, using four H100 GPUs and four A100 GPUs. The intended configuration specifies CUDA 12.3 and Python 3.10.18, but the saved result files do not record these fields for every run. These sweeps probe system-induced changes, not same-condition kernel non-determinism.

_Batch Size for MC Sampling._ Batch size refers to the number of Monte Carlo (MC) samples processed concurrently during inference. This parameter affects execution order and numerical behavior but does not change the total number of MC samples aggregated for prediction. For question answering datasets, we evaluate batch sizes of 1, 4, 8, 16, and 32.

##### Reproducibility.

Unless explicitly varied as part of a factor, random seeds, software versions, and decoding logic are held fixed by design. However, the historical result files do not jointly record every execution field (e.g., seed, confidence dtype, and remasking policy) for every cell. We report only documented provenance, do not infer missing fields, and treat the sweeps as descriptive matched-output evidence of configuration sensitivity. The experiments in Appendix H follow a fully recorded protocol. In three historical grids (LLaDA on HumanEval under CFG and under diffusion steps, and LLaDA on MBPP under GPU type), the recorded harness batch size also differs across cells (1 versus 32), so differences in these grids cannot be attributed to the named factor alone.

##### Matched-item metric computation.

Algorithm 1 summarizes how the matched-item quantities in Tables 2 and 3 and their bootstrap intervals are computed for one model–dataset–factor grid.

**Algorithm 1** Matched-item metrics for one factor grid

1: configurations $\mathcal{C}$ of one factor; outputs of each $c\in\mathcal{C}$ keyed by item

2: $\mathcal{I}\leftarrow\bigcap_{c\in\mathcal{C}}\mathcal{I}_{c}$ $\triangleright$ match by document hash, else dataset and document ID

3: build $Z=(z_{i,c})$ and $\hat{Y}=(\hat{y}_{i,c})$ for $i\in\mathcal{I}$, $c\in\mathcal{C}$; $N\leftarrow|\mathcal{I}|$, $C\leftarrow|\mathcal{C}|$

4: $a_{c}\leftarrow\frac{1}{N}\sum_{i}z_{i,c}$; $\bar{a},s_{a}\leftarrow$ mean and SD (ddof$=1$) of $\{a_{c}\}$

5: $V_{\mathrm{item}}\leftarrow\frac{1}{N}\sum_{i}\mathrm{Var}_{c}(z_{i,c})$ $\triangleright$ ddof$=0$

6: $\mathrm{Std}_{x}\leftarrow$ SD (ddof$=1$) of $\{\bar{z}_{i}\}$, where $\bar{z}_{i}=\frac{1}{C}\sum_{c}z_{i,c}$

7: $D_{\mathrm{corr}},D_{\mathrm{out}}\leftarrow$ mean fraction of unequal pairs $c<c^{\prime}$ in $Z$, $\hat{Y}$

8: **for** $b=1,\dots,1000$ **do**

9:   draw $N$ items from $\mathcal{I}$ with replacement, keeping each item’s full rows of $Z$ and $\hat{Y}$

10:   recompute $V_{\mathrm{item}}^{(b)},D_{\mathrm{corr}}^{(b)},D_{\mathrm{out}}^{(b)}$

11: **end** **for**

12: **return** point estimates and the 2.5th/97.5th percentiles of the replicates

## Appendix C Additional Visualizations

Figure 3: Dataset-level and sample-level Std for each factor, dataset, and backbone. Dataset-level bars are the standard deviation of aggregate scores across the evaluated configurations ($s_{a}$); sample-level bars are the cross-item standard deviation of configuration-averaged correctness ($\mathrm{Std}_{x}$; Section 3.2), which reflects heterogeneity across items rather than within-item change across configurations. Results are shown for both LLaDA and LLaDA-1.5 on question answering and code generation tasks.

Figure 4: Dataset-level and sample-level SE for each factor, dataset, and backbone, computed as $s_{a}/\sqrt{C}$ and $\mathrm{Std}_{x}/\sqrt{N}$, respectively. Both are descriptive summaries of the quantities in Figure 3; they do not quantify the reliability of a factor effect, matched-item instability, or fixed-protocol reproducibility.

Figure 3 shows the dataset-level and cross-item standard deviations for each factor.

Figure 4 reports the corresponding standard errors. Because they divide the same standard deviations by the square root of the number of configurations or items, they are descriptive and are not used as evidence of matched-item instability; the bootstrap intervals in Tables 2 and 3 quantify item-sampling uncertainty instead.

## Appendix D Case Studies of Sample-Level Non-Determinism

Table 5 presents additional qualitative examples illustrating sample-level non-determinism induced by Monte Carlo (MC) sampling. For both questions, varying the number of MC samples leads to different predicted answers for the same input, despite all configurations being evaluated under the same model backbone and task setting. Importantly, these configurations contribute identically to dataset-level accuracy on these items, yet exhibit markedly different behaviors at the sample level.

In the first example, predictions fluctuate across multiple incorrect options as the MC size increases, indicating that the model’s uncertainty is resolved differently under different sampling budgets. In the second example, predictions alternate between two answer choices, neither of which matches the ground truth, demonstrating that correctness remains consistently incorrect while the specific error mode changes. Such behavior highlights that sample-level non-determinism can arise even in the absence of correctness flips, and that different inference-time configurations may correspond to qualitatively different failure paths.

These case studies reinforce the limitation of dataset-level evaluation: aggregate metrics cannot reveal which inputs are non-deterministic, nor how model errors vary across configurations. By contrast, sample-level analysis exposes both correctness variability and error-mode diversity, providing critical insight into the reliability of diffusion language model predictions under stochastic inference.

| Question                                                                                                        | Answer Options                                                                                                                                                                         | MC=8 | MC=16 | MC=32 | MC=64 | MC=128 | MC=256 | Ground Truth |
| --------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- | ----- | ----- | ----- | ------ | ------ | ------------ |
| Which statement best explains why the lower mantle of Earth is much more rigid and dense than the upper mantle? | A: The lower mantle is older B: The lower mantle is cooler C: The lower mantle is under more pressure D: The lower mantle is farther from the core                                     | D    | A     | B     | B     | B      | B      | C            |
| Which statement is an opinion about the heart?                                                                  | A: The heart moves blood through the body B: The heart helps perform athletic activities C: The heart rate changes during the day D: The heart is composed of different types of cells | A    | A     | D     | D     | D      | A      | B            |

Table 5: Additional examples of sample-level non-determinism under different Monte Carlo (MC) sampling budgets.

| **Backbone**   | **Factor**        | **PIQA** |               |              | **WinoGrande** |               |              | **ARC-Challenge** |               |              |
| -------------- | ----------------- | -------- | ------------- | ------------ | -------------- | ------------- | ------------ | ----------------- | ------------- | ------------ |
|                |                   | Accuracy | Dataset-level | Sample-level | Accuracy       | Dataset-level | Sample-level | Accuracy          | Dataset-level | Sample-level |
| **LLaMA-2-7B** | Precision (Std)   | $0.7818$ | $0.0005$      | $0.4081$     | $0.6967$       | $0.0051$      | $0.4442$     | $0.4266$          | $0.0034$      | $0.4863$     |
|                | Precision (SE)    | $0.7818$ | $0.0003$      | $0.0095$     | $0.6967$       | $0.0029$      | $0.0125$     | $0.4266$          | $0.0020$      | $0.0142$     |
|                | Batch size (Std)  | $0.7817$ | $0.0007$      | $0.4127$     | $0.6938$       | $0.0021$      | $0.4565$     | $0.4232$          | $0.0000$      | $0.4936$     |
|                | Batch size (SE)   | $0.7817$ | $0.0003$      | $0.0096$     | $0.6938$       | $0.0011$      | $0.0128$     | $0.4232$          | $0.0000$      | $0.0144$     |
|                | Temperature (Std) | $0.7824$ | $0.0000$      | $0.4127$     | $0.6930$       | $0.0000$      | $0.4614$     | $0.4232$          | $0.0000$      | $0.4943$     |
|                | Temperature (SE)  | $0.7824$ | $0.0000$      | $0.0096$     | $0.6930$       | $0.0000$      | $0.0130$     | $0.4232$          | $0.0000$      | $0.0144$     |
|                | GPUs (Std)        | $0.7802$ | $0.0031$      | $0.4123$     | $0.6946$       | $0.0022$      | $0.4556$     | $0.4249$          | $0.0024$      | $0.4924$     |
|                | GPUs (SE)         | $0.7802$ | $0.0022$      | $0.0096$     | $0.6946$       | $0.0016$      | $0.0128$     | $0.4249$          | $0.0017$      | $0.0144$     |
| **Qwen2.5-7B** | Precision (Std)   | $0.7876$ | $0.0006$      | $0.4042$     | $0.7285$       | $0.0041$      | $0.4301$     | $0.4807$          | $0.0025$      | $0.4908$     |
|                | Precision (SE)    | $0.7876$ | $0.0004$      | $0.0094$     | $0.7285$       | $0.0024$      | $0.0121$     | $0.4807$          | $0.0014$      | $0.0143$     |
|                | Batch size (Std)  | $0.7871$ | $0.0014$      | $0.4072$     | $0.7301$       | $0.0011$      | $0.4395$     | $0.4814$          | $0.0013$      | $0.4963$     |
|                | Batch size (SE)   | $0.7871$ | $0.0007$      | $0.0095$     | $0.7301$       | $0.0006$      | $0.0123$     | $0.4814$          | $0.0006$      | $0.0145$     |
|                | Temperature (Std) | $0.7873$ | $0.0000$      | $0.4094$     | $0.7309$       | $0.0000$      | $0.4437$     | $0.4821$          | $0.0000$      | $0.4999$     |
|                | Temperature (SE)  | $0.7873$ | $0.0000$      | $0.0095$     | $0.7309$       | $0.0000$      | $0.0125$     | $0.4821$          | $0.0000$      | $0.0146$     |
|                | GPUs (Std)        | $0.7873$ | $0.0000$      | $0.4077$     | $0.7313$       | $0.0006$      | $0.4388$     | $0.4804$          | $0.0024$      | $0.4973$     |
|                | GPUs (SE)         | $0.7873$ | $0.0000$      | $0.0095$     | $0.7313$       | $0.0004$      | $0.0123$     | $0.4804$          | $0.0017$      | $0.0145$     |

Table 6: Dataset-level and sample-level evaluation results on question answering datasets for autoregressive language model backbones. For each factor, we report mean accuracy, the standard deviation of aggregate accuracy across configurations (dataset-level Std), and the cross-item standard deviation of configuration-averaged correctness (sample-level Std, $\mathrm{Std}_{x}$ in Section 3.2), which reflects heterogeneity across items rather than within-item change. SE rows divide these by the square root of the number of configurations or items and are descriptive.

| **Backbone**   | **Factor**        | **HumanEval** |               |              | **MBPP** |               |              |
| -------------- | ----------------- | ------------- | ------------- | ------------ | -------- | ------------- | ------------ |
|                |                   | Pass@1        | Dataset-level | Sample-level | Pass@1   | Dataset-level | Sample-level |
| **LLaMA-2-7B** | Precision (Std)   | $0.0650$      | $0.0254$      | $0.1517$     | $0.1940$ | $0.0140$      | $0.3227$     |
|                | Precision (SE)    | $0.0650$      | $0.0147$      | $0.0118$     | $0.1940$ | $0.0081$      | $0.0144$     |
|                | Batch size (Std)  | $0.0549$      | $0.0122$      | $0.1358$     | $0.1935$ | $0.0090$      | $0.3172$     |
|                | Batch size (SE)   | $0.0549$      | $0.0061$      | $0.0106$     | $0.1935$ | $0.0045$      | $0.0142$     |
|                | Temperature (Std) | $0.0732$      | $0.0198$      | $0.1292$     | $0.2076$ | $0.0250$      | $0.3224$     |
|                | Temperature (SE)  | $0.0732$      | $0.0088$      | $0.0101$     | $0.2076$ | $0.0112$      | $0.0144$     |
|                | GPUs (Std)        | $0.0549$      | $0.0259$      | $0.1663$     | $0.2020$ | $0.0028$      | $0.3513$     |
|                | GPUs (SE)         | $0.0549$      | $0.0183$      | $0.0130$     | $0.2020$ | $0.0020$      | $0.0157$     |
| **Qwen2.5-7B** | Precision (Std)   | $0.4695$      | $0.0106$      | $0.4075$     | $0.6000$ | $0.0312$      | $0.4268$     |
|                | Precision (SE)    | $0.4695$      | $0.0061$      | $0.0318$     | $0.6000$ | $0.0180$      | $0.0191$     |
|                | Batch size (Std)  | $0.4665$      | $0.0061$      | $0.3882$     | $0.6125$ | $0.0180$      | $0.4139$     |
|                | Batch size (SE)   | $0.4665$      | $0.0030$      | $0.0303$     | $0.6125$ | $0.0090$      | $0.0185$     |
|                | Temperature (Std) | $0.4439$      | $0.0893$      | $0.3766$     | $0.5736$ | $0.0839$      | $0.3959$     |
|                | Temperature (SE)  | $0.4439$      | $0.0400$      | $0.0294$     | $0.5736$ | $0.0375$      | $0.0177$     |
|                | GPUs (Std)        | $0.4817$      | $0.0259$      | $0.4322$     | $0.6100$ | $0.0113$      | $0.4362$     |
|                | GPUs (SE)         | $0.4817$      | $0.0183$      | $0.0337$     | $0.6100$ | $0.0080$      | $0.0195$     |

Table 7: Dataset-level and sample-level evaluation results on code generation datasets for autoregressive language model backbones. Within each backbone, results follow the same evaluation protocol as in Table 6. For HumanEval, the LLaMA-2-7B rows use CodeLLaMA-2-7B.

| Dataset        | $\sigma^{2}_{\mathrm{between}}$ | $\sigma^{2}_{\mathrm{within}}$ | FVA   |
| -------------- | ------------------------------- | ------------------------------ | ----- |
| **LLaMA-2-7B** |                                 |                                |       |
| PIQA           | 0.000002                        | 0.000001                       | 0.664 |
| WinoGrande     | 0.000009                        | 0.000007                       | 0.559 |
| ARC-Challenge  | 0.000009                        | 0.000003                       | 0.759 |
| HumanEval      | 0.000307                        | 0.000397                       | 0.436 |
| MBPP           | 0.000191                        | 0.000314                       | 0.378 |
| **Qwen2.5-7B** |                                 |                                |       |
| PIQA           | 0.000000                        | 0.000001                       | 0.177 |
| WinoGrande     | 0.000004                        | 0.000004                       | 0.539 |
| ARC-Challenge  | 0.000002                        | 0.000002                       | 0.468 |
| HumanEval      | 0.000885                        | 0.003293                       | 0.212 |
| MBPP           | 0.001345                        | 0.003120                       | 0.301 |

Table 8: Factor Variance Attribution (FVA) across datasets for autoregressive language model backbones. For each backbone, we report the between- and within-factor mean squares ($MS_{B}$, $MS_{W}$; columns labeled $\sigma^{2}_{\mathrm{between}}$ and $\sigma^{2}_{\mathrm{within}}$) and the resulting FVA. Values are relative contrasts conditional on the evaluated grid.

|             | **LLaMA-2-7B** |        |        | **Qwen2.5-7B** |        |        |
| ----------- | -------------- | ------ | ------ | -------------- | ------ | ------ |
| Factor      | Mean           | Std    | SE     | Mean           | Std    | SE     |
| Batch       | 0.4294         | 0.2866 | 0.0641 | 0.6155         | 0.1322 | 0.0296 |
| Temperature | 0.4359         | 0.2779 | 0.0556 | 0.6035         | 0.1466 | 0.0293 |
| GPU         | 0.4313         | 0.2928 | 0.0926 | 0.6181         | 0.1329 | 0.0420 |
| Precision   | 0.4328         | 0.2870 | 0.0741 | 0.6133         | 0.1332 | 0.0344 |

Table 9: Factor-level summary statistics aggregated across datasets for autoregressive language model backbones. For each factor, we report the mean score, standard deviation (Std), and standard error (SE) across settings. Because cells are pooled across datasets, Std mixes between-dataset differences with within-factor sensitivity, and SE is a descriptive summary rather than a sampling interval.

## Appendix E Non-Determinism Analysis on Autoregressive Language Models

To complement our study on diffusion language models, we extend our analysis to autoregressive language models, including LLaMA-2-7B Touvron et al. (2023) and Qwen2.5-7B Yang et al. (2024), as cross-paradigm context. Unlike diffusion models, autoregressive models generate tokens sequentially and are often considered more stable under fixed decoding configurations. (For HumanEval, we use CodeLLaMA-2-7B Roziere et al. (2023) instead of LLaMA-2-7B due to known whitespace handling issues in the tokenizer, which can affect evaluation.)

We follow the same evaluation protocol as in the main paper, measuring both dataset-level performance and sample-level variability across different inference factors. Tables 6 and 7 show that dataset-level variability is relatively small for most factors, especially for QA tasks under deterministic decoding settings. The sample-level columns of these tables use the cross-item reduction ($\mathrm{Std}_{x}$ in Section 3.2) and reflect heterogeneity across items; on their own, they do not show that individual predictions change across settings. Matched-item measures were not computed for these sweeps, so we use them only as cross-paradigm context, not as matched-item evidence or as validation on another DLM family.

The Factor Variance Attribution results in Table 8 provide a complementary view. Although the absolute variance is very small compared to diffusion models, QA tasks tend to have higher FVA values than code generation tasks. Because FVA is a relative, grid-dependent contrast, these values must be read together with the small absolute variation. Table 9 further shows that mean performance is very similar across factors, with only small differences in aggregate scores. This table pools cells across datasets and is descriptive.

These sweeps show that aggregate scores of autoregressive models also vary across configurations: for example, the Qwen2.5 temperature sweep yields an aggregate-score SD of $0.0893$ on HumanEval and $0.0839$ on MBPP (Table 7). They do not substitute for validation on an independently developed DLM family and are not corrected matched-item evidence.

| **Dataset**   | **Base** | **Alt** | $\boldsymbol{\Delta}$**FVA** | $\boldsymbol{\Delta\eta^{2}}$ | **Cells** |
| ------------- | -------- | ------- | ---------------------------- | ----------------------------- | --------- |
| PIQA          | 0.5630   | 0.5669  | +0.0039                      | $-$0.0081                     | 21/22     |
| WinoGrande    | 0.5382   | 0.5323  | $-$0.0059                    | $-$0.0041                     | 21/21     |
| ARC-Challenge | 0.6190   | 0.5986  | $-$0.0203                    | $-$0.0290                     | 21/22     |
| HumanEval     | 0.7877   | 0.7972  | +0.0095                      | +0.0145                       | 15/15     |
| MBPP          | 0.7726   | 0.7507  | $-$0.0218                    | $-$0.0299                     | 15/15     |

Table 10: Limited sensitivity check of FVA to factor ranges and value selections (LLaDA). “Base” is the evaluated grid; “Alt” expands factor ranges (e.g., scaling CFG) and uses alternative values (e.g., diffusion steps). $\Delta$ is Alt $-$ Base for FVA and for observed-grid $\eta^{2}$; the last column gives the number of factor–setting cells. For ARC-Challenge and PIQA, the cell count also changes, so the difference combines range/value and setting-weight changes. No independent LLaDA-1.5 Alt grid is available.

## Appendix F Sensitivity Analysis of FVA to Factor Ranges and Value Choices

To further examine the design sensitivity of FVA, we perform a sensitivity analysis by varying both factor ranges and specific value selections. Concretely, we compare the original configuration (“base settings”) with an alternative configuration where: (1) factor ranges are expanded (e.g., scaling CFG values by a factor of 2), and (2) different discrete values are chosen within the same range (e.g., alternative diffusion step counts). Table 10 summarizes the results. Table 11 additionally gives the pooled factor-level summary of aggregate scores.

**Obs. 1.** Across the five LLaDA datasets, the Base–Alt changes are small (largest absolute change $0.0218$ in FVA and $0.0299$ in $\eta^{2}$, both on MBPP) and show no consistent direction.

**Obs. 2.** This is a limited perturbation rather than a general robustness test: it covers one backbone and two grids, and for ARC-Challenge and PIQA it also changes the number of cells. It does not establish insensitivity to omitted factors, other ranges, or interactions.

**Obs. 3.** Table 12 shows that FVA depends on how settings and factors are weighted: equal-factor summaries range from $0.262$ to $0.569$, equal-level subsampling medians from $0.418$ to $0.682$, and leave-one-factor-out values from $0.196$ to $0.823$. Factor rankings are stable under equal-level subsampling in 9 of 10 cases (median $\rho\geq 0.80$), with LLaDA-1.5/ARC-Challenge as the clear exception ($\rho=0.05$).

These results support FVA as a descriptive summary of the evaluated grid, to be reported together with its design (factors, ranges, setting counts, weights, and reference configuration) and with absolute matched-item measures. They do not establish population-level variance attribution, and we did not fit a mixed-effects variance-component model because the factors and settings are deliberately chosen rather than sampled.

|           | **LLaDA** |        |        | **LLaDA-1.5** |        |        |
| --------- | --------- | ------ | ------ | ------------- | ------ | ------ |
| Factor    | Mean      | Std    | SE     | Mean          | Std    | SE     |
| Batch     | 0.6348    | 0.1453 | 0.0375 | 0.6640        | 0.0975 | 0.0252 |
| CFG       | 0.4886    | 0.2107 | 0.0421 | 0.5098        | 0.2095 | 0.0419 |
| GPU       | 0.5258    | 0.1828 | 0.0578 | 0.5579        | 0.1658 | 0.0524 |
| MC        | 0.6119    | 0.1410 | 0.0332 | 0.6382        | 0.0998 | 0.0235 |
| Precision | 0.5257    | 0.1822 | 0.0470 | 0.5585        | 0.1572 | 0.0406 |
| Steps     | 0.1722    | 0.1337 | 0.0423 | 0.2542        | 0.1207 | 0.0427 |

Table 11: Factor-level summary of aggregate scores pooled across the datasets for which each factor is varied, for two LLaDA-family checkpoints. For each factor, we report the mean, standard deviation (Std), and $\mathrm{Std}/\sqrt{n}$ (SE) over the pooled dataset–setting cells. Because cells come from different datasets, Std mixes between-dataset differences with within-factor sensitivity, and SE is a descriptive summary rather than a sampling interval.

| Dataset       | FVA [95% CI]        | $\eta^{2}$ | $\omega^{2}$ | Equal-factor | Equal-level | LOFO        | $\rho$ |
| ------------- | ------------------- | ---------- | ------------ | ------------ | ----------- | ----------- | ------ |
| **LLaDA**     |                     |            |              |              |             |             |        |
| PIQA          | 0.563 [0.421,0.672] | 0.244      | 0.052        | 0.266        | 0.509       | 0.493–0.605 | 0.90   |
| WinoGrande    | 0.538 [0.337,0.684] | 0.226      | 0.031        | 0.262        | 0.476       | 0.358–0.566 | 0.90   |
| ARC-Challenge | 0.619 [0.421,0.753] | 0.289      | 0.106        | 0.374        | 0.529       | 0.479–0.782 | 0.80   |
| HumanEval     | 0.788 [0.734,0.823] | 0.503      | 0.351        | 0.569        | 0.476       | 0.772–0.795 | 1.00   |
| MBPP          | 0.773 [0.744,0.795] | 0.481      | 0.324        | 0.563        | 0.431       | 0.714–0.823 | 1.00   |
| **LLaDA-1.5** |                     |            |              |              |             |             |        |
| PIQA          | 0.583 [0.437,0.677] | 0.259      | 0.070        | 0.291        | 0.499       | 0.196–0.615 | 0.97   |
| WinoGrande    | 0.635 [0.465,0.740] | 0.304      | 0.124        | 0.369        | 0.418       | 0.626–0.654 | 0.80   |
| ARC-Challenge | 0.765 [0.596,0.846] | 0.449      | 0.301        | 0.516        | 0.682       | 0.643–0.792 | 0.05   |
| HumanEval     | 0.664 [0.589,0.722] | 0.373      | 0.174        | 0.439        | 0.420       | 0.475–0.756 | 1.00   |
| MBPP          | 0.653 [0.589,0.698] | 0.361      | 0.159        | 0.438        | 0.500       | 0.581–0.721 | 0.80   |

Table 12: FVA uncertainty, observed-grid effect sizes, and design sensitivity for each model–dataset grid. FVA is the setting-weighted contrast of Table 4 with its 95% unique-item bootstrap interval; $\eta^{2}$ and $\omega^{2}$ are observed-grid effect sizes. “Equal-factor” weights factors equally; “Equal-level” is the median FVA over random subsamples with the same number of settings per factor; “LOFO” is the range of FVA when one factor is left out; $\rho$ is the median Spearman correlation between the full-grid and subsampled factor rankings by aggregate-score range.

## Appendix G Additional Matched-Item and Choice-Score Diagnostics

Beyond $D_{\mathrm{corr}}$ and $D_{\mathrm{out}}$, Table 13 reports the fraction of configuration pairs whose predictions are both incorrect and differ, the normalized entropy of QA labels across configurations, Fleiss’ $\kappa$ for correctness and predictions, and an item-aware setting partial $\eta^{2}$. For nominal QA labels, Fleiss’ $\kappa$ avoids the arbitrary numerical encoding that an intraclass correlation would require. Because factors and settings are deliberately chosen finite-grid conditions, we do not treat them as sampled random effects or report population variance components. Semantic, code-functional, and mixed-effects comparisons are not available and are not claimed.

##### Where the measures diverge.

These diagnostics broadly support, but do not duplicate, the aggregation gap. (i) On ARC-Challenge, whose items have three to five options, full-output disagreement exceeds correctness disagreement (LLaDA-1.5 under MC: $D_{\mathrm{out}}=0.2232$ versus $D_{\mathrm{corr}}=0.1452$, with $D_{\mathrm{joint}}=0.0780$ and $H_{\mathrm{norm}}=0.2104$), so predictions change beyond correctness flips; on the two-option PIQA and WinoGrande, the two coincide by construction. (ii) High agreement can coexist with non-trivial disagreement: the same grid has $\kappa_{\mathrm{corr}}=0.7095$ and $\kappa_{\mathrm{pred}}=0.7005$. (iii) For code, exact-string agreement is much lower than correctness agreement (LLaDA on HumanEval under CFG: $\kappa_{\mathrm{pred}}=0.067$ versus $\kappa_{\mathrm{corr}}=0.525$), reflecting textual rather than functional variation. (iv) The item-aware partial $\eta^{2}$ can be small (e.g., $0.0067$ for the ARC grid above) even when $D_{\mathrm{corr}}$ is not, because it measures a different quantity. (v) Across the ten model–dataset cases, the Spearman correlation between factor rankings by aggregate-score range and by $D_{\mathrm{out}}$ spans $0.60$–$1.00$: broad correspondence, not equivalence.

##### Choice-score calibration proxies.

Table 14 summarizes calibration proxies computed from the saved option scores. For LLaDA on WinoGrande under CFG, accuracy varies by only $0.0166$, whereas ECE and Brier score vary by $0.1521$ and $0.1258$; the ECE range exceeds the accuracy range in 22 of 30 grids. These are choice-score proxies rather than token-level calibration, and they answer a narrower question than item-level prediction changes.

| Dataset       | Factor           | $D_{\mathrm{joint}}$ | $H_{\mathrm{norm}}$ | $\kappa_{\mathrm{corr}}$ | $\kappa_{\mathrm{pred}}$ | Partial $\eta^{2}$ |
| ------------- | ---------------- | -------------------- | ------------------- | ------------------------ | ------------------------ | ------------------ |
| **LLaDA**     |                  |                      |                     |                          |                          |                    |
| PIQA          | Precision        | 0.0000               | 0.0130              | 0.9758                   | 0.9811                   | 0.0001             |
| PIQA          | Batch Size of MC | 0.0000               | 0.2124              | 0.6787                   | 0.7517                   | 0.0037             |
| PIQA          | CFG              | 0.0000               | 0.1108              | 0.8343                   | 0.8686                   | 0.0014             |
| PIQA          | # of MC          | 0.0000               | 0.3769              | 0.4931                   | 0.5814                   | 0.0152             |
| PIQA          | GPUs             | 0.0000               | 0.0049              | 0.9875                   | 0.9902                   | 0.0005             |
| WinoGrande    | Precision        | 0.0000               | 0.0138              | 0.9744                   | 0.9800                   | 0.0004             |
| WinoGrande    | Batch Size of MC | 0.0000               | 0.2601              | 0.6132                   | 0.6942                   | 0.0029             |
| WinoGrande    | CFG              | 0.0000               | 0.1609              | 0.7610                   | 0.8089                   | 0.0011             |
| WinoGrande    | # of MC          | 0.0000               | 0.4602              | 0.3839                   | 0.4852                   | 0.0161             |
| WinoGrande    | GPUs             | 0.0000               | 0.0063              | 0.9838                   | 0.9874                   | 0.0000             |
| ARC-Challenge | Precision        | 0.0102               | 0.0161              | 0.9735                   | 0.9685                   | 0.0008             |
| ARC-Challenge | Batch Size of MC | 0.0523               | 0.1115              | 0.8450                   | 0.8262                   | 0.0018             |
| ARC-Challenge | CFG              | 0.0474               | 0.1102              | 0.8360                   | 0.8268                   | 0.0013             |
| ARC-Challenge | # of MC          | 0.0782               | 0.1984              | 0.7283                   | 0.7154                   | 0.0082             |
| ARC-Challenge | GPUs             | 0.0034               | 0.0064              | 0.9808                   | 0.9827                   | 0.0007             |
| HumanEval     | Precision        | 0.3598               | –                   | 0.8577                   | 0.5163                   | 0.0012             |
| HumanEval     | CFG              | 0.6220               | –                   | 0.5251                   | 0.0675                   | 0.0202             |
| HumanEval     | GPUs             | 0.2561               | –                   | 0.9313                   | 0.6629                   | 0.0305             |
| HumanEval     | Steps            | 0.7348               | –                   | 0.3483                   | 0.0766                   | 0.1867             |
| MBPP          | Precision        | 0.2793               | –                   | 0.8473                   | 0.5200                   | 0.0019             |
| MBPP          | CFG              | 0.5940               | –                   | 0.4383                   | 0.0118                   | 0.0524             |
| MBPP          | GPUs             | 0.1880               | –                   | 0.9041                   | 0.6614                   | 0.0001             |
| MBPP          | Steps            | 0.6730               | –                   | 0.2927                   | 0.0607                   | 0.2156             |
| **LLaDA-1.5** |                  |                      |                     |                          |                          |                    |
| PIQA          | Precision        | 0.0000               | 0.0085              | 0.9836                   | 0.9877                   | 0.0001             |
| PIQA          | Batch Size of MC | 0.0000               | 0.2106              | 0.6774                   | 0.7543                   | 0.0054             |
| PIQA          | CFG              | 0.0000               | 0.1167              | 0.8197                   | 0.8622                   | 0.0006             |
| PIQA          | # of MC          | 0.0000               | 0.3894              | 0.4682                   | 0.5678                   | 0.0165             |
| PIQA          | GPUs             | 0.0000               | 0.0082              | 0.9783                   | 0.9837                   | 0.0000             |
| WinoGrande    | Precision        | 0.0000               | 0.0261              | 0.9530                   | 0.9621                   | 0.0009             |
| WinoGrande    | Batch Size of MC | 0.0000               | 0.2753              | 0.6042                   | 0.6773                   | 0.0022             |
| WinoGrande    | CFG              | 0.0000               | 0.1602              | 0.7745                   | 0.8116                   | 0.0035             |
| WinoGrande    | # of MC          | 0.0000               | 0.4644              | 0.3945                   | 0.4805                   | 0.0103             |
| WinoGrande    | GPUs             | 0.0000               | 0.0253              | 0.9367                   | 0.9494                   | 0.0001             |
| ARC-Challenge | Precision        | 0.0068               | 0.0113              | 0.9806                   | 0.9779                   | 0.0013             |
| ARC-Challenge | Batch Size of MC | 0.0462               | 0.1207              | 0.8163                   | 0.8152                   | 0.0010             |
| ARC-Challenge | CFG              | 0.0393               | 0.0946              | 0.8592                   | 0.8529                   | 0.0028             |
| ARC-Challenge | # of MC          | 0.0780               | 0.2104              | 0.7095                   | 0.7005                   | 0.0067             |
| ARC-Challenge | GPUs             | 0.0009               | 0.0029              | 0.9897                   | 0.9920                   | 0.0023             |
| HumanEval     | Precision        | 0.2886               | –                   | 0.8152                   | 0.4776                   | 0.0086             |
| HumanEval     | CFG              | 0.6171               | –                   | 0.4861                   | 0.0796                   | 0.1250             |
| HumanEval     | GPUs             | 0.3171               | –                   | 0.7925                   | 0.4488                   | 0.0137             |
| HumanEval     | Steps            | 0.6209               | –                   | 0.3607                   | 0.0998                   | 0.1699             |
| MBPP          | Precision        | 0.2213               | –                   | 0.8959                   | 0.6568                   | 0.0031             |
| MBPP          | CFG              | 0.5768               | –                   | 0.5162                   | 0.0366                   | 0.0645             |
| MBPP          | GPUs             | 0.2580               | –                   | 0.8997                   | 0.6054                   | 0.0213             |
| MBPP          | Steps            | 0.5927               | –                   | 0.4875                   | 0.1114                   | 0.1379             |

Table 13: Additional matched-item diagnostics for every model–dataset–factor grid. $D_{\mathrm{joint}}$ is the fraction of configuration pairs whose predictions are both incorrect and differ; $H_{\mathrm{norm}}$ is the normalized entropy of QA labels across configurations; $\kappa_{\mathrm{corr}}$ and $\kappa_{\mathrm{pred}}$ are Fleiss’ $\kappa$ for correctness and predictions; and partial $\eta^{2}$ is the item-aware setting effect size. For code, $D_{\mathrm{joint}}$ and $\kappa_{\mathrm{pred}}$ compare exact filtered candidate strings and do not measure functional or semantic agreement, and $H_{\mathrm{norm}}$ is not defined.

| Dataset       | Factor           | Accuracy range | ECE range | Brier range | Confidence range |
| ------------- | ---------------- | -------------- | --------- | ----------- | ---------------- |
| **LLaDA**     |                  |                |           |             |                  |
| PIQA          | Precision        | 0.0011         | 0.0010    | 0.0001      | 0.0002           |
| PIQA          | Batch Size of MC | 0.0370         | 0.0402    | 0.0738      | 0.0052           |
| PIQA          | CFG              | 0.0158         | 0.0420    | 0.0612      | 0.0371           |
| PIQA          | # of MC          | 0.1055         | 0.1179    | 0.2155      | 0.0157           |
| PIQA          | GPUs             | 0.0016         | 0.0012    | 0.0006      | 0.0004           |
| WinoGrande    | Precision        | 0.0024         | 0.0050    | 0.0005      | 0.0004           |
| WinoGrande    | Batch Size of MC | 0.0387         | 0.0488    | 0.0600      | 0.0131           |
| WinoGrande    | CFG              | 0.0166         | 0.1521    | 0.1258      | 0.1394           |
| WinoGrande    | # of MC          | 0.1200         | 0.1825    | 0.2354      | 0.0681           |
| WinoGrande    | GPUs             | 0.0000         | 0.0019    | 0.0003      | 0.0002           |
| ARC-Challenge | Precision        | 0.0043         | 0.0041    | 0.0072      | 0.0003           |
| ARC-Challenge | Batch Size of MC | 0.0213         | 0.0229    | 0.0239      | 0.0077           |
| ARC-Challenge | CFG              | 0.0188         | 0.1370    | 0.1315      | 0.1336           |
| ARC-Challenge | # of MC          | 0.0563         | 0.0730    | 0.0997      | 0.0235           |
| ARC-Challenge | GPUs             | 0.0026         | 0.0022    | 0.0025      | 0.0008           |
| **LLaDA-1.5** |                  |                |           |             |                  |
| PIQA          | Precision        | 0.0011         | 0.0004    | 0.0006      | 0.0003           |
| PIQA          | Batch Size of MC | 0.0446         | 0.0506    | 0.0819      | 0.0071           |
| PIQA          | CFG              | 0.0114         | 0.0396    | 0.0430      | 0.0377           |
| PIQA          | # of MC          | 0.1148         | 0.1273    | 0.2382      | 0.0132           |
| PIQA          | GPUs             | 0.0005         | 0.0003    | 0.0002      | 0.0004           |
| WinoGrande    | Precision        | 0.0055         | 0.0056    | 0.0023      | 0.0011           |
| WinoGrande    | Batch Size of MC | 0.0347         | 0.0436    | 0.0578      | 0.0102           |
| WinoGrande    | CFG              | 0.0300         | 0.1521    | 0.1467      | 0.1173           |
| WinoGrande    | # of MC          | 0.0947         | 0.1578    | 0.2242      | 0.0568           |
| WinoGrande    | GPUs             | 0.0016         | 0.0004    | 0.0007      | 0.0012           |
| ARC-Challenge | Precision        | 0.0043         | 0.0045    | 0.0019      | 0.0006           |
| ARC-Challenge | Batch Size of MC | 0.0162         | 0.0151    | 0.0146      | 0.0083           |
| ARC-Challenge | CFG              | 0.0222         | 0.0759    | 0.0697      | 0.0979           |
| ARC-Challenge | # of MC          | 0.0461         | 0.0685    | 0.1261      | 0.0224           |
| ARC-Challenge | GPUs             | 0.0034         | 0.0049    | 0.0033      | 0.0015           |

Table 14: Choice-score calibration proxies on QA. For each grid, we report the range across configurations of accuracy, expected calibration error (ECE), multiclass Brier score, and mean choice confidence. Scores are a softmax over the saved option log-likelihood estimates; they are not token-logit calibration, and token logits and denoising trajectories were not retained.

## Appendix H Fixed-Protocol, Factorial, and Remasking Experiments

##### Protocol.

All experiments in Sections 4.6 and 5.2 use LLaDA-1.5 at checkpoint revision `84346fd (Footnote 7: Full revision hash: 84346fd91ba60252d260022201ad6fc5a3468fb2.)`, BF16 model weights, and an FP32 confidence softmax, and run as four processes on four A100 GPUs. For HumanEval, the model generates a 512-token continuation that starts fully masked and is decoded as 16 consecutive 32-token blocks with a linear transfer schedule; temperature is zero, so candidate tokens are argmax tokens. Low-confidence remasking commits the positions with the highest selected-token probabilities, whereas random remasking ranks positions by Torch-uniform scores. PyTorch deterministic algorithms are enabled. For each run, we record the seeds and random streams, dtypes, world size and evaluation order, backend flags, checkpoint and code revisions, prompts, answer extraction, and the exact launch command. In the fixed-protocol repetitions, PIQA uses CFG $0.5$, an MC budget of $128$, and batch size $8$; HumanEval uses CFG $0$, $512$ steps, low-confidence remasking, and batch size $1$. Identical launches use evaluation seed $1234$, and seed-only launches use seeds $2001$–$2010$. Code correctness is the harness’s whole-task pass flag; per-test execution vectors were not recorded, so exact-string disagreement is not a measure of functional disagreement.

| Task      | Mode      | Score  | Score SD [95% CI]      | $D_{\mathrm{corr}}$ [95% CI] | $D_{\mathrm{out}}$ [95% CI] |
| --------- | --------- | ------ | ---------------------- | ---------------------------- | --------------------------- |
| PIQA      | Identical | 0.7486 | 0.0000 [0.0000,0.0000] | 0.0000 [0.0000,0.0000]       | 0.0000 [0.0000,0.0000]      |
| PIQA      | Seed-only | 0.7503 | 0.0082 [0.0067,0.0131] | 0.1212 [0.1129,0.1305]       | 0.1212 [0.1129,0.1305]      |
| HumanEval | Identical | 0.4146 | 0.0000 [0.0000,0.0000] | 0.0000 [0.0000,0.0000]       | 0.0000 [0.0000,0.0000]      |
| HumanEval | Seed-only | 0.4146 | 0.0000 [0.0000,0.0000] | 0.0000 [0.0000,0.0000]       | 0.0000 [0.0000,0.0000]      |

Table 15: Fixed-protocol repetitions of LLaDA-1.5 (ten launches per mode). Score is mean accuracy (PIQA) or pass@1 (HumanEval); brackets give 95% unique-item bootstrap intervals conditional on the ten runs. For HumanEval, $D_{\mathrm{out}}$ compares exact filtered candidate strings.

|          | Steps $=128$       | Steps $=256$       | Steps $=512$       |
| -------- | ------------------ | ------------------ | ------------------ |
| CFG $=0$ | 0.1890 ($-$0.0264) | 0.3110 ($-$0.0183) | 0.4146 (0.0447)    |
| CFG $=1$ | 0.1037 ($-$0.0142) | 0.2561 (0.0244)    | 0.2622 ($-$0.0102) |
| CFG $=2$ | 0.0610 (0.0407)    | 0.1280 ($-$0.0061) | 0.1402 ($-$0.0346) |

Table 16: HumanEval pass@1 on the $3\times 3$ CFG $\times$ Steps grid for LLaDA-1.5; parentheses give the additive interaction residual of each cell.

| Steps | Low-confidence         | Random                 | $\Delta$                        | $D_{\mathrm{corr}}$    | $D_{\mathrm{out}}$     |
| ----- | ---------------------- | ---------------------- | ------------------------------- | ---------------------- | ---------------------- |
| 128   | 0.1890 [0.1280,0.2439] | 0.0732 [0.0366,0.1099] | $-$0.1159 [$-$0.1707,$-$0.0610] | 0.1402 [0.0915,0.1951] | 0.9695 [0.9451,0.9939] |
| 512   | 0.4146 [0.3354,0.4878] | 0.2073 [0.1524,0.2683] | $-$0.2073 [$-$0.2744,$-$0.1341] | 0.2805 [0.2134,0.3476] | 0.9573 [0.9267,0.9878] |

Table 17: HumanEval pass@1 of LLaDA-1.5 under low-confidence and random remasking. $\Delta$ is random minus low-confidence; $D_{\mathrm{corr}}$ and $D_{\mathrm{out}}$ compare the two policies item by item, with $D_{\mathrm{out}}$ based on exact filtered candidate strings. Brackets give 95% unique-item bootstrap intervals.

## Appendix I Reporting Checklist and Decision Rule

##### Checklist.

We recommend that evaluations of DLMs, and of other models with configurable inference, (i) separate fixed-protocol repetitions, system/execution changes, and deliberate decoding sweeps, and label each experiment accordingly; (ii) prespecify the factors, settings, reference configuration, setting weights, and seeds; (iii) report aggregate scores with their uncertainty together with matched-item correctness and full-output disagreement; (iv) test interactions that are plausible for the comparison being made; and (v) release item-level outputs and configurations where permitted.

##### No universal FVA threshold.

FVA is a relative contrast: it can be high even when the absolute variation is negligible. A universal FVA cutoff for acceptable instability would therefore be misleading.

##### Two-stage decision rule.

_Stage 1._ Before evaluation, fix a tolerance $\tau$ for an absolute measure, such as $D_{\mathrm{corr}}$ or the aggregate-score spread. On the fixed grid, an upper 95% bound below $\tau$ supports stability, a lower bound above $\tau$ supports material instability, and an interval spanning $\tau$ is inconclusive. Instability whose uncertainty is comparable to a claimed improvement, or that could change a model ranking, should be flagged. _Stage 2._ Only when Stage 1 finds material instability should FVA and per-factor measures be used to localize it; FVA does not measure absolute reliability.

##### Illustration.

With an illustrative tolerance $\tau=0.05$ for $D_{\mathrm{corr}}$ (Tables 2 and 3), LLaDA on PIQA is stable under precision changes ($0.0094$ [0.0058, 0.0131]) and shows material instability under CFG changes ($0.0657$ [0.0580, 0.0739]); LLaDA on HumanEval is inconclusive under GPU changes ($0.0305$ [0.0061, 0.0610]). The appropriate tolerance depends on the application and should be fixed before the evaluation.
