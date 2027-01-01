# Evaluating Losslessness in Speculative Decoding Under Finite-Precision Inference

> **Paper metadata**
>
> - **Authors:** Ilya Koziev, Leonid Sinev, Ivan Oseledets
> - **Venue/status:** arXiv preprint, under review
> - **Published:** arXiv 2026-09-14; revision 2026-09-27
> - **Identifier:** arXiv:2609.15504v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2609.15504v2)
> - **Ingest source:** `README/Papers/pdfs/evaluating-losslessness-in-speculative-decoding-under-finite-precision-inference.pdf` ([PDF](https://arxiv.org/pdf/2609.15504))
> - **Source SHA-256:** `9cb8c9541845227d9c899f0dc3e480e52217916e885f18d5195678d619e19189`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Table 2 extends beyond the PDF page boundary. Its task descriptions, prompt counts and mean lengths come from the uncropped text layer of the same PDF. Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [What Must Match for Reproducible Speculative Decoding? Auditing Tokens, Target State, and Draft Trees](./what-must-match-for-reproducible-speculative-decoding-auditing-tokens-target-state.md) — Check reproducibility beyond a one-token or aggregate throughput comparison.
- [Vega-Fafnir: Is Greedy Decoding the Same Decoding? Where Rounding Noise in Speculative Verification Comes From and What Removing It Costs](./vega-fafnir-is-greedy-decoding-the-same-decoding-where-rounding-noise-in-speculative.md) — Check reproducibility beyond a one-token or aggregate throughput comparison.
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](./eagle-speculative-sampling-requires-rethinking-feature-uncertainty.md) — cited in references (arXiv:2401.15077)
- **Papers:** [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](./understanding-and-mitigating-numerical-sources-of-nondeterminism-in-llm-inference.md) — cited in references (DOI 10.52202/085713-5653)

---

# Evaluating Losslessness in Speculative Decoding Under Finite-Precision Inference

Ilya Koziev, Leonid Sinev, Ivan Oseledets

*Lossless speculative decoding is typically defined at the algorithmic level: a speculative procedure proposes multiple tokens and a verification procedure is designed to preserve the output trajectory of an autoregressive reference model exactly. In practical neural inference, however, this guarantee is implemented using finite-precision floating-point computations, and discrete token selection can amplify small numerical differences into divergent generation trajectories. We investigate this distinction using Orthrus, a hybrid autoregressive-diffusion architecture that performs self-drafting and self-verification within a frozen autoregressive backbone, as a representative case study. Across 1,190 prompts from 12 domains, exact trajectory matching under BF16 occurs for only 45% of the authors’ checkpoint generations and 43% of those from our independently trained model. The probability of matching is strongly associated with the response-conditional perplexity of the autoregressive reference, indicating that trajectory divergence is not uniform across inputs. Despite these divergences, Orthrus does not exhibit systematic degradation on the evaluated downstream tasks. In contrast, FP32 inference yields exact trajectory matching on all evaluated prompts. These results demonstrate a gap between algorithmic losslessness and its implementation under finite-precision arithmetic, and motivate evaluating lossless speculative decoding at the level of exact generation trajectories as well as downstream task performance.*

## 1. Introduction

Autoregressive (AR) language models have become the dominant paradigm for text generation, but their decoding procedure remains inherently sequential. Given a generated prefix, the model must compute the next-token distribution before the next token can be appended to the context. Consequently, generating a sequence of $N$ tokens generally requires $N$ decoding steps and repeatedly accesses the growing key-value (KV) cache. This sequential dependency limits hardware utilization and makes inference increasingly expensive as model and context lengths grow.

Diffusion language models and related parallel decoding methods address this bottleneck by predicting multiple future tokens simultaneously. However, relaxing the strict autoregressive dependency can introduce discrepancies from the original model distribution. Orthrus (Nguyen et al. 2026) proposes an alternative in which, rather than replacing or substantially modifying the pretrained autoregressive model, the method augments a frozen AR backbone with a lightweight diffusion view. During inference, the AR component constructs the context representation while the diffusion component predicts multiple future tokens in parallel. An intra-model consensus mechanism then uses the autoregressive view to validate the proposed tokens. The authors report substantial inference acceleration while claiming that this procedure is strictly lossless, i.e., that the accelerated system preserves the exact predictive behavior of the original autoregressive model.

The present work investigates this losslessness claim experimentally. We independently implement the Orthrus architecture and training procedure and develop a configurable training framework that enables systematic investigation of training objectives, data distributions, and hyperparameters. This investigation leads to two observations.

First, we examine the inference efficiency of an independently trained Orthrus model using a teacher-generated distillation corpus. We construct this corpus by prompting the frozen AR model and recording its greedy-decoded continuations. The resulting data follows the model’s own prediction trajectories. Our independently trained model achieves a higher TPF point estimate than the released checkpoint in 10 of the 12 evaluation domains.

Second, and more importantly, our experiments reveal that the practical observation of losslessness depends on numerical precision. The Orthrus consensus mechanism is designed to preserve the autoregressive trajectory at the algorithmic level, but an implementation using finite-precision arithmetic need not reproduce the reference computation exactly. Because generation is discrete, even small numerical differences can eventually change the selected token and lead to divergent trajectories.

We demonstrate that this effect occurs in practical Orthrus inference. When generated sequences are compared directly against those of the corresponding frozen AR model, we observe non-zero rates of output divergence under BF16 inference. This finding is particularly relevant because Orthrus explicitly characterizes its generation procedure as strictly lossless. The observation does not imply that the consensus mechanism is ineffective: trajectory divergence and downstream task performance are distinct properties. Rather, it shows that the term “lossless” requires a more precise operational definition when applied to neural inference systems implemented with finite-precision arithmetic.

Interestingly, the numerical differences do not necessarily manifest as a degradation in standard task-level evaluation. In some experiments, Orthrus obtains benchmark scores that are slightly higher than those of the corresponding autoregressive model. This observation further illustrates why benchmark-level equality cannot establish exact inference equivalence: two systems may obtain similar task scores while producing different token sequences.

Our contributions are therefore threefold.

First, we provide an independent implementation of Orthrus training and inference and evaluate it alongside the released checkpoint.

Second, we evaluate an independently trained Orthrus and find a higher TPF point estimate than the released checkpoint in 10 of the 12 evaluated domains.

Third, we show that exact sequence-level equivalence is highly sensitive to numerical precision for both Orthrus implementations: substantial trajectory divergence occurs under BF16, whereas the same evaluation yields exact trajectory matching under FP32.

Taken together, these results do not undermine the utility of Orthrus as an inference-acceleration technique. Instead, they clarify an important limitation of strong losslessness claims for neural decoding systems: an algorithm may preserve the intended autoregressive computation in principle while still producing different discrete outputs when implemented with finite-precision arithmetic. We therefore argue that evaluations of “lossless” language-model acceleration should specify both the operational criterion for equivalence and the numerical precision under which it is measured.

## 2. Related Work

Speculative decoding accelerates autoregressive language-model inference by using a computationally cheaper mechanism to propose multiple future tokens and the target model to verify them in parallel. The framework introduced by Leviathan, Kalman, and Matias (2023) provides an exact sampling procedure that preserves the output distribution of the target model, establishing the basis for subsequent work on lossless speculative decoding.

A line of research removes the need for a separate draft model by using the target model itself for speculation. Zhang et al. (2024) selectively skips transformer layers during drafting and uses the complete model for verification, while LayerSkip (Elhoushi et al. 2024) combines early-exit training with self-speculative decoding. Other approaches augment the target model with lightweight components for parallel prediction. Medusa (Cai et al. 2024) adds multiple decoding heads and verifies their tree-structured predictions in parallel, while EAGLE (Li et al. 2024) performs autoregressive drafting at the hidden-feature level. These approaches illustrate several ways of constructing a speculative path while retaining the original autoregressive model as the verifier.

Multi-token prediction (MTP) provides another route to model-internal speculation. Gloeckle et al. (2024) train language models to predict multiple future tokens using auxiliary prediction heads and show that the resulting models can support faster inference through self-speculative decoding. DeepSeek-V3 (Liu et al. 2024) adopts a sequential MTP architecture in which additional prediction modules preserve the causal chain across prediction depths and can be used for speculative decoding.

Prior work on lossless speculative decoding commonly defines equivalence in terms of preserving the target model’s output distribution or generated sequence. Our work focuses on a related but distinct implementation-level question: whether an accelerated model reproduces the exact autoregressive trajectory under finite-precision inference. This question connects to recent studies of numerical reproducibility in LLM inference. Yuan et al. (2025) show that changes in numerical precision and other inference-system configurations can alter outputs even under greedy decoding. We investigate this issue specifically in the context of lossless speculative decoding, where exact trajectory equivalence is itself a stated property of the acceleration method.

## 3. Experimental Setup

### 3.1 Orthrus Models

The effects described in Section 4.2 and Section 4.4 are observed not only for the original `chiennv/Orthrus-Qwen3-1.7B` checkpoint<sup>1</sup>, but also for a model of the same capacity that we trained independently using the procedure described below. The two models share the same architecture and number of parameters and use the same Orthrus decoding procedure, but differ in their training-data composition, training configuration, and associated inference configuration. These differences allow us to assess whether the observed effects depend on the specific training setup of the released checkpoint. We therefore describe our training procedure below, focusing on the aspects relevant to the experiments rather than on implementation details.

1 `https://huggingface.co/chiennv/Orthrus-Qwen3-1.7B`

### 3.2 Training Data and Procedure

The training data was constructed by distilling the autoregressive model `Qwen/Qwen3-1.7B` (Yang et al. 2025). We collected prompts from a mixture of publicly available instructive datasets hosted on HuggingFace. The sources and numbers of retained prompts are reported in Table 1. For each prompt, the Qwen3-1.7B model generated a response using greedy decoding. Each original prompt together with its generated response was then used as a prompt–response sample for training Orthrus.

| Dataset | Count |
|---|---|
| openbmb/UltraData-SFT-2605 | 1419103 |
| GSAI-ML/ReFusion | 1052176 |
| MBZUAI/LaMini-instruction | 552577 |
| OLMo-Coding/starcoder-python-instruct | 284700 |
| meta-math/MetaMathQA | 274711 |
| nvidia/Nemotron-Post-Training-Dataset-v2 | 238290 |
| NTU-NLP-sg/xCodeEval | 135841 |
| nvidia/Nemotron-SFT-Instruction-Following-Chat-v2 | 128701 |
| jtatman/python-code-dataset-500k | 77618 |
| t-tech/T-Wix | 69259 |
| ZeroAgency/ru-big-russian-dataset | 64841 |
| d0rj/orca-math-word-problems-200k-ru | 64621 |
| OpenCoder-LLM/opc-sft-stage2 | 48896 |
| sayhan/strix-philosophy-qa | 43837 |
| Post-training-Data-Flywheel/AutoIF-instruct-61k | 29760 |
| Helsinki-NLP/opus-100 | 27614 |
| open-r1/OpenThoughts-114k-math | 27298 |
| openbmb/UltraInteract_sft | 26847 |
| argilla/ifeval-like-data | 17210 |
| camel-ai/math | 13175 |
| allenai/tulu-3-sft-personas-math-grade-filtered | 8983 |
| bingbangboom/philosophia-QA | 8396 |
| qwedsacf/competition_math | 7173 |
| Vikhrmodels/GrandMaster-PRO-MAX | 7112 |
| MuskumPillerum/General-Knowledge | 7057 |
| attn-signs/russian-code | 5491 |
| MexIvanov/CodeExercise-Python-27k-ru | 5451 |
| allenai/tulu-3-sft-personas-math-filtered | 5315 |
| ajibawa-2023/Python-Code-23k-ShareGPT | 4670 |
| teknium/OpenHermes-2.5 | 4293 |
| AITISPEC/physics-russian | 2978 |
| RushabhShah122000/python-expert-dataset | 2863 |
| MERA-evaluation/MERA | 956 |
| mizinovmv/ru_ifeval-like-data | 629 |
| jondurbin/airoboros-3.2 | 582 |
| ise-uiuc/Magicoder-Evol-Instruct-110K | 228 |
| attn-signs/russian-easy-instructions | 151 |
| greengerong/leetcode | 141 |
| nvidia/Nemotron-SFT-ARC-AGI-v1 | 69 |
| microsoft/NextCoderDataset | 31 |
| LLiserginov/russian-instructions-10k | 25 |
| newfacade/LeetCodeDataset | 21 |

**Table 1.** The number of prompts taken from each dataset for the training dataset.

**Table 2.** Datasets and task domains used for trajectory evaluation.

| Domain | Data Source | Task Description | No. prompts | Mean prompt length, toks |
|---|---|---|---|---|
| code | `me-aas/python-code-dataset-500k` | Python code generation in English | 100 | 141.4 |
| code-ru | `MERA-evaluation/MERA` | Python code generation in Russian | 100 | 179.0 |
| creative-en | `IsDeeCee/StoryMaker` | English story generation | 100 | 51.5 |
| gec-en | `jhu-clsp/jfleg` | English grammatical error correction | 90 | 53.1 |
| gec-ru | `https://github.com/ReginaNasyrova/LORuGEC` | Human-annotated Russian grammatical error correction | 100 | 68.3 |
| math | `HaimingW/math_train_decontaminated` | English-language mathematical problem solving | 100 | 93.1 |
| math-ru | `evilfreelancer/MATH-500-Russian` | Russian-language mathematical problem solving | 100 | 91.1 |
| poetry-en | `checkai/instruction-poems` | English poetry generation | 100 | 62.0 |
| poetry-ru | n/a (closed sources) | Russian poetry generation | 100 | 61.0 |
| qa | `smd20/social-engineering-qa-english` | General question answering in English | 100 | 33.9 |
| qa-ru | `MERA-evaluation/MERA` | General question answering in Russian | 100 | 111.4 |
| wmt ru-en | `wmt/wmt19` | Russian-to-English machine translation | 100 | 105.0 |

Only prompts containing between 50 and 1,000 characters were retained for distillation. The resulting dataset contains 4,698,485 prompt–response samples.

### 3.3 Training Parameters

Training was performed on eight NVIDIA H100 GPUs using CUDA 13.3.73, PyTorch 2.13.0, and Transformers 5.8.0. The training configuration was as follows:

- number of epochs: 1;
- initial learning rate: $2 \times 10^{-4}$;
- batch size: 10;
- loss function: cross-entropy;
- block size: 8;
- number of blocks: 32;
- maximum sequence length: 3,072 tokens.

This training configuration differs substantially from that used in the original Orthrus experiments.

### 3.4 Evaluation Dataset

All evaluations of trajectory matching were conducted using a specially curated set of prompts, grouped into 12 text domains with 100 prompts per domain, except for “gec-en”, which contains 90 prompts. The domains are described in Table 2. This breakdown makes it possible to assess variation in generation trajectories and their statistical properties across domains.

### 3.5 Trajectory Matching

We evaluate losslessness at the level of the generated token trajectory. For greedy decoding, we define a trajectory as the sequence of token indices generated from a given prompt until an end-of-sequence token is produced or the maximum generation length is reached. A trajectory is considered “matching” if it has the same length as the reference trajectory and all corresponding token indices are identical; otherwise, it is considered “diverging”. Thus, in the greedy setting studied here, exact trajectory matching is our operational criterion for losslessness.

The results presented in Section 4.2 and Section 4.3 were obtained in the following environment. We use Python 3.10.12, PyTorch 2.8.0+cu128, CUDA 12.8, and Transformers 5.8.1. All experiments are performed on an NVIDIA GeForce RTX 3090 GPU with 23 GB of memory (compute capability 8.6). Models are evaluated using BF16, FP16, or FP32 precision (`torch.bfloat16`, `torch.float16` and `torch.float32` respectively) with the eager attention implementation (`attn_implementation="eager"`).

The decoding algorithm for each Orthrus model uses the block_size parameter specified in that model’s configuration file, corresponding to its training protocol. Thus, inference for the original checkpoint uses a block_size of 32, while our checkpoint uses a block_size of 8.

All other model and decoding settings are kept fixed across precision conditions. For generation, we use the following arguments of the Transformers `generate()` method:

- `max_new_tokens=128`,
- `do_sample=False`,
- `temperature=0.0`.

Thus, all models use greedy decoding without sampling.

### 3.6 Downstream Evaluation

Evaluation on downstream tasks was conducted in the same hardware and software environment described above, using `lm_eval==0.4.12`. All BF16 and FP16 evaluations used identical model, tokenizer, task, and generation configurations and differed only in floating-point precision. Evaluations were performed using greedy generation with a batch size of 1. The calculations were performed by calling `lm_eval.simple_evaluate` with the argument `num_fewshot=0` for all models.

## 4. Results

### 4.1 Inference Efficiency

We first compare the inference efficiency of the released and independently trained Orthrus models using Tokens Per Forward (TPF), defined as the total number of generated tokens divided by the total number of forward passes during generation. The results are presented in Table 3. Our model has a higher TPF point estimate in 10 of the 12 domains, while the authors’ checkpoint has a higher point estimate in the remaining two. Because the two models differ in both training data and training configuration, the TPF comparison is descriptive and does not isolate the effect of either factor.

The independently trained model exhibits similar overall TPF behavior to the released checkpoint while achieving higher TPF in most domains. We next examine exact trajectory equivalence, which is the operational criterion used here to evaluate losslessness.

**Table 3.** Tokens Per Forward across different evaluation domains. Higher values indicate more effective parallel token generation. Values are means with 95% confidence intervals.

| Domain | `chiennv/Orthrus-Qwen3-1.7B` | `Orthrus-1.7B-final` |
|---|---|---|
| code | 3.24 ± 0.20 | **3.44** ± 0.13 |
| code-ru | 3.59 ± 0.22 | **3.93** ± 0.13 |
| creative-en | 1.85 ± 0.09 | **2.02** ± 0.10 |
| gec-en | **5.00** ± 0.30 | 4.23 ± 0.17 |
| gec-ru | 2.48 ± 0.18 | **3.23** ± 0.17 |
| math | **8.08** ± 0.65 | 4.99 ± 0.16 |
| math-ru | 4.04 ± 0.28 | **4.35** ± 0.14 |
| poetry-en | 1.61 ± 0.04 | **1.86** ± 0.04 |
| poetry-ru | 1.87 ± 0.19 | **2.37** ± 0.14 |
| qa | 2.01 ± 0.06 | **2.24** ± 0.06 |
| qa-ru | 1.58 ± 0.14 | **2.00** ± 0.20 |
| wmt ru-en | 2.04 ± 0.09 | **2.46** ± 0.12 |

**Table 4.** Orthrus–Qwen3 trajectory matching statistics under BF16 inference. Values are proportions with 95% Wilson score confidence intervals.

| Model | No. Trajectories | Sequence Match Rate | Diverging Trajectory Rate |
|---|---|---|---|
| Orthrus-Qwen3-1.7B | 1,190 | 0.45[0.42, 0.48] | 0.55[0.52, 0.58] |
| Orthrus-1.7B-final | 1,190 | 0.43[0.40, 0.46] | 0.57[0.54, 0.60] |

**Table 5.** Orthrus–Qwen3 trajectory matching statistics under FP16 inference. Values are proportions with 95% Wilson score confidence intervals.

| Model | No. Trajectories | Sequence Match Rate | Diverging Trajectory Rate |
|---|---|---|---|
| Orthrus-Qwen3-1.7B | 1,190 | 0.87[0.85, 0.89] | 0.13[0.11, 0.15] |
| Orthrus-1.7B-final | 1,190 | 0.87[0.85, 0.89] | 0.13[0.11, 0.15] |

### 4.2 Trajectory Equivalence Under Different Precisions

This section analyzes differences between the token trajectories generated by Orthrus and the original autoregressive model under different floating-point precision settings, using the inference procedure described in Section 3.5.

Table 4 shows the proportions of Orthrus trajectories that exactly match the corresponding Qwen3 trajectories and those that contain at least one divergent token under BF16 inference, aggregated across all evaluation domains. The corresponding results broken down by domain are shown in Table 6. The results under FP16 inference are presented in Table 5 and Table 7.

The BF16 and FP16 experiments show that neither Orthrus variant consistently reproduces the autoregressive trajectory exactly. We next examine whether this discrepancy persists under higher numerical precision. We therefore repeat the evaluation using FP32 precision for both Orthrus variants and their corresponding reference computations, while keeping the model parameters, decoding procedure, and evaluation prompts unchanged.

**Table 6.** Orthrus–Qwen3 trajectory matching rates by domain under BF16 inference. Values are proportions of exactly matching trajectories with 95% Wilson score confidence intervals.

| Domain | Authors | Ours |
|---|---|---|
| code | 0.36 ± 0.09 | 0.35 ± 0.09 |
| code-ru | 0.58 ± 0.09 | 0.52 ± 0.10 |
| creative-en | 0.12 ± 0.06 | 0.11 ± 0.06 |
| gec-en | 0.88 ± 0.07 | 0.88 ± 0.07 |
| gec-ru | 0.52 ± 0.10 | 0.49 ± 0.10 |
| math | 0.54 ± 0.10 | 0.54 ± 0.10 |
| math-ru | 0.59 ± 0.09 | 0.62 ± 0.09 |
| poetry-en | 0.11 ± 0.06 | 0.08 ± 0.05 |
| poetry-ru | 0.14 ± 0.07 | 0.11 ± 0.06 |
| qa | 0.25 ± 0.08 | 0.17 ± 0.07 |
| qa-ru | 0.73 ± 0.09 | 0.70 ± 0.09 |
| wmt ru-en | 0.64 ± 0.09 | 0.63 ± 0.09 |

**Table 7.** Orthrus–Qwen3 trajectory matching rates by domain under FP16 inference. Values are proportions of exactly matching trajectories with 95% Wilson score confidence intervals.

| Domain | Authors | Ours |
|---|---|---|
| code | 0.85 ± 0.07 | 0.87 ± 0.07 |
| code-ru | 0.92 ± 0.05 | 0.94 ± 0.05 |
| creative-en | 0.77 ± 0.08 | 0.79 ± 0.08 |
| gec-en | 0.99 ± 0.03 | 0.99 ± 0.03 |
| gec-ru | 0.94 ± 0.05 | 0.91 ± 0.06 |
| math | 0.91 ± 0.06 | 0.95 ± 0.05 |
| math-ru | 0.90 ± 0.06 | 0.90 ± 0.06 |
| poetry-en | 0.71 ± 0.09 | 0.67 ± 0.09 |
| poetry-ru | 0.77 ± 0.08 | 0.75 ± 0.08 |
| qa | 0.84 ± 0.07 | 0.83 ± 0.07 |
| qa-ru | 0.95 ± 0.05 | 0.90 ± 0.06 |
| wmt ru-en | 0.94 ± 0.05 | 0.94 ± 0.05 |

**Table 8.** Orthrus–Qwen3 trajectory matching statistics under FP32 inference. Values are proportions with 95% Wilson score confidence intervals.

| Model | No. of Trajectories | Sequence Match Rate | Diverging Trajectory Rate |
|---|---|---|---|
| `Orthrus-Qwen3-1.7B` | 1,190 | 1.00[0.997, 1.000] | 0.00[0.000, 0.003] |
| `Orthrus-1.7B-final` | 1,190 | 1.00[0.997, 1.000] | 0.00[0.000, 0.003] |

Under FP32 inference, Orthrus produces exactly the same token trajectories as the autoregressive reference on all 1,190 prompts in the trajectory evaluation (Table 8), whereas the corresponding BF16 configuration exhibits substantial trajectory divergence (Table 4). The FP32 experiment is restricted to trajectory matching; downstream benchmark evaluation is reported for BF16 and FP16.

These observations demonstrate that the practical behavior of Orthrus is sensitive to numerical precision. The rate of exact trajectory matching increases when moving from BF16 (Table 4) to FP16 (Table 5) and reaches 100% under FP32 (Table 8).

**Table 9.** Mean response-conditional PPL for matching and diverging Orthrus trajectories under BF16 inference. Values are means with 95% Student’s $t$-based confidence intervals.

| Model | Matching trajectories | Diverging trajectories |
|---|---|---|
| Orthrus-Qwen3-1.7B | 1.11 ± 0.01 | 1.28 ± 0.01 |
| Orthrus-1.7B-final | 1.10 ± 0.01 | 1.28 ± 0.01 |

**Table 10.** Mean response-conditional PPL for matching and diverging Orthrus trajectories under FP16 inference. Values are means with 95% Student’s $t$-based confidence intervals.

| Model | Matching trajectories | Diverging trajectories |
|---|---|---|
| Orthrus-Qwen3-1.7B | 1.18 ± 0.01 | 1.32 ± 0.03 |
| Orthrus-1.7B-final | 1.18 ± 0.01 | 1.32 ± 0.03 |

We therefore attribute the observed trajectory divergence to finite-precision numerical effects, without attributing it to any particular layer or computational operation. Identifying the specific computational stages responsible for these precision-dependent deviations remains an interesting direction for future work.

The sensitivity of LLM inference to numerical precision has also been observed in studies of inference reproducibility, where changes in floating-point precision and hardware configuration can alter outputs even under greedy decoding (Yuan et al. 2025).

Our setting differs in that we study numerical precision specifically in the context of lossless speculative decoding: the question is not merely whether an LLM is reproducible across inference configurations, but whether an accelerated model reproduces the exact trajectory of its autoregressive reference.

### 4.3 Trajectory Divergence and Reference-Model Perplexity

For a fixed model, prompt, and inference configuration, we next examine whether trajectory matching is systematically associated with characteristics of the generated responses.

A natural hypothesis is that trajectory matching may depend on the reference model’s confidence in the generated response. We quantify this confidence using the response-conditional perplexity assigned by the reference Qwen3-1.7B model. The conditional perplexity values, denoted as $\mathrm{PPL}(\text{response} \mid \text{prompt})$, shown in the tables are calculated by the Qwen3-1.7B model. For a prompt $x$ and generated response $y = (y_1, \ldots, y_{|y|})$, the response-conditional perplexity is defined as

$$\mathrm{PPL}_{\mathrm{Qwen}}(y \mid x) = \exp\left(-\frac{1}{|y|}\sum_{t=1}^{|y|} \log p_{\mathrm{Qwen}}(y_t \mid x, y_{<t})\right).$$

Diverging trajectories exhibit higher response-conditional perplexity under the reference model, as shown in Table 9 and Table 10 for BF16 and FP16 inference, respectively. The corresponding PPL distributions are shown in Figure 1, Figure 2, Figure 3, and Figure 4. These histograms show differences between the PPL distributions of matching and diverging trajectories under both precision settings and for both Orthrus variants.

**Figure 1.** Response-conditional perplexities for matching and diverging trajectories generated by Orthrus-Qwen3-1.7B under BF16 inference.

**Figure 2.** Response-conditional perplexities for matching and diverging trajectories generated by Orthrus-1.7B-final under BF16 inference.

To test whether this association persists after accounting for response length and domain, we fit a logistic regression to the trajectory-level observations, with exact trajectory matching as the binary response and $\log \mathrm{PPL}(y \mid x)$, response length, and domain as predictors:

$$\mathrm{logit}\, P(Y = 1) = \beta_0 + \beta_1 \log \mathrm{PPL}(y \mid x) + \beta_2 L + \gamma D.$$

Here, $Y = 1$ denotes an exact trajectory match and $\gamma D$ represents domain effects. A negative $\beta_1$ therefore indicates that higher response-conditional perplexity is associated with a lower probability of exact trajectory matching.

The model is fitted separately for each Orthrus checkpoint and precision setting. Logistic regression results for BF16 inference, computed using `statsmodels` (Seabold and Perktold 2010), are shown in Table 11. The results indicate a negative association between response-conditional perplexity and the probability of exact trajectory matching. For the `chiennv/Orthrus-Qwen3-1.7B` model, the estimated coefficient for $\log \mathrm{PPL}(y \mid x)$ is $\beta_1 = -8.10$ (95% CI $[-10.50, -5.71]$, $p = 3 \times 10^{-11}$). A similar association is observed for `Orthrus-1.7B-final`, with $\beta_1 = -10.92$ (95% CI $[-13.60, -8.24]$, $p = 1.3 \times 10^{-15}$).

**Figure 3.** Response-conditional perplexities for matching and diverging trajectories generated by Orthrus-Qwen3-1.7B under FP16 inference.

**Figure 4.** Response-conditional perplexities for matching and diverging trajectories generated by Orthrus-1.7B-final under FP16 inference.

The logistic regression results for FP16 inference are presented in Table 12.

Thus, for both implementations, responses assigned higher conditional perplexity by the reference Qwen3-1.7B model are associated with a lower probability of exact trajectory matching. The confidence intervals exclude zero for both Orthrus variants under both precision settings, indicating a negative association after controlling for response length and prompt domain. These results indicate that trajectory divergence is associated with higher response-conditional perplexity under the reference model rather than being uniformly distributed across inputs.

Despite the observed trajectory divergence under BF16 and FP16 inference, these deviations do not translate into systematic degradation in downstream task performance, as shown in Section 4.4.

**Table 11.** Logistic regression results for the association between response-conditional perplexity and exact trajectory matching for BF16 inference.

| Model | $\beta_1$ | 95% CI | p-value |
|---|---|---|---|
| `chiennv/Orthrus-Qwen3-1.7B` | −8.10 | [−10.50, −5.71] | $3 \times 10^{-11}$ |
| `Orthrus-1.7B-final` | −10.92 | [−13.60, −8.24] | $1.3 \times 10^{-15}$ |

**Table 12.** Logistic regression results for the association between response-conditional perplexity and exact trajectory matching for FP16 inference.

| Model | $\beta_1$ | 95% CI | p-value |
|---|---|---|---|
| `chiennv/Orthrus-Qwen3-1.7B` | −3.93 | [−6.81, −1.05] | 0.007 |
| `Orthrus-1.7B-final` | −3.78 | [−6.60, −0.95] | 0.009 |

### 4.4 Downstream Task Performance

The fact that Orthrus trajectories can diverge from Qwen3 trajectories—even during greedy generation—does not in itself imply that the resulting responses are defective. A qualitative inspection of divergent generations revealed cases in which the first differing token leads to a semantically similar continuation. One such example is shown below.

The prompt was:

“Correct grammar, punctuation, and spelling errors in the text: He said , in other words , that more fluoride may create damage in the human body , specifically the bone .”

Response generated by Qwen3-1.7B:

“He said, in other words, that more fluoride may create damage in the human body, specifically in the bones.”

Response generated by Orthrus-1.7B:

“He said, in other words, that more fluoride may cause damage in the human body, specifically in the bones.”

The responses differ by only one word: “create” in the Qwen3 response and “cause” in the Orthrus response.

To quantitatively assess whether trajectory deviations are associated with degradation in downstream task performance, we evaluated the models on the generative tasks GSM8K, HumanEval, and IFEval using the `lm-eval-harness` framework (Gao et al. 2023). Model and generation parameters are described in Section 3.6.

Under BF16 inference, our Orthrus model has higher point estimates than the autoregressive Qwen3 baseline on all evaluated metrics, as shown in Table 13. Under FP16 inference, both Orthrus variants have lower point estimates than Qwen3 on the evaluated metrics, as shown in Table 14. These differences should not be interpreted as statistically significant improvements or degradations given the reported uncertainty.

If the original autoregressive trajectory is taken as the reference behavior, trajectory deviations might be expected to result in degraded downstream performance. However, the observed deviations do not consistently correspond to lower task scores: under BF16, they coincide with higher point estimates for several evaluated metrics, whereas under FP16 the point estimates are generally lower. Because the BF16 and FP16 evaluations use the same hardware and software environment and differ only in floating-point precision, these results demonstrate that downstream benchmark outcomes can depend on the numerical precision used during inference. More importantly, the results show that the trajectory divergence explored in Section 4.2 does not by itself imply systematic degradation in downstream task performance.

**Table 13.** Comparison of Qwen3-1.7B, the authors’ Orthrus-Qwen3-1.7B, and our Orthrus-1.7B-final on `lm-eval-harness` benchmarks under BF16 inference.

| Task | Metric | Qwen3-1.7B | Orthrus-Qwen3-1.7B | Orthrus-1.7B-final |
|---|---|---|---|---|
| GSM8K | exact match (flexible) | 0.4003 ± 0.0135 | **0.4238** ± 0.0136 | 0.4147 ± 0.0136 |
| HumanEval | pass@1 | 0.4024 ± 0.0384 | 0.3659 ± 0.0377 | **0.4146** ± 0.0386 |
| IFEval | prompt-level loose accuracy | 0.2015 ± 0.0173 | 0.2052 ± 0.0174 | **0.2181** ± 0.0178 |
| IFEval | prompt-level strict accuracy | 0.1682 ± 0.0161 | 0.1756 ± 0.0164 | **0.1830** ± 0.0166 |

**Table 14.** Comparison of Qwen3-1.7B, the authors’ Orthrus-Qwen3-1.7B, and our Orthrus-1.7B-final on `lm-eval-harness` benchmarks under FP16 inference.

| Task | Metric | Qwen3-1.7B | Orthrus-Qwen3-1.7B | Orthrus-1.7B-final |
|---|---|---|---|---|
| GSM8K | exact match (flexible) | **0.4261** ± 0.0136 | 0.4230 ± 0.0136 | 0.4170 ± 0.0136 |
| HumanEval | pass@1 | **0.4085** ± 0.0385 | **0.4085** ± 0.0385 | 0.4024 ± 0.0384 |
| IFEval | prompt-level loose accuracy | **0.2200** ± 0.0178 | 0.2052 ± 0.0174 | 0.2107 ± 0.0175 |
| IFEval | prompt-level strict accuracy | **0.1811** ± 0.0166 | 0.1682 ± 0.0161 | 0.1738 ± 0.0163 |

## 5. Limitations and Future Work

Our analysis has several limitations. First, although we establish that the observed trajectory divergence under BF16 and FP16 disappears under FP32, we do not identify the specific computational stage responsible for this precision-dependent behavior. In particular, we do not determine whether the divergence originates from a particular layer, attention computation, or other operation in the Orthrus inference procedure. Localizing and characterizing these numerical effects is an important direction for future work.

Second, our experiments focus on the Qwen3-1.7B-based Orthrus architecture and a fixed set of evaluation domains. Although both the released and independently trained checkpoints exhibit the same qualitative precision-dependent behavior, the experiments do not establish whether the effect persists at other model scales or in other speculative decoding architectures.

Finally, our downstream evaluation does not examine how trajectory divergence affects Chain-of-Thought (CoT) reasoning or tool-calling behavior. In complex reasoning tasks, differences in intermediate generations may propagate through subsequent reasoning steps, while in tool-using scenarios they may change tool selection or arguments and thereby alter the subsequent execution trajectory. Qualitatively assessing these effects is an important direction for future work.

## 6. Conclusion

We investigated the losslessness claim of Orthrus by directly comparing its generated trajectories with those of the corresponding autoregressive model. Under BF16 inference, exact trajectory matching occurred for 45% of the released-checkpoint trajectories and 43% of those generated by our independently trained model. Trajectory matching was associated with the response-conditional perplexity of the reference model, while the observed divergences did not correspond to systematic degradation on the evaluated downstream benchmarks. Crucially, repeating the same trajectory evaluation with FP32 yielded exact matching on all 1,190 evaluated prompts. These results show that the empirical observation of losslessness in Orthrus depends on numerical precision. More generally, evaluations of lossless language-model acceleration should specify both the operational criterion used to define equivalence and the numerical precision under which that criterion is evaluated.

## References

- Cai, Tianle, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple llm inference acceleration framework with multiple decoding heads. *arXiv preprint arXiv:2401.10774*.
- Elhoushi, Mostafa, Akshat Shrivastava, Diana Liskovich, Basil Hosmer, Bram Wasti, Liangzhen Lai, Anas Mahmoud, Bilge Acun, Saurabh Agarwal, Ahmed Roman, et al. 2024. Layerskip: Enabling early exit inference and self-speculative decoding. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 12622–12642.
- Gao, Leo, Jonathan Tow, Baber Abbasi, Stella Biderman, Sid Black, Anthony DiPofi, Charles Foster, Laurence Golding, Jeffrey Hsu, Alain Le Noac’h, Haonan Li, Kyle McDonell, Niklas Muennighoff, Chris Ociepa, Jason Phang, Laria Reynolds, Hailey Schoelkopf, Aviya Skowron, Lintang Sutawika, and 5 others. 2023. A framework for few-shot language model evaluation. https://doi.org/10.5281/zenodo.10256836
- Gloeckle, Fabian, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, and Gabriel Synnaeve. 2024. Better & faster large language models via multi-token prediction. *arXiv preprint arXiv:2404.19737*.
- Leviathan, Yaniv, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In *International conference on machine learning*, pages 19274–19286.
- Li, Yuhui, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. Eagle: Speculative sampling requires rethinking feature uncertainty. *arXiv preprint arXiv:2401.15077*.
- Liu, Aixin, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. 2024. Deepseek-v3 technical report. *arXiv preprint arXiv:2412.19437*.
- Nguyen, Chien Van, Chaitra Hegde, Van Cuong Pham, Ryan A. Rossi, Franck Dernoncourt, and Thien Huu Nguyen. 2026. Orthrus: Memory-efficient parallel token generation via dual-view diffusion. *preprint arXiv:2605.12825*. https://arxiv.org/abs/2605.12825
- Seabold, Skipper and Josef Perktold. 2010. Statsmodels: Econometric and statistical modeling with Python. In *Proceedings of the 9th Python in Science Conference*, pages 92–96. https://doi.org/10.25080/Majora-92bf1922-011
- Yang, An, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, and 41 others. 2025. Qwen3 technical report. *preprint arXiv:2505.09388*. https://arxiv.org/abs/2505.09388
- Yuan, Jiayi, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. 2025. Understanding and mitigating numerical sources of nondeterminism in LLM inference. In *Advances in Neural Information Processing Systems*, volume 38, Main Conference, pages 169819–169851. https://doi.org/10.52202/085713-5653
- Zhang, Jun, Jue Wang, Huan Li, Lidan Shou, Ke Chen, Gang Chen, and Sharad Mehrotra. 2024. Draft& verify: Lossless large language model acceleration via self-speculative decoding. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 11263–11282.
