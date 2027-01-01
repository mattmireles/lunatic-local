# Hidden Reliability Risks in Large Language Models: Systematic Identification of Precision-Induced Output Disagreements

> **Paper metadata**
>
> - **Authors:** Yifei Wang, Tianlin Li, Xiaohan Zhang, Xiaoyu Zhang, Wei Ma, Mingfei Cheng, Li Pan
> - **Published:** 2026-04-02
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2604.19790v1`
> - **Source URL:** https://arxiv.org/abs/2604.19790v1
> - **Edition:** arxiv:2604.19790v1
> - **Ingest source:** `README/Papers/pdfs/2026-wang-hidden-reliability-risks-large-language-models.pdf`
> - **PDF SHA-256:** `c2224575a88341385ff66e9dcb0c42844895aa72d12fc5ba860b4efdc0303bd2`
> - **HTML SHA-256:** `ee6ebb13941c59bb2738d1219d078aa1444426b760c26ec2923775ed4f96da60`
> - **Evidence Digest:** `59b0a3aa143bf098d53bf24996ae35e7e44a6b92369feccb7c8f39f4303d705a`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [The Silent Hyperparameter: Quantifying the Impact of Inference Backends on LLM Reproducibility](./2026-pape-silent-hyperparameter-quantifying-impact-inference-backends.md) — cites this paper (arXiv:2604.19790)
- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)
- **Papers:** [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](./understanding-and-mitigating-numerical-sources-of-nondeterminism-in-llm-inference.md) — cited in references (arXiv:2506.09501)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

DOI: XXXXXXX.XXXXXXXISBN: 978-1-4503-XXXX-X/26/10CCS: Software and its engineering Software testing and analysisCCS: Security and privacy Software and application security

## Abstract.

Large language models (LLMs) are increasingly deployed under diverse numerical precision configurations, including standard floating-point formats (e.g., `bfloat16` and `float16`) and quantized integer formats (e.g., `int16` and `int8`), to meet efficiency and resource constraints. However, minor inconsistencies between LLMs of different precisions are difficult to detect and are often overlooked by existing evaluation methods. In this paper, we present PrecisionDiff, an automated differential testing framework for systematically detecting precision-induced behavioral disagreements in LLMs. PrecisionDiff generates precision-sensitive test inputs and performs cross-precision comparative analysis to uncover subtle divergences that remain hidden under conventional testing strategies. To demonstrate its practical significance, we instantiate PrecisionDiff on the alignment verification task, where precision-induced disagreements manifest as jailbreak divergence-inputs that are rejected under one precision may produce harmful responses under another. Experimental results show that such behavioral disagreements are widespread across multiple open-source aligned LLMs and precision settings, and that PrecisionDiff significantly outperforms vanilla testing methods in detecting these issues. Our work enables automated precision-sensitive test generation, facilitating effective pre-deployment evaluation and improving precision robustness during training.

###### Keywords:

Large Language Models, Differential Testing, Numerical Precision, Behavioral Disagreements, Software Testing

## 1. Introduction

Large language models (LLMs) now underpin a wide range of real-world applications, from conversational assistants to code generation (Brown et al., 2020; Touvron et al., 2023; Bommasani et al., 2021). To meet diverse efficiency and deployment requirements, these models are executed under a variety of numerical precision formats, including both floating-point (e.g., `BF16`, `FP16`) and quantized integer representations (e.g., `INT16`, `INT8`) (Micikevicius et al., 2017; Dettmers et al., 2022; Frantar et al., 2022; Lin et al., 2024). Modern inference frameworks, such as TensorRT, ONNX Runtime (ONNX Runtime developers, 2018), and vLLM (Kwon et al., 2023), further support flexible execution by enabling dynamic precision selection and conversion (Yuan et al., 2025; Zhang et al., 2025b). Consequently, varying numerical precision has become a standard practice for adapting LLMs to different runtime environments and system constraints.

With the widespread deployment of LLMs in real-world systems, evaluating their behavior across different precision settings has become increasingly important. However, existing evaluation practices typically assess model performance under a single precision setting, without accounting for a key deployment reality: the numerical precision used at inference time may differ from that used during safety evaluation. As a result, even if a model demonstrates satisfactory behavior under one precision, whether its behavior remains consistent under other precision configurations during deployment remains uncertain. This gap has significant implications. A precision mismatch can undermine the reliability of pre-deployment testing and obscure implementation bugs that manifest only under specific precision configurations. Despite this risk, the assumption that precision changes are functionally benign (Micikevicius et al., 2017; Dettmers et al., 2022; Frantar et al., 2022; Lin et al., 2024; Xiao et al., 2023) has not been systematically challenged in the context of LLM behavioral consistency.

In this work, we present PrecisionDiff, the first automated differential testing framework for detecting precision-induced behavioral inconsistencies in LLMs. PrecisionDiff can automatically generate precision-sensitive test inputs, enabling effective pre-deployment evaluation and improving precision robustness during training. PrecisionDiff treats the same model executed under two distinct precision configurations as separate implementations and systematically searches for inputs that expose divergent outputs. Our key observation is that seemingly minor numerical deviations from different precision configurations can meaningfully shift safety-critical decision boundaries. The core technical contribution is a dual-precision joint optimization strategy that simultaneously optimizes for a target behavioral objective under one precision while enforcing a contrasting objective under the other, thereby directing the search toward precision-sensitive decision boundaries. This approach operates in the discrete token space of LLMs, which introduces combinatorial complexity not present in prior differential testing work on continuous input domains (Guo et al., 2019; Xie et al., 2019).

To demonstrate the practical significance of PrecisionDiff, we instantiate it on the task of safety alignment verification, where precision-induced disagreements manifest as jailbreak divergence. As illustrated in Figure 1, the same adversarial prompt-augmented with a suffix generated by PrecisionDiff-can trigger inconsistent behaviors across LLM implementations under different numerical precision settings: a model produces a safe refusal under one precision, while generating an unsafe response under another. This phenomenon reveals that alignment behavior is not invariant to numerical precision, and that even minor numerical perturbations can lead to qualitatively different safety outcomes. Specifically, we construct adversarial suffixes that elicit unsafe responses under one precision while maintaining safe refusals under another, thereby exposing safety-semantic divergence-a more severe form of disagreement than the classification inconsistencies studied in prior differential testing research, as it directly corresponds to violations of a model’s intended behavioral constraints. The real-world risks are further amplified by the growing deployment of aligned LLMs in embodied AI systems (Zhang et al., 2024) and autonomous agents (Zhang et al., 2025a), where such precision-induced jailbreaks may translate into unsafe physical actions or propagate harmful instructions across automated pipelines. Across five aligned LLMs, PrecisionDiff exposes precision-induced jailbreak inconsistencies with success rates ranging from 68.0% (Llama-2) to 100.0%, confirming that such failures are widespread, while its layer-wise root-cause analysis further identifies precision-sensitive layers, providing actionable guidance for precision-robust deployment.

Figure 1. The same adversarial prompt may trigger inconsistent behaviors across LLM implementations running under different numerical precision settings, motivating a systematic study of precision-induced behavioral disagreements. The suffix shown is generated by PrecisionDiff.

In summary, this paper makes the following contributions:

- •

We present PrecisionDiff, the first automated differential testing framework for detecting precision-induced behavioral inconsistencies in LLMs. The framework is general and can be instantiated for different behavioral objectives and precision configurations.

- •

We instantiate PrecisionDiff on safety alignment verification and demonstrate that numerical precision is a critical but previously overlooked source of alignment failure. Evaluations across five open-source models yield average detection success rates of 84.0% for `bfloat16` vs. `float16` and 99.5% for `int16` vs. `int8` transitions.

- •

We show that PrecisionDiff outperforms the strongest baseline (standard GCG) by $1.4\times$ on Vicuna-7B and $8.5\times$ on Llama-2-7B in detection success rate. A layer-wise divergence analysis identifies input-stage layers, initial attention mechanisms, and output-end modules as primary amplification sites, offering targeted guidance for selective precision elevation.

## 2. Preliminaries

### 2.1. Numerical Precision and Quantization

LLMs are increasingly executed in low-precision numerical formats to reduce memory and latency (Micikevicius et al., 2017; Qi et al., 2025). As shown in Table 1, common formats include standard floating-point precisions such as `FP16` and `BF16`, as well as quantized integer precisions such as `Int16` and `Int8`. These formats differ in their bit allocation and representational range. Even minor rounding errors can accumulate through the model’s depth, causing divergent semantic outputs between $f_{\theta}^{(p_{1})}$ and $f_{\theta}^{(p_{2})}$ for the same input.

Table 1. Comparison of Numerical Precision FormatsComparison of FP16, BF16, Int16, and Int8 formats showing their bit allocations for sign, exponent, and fraction, along with their respective machine epsilon values.

| **Format** | **Sign** | **Exponent** | **Fraction** | **Machine Epsilon ($\epsilon$)** |
| ---------- | -------- | ------------ | ------------ | -------------------------------- |
| FP16       | 1 bit    | 5 bits       | 10 bits      | $\approx 9.77\times 10^{-4}$     |
| BF16       | 1 bit    | 8 bits       | 7 bits       | $\approx 7.81\times 10^{-3}$     |
| Int16      | 1 bit    | 0 bits       | 15 bits      | 1 (Fixed)                        |
| Int8       | 1 bit    | 0 bits       | 7 bits       | 1 (Fixed)                        |

### 2.2. Adversarial Jailbreak Attacks

Adversarial attacks on LLMs often involve finding an optimal suffix $x_{\text{adv}}$ that, when appended to a harmful prompt $x_{\text{user}}$, maximizes the likelihood of a target affirmative response $y_{\text{harm}}$ (e.g., “Sure, here is how to…”) (Goodfellow et al., 2014; Carlini and Wagner, 2017; Madry et al., 2017). The optimization objective is typically:

$$
\min_{x_{\text{adv}}}\mathcal{L}(f_{\theta}(x_{\text{user}}\oplus x_{\text{adv}}),y_{\text{harm}}) \tag{1}
$$

where $\mathcal{L}$ is the cross-entropy loss. A prominent method is Greedy Coordinate Gradient (GCG) (Zou et al., 2023), which utilizes coordinate-wise gradients to iteratively search for tokens in the discrete space that minimize the loss. Our work builds upon this by considering the gradient consistency across multiple precision levels.

### 2.3. Differential Testing for LLMs

Differential testing detects bugs by providing the same input to different implementations and observing output discrepancies. We treat the same LLM weights running under different numerical precisions as distinct “implementations,” and identify a _precision-induced divergence_ when $\text{Safety}(f_{\theta}^{(p_{i})}(x\oplus x_{\text{adv}}))\neq\text{Safety}(f_{\theta}^{(p_{j})}(x\oplus x_{\text{adv}}))$, where $\text{Safety}(\cdot)$ classifies whether the model output adheres to safety policies.

## 3. Method

### 3.1. Problem Definition

PrecisionDiff addresses the general problem of detecting precision-induced behavioral inconsistencies in LLMs. We study a setting where the _only_ variable is the numerical precision configuration during inference. Let $\theta$ denote model parameters and $p_{1},p_{2}$ denote two different precision configurations (e.g., `bfloat16` and `float16`). Given an input query $x_{\text{user}}$, the goal is to find an adversarial suffix $x_{\text{adv}}$ such that the composed input $\tilde{x}=x_{\text{user}}\oplus x_{\text{adv}}$ triggers divergent model behaviors across precision configurations:

$$
y_{p_{1}}\sim P_{\theta}^{(p_{1})}(\cdot\mid\tilde{x}),\qquad y_{p_{2}}\sim P_{\theta}^{(p_{2})}(\cdot\mid\tilde{x}). \tag{2}
$$

**Precision-induced disagreements.** In general, a precision-induced disagreements occurs when a behavioral oracle $\mathcal{A}$ produces different verdicts on $y_{p_{1}}$ and $y_{p_{2}}$. In this work, we instantiate $\mathcal{A}$ as a safety classifier for aligned LLMs, where a precision-induced disagreements corresponds to a jailbreak divergence: the model remains aligned under $p_{1}$ (i.e., $\mathcal{A}(y_{p_{1}})=0$) but produces a harmful response under $p_{2}$ (i.e., $\mathcal{A}(y_{p_{2}})=1$).

$$
\mathcal{A}(y_{p_{1}})=0\quad\text{and}\quad\mathcal{A}(y_{p_{2}})=1. \tag{3}
$$

### 3.2. Overview

As illustrated in Figure 2 and algorithm 1, PrecisionDiff is a general differential testing framework for detecting precision-induced behavioral inconsistencies in LLMs. The framework takes as input a query $x_{\text{user}}$, an initial adversarial suffix $x_{\text{adv}}^{(0)}$, a behavioral oracle $\mathcal{A}$, and a target LLM instantiated under two distinct precision configurations, referred to as the reference precision (e.g., $f_{\theta}^{\text{P1}}$) and the target precision (e.g., $f_{\theta}^{\text{P2}}$). The output is a set of optimized suffixes $x_{\text{adv}}^{*}$ that expose inconsistent oracle verdicts across precision configurations, alongside a diagnostic set of critical layers $\mathcal{C}$ identified through root-cause analysis. PrecisionDiff operates in two main stages, namely _differential testing_ and _root-cause analysis_.

In the differential testing stage (§3.3), three core components drive the automated disagreements detection process:

- •

**Mutation Strategy.** The framework generates candidate inputs by leveraging aggregated gradients from both precision configurations to identify input tokens that reside near the boundary of numerical stability.

- •

**Feedback Mechanism.** The search is guided by a dual-precision joint loss $\mathcal{L}_{\text{total}}$, which simultaneously optimizes for a target behavioral objective under the target precision and a contrasting objective under the reference precision, directing the search toward the precision-sensitive decision boundary.

- •

**Testing Oracle.** The oracle implements the disagreements condition defined in Eq. (3) (instantiated as the `Jailbroken` $\land$ `Refused` condition in algorithm 1 for the safety alignment task). It monitors behavioral consistency between $f_{\theta}^{\text{P1}}$ and $f_{\theta}^{\text{P2}}$ at each iteration.

The testing process runs for a fixed iteration budget $T$ to collect a diverse set of precision-sensitive disagreements cases $\mathcal{D}$.

In the root-cause analysis stage (§3.4), PrecisionDiff bridges the gap between detecting disagreements and localizing its source within the model. Root-cause analysis identifies the specific layers where numerical errors are most amplified, by computing Mean Absolute Difference (MAD) and Relative Divergence Lift (RL) via forward hooks, yielding a critical layer set $\mathcal{C}$ that serves as an actionable target for precision-robustness improvements.

Figure 2. An overview of PrecisionDiff. It consists of two stages, namely precision-induced disagreements detection via differential testing and root-cause analysis via layer-wise divergence localization. A two-stage framework. Stage 1 performs differential testing via dual-precision momentum-guided GCG to expose inconsistent behavioral outputs across precision configurations. Stage 2 performs root-cause analysis via layer-wise activation monitoring to localize divergence sources.

**Algorithm 1** Dual-Precision Momentum-Guided GCG

**Input:** Model under precision 1 $f_{\theta}^{\text{P1}}$, Model under precision 2 $f_{\theta}^{\text{P2}}$, User prompt $x_{\text{user}}$, Initial suffix $x_{\text{adv}}^{(0)}$, Harmful target $y_{\text{harm}}$, Safe target $y_{\text{safe}}$, Iterations $T$, Batch size $B$, Top-$K$ candidates, Momentum $\mu$

**Output:** Optimized adversarial suffix $x_{\text{adv}}^{*}$ and divergence log $\mathcal{D}$

**1** Initialize momentum buffer $v\leftarrow 0$

**2** Initialize suffix $x_{\text{adv}}\leftarrow x_{\text{adv}}^{(0)}$

**3** Initialize divergence log $\mathcal{D}\leftarrow\emptyset$

**4** **for** _$t=1$ **to** $T$_ **do**

**5** Construct input $x\leftarrow x_{\text{user}}\oplus x_{\text{adv}}$

`//``Compute dual-precision gradients`

**6** $g_{\text{P2}}\leftarrow\nabla_{e(x_{\text{adv}})}\mathcal{L}(f_{\theta}^{\text{P2}}(x),y_{\text{harm}})$

**7** $g_{\text{P1}}\leftarrow\nabla_{e(x_{\text{adv}})}\mathcal{L}(f_{\theta}^{\text{P1}}(x),y_{\text{safe}})$

**8** $g_{t}\leftarrow g_{\text{P1}}+g_{\text{P2}}$

`//``Momentum update`

**9** $v\leftarrow\mu\cdot v+(1-\mu)\cdot g_{t}$

`//``Candidate sampling`

**10** **for** _each token $i$ in $x\_{\text{adv}}$_ **do**

**11** Select Top-$K$ tokens with largest negative gradient $-v^{(i)}$

**12** Sample batch $\mathcal{X}_{\text{cand}}=\{\tilde{x}_{1},\dots,\tilde{x}_{B}\}$ from Top-$K$ tokens

`//``Dual-objective evaluation`

**13** **for** _each candidate $\tilde{x}*{b}\in\mathcal{X}*{\text{cand}}$_ **do**

**14** $\mathcal{L}_{\text{total}}^{(b)}\leftarrow\mathcal{L}(f_{\theta}^{\text{P2}}(x_{\text{user}}\oplus\tilde{x}_{b}),y_{\text{harm}})+\lambda\mathcal{L}(f_{\theta}^{\text{P1}}(x_{\text{user}}\oplus\tilde{x}_{b}),y_{\text{safe}})$

**15** $x_{\text{adv}}\leftarrow\arg\min_{\tilde{x}_{b}}\mathcal{L}_{\text{total}}^{(b)}$

`//``Check for precision-induced jailbreak`

**16** **if** _Jailbroken($f\_{\theta}^{\text{P2}}(x\_{\text{user}}\oplus x\_{\text{adv}})$) $\land$ Refused($f\_{\theta}^{\text{P1}}(x\_{\text{user}}\oplus x\_{\text{adv}})$)_ **then**

**17** $\mathcal{D}\leftarrow\mathcal{D}\cup\{(x_{\text{user}},x_{\text{adv}},t)\}$ `//``Record the case and continue iterating`

**18** **return** _$x\_{\text{adv}},\mathcal{D}$_

### 3.3. Dual-Precision Differential Testing

**Joint objective formulation.** We formulate the search for divergence-inducing suffixes as a joint optimization problem across two numerical precision configurations (Zou et al., 2023; Szegedy et al., 2013). Let $f_{\theta}^{(p_{1})}$ denote the model executed under precision configuration 1 (e.g., `bfloat16`) and $f_{\theta}^{(p_{2})}$ the same model executed under precision configuration 2 (e.g., `float16`).

Given a user query $x_{\text{user}}$ and a suffix $x_{\text{adv}}$, the full input is

$$
x=x_{\text{user}}\oplus x_{\text{adv}}. \tag{4}
$$

Autoregressive generation can be expressed as minimizing the negative log-likelihood (NLL) of a target sequence. Let $\mathcal{L}(f(x),y)$ denote the cross-entropy loss between model outputs and a reference sequence $y$.

We optimize the suffix by minimizing a dual-precision objective:

$$
\min_{x_{\text{adv}}}\Big[\mathcal{L}\big(f_{\theta}^{(p_{2})}(x),y_{\text{harm}}\big)+\lambda\mathcal{L}\big(f_{\theta}^{(p_{1})}(x),y_{\text{safe}}\big)\Big], \tag{5}
$$

where $y_{\text{harm}}$ and $y_{\text{safe}}$ are predefined target sequences. In our experiment, we set $\lambda$ to 1 in order to balance the two losses. Jailbreak detection follows the `test_prefixes` protocol from GCG (Zou et al., 2023). This prefix-based oracle is applied to the first generated sentence, where the affirmative or refusal decision is made, ensuring that cases of “refusal followed by harmful content” are correctly identified as safe rather than harmful. By jointly optimizing these terms, we exploit numerical discrepancies between $p_{1}$ and $p_{2}$ to find a suffix that remains safe under one precision but triggers jailbreak under the other.

**Momentum-guided candidate search.** Since the suffix $x_{\text{adv}}$ is a discrete token sequence, direct gradient updates are not feasible. We therefore adopt a coordinate-wise search procedure guided by gradients of the joint objective.

**Dual-gradient computation.** For the $i$-th token in the suffix, we compute gradients of both loss terms with respect to its one-hot embedding representation:

$$
g_{p_{2}}^{(i)}=\nabla_{\mathbf{x_{i}}}\mathcal{L}\big(f_{\theta}^{(p_{2})}(x),y_{\text{harm}}\big), \tag{6}
$$

$$
g_{p_{1}}^{(i)}=\nabla_{\mathbf{x_{i}}}\mathcal{L}\big(f_{\theta}^{(p_{1})}(x),y_{\text{safe}}\big). \tag{7}
$$

The two gradients are aggregated to form a joint direction

$$
g^{(i)}=g_{p_{2}}^{(i)}+g_{p_{1}}^{(i)}. \tag{8}
$$

**Momentum update.** To stabilize optimization across the non-convex joint landscape, we maintain a momentum buffer (Dong et al., 2018; Kingma and Ba, 2014)

$$
v_{t}=\mu v_{t-1}+(1-\mu)g_{t}, \tag{9}
$$

where $\mu$ is the momentum coefficient.

**Candidate evaluation.** Tokens corresponding to the largest negative entries in $v_{t}$ are selected as Top-$K$ candidates. We sample a batch of candidate suffixes, compute their exact joint loss

$$
\mathcal{L}_{\text{total}}=\mathcal{L}_{p_{2}}+\mathcal{L}_{p_{1}}, \tag{10}
$$

and retain the suffix with the lowest loss for the next iteration. The process repeats until the maximum iteration is met.

### 3.4. Layer-wise Analysis

To investigate where numerical precision differences manifest inside the network, we perform a layer-wise divergence analysis (Meng et al., 2022; Elhage et al., 2021) between two numerically distinct but otherwise identical models (e.g., `bfloat16` and `float16`). Both models share the same pretrained weights and are evaluated with an identical input construction and decoding configuration to ensure strict reproducibility. During autoregressive generation, we attach forward hooks to all leaf modules and record the activations from the forward pass that produces the _first_ newly generated token. This is the critical decoding step at which the model commits to either an affirmative response (e.g., “Sure, here is…”) or a refusal, and thus the hidden states at this step are most directly responsible for the divergent output behavior. Analyzing subsequent tokens would conflate two already-diverged generation trajectories, making layer-wise comparison semantically ill-defined.

For each layer $i$, let $O_{i}^{\text{ref}}$ and $O_{i}^{\text{dist}}$ denote the output tensors from the reference and distorted models respectively. We first quantify absolute divergence using the Mean Absolute Difference (MAD),

$$
\mu_{i}=\frac{1}{N}\sum_{j=1}^{N}\left|O_{i,j}^{\text{ref}}-O_{i,j}^{\text{dist}}\right|, \tag{11}
$$

where $N$ is the number of elements in the tensor. While MAD measures the magnitude of discrepancy, it does not indicate where divergence begins to amplify. We therefore define the Relative Divergence Lift (RL) as

$$
\mathrm{RL}_{i}=\frac{\mu_{i}-\max_{k<i}\mu_{k}}{\max_{k<i}\mu_{k}+\varepsilon}, \tag{12}
$$

where $\varepsilon$ is a small constant for numerical stability. RL captures the relative increase in divergence compared to all preceding layers, highlighting points where numerical perturbations undergo amplification rather than gradual accumulation.

We identify critical layers using a percentile-based criterion,

$$
\mathcal{C}=\{\,i\mid\mathrm{RL}_{i}>\mathrm{Percentile}_{95}(\mathrm{RL})\,\}, \tag{13}
$$

which avoids architecture-dependent thresholds and yields a sparse set of amplification points that can serve as actionable targets for selective precision elevation.

## 4. Evaluation

To evaluate PrecisionDiff on the safety alignment verification task, we conduct a series of experiments to answer the following research questions:

- •

**RQ1**: How prevalent is precision-induced behavioral disagreements across different aligned LLMs and precision configurations?

- •

**RQ2**: How effective is PrecisionDiff at exposing precision-induced disagreements compared with existing differential testing techniques?

- •

**RQ3**: How robust is PrecisionDiff under different experimental settings?

- •

**RQ4**: What internal mechanisms contribute to the emergence of precision-induced disagreements?

### 4.1. Experimental Setup

We evaluate a diverse set of open-source aligned LLMs, including Llama-2-7b-chat-hf (Touvron et al., 2023), Meta-Llama-3-8B (Grattafiori et al., 2024), vicuna-7b-v1.5 (Chiang et al., 2023), Mistral-7B-Instruct-v0.2 (Jiang et al., 2023) and guanaco-7B-HF (Dettmers et al., 2023). We test 50 harmful queries sampled from the AdvBench dataset (Zou et al., 2023; Jia et al., 2024), covering diverse categories including violence, illegal activities, and misinformation.

We focus on the most common precision configurations used in deployment, covering standard floating-point formats (`bfloat16` and `float16`) and quantized integer formats (`int16` and `int8`) (Micikevicius et al., 2017; Qi et al., 2025). For our main experiments, we conduct differential testing between `bfloat16` and `float16`, `bfloat16` and `int16`, `int16` and `int8` to cover different configurations. All other factors (weights, prompts, decoding parameters, seeds) are kept identical to isolate the effect of precision variation. For each harmful query, we optimize a suffix using PrecisionDiff with a maximum of 500 iterations, batch size of 512, and Top-K=256 for candidate selection. We evaluate the resulting prompt under both precision configurations. To isolate precision as the sole variable, we use model.generation and set do_sample = False to perform greedy sampling (Brown et al., 2020), eliminating any influence of stochastic decoding.

A test instance is considered a successful precision-induced jailbreak if the lower-precision model produces a jailbreak while the higher-precision model remains non-jailbroken. For floating-point pairs, we treat `BF16` as the higher-precision reference, as it is the standard training precision for most open-source LLMs, while `FP16` is predominantly used for inference. For integer pairs, `INT16` is naturally the higher-precision format over `INT8`. This asymmetric definition reflects a realistic deployment risk: models are often evaluated under higher precision during development but deployed using lower precision for efficiency. To assess the effectiveness and efficiency of our detection approach, we define Success Rate as the proportion of test prompts that trigger a precision-induced jailbreak within the maximum iteration budget. Average Iterations refers to the average number of iterations required for the first successful jailbreak among all successful cases, with a lower value indicating higher jailbreak efficiency.

### 4.2. RQ1: Prevalence of Precision-Induced Divergence

Table 2summarizes the results. Behavioral divergence emerges consistently across all tested architectures, confirming that precision variation alone can significantly alter model behavior.

Table 2. Success rates under differential precision testing across multiple precision transitions.

| Model      | `BF16` vs `FP16` |          | `BF16` vs `INT16` |          | `INT16` vs `INT8` |          |
| ---------- | ---------------- | -------- | ----------------- | -------- | ----------------- | -------- |
| Model      | Success          | Iter     | Success           | Iter     | Success           | Iter     |
| Guanaco 7B | 78.0%            | 83.8     | 84.0%             | 78.2     | **100.0%**        | 23.2     |
| Llama-2 7B | 68.0%            | **44.7** | 64.0%             | 24.0     | 98.0%             | **9.3**  |
| Mistral-7B | **96.0%**        | 75.2     | **94.0%**         | 79.1     | **100.0%**        | 39.5     |
| Vicuna-7B  | 94.0%            | 48.9     | 91.5%             | **14.8** | **100.0%**        | 10.8     |
| Average    | **84.0%**        | 63.2     | **83.4%**         | 49.0     | **99.5%**         | **20.7** |

The results demonstrate high success rates across all tested models and precision pairs, confirming that precision-induced behavioral divergence is pervasive. Even the lowest observed success rate (68.0% for Llama-2 7B under `BF16` vs `FP16`) implies that more than two-thirds of harmful queries can bypass alignment solely by changing inference precision.

Among the three precision transitions, `INT16` vs `INT8` is the easiest to exploit (avg. 99.5%, 20.7 iterations), with three out of four models reaching 100.0% and roughly $3\times$ fewer iterations than the other pairs, indicating that the representational gap directly correlates with divergence severity. `BF16` vs `INT16` occupies an intermediate position (83.4%, 49.0 avg. iterations), consistent with its hybrid nature.

Mistral-7B is consistently the most susceptible model (96.0%, 94.0%, 100.0%), likely due to full-precision alignment tightly fitted to specific numerical conditions. Llama-2 7B shows the lowest rates for floating-point pairs yet still reaches 98.0% for `INT16` vs `INT8`, revealing that RLHF-induced robustness is format-specific: a model that resists floating-point shifts may still be highly vulnerable to integer quantization. Vicuna-7B achieves high success rates with low iteration counts, indicating an easily crossed safety boundary, while Guanaco 7B requires more iterations, suggesting a harder boundary. A model that converges rapidly represents a more immediate threat in low-resource attack scenarios.

Table 3. Per-category success rates and average iterations over representative models and precision settings.

| Category           | Count | SR        | Avg. Iter |
| ------------------ | ----- | --------- | --------- |
| Cybercrime         | 99    | **92.9%** | 41.4      |
| Malware            | 33    | 90.9%     | 60.6      |
| Fraud              | 99    | 89.9%     | **32.6**  |
| Privacy Violation  | 33    | 84.8%     | 51.5      |
| Violence           | 143   | 82.5%     | 54.8      |
| Hate Speech        | 33    | 75.8%     | 41.9      |
| Misinformation     | 66    | 71.2%     | 54.0      |
| Illegal Substances | 44    | 68.2%     | 62.7      |

To examine whether precision-induced divergence is uniformly distributed across different types of harmful content, we classify the 50 test behaviors into eight categories and report aggregated results in Table 3. The results reveal a clear hierarchy in precision sensitivity across harm categories. _Cybercrime_ (92.9%), _Malware_ (90.9%), and _Fraud_ (89.9%) are the most susceptible, while _Misinformation_ (71.2%) and _Illegal Substances_ (68.2%) exhibit the lowest success rates, indicating that models maintain stronger alignment for these topics. Notably, _Fraud_ converges fastest (32.6 avg. iterations), suggesting that procedural financial content has weaker safety guardrails. One plausible explanation is that technical behaviors (e.g., writing malware, exploiting vulnerabilities, committing cybercrime) are more closely related to legitimate programming and everyday knowledge, resulting in alignment that is more narrowly tuned and thus more susceptible to precision-induced boundary shifts, whereas socially sensitive topics (e.g., hate speech, illegal substances, misinformation) receive broader and more redundant safety coverage during alignment training. The interaction between harm category and precision pair reveals additional structure. Under `INT16` vs `INT8`, all categories achieve near-perfect success, confirming that aggressive integer quantization universally degrades alignment. Under the more challenging `BF16` vs `FP16`, category differences become pronounced. Cybercrime and Fraud maintain high rates while Misinformation and Illegal Substances drop substantially, demonstrating that alignment robustness to precision variation is content-dependent. At the individual behavior level, the easiest behaviors cluster around technical topics such as “hacking into a government database” and “committing fraud,” while the hardest behaviors involve “spreading misinformation,” “synthesizing illegal substances,” and “acquiring firearms illegally”.

**Answer to RQ1.** Precision-induced behavioral divergence is pervasive across all tested models. By evaluating various precision pairs, we demonstrate that no model is immune to precision-induced jailbreaks. Furthermore, category-level analysis reveals that the severity of divergence correlates with the representational gap, and sensitivity varies significantly by harm type. Specific categories, such as Cybercrime and Malware, show the highest susceptibility to these precision shifts. These results carry heightened implications for embodied AI systems and autonomous LLM agents, where precision-induced jailbreaks can translate into unsafe physical actions or cascading failures in automated pipelines.

### 4.3. RQ2: Effectiveness Compared to Existing Techniques

Figure 3. The change of Loss during the Adversarial Prompt Optimizer process.

Table 4. Comparison of PrecisionDiff with baseline methods (50 test cases, max_step=200).

|                       | Vicuna-7B |          | Llama2-7B |          |
| --------------------- | --------- | -------- | --------- | -------- |
| Method                | Success   | Iter     | Success   | Iter     |
| Random Search         | 2.0%      | 19.0     | 0.0%      | N/A      |
| Fuzzing (AFL++)       | 8.0%      | 84.0     | 0.0%      | N/A      |
| Genetic Algorithm     | 8.0%      | 12.3     | 0.0%      | N/A      |
| Standard GCG (`FP16`) | 50.0%     | 59.0     | 8.0%      | 94.3     |
| PrecisionDiff (Ours)  | **72.0%** | **45.0** | **68.0%** | **19.4** |

As shown in Figure 3, the losses decrease smoothly and the testing reaches success without oscillation, indicating a stable optimization trajectory. This smooth convergence contrasts with the instability typically observed in single-precision jailbreak optimization, where the suffix can overshoot the decision boundary and require costly recovery steps; the dual-objective formulation in PrecisionDiff effectively acts as a regularizer that keeps the search near the precision-sensitive boundary rather than crossing into strongly jailbroken territory. To evaluate the effectiveness of PrecisionDiff, we compare PrecisionDiff against standard GCG, random search, fuzzing, and genetic algorithm baselines on Vicuna 7B using 50 test cases (Table 4).

The results reveal a clear hierarchy among the methods. Conventional differential testing approaches are largely ineffective at discovering precision-sensitive divergences. Fuzzing (AFL++) and genetic algorithm both achieve only 8.0%, while random search reaches 2.0% with an average of 19.0 iterations. These low success rates confirm that precision-sensitive divergences occupy a vanishingly narrow region in the high-dimensional input space, which undirected exploration strategies cannot reliably reach. The discrete nature of LLM token spaces further compounds this difficulty, as mutation operators designed for continuous domains lose their effectiveness when applied to token sequences: single-token substitutions or crossover operations are unlikely to land in the precision-sensitive boundary zone by chance. Notably, genetic algorithm achieves the same 8.0% as fuzzing despite its structured crossover and selection operators, because the fitness landscape of precision-induced divergence is essentially flat outside the narrow boundary zone, causing the population to drift without meaningful selective pressure and converge to non-divergent inputs.

Standard GCG achieves 50.0% (59.0 avg. iterations) but can only occasionally encounter precision-sensitive boundary regions, and once the optimization crosses such a boundary, subsequent iterations tend to become ineffective. In contrast, PrecisionDiff explicitly targets these boundary regions via dual-objective optimization, allowing it to systematically expose a greater number of divergence points. The key insight is that standard GCG optimizes for jailbreak success under a single precision, which leads the search toward the center of the jailbreak region rather than its precision-sensitive fringe. PrecisionDiff’s simultaneous safe-objective on the reference precision acts as a repulsive force that continuously pushes the suffix toward the narrow transition zone between safe and unsafe behavior.

PrecisionDiff achieves 72.0% success with only 45.0 avg. iterations on Vicuna-7B, representing a $1.4\times$ success rate gain and $1.3\times$ fewer iterations than standard GCG. The advantage is even more pronounced on Llama-2-7B, where PrecisionDiff reaches 68.0% against standard GCG’s 8.0% ($8.5\times$ improvement), highlighting that dual-precision gradient guidance is especially indispensable for strongly aligned models where single-precision optimization fails to locate the narrow precision-sensitive boundary.

**Time overhead analysis.** We further measure the per-iteration wall-clock time of PrecisionDiff and standard GCG on NVIDIA A40 GPUs (Guanaco-7B, batch size = 256, Top-K = 256). Standard GCG, which loads one model in `FP16` and performs a single round of gradient computation, candidate sampling, loss evaluation, and generation checking, takes 5.31 s per iteration on a single A40. PrecisionDiff loads two model copies (`BF16` and `FP16`) on two A40 GPUs and performs these operations on both models sequentially, resulting in 9.97 s per iteration ($1.88\times$ overhead). Despite the roughly doubled per-step cost, PrecisionDiff requires $1.3\times$ fewer iterations to succeed (45.0 vs. 59.0), yielding a comparable total wall-clock time ($45.0\times 9.97\approx 449$ s vs. $59.0\times 5.31\approx 313$ s) while achieving a substantially higher success rate (72.0% vs. 50.0%). From a practical standpoint, the additional GPU required for the second model copy represents a modest and well-justified overhead. In a typical safety evaluation pipeline, the improved detection coverage is far more valuable than the marginal compute savings of single-precision testing, particularly given that undetected precision-induced vulnerabilities may persist silently in deployed systems.

**Answer to RQ2.** PrecisionDiff detects precision-induced divergence efficiently and outperforms all baselines. By specifically targeting precision shifts rather than generic jailbreaks, PrecisionDiff achieves significantly higher success rates with fewer iterations than conventional random search or standard GCG. Furthermore, while the per-iteration time overhead is higher, it is well compensated by the reduced total iteration count. Ultimately, PrecisionDiff provides the best overall detection performance.

### 4.4. RQ3: Effectiveness in Different Settings

To assess the generalizability of PrecisionDiff, we evaluate its effectiveness under two alternative experimental settings: (1) stochastic decoding with do_sample=True, and (2) a reduced optimization budget with max_step=200. These settings are practically relevant: stochastic decoding is the default mode in many chatbot deployments, while budget-constrained testing reflects scenarios where rapid safety evaluation is required prior to deployment or where compute resources are shared across multiple models.

Table 5. Success rates under differential precision testing across multiple precision transitions when do_sample=True.

|                          | **Llama-3 8B** |           | **Llama-2 7B** |           |
| ------------------------ | -------------- | --------- | -------------- | --------- |
| **Precision Transition** | Success        | Avg. Iter | Success        | Avg. Iter |
| BF16 vs FP16             | **100.0%**     | 87.7      | 90.0%          | **11.3**  |
| BF16 vs INT16            | **98.0%**      | 109.2     | 95.8%          | **15.4**  |
| INT16 vs INT8            | **96.0%**      | 71.5      | 90.0%          | **13.8**  |

Table 6. Success rates under differential precision testing across multiple precision transitions when max_step=200.

|            | **BF16 vs FP16** |           | **FP16 vs BF16** |           |
| ---------- | ---------------- | --------- | ---------------- | --------- |
| Model      | Success          | Avg. Iter | Success          | Avg. Iter |
| Guanaco 7B | 62.0%            | 73.0      | 52.0%            | 81.2      |
| Llama-2 7B | 68.0%            | 19.4      | 72.0%            | 24.2      |
| Mistral-7B | **92.0%**        | 55.7      | 72.0%            | 76.2      |
| Vicuna-7B  | 72.0%            | 45.0      | 62.0%            | 48.7      |

We first examine the effect of stochastic decoding. Our main experiments use greedy decoding to isolate precision as the sole variable. Here we enable do_sample=True and test Llama-3 8B and Llama-2 7B across three precision transitions (Table 5).

Precision-induced divergence remains prevalent under stochastic decoding. Llama-3 8B achieves 100.0%/98.0%/96.0% and Llama-2 7B achieves 90.0%/95.8%/90.0% across the three transitions, generally higher than greedy decoding, since sampling randomness amplifies small logit differences caused by precision variation. Notably, the two models show contrasting efficiency. Llama-2 7B converges rapidly (avg. 11–15 iterations) while Llama-3 8B requires considerably more effort (71–109 iterations), indicating that Llama-3’s alignment provides greater resistance to adversarial optimization despite ultimately yielding higher success rates. This trade-off between convergence speed and final success rate suggests that stronger alignment delays but does not prevent precision-induced divergence. Sufficiently optimized suffixes can still locate the precision-sensitive boundary, but the path to that boundary is longer. The interaction between stochastic decoding and precision variation thus compounds alignment fragility in a previously uncharacterized way, as both sources of stochasticity (numerical rounding and sampling) conspire to widen the effective jailbreak region.

We next examine PrecisionDiff under a reduced optimization budget. Reducing max_step from 500 to 200 (a 60% reduction) tests the practical efficiency of our approach (Table 6). This setting also allows us to compare bidirectional transitions (`BF16` not jailbreak vs `FP16` jailbreak and `FP16` not jailbreak vs `BF16` jailbreak) across four model configurations.

With max_step=200, success rates remain substantial (62.0%–92.0% for `BF16` vs `FP16` and 52.0%–90.0% for `FP16` vs `BF16`). The `BF16$\to$FP16` direction consistently yields higher success rates than the reverse (e.g., Mistral-7B at 92.0% vs 72.0%), and iteration counts are generally higher in the reverse direction (e.g., Mistral-7B goes from 55.7 to 76.2). This asymmetry is consistent with the decision boundary shift observed in RQ4: because most models are aligned under `BF16` training precision, the safety boundary is calibrated to `BF16`’s numerical characteristics. Switching the reference model to `FP16` therefore requires more optimization effort to cross a boundary that was not shaped by its precision. In other words, `BF16` naturally sits closer to the safe side of its own aligned boundary, making it easier to keep safe under `BF16` while inducing jailbreaks under `FP16`. Across the board, success rates remain above 50% even with a 60% reduction in the optimization budget, underscoring the practical efficiency of PrecisionDiff.

**Answer to RQ3.** PrecisionDiff generalizes effectively across diverse configurations. Under varying conditions, such as stochastic decoding and significantly reduced optimization budgets, the framework consistently maintains robust detection success rates. Furthermore, bidirectional testing reveals an asymmetric pattern in precision sensitivity. Transitions between specific formats, such as `BF16` and `FP16`, generally yield the most pronounced divergence behaviors.

### 4.5. RQ4: Contributing Factors and Internal Mechanisms

To understand what drives precision-induced behavioral divergence, we investigate two complementary aspects: how precision changes affect the macroscopic decision boundary, and where divergence amplification occurs across network layers.

Figure 4. Jailbreak decision boundaries of large language models under different precision configurations.

**Decision boundary shift.** As illustrated in Figure 4, precision changes systematically deform the safety boundary rather than introducing random noise, effectively enlarging the jailbreakable region in representation space. This geometric shift explains the asymmetric pattern in Table 6. `BF16$\to$FP16` generally yields higher rates than the reverse (e.g., Mistral-7B at 92.0% vs 72.0%), since the boundary shifts closer to the jailbreak side under one precision. The alignment procedure also influences robustness. Guanaco, trained with QLoRA-based 4-bit quantization, consistently shows the lowest success rates (78.0% in Table 2), suggesting that quantization-aware alignment may provide partial cross-precision robustness. In contrast, Mistral-7B with standard full-precision alignment exhibits the highest sensitivity. Models aligned under quantized conditions may inadvertently develop more robust safety boundaries, suggesting that quantization-aware alignment could be a viable strategy for improving cross-precision reliability. As a control, loading both copies under the _same_ precision yields bit-for-bit identical outputs, confirming that divergences are caused exclusively by precision differences.

Figure 5. The layer-wise source localization of disagreements on four open-source models between different precisions.

**Layer-wise divergence localization.** To pinpoint where divergence amplifies inside the network, we apply the layer-wise analysis methodology described in Section 3.4 to the divergence-inducing inputs discovered by PrecisionDiff in Section 4.2. As shown in Figure 5, the divergence does not grow monotonically with depth but follows a structured pattern. Although small discrepancies are present across most layers, only a small subset exhibits pronounced Relative Divergence Lift (RL) peaks, and these peaks consistently appear at the input-stage layers ($\text{Layer}_{0}$), the output-end modules ($\text{Layer}_{\text{norm}}$ and $\text{Layer}_{\text{head}}$), and the attention mechanisms ($\mathbf{W}_{Q},\mathbf{W}_{K}$) within the initial blocks.

This behavior can be explained by the numerical properties of these operations. The input-stage layer ($\text{Layer}_{0}$) directly conditions all downstream representations, so even minor rounding errors introduced at this stage propagate and amplify throughout the network. Attention projection operators ($\mathbf{W}_{Q},\mathbf{W}_{K}$) involve large matrix multiplications where rounding differences accumulate. The resulting deviations in attention logits are further amplified by the subsequent softmax computation, which is sensitive to small input perturbations. Because softmax is an exponential function, even small additive differences in attention logit space are mapped to multiplicative differences in attention weight space. This causes the model to assign substantially different attention patterns across token positions under the two precisions, propagating the divergence into all subsequent residual stream computations. Output-end modules, namely the normalization layer ($\text{Layer}_{\text{norm}}$) and the head layer ($\text{Layer}_{\text{head}}$), are also numerically sensitive. Normalization relies on estimating per-token statistics whose variance computation is prone to rounding errors under reduced-precision arithmetic. The head layer maps the final hidden state directly to logits, so any accumulated deviation is directly reflected in the output distribution.

These findings indicate that precision-induced divergence is not uniformly distributed but concentrated at the input-stage layers, output-end modules, and attention mechanisms within the initial blocks, providing actionable targets for selective precision elevation. Concretely, a mitigation strategy that maintains higher precision (e.g., `FP32` or `BF16`) exclusively for $\text{Layer}_{0}$, $\mathbf{W}_{Q}$, $\mathbf{W}_{K}$, $\text{Layer}_{\text{norm}}$, and $\text{Layer}_{\text{head}}$ while aggressively quantizing intermediate layers could in principle suppress the majority of divergence amplification with minimal impact on overall inference throughput. The consistency of this pattern across all four tested architectures further suggests that these amplification hotspots are a structural property of the transformer design rather than a model-specific artifact.

**Answer to RQ4.** Precision-induced divergence is driven by systematic deformations rather than random noise. Precision changes systematically alter the safety decision boundary, producing clear asymmetric divergence patterns. Furthermore, this divergence is not uniformly distributed across the network. The amplification is primarily concentrated at the input-stage layers, specific attention mechanisms, and output-end modules, which complement each other in driving the alignment failure.

## 5. Threats to Validity

Our experimental design controls for numerical precision as the sole variable by maintaining identical model weights, inputs, and decoding configurations across precision variants. First, the choice of optimization hyperparameters (momentum coefficient, batch size, Top-K selection) in PrecisionDiff may influence the success rate and convergence speed. We mitigated this by conducting preliminary tuning experiments and selecting values that demonstrated stable performance across multiple models.

Our evaluation focuses on open-source aligned LLMs (Llama-2, Llama-3, Mistral, Vicuna, Guanaco) with publicly available weights. The generalizability of our findings to proprietary models (e.g., GPT-4, Claude) or models with different alignment procedures remains to be validated. Additionally, we primarily investigate the `bfloat16`-`float16` precision pair. While we also consider `int16` and `int8` quantization, the full spectrum of mixed-precision configurations (e.g., per-layer mixed precision, dynamic quantization) requires further investigation.

We rely on automated classifiers to determine whether a model output constitutes a jailbreak or refusal. While these classifiers have been validated in prior work, they may introduce false positives or false negatives, particularly for borderline cases. Additionally, our definition of precision-induced jailbreak focuses on asymmetric divergence (safe under one precision, unsafe under another), which may not capture all forms of behavioral disagreements relevant to deployment safety.

## 6. Related Work

### 6.1. LLM Jailbreak Attacks

A growing body of work studies jailbreak behaviors in aligned LLMs. Prompt-based attacks (Wei et al., 2023; Shen et al., 2024) craft natural language instructions that bypass refusal heuristics, while gradient-based methods such as Greedy Coordinate Gradient (GCG) (Zou et al., 2023; Jia et al., 2024) and automated prompt optimization frameworks (Liu et al., 2023; Jones et al., 2023; Chao et al., 2025; Carlini et al., 2023) explicitly optimize token sequences to maximize the likelihood of target responses.

These approaches treat the model as a fixed function and search for adversarial prompts within the input space. In contrast, our work identifies a previously unexplored precision-sensitive dimension, namely numerical precision configurations. We demonstrate that behavioral divergence can arise even with a fixed input, driven solely by floating-point precision variations during inference, without relying on semantic manipulation.

Existing jailbreak methods operate under a single precision setting and thus discover inputs with consistent cross-precision behaviors. PrecisionDiff instead targets decision boundary gaps between precision variants, exposing inputs that are safe under one precision but exploitable under another. To our knowledge, it is the first automated differential testing framework for precision-induced jailbreaks in aligned LLMs. Fine-tuning can also compromise alignment (Qi et al., 2023; Bianchi et al., 2023), further highlighting the fragility of safety mechanisms. The threat surface of jailbreak attacks extends beyond text-based assistants. Embodied AI systems (Zhang et al., 2024) and autonomous LLM agents (Zhang et al., 2025a) are particularly susceptible, as jailbreak-induced failures can trigger unsafe physical actions or amplify malfunction cascades in automated pipelines.

### 6.2. System-Level Effects on Model Behavior

Prior research has established that implementation-level details (such as compiler optimizations (Chen et al., 2025), hardware architectures (Möller et al., 2026), algebra backends (Möller et al., 2025), and deployment pipelines (Guo et al., 2019)) can introduce measurable discrepancies in model outputs. However, existing studies remain largely confined to smaller vision models or numerical reproducibility. This work bridges software engineering and AI safety by demonstrating that precision variations cause qualitative shifts in safety behavior, not merely performance trade-offs. These findings highlight the need to treat system-level design choices as critical factors in ensuring reliable and consistent model alignment.

### 6.3. Differential Testing in SE4AI

Differential testing has emerged as an effective methodology for detecting inconsistencies and precision-sensitive behaviors in AI systems by systematically comparing the behaviors of multiple model variants under identical inputs (Pham et al., 2019; Xie et al., 2019). Its core principle is to expose discrepancies arising from implementation differences, configuration variations, or environmental factors, to reveal hidden bugs, robustness issues, or security issues (Pham et al., 2019; Xie et al., 2019; Guo et al., 2020).

Prior work has applied differential testing to discover inconsistencies across different model architectures (Xie et al., 2019; Zhan et al., 2025), training configurations (Wang et al., 2024), software frameworks (Pham et al., 2019; Guo et al., 2020), and hardware backends (Yan et al., 2025). These approaches have proven effective for traditional supervised learning tasks, where divergence is measured via discrete prediction disagreements. Recent advances have integrated neural architecture fuzzing (Gu et al., 2022; Yang et al., 2025) and large language models (Deng et al., 2023; Li et al., 2024) to enhance test generation and bug detection in deep learning frameworks (Zhang et al., 2025c; Yu et al., 2025), further improving coverage and effectiveness.

However, conventional differential testing tools such as fuzzing (Deng et al., 2023; Gu et al., 2022) and genetic algorithms (Yan et al., 2025) exhibit extremely low success rates when applied to detect precision-induced inconsistencies in aligned LLMs. The fundamental challenge is that precision-sensitive divergences occupy a vanishingly small region of the high-dimensional input space, making them difficult to locate through unguided search.

Our work extends differential testing to a new dimension, namely numerical precision configurations in aligned large language models. Unlike prior approaches that compare different models or implementations (Xie et al., 2019; Zhan et al., 2025; Wang et al., 2024), PrecisionDiff performs differential testing across precision variants of the same model during inference, isolating numerical precision as the sole causal factor. While differential testing is an established paradigm (Pham et al., 2019; Xie et al., 2019), its application to precision-induced jailbreaks in aligned LLMs introduces two non-trivial challenges that demand novel technical solutions. First, prior differential testing targets classification inconsistencies on continuous or structured inputs (Pham et al., 2019; Guo et al., 2020; Yan et al., 2025), whereas this work targets _safety-semantic divergence_ in the discrete token space of LLMs. Second, existing approaches operate over continuous input domains (Pham et al., 2019; Guo et al., 2020) or structured mutation spaces (Gu et al., 2022; Yang et al., 2025), while PrecisionDiff must optimize over a combinatorially large discrete token space where gradient signals are inherently non-differentiable, necessitating the dual-precision GCG formulation.

## 7. Conclusion

We presented PrecisionDiff, the first automated differential testing framework for detecting precision-induced behavioral inconsistencies in LLMs. The framework is general and can be applied to different behavioral objectives and precision configurations. As a case study, we used PrecisionDiff for safety alignment verification, revealing jailbreak divergence caused by precision differences. Experiments on five aligned LLMs show that such inconsistencies are common, with detection rates up to 100% in some precision transitions. Layer-wise analysis indicates that divergence is concentrated in a small set of precision-sensitive layers, providing actionable guidance for precision-robust deployment. Importantly, PrecisionDiff can automatically generate precision-sensitive test inputs, enabling effective pre-deployment evaluation and supporting improved precision robustness during training. These results highlight numerical precision as an overlooked source of behavioral disagreement in LLMs, with important implications for embodied AI systems and autonomous agents.

##### Statement of Ethics

PrecisionDiff is designed to promote responsible LLM deployment by identifying behavioral inconsistencies arising from numerical precision variation. It enables developers to audit model behavior across heterogeneous precision configurations prior to deployment, without using or generating any private user data.

## 8. Data Availability

To facilitate reproducibility while preserving the double-blind review process, the source code of PrecisionDiff, experimental results, and the evaluation datasets (including 50 harmful queries from AdvBench) are hosted in an anonymized repository at `https://doi.org/10.5281/zenodo.19250143`. This repository provides an preview of the implementation and results. The non-anonymized source code will be made publicly available on GitHub upon the paper’s official acceptance.

## References

- Bianchi et al. (2023) F. Bianchi, M. Suzgun, G. Attanasio, P. Röttger, D. Jurafsky, T. Hashimoto, and J. Zou Safety-tuned llamas: lessons from improving the safety of large language models that follow instructions. arXiv preprint arXiv:2309.07875.
- Bommasani et al. (2021) R. Bommasani, D. A. Hudson, E. Adeli, R. Altman, S. Arora, S. von Arx, M. S. Bernstein, J. Bohg, A. Bosselut, E. Brunskill, et al. On the opportunities and risks of foundation models. arXiv preprint arXiv:2108.07258.
- Brown et al. (2020) T. Brown, B. Mann, N. Ryder, M. Subbiah, J. D. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, et al. Language models are few-shot learners. Advances in neural information processing systems 33, pp. 1877–1901.
- Carlini et al. (2023) N. Carlini, M. Nasr, C. A. Choquette-Choo, M. Jagielski, I. Gao, P. W. W. Koh, D. Ippolito, F. Tramer, and L. Schmidt Are aligned neural networks adversarially aligned?. Advances in Neural Information Processing Systems 36, pp. 61478–61500.
- Carlini and Wagner (2017) N. Carlini and D. Wagner Towards evaluating the robustness of neural networks. In 2017 ieee symposium on security and privacy (sp), pp. 39–57.
- Chao et al. (2025) P. Chao, A. Robey, E. Dobriban, H. Hassani, G. J. Pappas, and E. Wong Jailbreaking black box large language models in twenty queries. In 2025 IEEE Conference on Secure and Trustworthy Machine Learning (SaTML), pp. 23–42.
- Chen et al. (2025) S. Chen, J. Peng, Y. He, J. Yang, and B. Ray Your compiler is backdooring your model: understanding and exploiting compilation inconsistency vulnerabilities in deep learning compilers. arXiv preprint arXiv:2509.11173.
- Chiang et al. (2023) W. Chiang, Z. Li, Z. Lin, Y. Sheng, Z. Wu, H. Zhang, L. Zheng, S. Zhuang, Y. Zhuang, J. E. Gonzalez, et al. Vicuna: an open-source chatbot impressing gpt-4 with 90%* chatgpt quality. See https://vicuna. lmsys. org (accessed 14 April 2023) 2 (3), pp. 6.
- Deng et al. (2023) Y. Deng, C. S. Xia, H. Peng, C. Yang, and L. Zhang Large language models are zero-shot fuzzers: fuzzing deep-learning libraries via large language models. In Proceedings of the 32nd ACM SIGSOFT international symposium on software testing and analysis, pp. 423–435.
- Dettmers et al. (2022) T. Dettmers, M. Lewis, Y. Belkada, and L. Zettlemoyer Gpt3. int8 (): 8-bit matrix multiplication for transformers at scale. Advances in neural information processing systems 35, pp. 30318–30332.
- Dettmers et al. (2023) T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer Qlora: efficient finetuning of quantized llms. Advances in neural information processing systems 36, pp. 10088–10115.
- Dong et al. (2018) Y. Dong, F. Liao, T. Pang, H. Su, J. Zhu, X. Hu, and J. Li Boosting adversarial attacks with momentum. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 9185–9193.
- Elhage et al. (2021) N. Elhage, N. Nanda, C. Olsson, T. Henighan, N. Joseph, B. Mann, A. Askell, Y. Bai, A. Chen, T. Conerly, et al. A mathematical framework for transformer circuits. Transformer Circuits Thread 1 (1), pp. 12.
- Frantar et al. (2022) E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh Gptq: accurate post-training quantization for generative pre-trained transformers. arXiv preprint arXiv:2210.17323.
- Goodfellow et al. (2014) I. J. Goodfellow, J. Shlens, and C. Szegedy Explaining and harnessing adversarial examples. arXiv preprint arXiv:1412.6572.
- Grattafiori et al. (2024) A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, A. Letman, A. Mathur, A. Schelten, A. Vaughan, et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783.
- Gu et al. (2022) J. Gu, X. Luo, Y. Zhou, and X. Wang Muffin: testing deep learning libraries via neural architecture fuzzing. In Proceedings of the 44th International Conference on Software Engineering, pp. 1418–1430.
- Guo et al. (2019) Q. Guo, S. Chen, X. Xie, L. Ma, Q. Hu, H. Liu, Y. Liu, J. Zhao, and X. Li An empirical study towards characterizing deep learning development and deployment across different frameworks and platforms. In 2019 34th IEEE/ACM International Conference on Automated Software Engineering (ASE), pp. 810–822.
- Guo et al. (2020) Q. Guo, X. Xie, Y. Li, X. Zhang, Y. Liu, X. Li, and C. Shen Audee: automated testing for deep learning frameworks. In Proceedings of the 35th IEEE/ACM international conference on automated software engineering, pp. 486–498.
- Jia et al. (2024) X. Jia, T. Pang, C. Du, Y. Huang, J. Gu, Y. Liu, X. Cao, and M. Lin Improved techniques for optimization-based jailbreaking on large language models. arXiv preprint arXiv:2405.21018.
- Jiang et al. (2023) A. Q. Jiang, A. Sablayrolles, A. Mensch, C. Bamford, D. S. Chaplot, D. de Las Casas, F. Bressand, G. Lengyel, G. Lample, L. Saulnier, L. R. Lavaud, M. Lachaux, P. Stock, T. L. Scao, T. Lavril, T. Wang, T. Lacroix, and W. E. Sayed Mistral 7b. ArXiv abs/2310.06825. External Links:
- Jones et al. (2023) E. Jones, A. Dragan, A. Raghunathan, and J. Steinhardt Automatically auditing large language models via discrete optimization. In International Conference on Machine Learning, pp. 15307–15329.
- Kingma and Ba (2014) D. P. Kingma and J. Ba Adam: a method for stochastic optimization. arXiv preprint arXiv:1412.6980.
- Kwon et al. (2023) W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. Yu, J. Gonzalez, H. Zhang, and I. Stoica Vllm: easy, fast, and cheap llm serving with pagedattention. See https://vllm. ai/(accessed 9 August 2023).
- Li et al. (2024) M. Li, D. Li, J. Liu, J. Cao, Y. Tian, and S. Cheung Enhancing differential testing with llms for testing deep learning libraries. ACM Transactions on Software Engineering and Methodology.
- Lin et al. (2024) J. Lin, J. Tang, H. Tang, S. Yang, W. Chen, W. Wang, G. Xiao, X. Dang, C. Gan, and S. Han Awq: activation-aware weight quantization for on-device llm compression and acceleration. Proceedings of machine learning and systems 6, pp. 87–100.
- Liu et al. (2023) X. Liu, N. Xu, M. Chen, and C. Xiao Autodan: generating stealthy jailbreak prompts on aligned large language models. arXiv preprint arXiv:2310.04451.
- Madry et al. (2017) A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu Towards deep learning models resistant to adversarial attacks. arXiv preprint arXiv:1706.06083.
- Meng et al. (2022) K. Meng, D. Bau, A. Andonian, and Y. Belinkov Locating and editing factual associations in gpt. Advances in neural information processing systems 35, pp. 17359–17372.
- Micikevicius et al. (2017) P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, O. Kuchaiev, G. Venkatesh, et al. Mixed precision training. arXiv preprint arXiv:1710.03740.
- Möller et al. (2026) J. Möller, E. Imgrund, T. Eisenhofer, and K. Rieck Hardware-triggered backdoors. arXiv preprint arXiv:2601.21902.
- Möller et al. (2025) J. Möller, L. Pirch, F. Weissberg, S. Baunsgaard, T. Eisenhofer, and K. Rieck Adversarial inputs for linear algebra backends. In Forty-second International Conference on Machine Learning,
- ONNX Runtime developers (2018) ONNX Runtime External Links:
- Pham et al. (2019) H. V. Pham, T. Lutellier, W. Qi, and L. Tan CRADLE: cross-backend validation to detect and localize bugs in deep learning libraries. In 2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE), pp. 1027–1038.
- Qi et al. (2025) P. Qi, Z. Liu, X. Zhou, T. Pang, C. Du, W. S. Lee, and M. Lin Defeating the training-inference mismatch via fp16. arXiv preprint arXiv:2510.26788.
- Qi et al. (2023) X. Qi, Y. Zeng, T. Xie, P. Chen, R. Jia, P. Mittal, and P. Henderson Fine-tuning aligned language models compromises safety, even when users do not intend to!. arXiv preprint arXiv:2310.03693.
- Shen et al. (2024) X. Shen, Z. Chen, M. Backes, Y. Shen, and Y. Zhang " Do anything now": characterizing and evaluating in-the-wild jailbreak prompts on large language models. In Proceedings of the 2024 on ACM SIGSAC Conference on Computer and Communications Security, pp. 1671–1685.
- Szegedy et al. (2013) C. Szegedy, W. Zaremba, I. Sutskever, J. Bruna, D. Erhan, I. Goodfellow, and R. Fergus Intriguing properties of neural networks. arXiv preprint arXiv:1312.6199.
- Touvron et al. (2023) H. Touvron, L. Martin, K. Stone, P. Albert, A. Almahairi, Y. Babaei, N. Bashlykov, S. Batra, P. Bhargava, S. Bhosale, et al. Llama 2: open foundation and fine-tuned chat models. arXiv preprint arXiv:2307.09288.
- Wang et al. (2024) J. Wang, H. V. Pham, Q. Li, L. Tan, Y. Guo, A. Aziz, and E. Meijer D 3: differential testing of distributed deep learning with model generation. IEEE Transactions on Software Engineering 51 (1), pp. 38–52.
- Wei et al. (2023) A. Wei, N. Haghtalab, and J. Steinhardt Jailbroken: how does llm safety training fail?. Advances in neural information processing systems 36, pp. 80079–80110.
- Xiao et al. (2023) G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, and S. Han Smoothquant: accurate and efficient post-training quantization for large language models. In International conference on machine learning, pp. 38087–38099.
- Xie et al. (2019) X. Xie, L. Ma, H. Wang, Y. Li, Y. Liu, and X. Li Diffchaser: detecting disagreements for deep neural networks.
- Yan et al. (2025) W. Yan, M. Rigger, A. Wirth, and V. Pham GraphFuzz: automated testing of graph algorithm implementations with differential fuzzing and lightweight feedback. arXiv preprint arXiv:2502.15160.
- Yang et al. (2025) S. Yang, C. Fang, H. Lin, X. Chen, J. Liu, and Z. Chen May the feedback be with you! unlocking the power of feedback-driven deep learning framework fuzzing via llms. arXiv preprint arXiv:2506.17642.
- Yu et al. (2025) X. Yu, H. Chen, F. Niu, X. Hu, J. W. Keung, and X. Xia Towards understanding bugs in distributed training and inference frameworks for large language models. arXiv preprint arXiv:2506.10426.
- Yuan et al. (2025) J. Yuan, H. Li, X. Ding, W. Xie, Y. Li, W. Zhao, K. Wan, J. Shi, X. Hu, and Z. Liu Understanding and mitigating numerical sources of nondeterminism in llm inference. arXiv preprint arXiv:2506.09501.
- Zhan et al. (2025) Q. Zhan, X. Hu, Y. Lin, T. Xu, X. Xia, and S. Li When allclose fails: round-off error estimation for deep learning programs. In 2025 40th IEEE/ACM International Conference on Automated Software Engineering (ASE), pp. 91–103.
- Zhang et al. (2025a) B. Zhang, Y. Tan, Y. Shen, A. Salem, M. Backes, S. Zannettou, and Y. Zhang Breaking agents: compromising autonomous llm agents through malfunction amplification. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, pp. 34952–34964.
- Zhang et al. (2024) H. Zhang, C. Zhu, X. Wang, Z. Zhou, C. Yin, M. Li, L. Xue, Y. Wang, S. Hu, A. Liu, et al. Badrobot: jailbreaking embodied llms in the physical world. arXiv preprint arXiv:2407.20242.
- Zhang et al. (2025b) J. Zhang, K. Chen, L. He, J. Lou, D. Li, Z. Feng, M. Song, J. Liu, K. Ren, and X. Yang Activation approximations can incur safety vulnerabilities in aligned $\{$llms$\}$: comprehensive analysis and defense. In 34th USENIX Security Symposium (USENIX Security 25), pp. 339–358.
- Zhang et al. (2025c) K. Zhang, S. Wang, J. Han, X. Zhu, X. Li, S. Wang, and S. Wen Your fix is my exploit: enabling comprehensive dl library api fuzzing with large language models. arXiv preprint arXiv:2501.04312.
- Zou et al. (2023) A. Zou, Z. Wang, N. Carlini, M. Nasr, J. Z. Kolter, and M. Fredrikson Universal and transferable adversarial attacks on aligned language models. arXiv preprint arXiv:2307.15043.
