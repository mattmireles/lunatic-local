# An Empirical Study of Speculative Decoding on Software Engineering Tasks

> **Paper metadata**
>
> - **Authors:** Yijia Li, Junkai Chen, Xing Hu, Xin Xia
> - **Venue/status:** Proceedings of the ACM on Software Engineering
> - **Published:** 2026-10-01; arXiv 2026-04-29; revision 2026-08-16
> - **Identifier:** DOI 10.1145/3832145; arXiv:2604.26469v4
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2604.26469v4) · [Publication](https://doi.org/10.1145/3832145)
> - **Ingest source:** `README/Papers/pdfs/an-empirical-study-of-speculative-decoding-on-software-engineering-tasks.pdf` ([PDF](https://arxiv.org/pdf/2604.26469))
> - **Source SHA-256:** `87543dbbc6d849ff9e558104ab8c5d587ea35d9607c562a859a56eadab67211e`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2604.26469v4) — panel captions for Figure 3; HTML SHA-256 `b159a1e4d1c598bb1d2f5b54120e1b4628ecb2d68d14d71de6944b4b4fa395f4`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](./suffixdecoding-extreme-speculative-decoding-for-emerging-ai-applications.md) — Compare supplied text and retrieval as sources of draft spans.
- [EfficientEdit: Accelerating Code Editing via Edit-Oriented Speculative Decoding](./efficientedit-accelerating-code-editing-via-edit-oriented-speculative-decoding.md) — Compare supplied text and retrieval as sources of draft spans.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (arXiv:2406.16858)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)
- **Papers:** [REST: Retrieval-Based Speculative Decoding](./rest-retrieval-based-speculative-decoding.md) — cited in references (DOI 10.18653/v1/2024.naacl-long.88)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (DOI 10.1145/3620666.3651335)
- **Papers:** [Testing Processor Contracts in Speculative Decoding Engines](./testing-processor-contracts-in-speculative-decoding-engines.md) — cites this paper (arXiv:2604.26469)

---

# An Empirical Study of Speculative Decoding on Software Engineering Tasks

YIJIA LI, Zhejiang University, China

JUNKAI CHEN, Singapore Management University, Singapore

XING HU<sup>∗</sup>, Zhejiang University, China

XIN XIA, Zhejiang University, China and Hangzhou High-Tech Zone (Binjiang) Institute of Blockchain and Data Security, China

Large Language Models (LLMs) have become widely used for Software Engineering (SE) tasks, spanning from function-level code generation to complex repository-level workflows. However, the high latency of autoregressive inference remains a significant bottleneck, hindering their deployment in interactive environments. While Speculative Decoding (SD) offers a promising technique for lossless acceleration, prior research on long-context repository-level tasks and complex agentic interactions remains limited. To bridge this gap, we present a systematic empirical study to evaluate the effectiveness of SD in SE tasks. We benchmark a representative spectrum of strategies, encompassing both model-based and model-free methods, across generation, editing, and repair scenarios. Our empirical results show that SD provides clear acceleration potential for SE tasks, but its realized benefits jointly vary with model architecture and task scenario. Specifically, model-based approaches are well-suited for code generation, whereas model-free methods are better adapted to repository-level repair and editing scenarios. We further observe that the repetitiveness of SE tasks improves the performance of model-free methods, while complex agentic workflows can introduce repetitive failure modes that skew acceleration measurements. In contrast to natural language tasks, the higher predictability of SE tasks allows for more aggressive hyperparameter settings. Our findings provide practical guidance for selecting, configuring, and evaluating SD methods in SE scenarios.

CCS Concepts: • *Software and its engineering* → *Software performance*; *Software creation and management*.

Additional Key Words and Phrases: speculative decoding, llm, software engineering

### ACM Reference Format:

Yijia Li, Junkai Chen, Xing Hu, and Xin Xia. 2026. An Empirical Study of Speculative Decoding on Software Engineering Tasks. *Proc. ACM Softw. Eng.* 3, ISSTA, Article ISSTA054 (October 2026), 25 pages. https://doi.org/10.1145/3832145

∗Corresponding author.

Authors' Contact Information: Yijia Li, Zhejiang University, China, yijia.li@zju.edu.cn; Junkai Chen, Singapore Management University, Singapore, junkaichen@smu.edu.sg; Xing Hu, Zhejiang University, China, xinghu@zju.edu.cn; Xin Xia, Zhejiang University, China and Hangzhou High-Tech Zone (Binjiang) Institute of Blockchain and Data Security, China, xin.xia@acm.org.

This work is licensed under a Creative Commons Attribution 4.0 International License.

© 2026 Copyright held by the owner/author(s). ACM 2994-970X/2026/10-ARTISSTA054

https://doi.org/10.1145/3832145

## 1 Introduction

The capabilities of Large Language Models (LLMs) have advanced significantly during the past few years, leading to a paradigm shift across various domains, including Software Engineering (SE) [26]. In the early stages of LLM development around 2023, their application in SE was typically limited to relatively simple tasks, such as function-level code generation [4, 11]; by contrast, we observed that state-of-the-art LLMs in late 2025 could even handle long-horizon SE tasks, like solving complex GitHub issues [14, 32]. Assisted by techniques including LLM agents [64, 69] and reinforcement learning [22, 29], these models are enabled to think, observe, and reflect by inference-time scaling (i.e., generating more output tokens) to improve performance. For instance, Qwen3-32B improves its LiveCodeBench Pass@1 from 31.3% to 65.7% by generating extended reasoning traces to verify and refine its logic [61].

As LLMs generate more tokens to solve tasks, response latency has become a major bottleneck for user experience. Therefore, many researchers have been exploring how to improve the speed of this generation process (i.e., inference acceleration of LLMs) [35] to mitigate this issue. For example, parameter quantization [15, 19, 45] and model pruning [18] accelerate LLM inference by simplifying the architecture and weights of models to reduce the computation requirements, thereby accelerating their generation. Among these solutions, Speculative Decoding (SD) [7, 38] has emerged as a promising technique by optimizing the decoding process of LLMs. Specifically, it operates on a "draft-verify" paradigm, where a lightweight proxy of the original model first rapidly generates multiple draft tokens as candidates, which are then verified in parallel by the target model. The technique of SD presents many advantages over other techniques, e.g., it is easy to integrate without modification of model weights and does not degrade the generation quality by design. Therefore, it is widely adopted and researched [12, 25, 60, 66, 73] in the field of natural language. In the context of SE, although there are some works exploring the adoption and improvement of SD in SE [54, 72], it remains unknown how mainstream SD methods perform on popular SE tasks and LLMs.

To bridge the gap, this paper presents the first systematic empirical evaluation of different SD approaches on SE tasks. Specifically, we design the following research questions (RQs) to guide our study:

- **RQ1: How effective is SD on various SE tasks?** In this research question (RQ), we would like to uncover the overall effectiveness of SD approaches on SE tasks. Specifically, we select four representative SD methods (e.g., Eagle-3 [43]) and experiment with them on diverse SE benchmarks, including six benchmarks spanning code generation, repair, and editing. These approaches and benchmarks are widely adopted by various entities and reasonably representative.

- **RQ2: How do model scale and architecture impact acceleration?** In this RQ, we investigate how model scale and architecture affect the effectiveness of SD. By evaluating both dense and sparsely activated MoE models spanning diverse scales, we analyze how model scale, activation patterns, and generation quality influence SD performance. Through this exploration, we aim to provide insights on how to better evaluate SD in SE.

- **RQ3: How does the performance of SD differ between natural language and code?** This RQ presents a comparative analysis between SE and natural language tasks on their inference acceleration. We try to explore the performance difference of SD and understand why this discrepancy exists from the perspective of language modeling and the acceleration principle.

We obtain the following findings when answering the RQs:

- SD demonstrates clear acceleration potential across SE tasks, but its realized benefits are affected by task category and target-model characteristics, including scale and architecture.

- We find that the widespread "infinite loops" in complex agentic tasks introduce significant noise when evaluating the performance of SD.

- The repetitiveness of SE tasks improves the performance of model-free methods. In contrast to general natural language tasks, the higher predictability of SE tasks allows for more aggressive hyperparameters (i.e., a larger number of draft tokens).

Our contributions are summarized as follows:

- We present a large-scale empirical study of SD on SE tasks. To the best of our knowledge, it is the first systematic empirical study of SD in the SE community.

- We conduct an in-depth analysis of the acceleration performance under various settings, e.g., different LLMs, SD methods, tasks, and parameters. Valuable takeaways are provided based on our analyses and discussion.

- We provide insights and implications to practitioners in both academia and industry. These findings shed light on future deployment and research directions on SD for SE.

**Paper Organization.** Section 2 introduces the background of SD and related works on LLM and SE. Section 3 discusses our research methodology, including studied methods, benchmarks, etc. Section 4 describes the results of our experiments. Section 5 discusses the impact of hyperparameters, implications, and threats to validity of our paper. Section 6 concludes the paper.

## 2 Background and Related Work

The application of LLMs in SE has been widely investigated through various empirical studies. Existing literature predominantly focuses on evaluating model capabilities across the software development lifecycle, ranging from replicating empirical research workflows [44] to code generation and automated program repair [28, 57, 59]. Researchers have also analyzed how execution information and prompt engineering enhance the functional correctness of generated code [31, 74]. However, these prior evaluations mainly concentrate on functional correctness and generation quality, using metrics such as repair rates and test pass rates. As LLMs are increasingly integrated into interactive development environments, inference latency becomes a critical bottleneck that directly affects user experience, motivating a closer examination of inference efficiency in SE scenarios.

To address the deployment requirements of LLMs, various inference acceleration techniques have been proposed, including parameter quantization, model pruning, and knowledge distillation. However, these techniques often introduce trade-offs in model performance and cannot guarantee lossless acceleration. Recent empirical studies have started to investigate such acceleration techniques in SE [1, 23, 48, 58, 63]. In contrast, SD has emerged as a promising lossless acceleration strategy that maintains the original output distribution. Yet, previous evaluations of SD have primarily been conducted on general natural language benchmarks, leaving its efficiency and behavioral characteristics on complex SE tasks largely unexplored. Our study bridges this gap by providing a systematic empirical evaluation of SD in SE scenarios.

To provide the necessary context for our study, this section first introduces the representative paradigms of SD, and then reviews commonly used SE benchmarks that motivate our benchmark selection.

### 2.1 Speculative Decoding

SD accelerates LLM inference by employing a "draft-verify" paradigm [7, 38]. Instead of generating tokens one by one, it first uses a lightweight method to tentatively predict a sequence of future tokens (the "drafting" phase). The large target model whose inference we aim to accelerate then validates these predictions in parallel (the "verifying" phase). This strategy works because standard inference requires generating tokens serially. In contrast, the verification phase allows the target model to process an entire sequence of drafted tokens in parallel, with a latency roughly equivalent to generating a single token. As an effective optimization for LLM inference, SD is widely applicable to autoregressive models and has demonstrated widespread utility, being integrated into mainstream inference engines such as vLLM [36] and NVIDIA TensorRT-LLM [51]. Note that in this paper, we only discuss the SD technique on autoregressive, Transformer-based language models.

Formally, the SD framework involves a target model $M_q$ parameterized by $\theta_q$ and a specialized efficient draft model $M_p$. In this process, given a context sequence $x_{<t}$, the draft model $M_p$ first efficiently generates a candidate chain $\hat{x}_{t:t+\gamma}$ of length $\gamma$, which is subsequently validated by the verifier $M_q$ in a single forward pass via a verification mechanism to ensure the output is lossless, in other words, mathematically identical to what the target model would generate alone.

In the greedy decoding setting, the verification simplifies to a strict equality check. A candidate token $\hat{x}_{t+i}$ at step $i$ (where $0 \le i < \gamma$) is accepted if and only if it aligns exactly with the top-1 prediction of the target model $M_q$:

$$\hat{x}_{t+i} = \arg\max_{x} P_{M_q}(x \mid x_{<t}, \hat{x}_{t:t+i-1}). \tag{1}$$

Upon the first mismatch at index $i$ (i.e., rejection), the rejected draft token $\hat{x}_{t+i}$ is discarded and replaced by the correct token $x_{t+i}$, which is derived directly from the target model's logits computed during the parallel verification phase. All subsequent candidate tokens are also discarded.

For stochastic settings (i.e., Temperature $> 0$), SD employs speculative sampling [7, 38] to guarantee that the generation remains lossless. Given that the experiments in this study are conducted under the greedy decoding setting, we omit a detailed discussion of this technique.

Based on the techniques used for drafting, we categorize existing approaches into two primary categories: *Model-Based* and *Model-Free*.

#### 2.1.1 Model-Based Methods

This category utilizes a smaller neural model to approximate the target distribution of $M_q$. Standard SD methods [7, 38] employ a separate small language model to generate drafts for a larger target model. To improve verification efficiency, SpecInfer [49] introduced token-tree verification to check multiple draft branches simultaneously. Instead of using a separate model, LayerSkip [17] adopted a self-speculative approach, utilizing the target model's own early layers for drafting to reduce memory overhead.

Recent advancements focus on architectures that incorporate auxiliary drafting modules to mitigate the discrepancy between the draft model and the target model. Medusa [5] adds multiple MLP heads onto the target backbone, enabling the simultaneous prediction of tokens at multiple future positions. Addressing Medusa's independence assumption, Hydra [3] introduces sequentially dependent heads to capture inter-token correlations. Eagle [41] and HASS [71] use feature-level speculation to align the representation of the draft model with the target model. Eagle-3 [43] further advances this by adopting direct token prediction to unlock scaling laws [34], while using a training-time test scheme to mitigate error accumulation.

#### 2.1.2 Model-Free Methods

In contrast, model-free approaches capitalize on the redundancy of context to generate drafts without training additional parameters. Retrieval-based methods, such as REST [24], fetch candidates from external or contextual data stores. To exploit internal patterns, Prompt Lookup Decoding (PLD) [56] utilizes N-gram repetitions within the prompt. To handle complex structures, Suffix Decoding [52] leverages dynamic suffix trees to efficiently retrieve variable-length patterns. Methods like Lookahead Decoding [20] and Parallel Decoding [55] break the strict sequential dependency via Jacobi iteration or N-gram pooling, treating the decoding process as solving a system of nonlinear equations in parallel, all without relying on auxiliary models.

Based on this taxonomy, our study selects representative methods from both categories. This selection establishes a balanced experimental setup, allowing us to rigorously evaluate the performance trade-offs between parametric reasoning and heuristic pattern matching in SE scenarios.

### 2.2 Benchmarks for LLMs in SE

LLMs show strong capabilities in SE [26], and numerous benchmarks have been proposed to assess their performance on various SE tasks [27], such as code generation and understanding [4, 8–11, 30], program repair [33, 68, 69], and code editing [2, 6].

These scenarios represent common activities in the daily workflows of software developers and engineers. In these practical applications, the responsiveness of the model is an important factor that directly influences the efficiency of the software development lifecycle. Reducing inference latency can significantly improve the user experience by enabling more fluid and interactive coding assistance. Therefore, optimizing the inference speed for these specific tasks is of great practical importance for the widespread adoption of LLMs in the software industry. In the following, we provide a detailed introduction to the datasets associated with these three usage scenarios:

(i) For code generation, HumanEval [11] and MBPP [4] are two widely used benchmarks for evaluating function-level coding. They require models to complete a standalone function based on a natural language description and correctness is verified using test cases. To address the issue of data contamination, LiveCodeBench [30] continuously collects new problems from coding contests like LeetCode [37] and provides a reliable evaluation on competition-level programming. At the repository level, benchmarks such as RepoBench [46] and CrossCodeEval [16] have also been proposed for code generation. (ii) Program repair focuses on identifying and fixing software defects. Benchmarks like Defects4J [33] and HumanEval-Fix [50] are widely used to evaluate model performance on identifying and fixing bugs within specific functions or classes. To represent modern SE, SWE-bench [32] evaluates the ability to resolve real-world GitHub issues, requiring models to understand the repository context and handle long-range dependencies to generate valid patches. (iii) Code Editing focuses on modifying existing source code to follow user instructions. These tasks evaluate how well models follow instructions in different settings, ranging from single-turn editing in benchmarks like CanItEdit [6] to multi-turn interactions in environments like Aider Polyglot [2], where models must update their code based on test feedback.

These benchmarks are widely used in academia and industry [13, 21, 47] to present models' capabilities in real-world coding and programming; we therefore follow their choice, aiming for our work to be representative and practically relevant.

## 3 Methodology

### 3.1 Studied SD Methods

Our method selection prioritizes representativeness and reproducibility. To ensure a fair evaluation and avoid potential bias from reimplementation, we require all evaluated methods to be officially supported by the same inference framework. Based on these considerations and the taxonomy introduced in §2.1, we select four SD approaches. These include two model-free methods (Prompt Lookup Decoding and Suffix Decoding) and two model-based methods (MLP Speculators and Eagle-3), which cover both classic techniques and state-of-the-art advancements. These methods accelerate the inference of LLMs with diverse techniques (e.g., structural retrieval, neural-based drafting) and have gained wide adoption in various research domains [66]. In the following, we begin by describing the formulation of SD, and then introduce the selected approaches.

#### 3.1.1 Problem Formulation

Let $M_q$ denote the target Large Language Model parameterized by $\theta_q$. Given a historical context sequence $x_{<t}$, the standard autoregressive inference computes the probability distribution $P_{M_q}(x_t | x_{<t})$ for the next token.

To accelerate this process, SD utilizes a speculative drafter, denoted as $M_p$. The objective of $M_p$ is to efficiently synthesize a candidate chain $\hat{x}_{t:t+\gamma}$ of length $\gamma$ (referring to the speculation budget). The goal is to maximize the acceptance rate of these candidates by $M_q$ during the parallel verification phase, which is governed by Greedy Decoding (Eq. 1) or Speculative Sampling, while minimizing the computational overhead of $M_p$ itself. Please refer to §2.1 for the detailed formulation.

#### 3.1.2 Model-Free Methods

Model-free methods exploit the intrinsic contextual repetition without additional training overhead.

**Prompt Lookup Decoding (PLD) [56].** As illustrated in the upper-left corner of Figure 1, PLD implements a deterministic N-gram retrieval strategy over the entire context. The method operates by matching the current context suffix with previous occurrences in the input sequence. As shown in the figure, the input sequence ends with the suffix "B C". The algorithm identifies a prior occurrence of this pattern and observes that it is followed by the token "D". Consequently, PLD retrieves "D" as the draft token. Formally, if a suffix $x_{t-N:t}$ (where $N$ can vary up to a maximum $N_{max}$) appeared previously at position $k$, the method assumes the sequence following that historical occurrence is a likely candidate. Upon a successful match (visualized as the dotted arrow in the figure), PLD copies a fixed number of subsequent tokens as the speculation:

$$\hat{x}_{t+i} = x_{k+N+i}, \quad \forall i \in \{1, \ldots, K\}. \tag{2}$$

PLD is primarily constrained by its static speculation budget $K$. This fixed budget fails to adapt to the varying confidence levels of the retrieved context; it may either be too aggressive in uncertain scenarios, leading to frequent verification rollbacks, or too conservative when the historical pattern is highly repetitive and predictable.

**Suffix Decoding [52].** To overcome the fixed budget limitation of PLD, as visualized in the lower-left of Figure 1, Suffix Decoding utilizes Suffix Trees for probabilistic structural retrieval. As depicted in the schematic, the method maintains two distinct data structures: a Global Tree that indexes historical outputs from prior requests, and a Local Tree that tracks the current ongoing generation. The core mechanism involves querying these trees to retrieve frequent patterns. Nodes in the trees encode the occurrence frequency $\text{Count}(s)$ of sub-sequences. The "Prob." block in the figure represents the scoring phase, where the conditional probability of a next token $v$ given a suffix context $s$ is estimated via:

$$P_{\text{suffix}}(v \mid s) = \frac{\text{Count}(s \oplus v)}{\text{Count}(s)}, \tag{3}$$

where $\oplus$ denotes the concatenation. Based on these probabilities, the method performs a greedy expansion to construct a Speculation Tree (shown as the tree-structured "Draft" in the figure). Moreover, it employs an Adaptive Speculation Strategy: the speculation budget $\gamma$ (the total token count in the draft tree) is dynamically scaled proportional to the pattern match length $L_{\text{match}}$ ($\gamma = \lfloor \alpha \cdot L_{\text{match}} \rfloor$). This allows the method to perform "extreme speculation" by generating deep draft trees when historical patterns are strong, while falling back to conservative drafting for novel logic.

This approach is specifically tailored for agentic applications, particularly automated coding assistants and multi-agent workflows, where workloads exhibit high repetitiveness [52].

#### 3.1.3 Model-Based Methods

This category leverages auxiliary trainable parameters to approximate the target distribution.

**MLP Speculators [65].** We utilize the Multi-stage MLP architecture proposed by Wertheimer et al. [65], as illustrated in Figure 1. This method attaches a series of lightweight Multi-Layer Perceptron (MLP) layers to the top of the frozen target LLM. Instead of predicting multiple future tokens independently, it employs a multi-stage generation approach with sequential dependencies. Specifically, as visually depicted by the sequential chain in the figure, the prediction of the $k$-th future token depends on the hidden state of the $(k-1)$-th step. This allows the drafter to capture the logical dependencies between consecutive tokens (i.e., the second word depends on the first word) while maintaining high inference speed.

Formally, let $z$ denote the final hidden state of the base model (Stage 0). The state $h_k$ for the $k$-th speculative step is derived recursively:

$$h_k = \text{LN}(\text{Act}(\text{Proj}(h_{k-1} \oplus e_{k-1}))), \quad P_{\text{spec}}(x_{t+k}) = \text{Softmax}(W_{\text{head}}^{(k)} \cdot h_k), \tag{4}$$

where $h_0 = z$, $e_{k-1}$ is the embedding of the sampled token from the previous stage, and $\oplus$ denotes concatenation. $\text{Proj}_k$ and $W_{\text{head}}^{(k)}$ refer to the linear projection and prediction head specific to stage $k$; notably, these layers do not share weights across stages to maximize adaptability. Finally, Act, LN, and Softmax correspond to the GeLU activation, Layer Normalization, and standard softmax function, respectively. While introducing sequential dependencies significantly enhances the quality of generated drafts and their alignment with the target LLM, it necessitates a complex two-stage training regime to effectively align the speculator's output distribution with that of the target LLM.

**Eagle-3 [43].** The Eagle series [41–43] is a prominent family of SD frameworks. Specifically, we select Eagle-3 [43], illustrated in lower right Figure 1, to represent state-of-the-art model-based speculation. Unlike its predecessor (Eagle [41]) which relies on feature-level regression, Eagle-3 shifts to direct token prediction and introduces TTT alongside Multi-Layer Feature Fusion to effectively leverage scaling laws [34]. As visually detailed in the figure, instead of relying solely on top-layer features, the drafter integrates low-, middle-, and high-level features (labeled as $h_{low}, h_{middle}, h_{high}$) from the target model to capture richer semantic information. TTT does not imply updating parameters during inference; rather, it refers to a novel training paradigm where the drafter simulates the multi-step generation process during training. While removing the feature prediction constraint enhances the model's expressiveness and scalability, it creates a discrepancy between training inputs (ground truth) and testing inputs (predicted vectors). TTT addresses this by exposing the model to its own predicted deviations during training, thereby mitigating the distribution shift typically encountered during autoregressive generation. Formally, let $g_t$ be the fused features from the target model and $e_t$ be the token embedding. The drafter generates an unconstrained vector $a_{t+1}$, which is then projected by the target model's LM head to predict the next token:

$$a_{t+1} = \text{Transformer}_{\theta_{\text{draft}}}(e_t, g_t), \quad P_{\text{draft}}(x_{t+1}) = \text{Softmax}(W_{\text{target\_head}} \cdot a_{t+1}) \tag{5}$$

Fig. 1. Overview of the studied SD methods.

### 3.2 Evaluation Metrics

Following previous research [7, 43, 52, 56], we employ three key metrics to quantify the acceleration performance of SD. For all metrics listed below, higher values indicate better performance.

- **Speedup** is defined as the ratio of the generation throughput (i.e., the number of tokens produced per second) of the speculative method to that of the autoregressive baseline.

- **Mean Acceptance Length ($\tau$)** is the expected number of candidate tokens validated by the target model in a single verification step. This metric serves as a direct proxy for the drafting model's quality and the semantic alignment between the drafter and the verifier.

- **Acceptance Rate ($n-\alpha$)** denotes the acceptance rate $\alpha$ at a specific position index $n$ within the draft chain. It is calculated as the conditional probability that the draft token at position $n$ is accepted, given that all preceding tokens ($0 \ldots n-1$) have been verified as correct. For example, we calculate $3-\alpha$ by dividing the number of tokens accepted at position 3 by the number of tokens accepted at position 2.

### 3.3 SE Benchmarks

We evaluate SD on six representative datasets covering three common SE scenarios: code generation, program repair, and code editing. For each scenario, we select two benchmarks to enrich the benchmark suite and support a more comprehensive evaluation.

- **LiveCodeBench [30]**: LiveCodeBench is a benchmark designed to evaluate the code generation capabilities of LLMs on competition-level programming problems. It collects problems from contests such as LeetCode, AtCoder, and Codeforces. The task involves generating a standalone solution function based on a natural language problem description and passing a comprehensive set of test cases. For our experiments, we utilize the release_v6 dataset comprising 1,055 problems. We bypass the standard temporal filtering (designed to prevent data contamination), since our focus is on measuring decoding latency rather than evaluating generalization.

- **HumanEval [11]**: HumanEval is a widely used benchmark for evaluating function-level code generation. Each task requires the model to synthesize a complete Python function from a natural language specification, and correctness is checked by executing unit tests against the generated solution. In our experiments, we use the standard HumanEval split with 164 problems.

- **SWE-bench Verified [32] (SWE-bench)**: SWE-bench evaluates the ability of LLMs and autonomous agents to resolve real-world SE issues collected from popular GitHub repositories. Given a full codebase and a natural language issue description, the model is required to navigate the repository context and generate a patch file to fix the reported bug. In this study, we employ the Verified split (comprising 500 issues), which has undergone manual quality assurance to ensure solvability.

- **Defects4J [33]**: Defects4J is a classic benchmark for automated program repair on real Java bugs. We evaluate it through the D4C [67] framework, which formulates repair as direct debugging rather than first localizing buggy hunks and then applying an infilling-style patch. Specifically, D4C constructs prompts from the buggy function, its comment, failed JUnit test, and error message, and asks the model to regenerate the repaired function.

- **Aider Polyglot [2]**: The Aider Polyglot benchmark assesses the code editing capabilities of models across diverse programming languages within a chat-based interface. The task simulates a pair programming scenario: the model is presented with an existing source file and a user instruction to modify the logic. We utilize the polyglot-benchmark suite (comprising 225 tasks). We standardize the interaction on the whole edit format. We adopt this format following the Aider developers' recommendation to ensure robustness for models with limited diff-generation capabilities, requiring the model to regenerate the entire source file.

- **CanItEdit [6]**: CanItEdit is a code editing benchmark that measures whether models can follow natural language instructions to revise existing source code. The tasks are designed around localized edits, where the model must update a given program to satisfy a requested behavior change while preserving the surrounding implementation. In our experiments, we use the full benchmark suite to evaluate edit quality and decoding efficiency in instruction-driven modification scenarios.

### 3.4 Subject LLMs

We employ four widely used open-weights models selected to represent a diverse spectrum of parameter scales, activation patterns, and reasoning capabilities, spanning from lightweight architectures suitable for edge deployment to large-scale models approximating frontier-level performance. Their corresponding model IDs on Hugging Face<sup>1</sup> are listed as follows:

- **Qwen/Qwen3-32B [61](Qwen3-32B)**: Qwen3-32B is the primary dense model of the Qwen3 family, designed to bridge the gap between varying inference budgets through a novel Hybrid Thinking architecture. Released by the Qwen Team in April 2025, it features 32.8 billion parameters and supports dynamic switching between a compute-intensive "Thinking Mode" (for complex reasoning) and a latency-optimized "Non-Thinking Mode". For this study, we explicitly disable the Thinking Mode (setting enable_thinking=False).

- **Qwen/Qwen3-30B-A3B-Instruct-2507 [61](Qwen3-30A3)**: Qwen3-30A3 is a mixture-of-experts variant in the Qwen3 family, designed to improve the trade-off between model capacity and inference efficiency through sparse activation. It contains 30.5 billion total parameters while activating 3.3 billion parameters per token, enabling it to retain broad instruction-following and coding capabilities with lower per-token computational cost. As an instruction-only variant, it supports the latency-optimized non-thinking mode by default and does not require explicitly disabling thinking behavior during inference.

- **meta-llama/Llama-3.1-8B-Instruct [21](L31-8B)**: L31-8B is the lightweight entry in the Llama 3.1 series, designed to deliver strong reasoning capabilities within a compact parameter budget suitable for edge deployment. Developed by Meta, it utilizes a standard dense transformer architecture with a 128k context window and is optimized for multilingual dialogue and code generation tasks.

- **meta-llama/Llama-3.1-70B-Instruct [21](L31-70B)**: L31-70B represents a tier with high performance in the Llama 3.1 series, positioned to approximate the capabilities of frontier proprietary models in long-context understanding and code synthesis. It utilizes a large-scale dense transformer architecture trained on over 15 trillion tokens, excelling in complex instruction following and reasoning tasks.

<sup>1</sup>https://huggingface.co/

### 3.5 Implementation Details

**Experimental Environments.** All experiments are conducted on a Linux server with 6 NVIDIA A800 (80GB) GPUs. The system is powered by *Intel Xeon Platinum 8358P* processors and operates on *Ubuntu 20.04.6 LTS*.

**Studied Models.** We use a popular LLM inference library vLLM [36] v0.12.0 with 8 concurrent threads to implement the local deployment. We standardize the maximum context length to 32,768 across all models and limit generation to 1,024 tokens per turn for agent interactions. For Qwen3-32B, we explicitly disable its thinking mode by setting the parameter enable_thinking to False. For issue-solving tasks in SWE-bench, we adopt mini-swe-agent [69], a popular and powerful framework as the agent scaffold.

**SD Approaches.** To ensure reproducibility and prioritize precision in code generation, we employ greedy decoding across all experiments. For detailed configurations of different methods, we conduct the experiments following their common practice: (i) For PLD, it is configured with a lookup window size $N = 4$ and a draft length $K = 5$, adhering to the default recommendations provided by the vLLM framework. (ii) For Suffix Decoding, we use a maximum draft length of $K = 32$, adhering to the authors' recommended default settings [52]. (iii) For Eagle-3, the speculative length is fixed at 3. We use official RedHatAI<sup>2</sup> checkpoints for 8B/30B/32B models; for the 70B model, due to the unavailability of pre-trained drafter weights, we train a custom drafter via SpecForge [40] on BAAI/TACO [39] and SWE-Gym/SWE-Gym [53] with a learning rate of 5e-5. (iv) For MLP Speculator, we employ the standard implementation with default hyperparameters, utilizing the pre-trained draft models provided by IBM AI Platform<sup>3</sup>. Note that this baseline is evaluated on vLLM v0.9.2 due to specific version compatibility constraints, which restrict it to single-threaded execution.

<sup>2</sup>https://huggingface.co/RedHatAI

<sup>3</sup>https://huggingface.co/ibm-ai-platform

## 4 Results

In this section, we present the results and analysis to answer the research questions:

- **RQ1: How effective is SD on various SE tasks?**

- **RQ2: How do model scale and architecture impact acceleration?**

- **RQ3: How does the performance of SD differ between natural language and code?**

### 4.1 RQ1: Overall Effectiveness of SD

**General Effectiveness.** As presented in Table 1, our evaluation shows that SD is an effective technique for accelerating LLM inference in SE tasks. Notably, the mean speedups of most model–method combinations exceed 1.00×, demonstrating the general effectiveness of this technique in reducing inference latency. However, the actual performance exhibits high variance across different setups. Specifically, excluding MLP Speculators due to its different inference setup, the unweighted mean speedup across all PLD, Suffix Decoding, and Eagle-3 results in Table 1 is 1.46×. On one end of the spectrum, Suffix Decoding achieves a 3.35× speedup on L31-8B for SWE-bench. Conversely, we also observe significant instability, with performance dropping to a 0.41× slowdown in the worst-case scenario (Eagle-3 with Qwen3-30A3 on SWE-bench). This data point reveals that while SD can accelerate LLM inference for code tasks, it may also have a negative effect in some cases. We discuss the MLP Speculators method separately due to potential bias introduced by the inference infrastructure (see Section 3.5 for details). As shown in Table 1, this method achieves a notable 1.23× speedup on Aider Polyglot but exhibits limited acceleration overall, resulting in an average speedup of 1.01× for L31-70B across the six benchmarks. We attribute this outcome to the advanced kernel optimizations [62] in vLLM, which accelerate the baseline and consequently limit the realized speedup.

Table 1. Performance comparison of SD methods across different benchmarks. We report Speedup relative to the autoregressive decoding baseline (1.00×) and Mean Acceptance Length ($\tau$). We omit $\tau$ for MLP Speculators due to framework version limitations. **Bold** indicates the best performance in each category.

| **Model** | **Method** | **LiveCodeBench Speedup** | **LiveCodeBench $\tau$** | **HumanEval Speedup** | **HumanEval $\tau$** | **SWE-bench Speedup** | **SWE-bench $\tau$** | **Defects4J Speedup** | **Defects4J $\tau$** | **Aider Polyglot Speedup** | **Aider Polyglot $\tau$** | **CanItEdit Speedup** | **CanItEdit $\tau$** | **Mean Speedup** | **Mean $\tau$** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-32B | PLD | 1.13× | **2.89** | 1.17× | **2.89** | 1.05× | 2.92 | 1.87× | **3.40** | 1.08× | **3.19** | 2.23× | 4.07 | 1.42× | **3.23** |
| Qwen3-32B | Suffix Decoding | 1.27× | 1.21 | 1.56× | 1.10 | **1.66**× | **3.48** | **2.61**× | 3.33 | 1.22× | 1.35 | **3.05**× | **4.11** | **1.90**× | 2.43 |
| Qwen3-32B | Eagle-3 | **1.71**× | 1.87 | **1.94**× | 1.99 | 1.10× | 1.87 | 1.21× | 2.10 | **1.29**× | 1.81 | 2.14× | 2.35 | 1.57× | 2.00 |
| Qwen3-30A3 | PLD | 0.87× | **2.21** | 0.99× | **2.57** | 1.02× | 3.25 | 1.36× | **3.38** | 1.08× | **3.29** | 1.55× | **3.83** | 1.15× | **3.09** |
| Qwen3-30A3 | Suffix Decoding | **0.95**× | 1.02 | **1.03**× | 0.91 | **1.73**× | **4.78** | **1.53**× | 3.14 | 0.99× | 1.41 | **1.83**× | 2.93 | **1.34**× | 2.37 |
| Qwen3-30A3 | Eagle-3 | 0.77× | 1.75 | 0.54× | 1.93 | 0.41× | 0.43 | 0.55× | 1.57 | **1.15**× | 1.52 | 0.87× | 2.22 | 0.72× | 1.57 |
| L31-8B | PLD | 1.07× | **2.36** | 1.16× | **2.81** | 1.71× | 2.99 | 1.78× | **3.23** | 1.30× | **3.36** | 2.05× | **4.01** | 1.51× | **3.13** |
| L31-8B | Suffix Decoding | 1.58× | 1.30 | 1.63× | 1.13 | **3.35**× | **5.48** | **2.74**× | 3.18 | **1.82**× | 1.99 | **2.90**× | 3.54 | **2.34**× | 2.77 |
| L31-8B | Eagle-3 | **1.77**× | 1.82 | **2.19**× | 2.11 | 0.70× | 0.64 | 1.55× | 1.56 | 1.32× | 1.49 | 2.12× | 2.18 | 1.61× | 1.63 |
| L31-70B | PLD | 0.97× | **2.39** | 0.99× | **2.40** | 1.02× | 2.69 | 1.67× | **3.77** | 1.12× | **3.40** | 1.71× | **4.05** | 1.25× | **3.12** |
| L31-70B | Suffix Decoding | 1.24× | 1.08 | 1.13× | 1.00 | **1.79**× | **3.39** | **1.70**× | 3.55 | **1.50**× | 2.72 | **1.99**× | 3.93 | **1.56**× | 2.61 |
| L31-70B | Eagle-3 | **1.66**× | 1.74 | **1.41**× | 1.27 | 0.87× | 1.07 | 0.83× | 0.35 | 0.88× | 0.48 | 1.29× | 1.09 | 1.16× | 1.00 |
| L31-70B | MLP Speculators | 0.81× | — | 1.22× | — | 0.91× | — | 0.88× | — | 1.23× | — | 1.03× | — | 1.01× | — |

**Finding 1:** SD shows clear acceleration potential on SE tasks, with an average speedup of 1.46× across six benchmarks and four subject models. However, the gains are highly configuration-dependent, and some settings even lead to slower inference.

**Suitability of SD Methods across Task Categories.** As detailed in Table 1, our empirical evaluation reveals that no single SD method serves as a universally optimal solution; rather, the performance of SD varies across SE task categories. Figure 2 further illustrates this trend on three representative benchmarks, one from each category.

For code generation, represented by LiveCodeBench and HumanEval, Eagle-3 demonstrates superior performance. As shown in Table 1, Eagle-3 achieves an average speedup of 1.50× across these two benchmarks, outperforming Suffix Decoding (1.30×) and PLD (1.04×). We attribute this advantage to the characteristic of the task, which involves translating natural language into code; since the ground-truth code does not appear in the context history, model-free methods fail to find sufficient repetitive patterns to copy. As shown in Table 1, Suffix Decoding achieves a mean $\tau$ of 1.09 on code generation benchmarks, compared to 3.79 on code repair benchmarks and 2.75 on code editing benchmarks, respectively. PLD exhibits a similar trend, recording a mean $\tau$ of 2.57 on code generation benchmarks, which is consistently lower than the 3.20 and 3.65 observed on code repair and code editing benchmarks.

In contrast, for code repair and code editing tasks, Suffix Decoding demonstrates distinct superiority. Across SWE-bench and Defects4J, Suffix Decoding achieves an average speedup of 2.14×, compared with 1.44× for PLD and 0.90× for Eagle-3. Across Aider Polyglot and CanItEdit, Suffix Decoding reaches 1.91×, compared with 1.52× for PLD and 1.38× for Eagle-3. We attribute this dominance to the higher contextual redundancy in repair and editing scenarios, which is especially pronounced in repository-level agentic workflows such as SWE-bench and also appears when models modify code around existing context. As suggested by Oliaro et al. [52], such redundancy inherently favors Suffix Decoding, which retrieves explicit repetitive patterns rather than approximating distributions.

Fig. 2. The $n-\alpha$ curves on (a) LiveCodeBench, (b) SWE-bench, and (c) Aider Polyglot.

For PLD, as detailed in Table 1, it achieves the highest Mean Acceptance Length ($\tau$) in the majority of evaluated benchmarks. This observation is consistent with Figure 2, which illustrates that PLD maintains higher acceptance rates compared to others. However, the method does not translate these favorable metrics into the strongest acceleration, yielding an average speedup of 1.33× across the evaluated benchmarks. We attribute this discrepancy to its algorithmic complexity. PLD's N-gram retrieval entails a complexity of $O(T)$, where $T$ denotes the current context length. Consequently, the overhead becomes non-negligible, effectively neutralizing the latency gains derived from a higher $\tau$.

**Finding 2:** Eagle-3 excels in code generation tasks, whereas Suffix Decoding demonstrates superior performance in code repair and code editing scenarios.

**Diminishing Returns in Long-Context Tasks.** In SWE-bench, we observe a phenomenon of diminishing returns. Specifically, the increase in speedup slows down even as the mean acceptance length ($\tau$) continues to grow. We demonstrate this by comparing representative macro-average values of speedup and $\tau$ on LiveCodeBench and SWE-bench, which correspond to code generation and repository-level repair tasks, respectively. For Suffix Decoding, as shown in Table 1, although high redundancy in the repository causes $\tau$ to increase from 1.15 to 4.28, the speedup only increases from 1.26× to 2.13×. Similarly, for Eagle-3 and PLD, we observe that the speedup decreases even when the mean acceptance length ($\tau$) remains stable. Taking Qwen3-32B as an example, Eagle-3 maintains an identical $\tau$ of 1.87 on both benchmarks. However, the speedup drops from 1.71× to 1.10×. In the same way, for PLD, while $\tau$ stays at a high level (2.89 on LiveCodeBench and 2.92 on SWE-bench), the speedup declines from 1.13× to 1.05×. This indicates that draft quality (implied by $\tau$) is not the only factor for acceleration in complex tasks.

We attribute this phenomenon to the extensive context windows of repository-level tasks. According to Yang et al. [70], in long-context scenarios, the inefficiencies in attention mechanisms and massive KV cache demands significantly impede verification efficiency, offsetting potential speedup offered by the high acceptance rates. Our analysis of L31-8B request logs reveals that SWE-bench tasks average 15,999 total tokens per request, substantially higher than the 817 tokens for LiveCodeBench. Here, total tokens include both prompt and generated tokens, and the average is computed over assistant model requests. This implies that in repository-level tasks, the verification process transitions into a compute-bound regime, ultimately limiting the realizable speedup.

Table 2. Comparison between the official RedHatAI Eagle-3 drafter and our SE-trained Eagle-3 drafter on Qwen3-32B. The SE-trained drafter uses the same training datasets and experimental setup as the custom L31-70B drafter.

| **Drafter Source** | **LiveCodeBench Speedup** | **LiveCodeBench $\tau$** | **HumanEval Speedup** | **HumanEval $\tau$** | **SWE-bench Speedup** | **SWE-bench $\tau$** | **Defects4J Speedup** | **Defects4J $\tau$** | **Aider Polyglot Speedup** | **Aider Polyglot $\tau$** | **CanItEdit Speedup** | **CanItEdit $\tau$** | **Mean Speedup** | **Mean $\tau$** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RedHatAI | 1.71× | 1.87 | 1.94× | 1.99 | 1.10× | 1.87 | 1.21× | 2.10 | 1.29× | 1.81 | 2.14× | 2.35 | 1.57× | 2.00 |
| SE-trained (ours) | 1.34× | 1.15 | 1.08× | 0.51 | 0.65× | 0.60 | 0.71× | 0.23 | 0.76× | 0.29 | 1.11× | 0.65 | 0.94× | 0.57 |

**Finding 3:** In repository-scale tasks, high mean acceptance length ($\tau$) does not translate linearly into speedup gains due to the increased verification overhead.

**Generalization Challenges of Draft Models.** The effectiveness of Eagle-3 varies substantially across target models. For L31-8B, Qwen3-32B, and Qwen3-30A3, whose draft models are obtained from RedHatAI, the average acceptance length differs markedly: 1.63, 2.00, and 1.57, respectively. This suggests that model-based methods are sensitive to draft-target alignment, which is closely tied to target-model characteristics such as model scale and architecture.

To further separate the effect of target-model characteristics from the effect of drafter training data, we conduct a controlled comparison on Qwen3-32B. Specifically, we train an additional Eagle-3 drafter using the same SE datasets and experimental setup as the custom L31-70B drafter, and compare it with the official RedHatAI drafter on the same target model. As shown in Table 2, the SE-trained drafter underperforms the RedHatAI drafter across all six benchmarks. Its mean speedup decreases from 1.57× to 0.94×, and its mean acceptance length drops from 2.00 to 0.57.

This result suggests that domain relevance alone is insufficient for robust model-based speculation. Although the SE-trained drafter uses code- and repository-oriented data, the training corpus may still be too limited in scale and diversity to cover the heterogeneous distributions of SE tasks. In contrast, the RedHatAI drafter achieves stronger generalization on Qwen3-32B, indicating that training data scale, coverage, and training quality can be as important as domain match when building model-based drafters. A similar pattern also appears in our custom L31-70B drafter, which performs better on code generation benchmarks but degrades on several repair and editing benchmarks.

**Finding 4:** Model-based methods are sensitive to draft-target alignment. To enable the drafter to generalize across downstream task distributions, draft-target alignment requires training data with sufficient scale and coverage over diverse SE workflows.

### 4.2 RQ2: The Impact of Model Scale and Architecture

**Effects of Model Scale and Architecture.** To investigate the impact of target models, we calculate the grand mean speedup of PLD, Suffix Decoding, and Eagle-3 across the six SE benchmarks for each model. The results show that SD acceleration varies substantially across target models, suggesting that model scale and architecture both matter. Among dense models, the average speedup decreases from L31-8B (1.82×) to Qwen3-32B (1.63×) and L31-70B (1.32×), indicating that larger dense models tend to receive smaller relative latency reductions from SD.

This scale-related trend is particularly visible for model-free methods. For example, Suffix Decoding achieves 2.34× on L31-8B, 1.90× on Qwen3-32B, and 1.56× on L31-70B; PLD similarly decreases from 1.51× to 1.42× and 1.25×. One possible explanation is that verification overhead and baseline decoding efficiency change with model scale, reducing the relative gain available to SD on larger dense models.

However, architecture also matters. Qwen3-30A3, a sparsely activated MoE model, achieves the lowest average speedup at 1.07× despite having a total parameter count comparable to Qwen3-32B. Its Eagle-3 mean acceptance length is 1.57, yet the realized speedup is only 0.72×, suggesting that mean acceptance length alone cannot explain latency gains on this MoE model; the lower inference cost of sparse activation may reduce the additional speedup that SD can provide.

**Finding 5:** SD acceleration varies with target-model scale and architecture: larger dense models tend to receive smaller relative speedups, while the sparsely activated MoE model shows limited latency gains due to efficient target inference.

**Evaluation Noise from Agentic Infinite Loops.** In addition to model scale and architecture, agentic infinite loops can introduce additional noise into SD acceleration measurements. In SWE-bench, we observe that some models enter repetitive action loops, producing nearly identical Thought and Action sequences over multiple turns. Such loops create artificial context redundancy, which can be exploited by model-free SD methods.

Figure 3a illustrates an infinite loop extracted from task django__django-15525 of SWE-bench Verified. When the L31-8B model encounters a reasoning bottleneck, it enters a repetitive action pattern, repeatedly generating identical Thought and Action sequences. Unlike simple syntactic repetition, this represents a higher-level Agentic Action Loop. Suffix Decoding, relying on token-level redundancy, identifies the recurring reasoning trace as a high-confidence pattern, thereby achieving a near-perfect match rate by retrieving historical sequences. In contrast, L31-70B generates more divergent tokens in this example, which reduces the match with the preceding context and leads to a lower acceptance rate.

The impact of infinite loops extends beyond model-free methods and can also affect model-based approaches. On SWE-bench, Eagle-3 shows unusually low speculation efficiency on Qwen3-30A3 and L31-8B, where the mean acceptance length drops to $\tau = 0.43$ and $\tau = 0.64$, respectively, compared with $\tau = 1.87$ on Qwen3-32B and $\tau = 1.07$ on L31-70B. These low values suggest that degenerate or highly repetitive agentic traces can disrupt draft-target alignment for model-based SD as well.

Fig. 3. Illustration of the agentic loop (a) and the statistics of infinite loops observed across different models (b).

(a) Agentic Loop Process

(b) Frequency of Infinite Loops

The occurrence of "Infinite Loops" represents a widespread phenomenon rather than an isolated anomaly in current LLM-based agents. To investigate this further, we conducted a quantitative analysis of the execution trajectories within the SWE-bench Verified dataset. We define an infinite loop as a trajectory in which the agent produces the same output block at least five times while solving a single instance. As illustrated in Figure 3b, the L31-8B model encounters infinite loops in 226 distinct tasks. In a similar vein, the Qwen3-32B model demonstrates this pattern in 210 tasks. Qwen3-30A3 also exhibits this behavior in 167 tasks. Conversely, L31-70B exhibits a notably lower frequency, with only 89 tasks affected by such repetitive generations. These quantitative findings suggest that repetitive agentic behavior varies substantially across target models and can become a major confounding factor in SD evaluation.

This ubiquity necessitates a shift in how we evaluate SD in agentic applications. It suggests that infinite loops are not merely isolated anomalies, but a recurring failure mode in agentic SE evaluation. Consequently, relying solely on intrinsic acceleration metrics is insufficient and potentially misleading, as the higher predictability of these loops can introduce noise into speedup measurements without reflecting meaningful task progress.

**Finding 6:** The prevalence of "infinite loops" in complex agentic scenarios introduces noise into the evaluation of SD.

### 4.3 RQ3: Comparison of SD between Natural Language and Code

Table 3. Experimental results on MT-bench compared with SE tasks. The SE column reports the arithmetic mean of performance metrics across the six evaluated SE benchmarks.

| **Model** | **Method** | **MT-bench Speedup** | **MT-bench $\tau$** | **SE Speedup** | **SE $\tau$** |
|---|---|---|---|---|---|
| Qwen3-32B | PLD | 0.94× | 1.70 | 1.42× | 3.23 |
| Qwen3-32B | Suffix | 1.05× | 0.44 | 1.90× | 2.43 |
| Qwen3-32B | Eagle-3 | 1.69× | 1.56 | 1.57× | 2.00 |
| Qwen3-30A3 | PLD | 0.85× | 1.82 | 1.15× | 3.09 |
| Qwen3-30A3 | Suffix | 0.74× | 0.40 | 1.34× | 2.37 |
| Qwen3-30A3 | Eagle-3 | 0.66× | 1.27 | 0.72× | 1.57 |
| L31-8B | PLD | 1.09× | 2.27 | 1.51× | 3.13 |
| L31-8B | Suffix | 1.27× | 0.64 | 2.34× | 2.77 |
| L31-8B | Eagle-3 | 1.95× | 1.74 | 1.61× | 1.63 |
| L31-70B | PLD | 0.96× | 2.19 | 1.25× | 3.12 |
| L31-70B | Suffix | 1.05× | 0.60 | 1.56× | 2.61 |
| L31-70B | Eagle-3 | 0.97× | 0.39 | 1.16× | 1.00 |

**Method Robustness on Natural Language.** To answer RQ3, we employed the same experimental setup on MT-bench [73], a representative natural language benchmark. MT-bench is a widely used benchmark designed to evaluate the conversational and instruction-following capabilities of LLMs. It comprises high-quality multi-turn questions across diverse categories, where the response quality is typically scored by a judge model. The SE results in Table 3 are averaged across the six evaluated SE benchmarks.

Fig. 4. The $n-\alpha$ curves on (a) LiveCodeBench and (b) MT-bench.

The results show that acceptance lengths drop markedly on MT-bench for model-free methods than for Eagle-3. Across the four models, PLD's average $\tau$ decreases from 3.14 on SE tasks to 2.00 on MT-bench, while Suffix Decoding decreases more sharply from 2.55 to 0.52. Such short acceptance lengths make it difficult for model-free methods to translate drafted tokens into tangible acceleration. By contrast, Eagle-3 exhibits a smaller decrease in $\tau$, suggesting stronger robustness on natural language tasks.

To better understand why model-free methods degrade on MT-bench, we analyze the $n-\alpha$ curves in Figure 4 and Figure 2. Interestingly, both PLD and Suffix Decoding exhibit upward trends on MT-bench, similar to their behavior on SE tasks. This trajectory is determined by their draft generation mechanism, which relies on retrieving tokens from context history. However, compared with SE tasks, MT-bench appears to provide fewer long contextual spans that can be reused by context-retrieval-based drafting. Consequently, even though the acceptance rate increases when a long match is found, such matches occur less frequently in natural language. This reduces the overall $\tau$ and weakens the effectiveness of model-free methods.

This contrast is consistent with the mechanism of Eagle-3. Unlike model-free methods, Eagle-3 does not rely on exact contextual repetitions; instead, its drafter approximates the target distribution. Excluding L31-70B, whose Eagle-3 drafter is trained separately in our study, Eagle-3 maintains comparable acceptance lengths between SE tasks and MT-bench: its average $\tau$ changes from 1.73 on SE tasks to 1.52 on MT-bench across Qwen3-32B, Qwen3-30A3, and L31-8B. This suggests that model-based methods are less sensitive to the loss of long repeated spans in natural language than model-free methods.

**Finding 7:** Model-based SD methods are more robust than model-free methods on natural language tasks.

**Quantitative Analysis of Contextual Redundancy.** To empirically illustrate the stronger long-range repetitiveness of code tasks, we extended our analysis to the entire datasets of LiveCodeBench and MT-bench. We define the output repetition ratio as the proportion of output-side $N$-grams that appear more than once in the full context, including both the prompt prefix and the generated output. The dataset-level value is the macro-average of this ratio across all samples.

Table 4. Comparison of local repetitiveness between LiveCodeBench and MT-bench for $N \in \{2, 3, 4, 5\}$. The metric represents the percentage of $N$-grams that are part of a repeating sequence within the context.

| **Domain (Task)** | **N=2** | **N=3** | **N=4** | **N=5** |
|---|---|---|---|---|
| **Code** | 28.64% | 17.66% | 12.68% | 9.62% |
| **Natural Language** | 28.66% | 15.40% | 9.63% | 6.85% |

As shown in Table 4, the two tasks are similar at $N = 2$, but code retains more long-range repetitions as $N$ increases. At $N = 3$, code reaches 17.66%, compared with 15.40% for natural language. This gap widens further at $N = 4$ and $N = 5$, indicating that code provides more reusable contextual spans for model-free methods.

Furthermore, SE tasks contain substantial text alongside code. For instance, code tokens and text tokens account for 35.17% and 64.83% of the SWE-bench dataset, respectively.<sup>4</sup> Despite this high proportion of text, model-free methods still achieve higher mean acceptance length on SWE-bench than on MT-bench. This suggests that the textual portions in SE tasks are more structured and reusable than natural language.

**Finding 8:** Compared with MT-bench, SE tasks provide more reusable contextual patterns, which helps model-free SD achieve stronger acceleration.

**Capability to Capture Repetitions via Domain-Specific Training.** We observe an interesting phenomenon regarding Eagle-3 on L31-70B-Instruct. Unlike the downward trends exhibited by the other RedHatAI draft models, the custom Eagle-3 draft model for L31-70B displays an ascending $n-\alpha$ curve on both MT-bench and SE tasks (shown in Figure 2 and Figure 4), mirroring the behavior of model-free methods. We attribute this distinct behavioral divergence to the specific composition of the training data. The Eagle-3 drafter for the 70B model was trained on SE datasets (BAAI/TACO and SWE-Gym/SWE-Gym), whereas the drafters for the smaller models were trained on general natural language corpora (ShareGPT and UltraChat200k). This suggests that training on SE data may help the model capture repetition-oriented patterns.

**Finding 9:** Model-based methods trained on SE datasets exhibit stronger repetition-oriented drafting behavior.

## 5 Discussion

### 5.1 Parameter Sensitivity of SD

We further investigate the sensitivity of inference acceleration to the number of draft tokens $K$. Given that SE tasks exhibit stronger contextual redundancy compared to natural language, the optimal parameters for SD in SE scenarios should be more aggressive than those in natural language. Based on this, we conducted an experiment on Eagle-3 with Qwen3-32B by increasing the number of speculative tokens from the default value of 3 to 5.

<sup>4</sup>These token proportions are computed from the Qwen3-32B SWE-bench execution traces.

Table 5. Performance sensitivity of Eagle-3 (Qwen3-32B) to number of speculative tokens ($K$). Comparison between default ($K = 3$) and aggressive ($K = 5$) settings. **Bold** indicates the best performance.

| **Configuration** | **LiveCodeBench Speedup** | **LiveCodeBench $\tau$** | **HumanEval Speedup** | **HumanEval $\tau$** | **SWE-bench Speedup** | **SWE-bench $\tau$** | **Defects4J Speedup** | **Defects4J $\tau$** | **Aider Polyglot Speedup** | **Aider Polyglot $\tau$** | **CanItEdit Speedup** | **CanItEdit $\tau$** | **MT-bench Speedup** | **MT-bench $\tau$** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $K=3$ | 1.71× | 1.87 | 1.94× | 1.99 | 1.10× | 1.87 | 1.21× | 2.10 | 1.29× | 1.81 | 2.14× | 2.35 | 1.69× | 1.56 |
| $K=5$ | **1.79**× | **2.25** | **2.26**× | **2.55** | **1.53**× | **2.39** | **2.23**× | **2.83** | **1.43**× | **2.27** | **2.56**× | **3.32** | **1.76**× | **1.86** |

As presented in Table 5, the aggressive configuration ($K = 5$) yields consistent performance gains across both SE and natural language tasks. However, the improvements are more pronounced in the SE domain. Across the six SE benchmarks, the mean speedup and mean acceptance length ($\tau$) increase by approximately 25.7% (from 1.57× to 1.97×) and 30.2% (from 2.00 to 2.60), respectively. In contrast, on the natural language task, the gains are relatively modest, with speedup and $\tau$ increasing by 4.1% (from 1.69× to 1.76×) and 19.2% (from 1.56 to 1.86), respectively. Notably, on the repository-level SWE-bench task, the speedup increases substantially from 1.10× to 1.53×, and similar gains appear on Defects4J and CanItEdit.

This observation indicates that due to the higher predictability and contextual redundancy of SE tasks compared to natural language, SD in SE tasks can accommodate more aggressive hyperparameter settings than the standard configurations used in natural language.

### 5.2 Implications

Based on the findings from our research questions, we discuss the following implications for the SE community:

**The Strategy of Deployment and Model Alignment.** Our results in RQ1 and RQ3 reveal that the effectiveness of SD is highly dependent on the choice of decoding strategy and the alignment of the draft model.

Our experiments indicate that model-free methods often provide practical acceleration in SE tasks, particularly when the workload contains reusable contextual redundancy, such as in repository-level editing and repair. However, their benefits are not universal across all model-task combinations. Due to their simple deployment, zero training cost, and absence of additional GPU memory overhead for draft inference, we still recommend prioritizing these methods for resource-constrained environments, such as local IDE assistants.

In contrast, model-based methods can be effective in fresh code generation tasks where context history is limited, but their benefits depend on draft-target and task alignment. Furthermore, our discussion in Section §5.1 indicates that SE tasks can accommodate more aggressive hyperparameters than standard natural language tasks due to the higher predictability. For example, increasing the number of draft tokens yields significantly higher marginal gains in SE tasks. However, we observed that drafters trained on general chat corpora may suffer from distribution shifts when applied to SE tasks, leading to performance degradation or even negative speedups. Therefore, practitioners who adopt model-based SD for SE workloads should carefully validate draft-target alignment and, when necessary, consider domain-specific training or adaptation to bridge this distributional gap.

**The Evaluation of SD in Agentic Tasks.** In RQ2, we identified the prevalence of "infinite loops" in agentic workflows, where agents encountering reasoning deadlocks generate identical thought and action blocks repeatedly. This phenomenon introduces noise into SD evaluation, as such high context redundancy can favor model-free methods that rely on retrieving contextual repetitions. To further examine this issue, we compare task-specific performance scores with the mean acceptance length of different SD methods in Table 6.

Table 6. Comparison between task performance and SD acceptance length. Performance Score denotes the task-specific metric, while Mean Acceptance Length ($\tau$) indicates the average number of accepted tokens per step.

| **Benchmark** | **Metrics** | **Model** | **Performance Score** | **PLD $\tau$** | **Suffix $\tau$** | **Eagle-3 $\tau$** |
|---|---|---|---|---|---|---|
| **LiveCodeBench** | *Pass@1* (%) | Qwen3-32B | 46.1 | 2.89 | 1.21 | 1.87 |
| **LiveCodeBench** | *Pass@1* (%) | Qwen3-30A3 | 56.0 | 2.21 | 1.02 | 1.75 |
| **LiveCodeBench** | *Pass@1* (%) | L31-8B | 17.0 | 2.36 | 1.30 | 1.82 |
| **LiveCodeBench** | *Pass@1* (%) | L31-70B | 30.5 | 2.39 | 1.08 | 1.74 |
| **HumanEval** | *Pass@1* (%) | Qwen3-32B | 83.5 | 2.89 | 1.10 | 1.99 |
| **HumanEval** | *Pass@1* (%) | Qwen3-30A3 | 96.3 | 2.57 | 0.91 | 1.93 |
| **HumanEval** | *Pass@1* (%) | L31-8B | 68.9 | 2.81 | 1.13 | 2.11 |
| **HumanEval** | *Pass@1* (%) | L31-70B | 72.6 | 2.40 | 1.00 | 1.27 |
| **SWE-bench** | *Resolved* (%) | Qwen3-32B | 12.4 | 2.92 | 3.48 | 1.87 |
| **SWE-bench** | *Resolved* (%) | Qwen3-30A3 | 10.4 | 3.25 | 4.78 | 0.43 |
| **SWE-bench** | *Resolved* (%) | L31-8B | 1.4 | 2.99 | 5.48 | 0.64 |
| **SWE-bench** | *Resolved* (%) | L31-70B | 7.2 | 2.69 | 3.39 | 1.07 |
| **Defects4J** | *Correct* (%) | Qwen3-32B | 18.54 | 3.40 | 3.33 | 2.10 |
| **Defects4J** | *Correct* (%) | Qwen3-30A3 | 18.08 | 3.38 | 3.14 | 1.57 |
| **Defects4J** | *Correct* (%) | L31-8B | 7.09 | 3.23 | 3.18 | 1.56 |
| **Defects4J** | *Correct* (%) | L31-70B | 19.68 | 3.77 | 3.55 | 0.35 |
| **Aider Polyglot** | *Pass Rate 1 & 2* (%) | Qwen3-32B | 18.2 & 41.3 | 3.19 | 1.35 | 1.81 |
| **Aider Polyglot** | *Pass Rate 1 & 2* (%) | Qwen3-30A3 | 11.6 & 25.8 | 3.29 | 1.41 | 1.52 |
| **Aider Polyglot** | *Pass Rate 1 & 2* (%) | L31-8B | 1.3 & 2.7 | 3.36 | 1.99 | 1.49 |
| **Aider Polyglot** | *Pass Rate 1 & 2* (%) | L31-70B | 1.8 & 7.1 | 3.40 | 2.72 | 0.48 |
| **CanItEdit** | *Pass@1* (%) | Qwen3-32B | 58.1 | 4.07 | 4.11 | 2.35 |
| **CanItEdit** | *Pass@1* (%) | Qwen3-30A3 | 54.8 | 3.83 | 2.93 | 2.22 |
| **CanItEdit** | *Pass@1* (%) | L31-8B | 43.3 | 4.01 | 3.54 | 2.18 |
| **CanItEdit** | *Pass@1* (%) | L31-70B | 53.3 | 4.05 | 3.93 | 1.09 |

Table 6 suggests that, in agentic tasks, lower task performance can coincide with higher acceptance lengths for model-free methods. This pattern is particularly clear on Aider Polyglot: Qwen3-32B achieves the best task score (18.2% and 41.3%) but has lower PLD and Suffix acceptance lengths ($\tau = 3.19$ and $\tau = 1.35$), while L31-70B obtains much lower task scores (1.8% and 7.1%) but higher PLD and Suffix acceptance lengths ($\tau = 3.40$ and $\tau = 2.72$). On SWE-bench, L31-8B has the lowest problem-solving capability (1.4% Resolved) but reaches the highest Suffix Decoding acceptance length ($\tau = 5.48$). Similarly, Qwen3-30A3 achieves a lower task score than Qwen3-32B (10.4% vs. 12.4%) but obtains a higher PLD acceptance length ($\tau = 3.25$ vs. 2.92). These examples suggest that model-free acceptance statistics can be inflated by repetitive or degenerate agentic traces, rather than reflecting meaningful task progress alone.

Eagle-3 does not exhibit the same pattern consistently, because its acceptance length is more affected by draft-target alignment than by direct contextual reuse. For example, on SWE-bench, Qwen3-32B obtains $\tau = 1.87$, while Qwen3-30A3 and L31-8B obtain much lower values ($\tau = 0.43$ and $\tau = 0.64$). On Aider Polyglot, Qwen3-32B and Qwen3-30A3 also achieve higher Eagle-3 acceptance lengths than L31-70B. Therefore, when evaluating SD on complex agentic tasks, researchers should interpret acceleration metrics together with task-specific quality metrics and method-specific drafting mechanisms.

**Verification Efficiency in Long-Context Regimes.** Our investigation into repository-level benchmarks highlights a phenomenon of diminishing returns where high acceptance rates (implied by $\tau$) do not linearly translate into speedup gains. In tasks like SWE-bench where context windows often exceed 16k tokens, the verification process transitions into a compute-bound regime, which is driven by the significant overhead of attention mechanisms and KV cache management. Consequently, even accurate draft models may fail to deliver effective acceleration if the verification latency remains high. This implies that solely optimizing the acceptance rate of the draft model is insufficient for repository-level SE assistants. Future research and system design should place more emphasis on optimizing verification efficiency.

**The practical impact of SD on SE.** In SE scenarios, the Cursor editor<sup>5</sup> adopts a highly optimized approach for SD. Specifically, rather than relying on an auxiliary draft model, it leverages the local user context as a deterministic prior for draft generation, which are subsequently verified by a customized target model to achieve rapid code edits. This integration effectively exploits contextual redundancy while maintaining high generation quality. While the practical deployment of SD still faces challenges regarding computational resource limits and long context processing, this technology demonstrates clear potential. It can accelerate inference and transition intelligent programming tools from conventional dialogue-based systems to low-latency code completion assistants. This reduction in latency directly enhances the responsiveness of programming tools and makes it feasible to deploy LLMs in agent workflows that require rapid and iterative interactions.

<sup>5</sup>https://cursor.sh/blog/1000-tokens

### 5.3 Threats to Validity

We identify the following threats to validity of our study:

- **Limited Benchmarks and Models.** The empirical experiments presented in this study are conducted on a selection of six specific benchmarks and two distinct model families. We acknowledge that this constrained scope may potentially limit the broader generalizability of our derived findings to other untested scenarios. To mitigate this, we meticulously selected widely adopted and representative benchmarks that cover the primary scenarios in SE (i.e., code generation, code repair, and code editing). Furthermore, we employed two influential model families (Llama-3.1 and Qwen3) spanning diverse parameter scales and architectures, including both dense and sparsely activated MoE models, ensuring that our conclusions remain robust across varying model architectures and capacities.

- **Mismatch in Training Data and Configurations.** The Eagle-3 draft models in our evaluation are primarily trained on natural language datasets and used with default hyperparameters, which might fail to represent the method's optimal performance in the SE domain. To address this, we extended our analysis by training a specialized draft model using SE-specific datasets and conducting sensitivity analyses with varying hyperparameters.

- **Generalizability of Decoding Strategies.** We primarily utilized greedy decoding ($T = 0$), whereas real-world coding assistants often employ stochastic sampling ($T > 0$) to encourage diversity. Theoretical analysis suggests that as sampling temperature increases, the divergence between the draft and target output distributions widens, inherently reducing the acceptance rate of speculative tokens [38]. Consequently, our results under greedy settings serve as a rigorous *upper-bound baseline*, providing a theoretical performance ceiling for system designers.

## 6 Conclusion

In this paper, we present a systematic empirical study to explore the effectiveness and mechanisms of SD across six benchmarks covering three representative SE task categories. Our experiments are conducted across a diverse spectrum of SD strategies, and the results demonstrate that this paradigm serves as an effective approach to reduce inference latency, albeit with notable variance across different experimental settings. Additionally, we observe that models deployed in complex agentic scenarios could fall into infinite loops, a phenomenon that introduces noise into the evaluation of SD. Compared with natural language, SE tasks provide more useful long-range contextual repetitions, enabling simple, training-free methods to achieve practical acceleration in suitable scenarios. We further discuss the impact of hyperparameters and provide guidelines based on our findings, expecting future research in inference acceleration for SE tasks to benefit from our insights.

## Data Availability

To support open science, we make the replication package with source code publicly available at: https://github.com/AltriaSetsuna/speculative-decoding-empirical.

## Acknowledgments

This work was supported by the National Key R&D Program of China (No. 2024YFB4506400) and CCF-Huawei Populus Grove Fund.

## References

[1] Saima Afrin, Bowen Xu, and Antonio Mastropaolo. 2025. Is Quantization a Deal-Breaker? Empirical Insights From Large Code Models. In *2025 IEEE International Conference on Software Maintenance and Evolution (ICSME)*. 1–13. doi:10.1109/ICSME64153.2025.00049

[2] Aider AI. 2024. polyglot-benchmark: Coding problems used in aider's polyglot benchmark. https://github.com/AiderAI/polyglot-benchmark.

[3] Zachary Ankner, Rishab Parthasarathy, Aniruddha Nrusimha, Christopher Rinard, Jonathan Ragan-Kelley, and William Brandon. 2024. Hydra: Sequentially-Dependent Draft Heads for Medusa Decoding. arXiv:2402.05109 [cs.LG] https://arxiv.org/abs/2402.05109

[4] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and Charles Sutton. 2021. Program Synthesis with Large Language Models. arXiv:2108.07732 [cs.PL] https://arxiv.org/abs/2108.07732

[5] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. [n. d.]. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. In *Forty-first International Conference on Machine Learning*.

[6] Federico Cassano, Luisa Li, Akul Sethi, Noah Shinn, Abby Brennan-Jones, Jacob Ginesin, Edward Berman, George Chakhnashvili, Anton Lozhkov, Carolyn Jane Anderson, et al. 2023. Can It Edit? Evaluating the Ability of Large Language Models to Follow Code Editing Instructions. In *First Conference on Language Modeling*.

[7] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318* (2023).

[8] Junkai Chen, Xing Hu, Zhenhao Li, Cuiyun Gao, Xin Xia, and David Lo. 2024. Code search is all you need? improving code suggestions with code search. In *Proceedings of the IEEE/ACM 46th international conference on software engineering*. 1–13.

[9] Junkai Chen, Huihui Huang, Yunbo Lyu, Junwen An, Jieke Shi, Chengran Yang, Ting Zhang, Haoye Tian, Yikun Li, Zhenhao Li, et al. 2026. Securevibebench: Benchmarking secure vibe coding of ai agents via reconstructing vulnerability-introducing scenarios. In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 24144–24168.

[10] Junkai Chen, Zhiyuan Pan, Xing Hu, Zhenhao Li, Ge Li, and Xin Xia. 2025. Reasoning Runtime Behavior of a Program with LLM: How Far are We?. In *2025 IEEE/ACM 47th International Conference on Software Engineering (ICSE)*. IEEE, 1869–1881.

[11] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. 2021. Evaluating Large Language Models Trained on Code. arXiv:2107.03374 [cs.LG] https://arxiv.org/abs/2107.03374

[12] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168 [cs.LG] https://arxiv.org/abs/2110.14168

[13] DeepSeek-AI, Qihao Zhu, Daya Guo, Zhihong Shao, Dejian Yang, Peiyi Wang, Runxin Xu, Y. Wu, Yukun Li, Huazuo Gao, Shirong Ma, Wangding Zeng, Xiao Bi, Zihui Gu, Hanwei Xu, Damai Dai, Kai Dong, Liyue Zhang, Yishi Piao, Zhibin Gou, Zhenda Xie, Zhewen Hao, Bingxuan Wang, Junxiao Song, Deli Chen, Xin Xie, Kang Guan, Yuxiang You, Aixin Liu, Qiushi Du, Wenjun Gao, Xuan Lu, Qinyu Chen, Yaohui Wang, Chengqi Deng, Jiashi Li, Chenggang Zhao, Chong Ruan, Fuli Luo, and Wenfeng Liang. 2024. DeepSeek-Coder-V2: Breaking the Barrier of Closed-Source Models in Code Intelligence. arXiv:2406.11931 [cs.SE] https://arxiv.org/abs/2406.11931

[14] Xiang Deng, Jeff Da, Edwin Pan, Yannis Yiming He, Charles Ide, Kanak Garg, Niklas Lauffer, Andrew Park, Nitin Pasari, Chetan Rane, et al. 2025. SWE-Bench Pro: Can AI Agents Solve Long-Horizon Software Engineering Tasks? *arXiv preprint arXiv:2509.16941* (2025).

[15] Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. 2022. GPT3.int8(): 8-bit Matrix Multiplication for Transformers at Scale. In *Advances in Neural Information Processing Systems*, S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh (Eds.), Vol. 35. Curran Associates, Inc., 30318–30332. doi:10.52202/068431-2198

[16] Yangruibo Ding, Zijian Wang, Wasi Ahmad, Hantian Ding, Ming Tan, Nihal Jain, Murali Krishna Ramanathan, Ramesh Nallapati, Parminder Bhatia, Dan Roth, and Bing Xiang. 2023. CrossCodeEval: A Diverse and Multilingual Benchmark for Cross-File Code Completion. In *Advances in Neural Information Processing Systems*, A. Oh, T. Naumann, A. Globerson, K. Saenko, M. Hardt, and S. Levine (Eds.), Vol. 36. Curran Associates, Inc., 46701–46723. doi:10.52202/075280-2023

[17] Mostafa Elhoushi, Akshat Shrivastava, Diana Liskovich, Basil Hosmer, Bram Wasti, Liangzhen Lai, Anas Mahmoud, Bilge Acun, Saurabh Agarwal, Ahmed Roman, et al. 2024. Layerskip: Enabling early exit inference and self-speculative decoding. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 12622–12642.

[18] Elias Frantar and Dan Alistarh. 2023. Sparsegpt: Massive language models can be accurately pruned in one-shot. In *International conference on machine learning*. PMLR, 10323–10337.

[19] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. [n. d.]. OPTQ: Accurate Quantization for Generative Pre-trained Transformers. In *The Eleventh International Conference on Learning Representations*.

[20] Yichao Fu, Peter Bailis, Ion Stoica, and Hao Zhang. [n. d.]. Break the Sequential Dependency of LLM Inference Using Lookahead Decoding. In *Forty-first International Conference on Machine Learning*.

[21] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. 2024. The llama 3 herd of models. *arXiv preprint arXiv:2407.21783* (2024).

[22] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, Qihao Zhu, Runxin Xu, Ruoyu Zhang, Shirong Ma, Xiao Bi, et al. 2025. DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. *Nature* 645, 8081 (2025), 633–638. doi:10.1038/s41586-025-09422-z

[23] Md Nazmul Haque, Hua Yang, Zhou Yang, and Bowen Xu. 2025. How Quantization Impacts Privacy Risk on LLMs for Code? *arXiv preprint arXiv:2508.00128* (2025).

[24] Zhenyu He, Zexuan Zhong, Tianle Cai, Jason D Lee, and Di He. 2024. REST: Retrieval-Based Speculative Decoding. In *2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, NAACL 2024*. Association for Computational Linguistics (ACL), 1582–1595. doi:10.18653/v1/2024.naacl-long.88

[25] Karl Moritz Hermann, Tomas Kocisky, Edward Grefenstette, Lasse Espeholt, Will Kay, Mustafa Suleyman, and Phil Blunsom. 2015. Teaching machines to read and comprehend. *Advances in neural information processing systems* 28 (2015).

[26] Xinyi Hou, Yanjie Zhao, Yue Liu, Zhou Yang, Kailong Wang, Li Li, Xiapu Luo, David Lo, John Grundy, and Haoyu Wang. 2024. Large language models for software engineering: A systematic literature review. *ACM Transactions on Software Engineering and Methodology* 33, 8 (2024), 1–79. doi:10.1145/3695988

[27] Xing Hu, Feifei Niu, Junkai Chen, Xin Zhou, Junwei Zhang, Junda He, Xin Xia, and David Lo. 2025. Assessing and advancing benchmarks for evaluating large language models in software engineering tasks. *ACM Transactions on Software Engineering and Methodology* (2025). doi:10.1145/3786771

[28] Kai Huang, Xiangxin Meng, Jian Zhang, Yang Liu, Wenjie Wang, Shuhao Li, and Yuqing Zhang. 2023. An empirical study on fine-tuning large language models of code for automated program repair. In *2023 38th IEEE/ACM International Conference on Automated Software Engineering (ASE)*. IEEE, 1162–1174. doi:10.1109/ASE56229.2023.00181

[29] Aaron Jaech, Adam Kalai, Adam Lerer, Adam Richardson, Ahmed El-Kishky, Aiden Low, Alec Helyar, Aleksander Madry, Alex Beutel, Alex Carney, et al. 2024. Openai o1 system card. *arXiv preprint arXiv:2412.16720* (2024).

[30] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. [n. d.]. LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code. In *The Thirteenth International Conference on Learning Representations*.

[31] Nan Jiang, Kevin Liu, Thibaud Lutellier, and Lin Tan. 2023. Impact of code language models on automated program repair. In *2023 IEEE/ACM 45th International Conference on Software Engineering (ICSE)*. IEEE, 1430–1442. doi:10.1109/ICSE48619.2023.00125

[32] Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik R Narasimhan. [n. d.]. SWE-bench: Can Language Models Resolve Real-world Github Issues?. In *The Twelfth International Conference on Learning Representations*.

[33] René Just, Darioush Jalali, and Michael D Ernst. 2014. Defects4J: A database of existing faults to enable controlled testing studies for Java programs. In *Proceedings of the 2014 international symposium on software testing and analysis*. 437–440.

[34] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. 2020. Scaling Laws for Neural Language Models. arXiv:2001.08361 [cs.LG] https://arxiv.org/abs/2001.08361

[35] Mahsa Khoshnoodi, Vinija Jain, Mingye Gao, Malavika Srikanth, and Aman Chadha. 2024. A Comprehensive Survey of Accelerated Generation Techniques in Large Language Models. arXiv:2405.13019 [cs.CL] https://arxiv.org/abs/2405.13019

[36] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. *CoRR* (2023). doi:10.1145/3600006.3613165

[37] LeetCode Inc. 2026. LeetCode. https://leetcode.com. Accessed: 2026-01-27.

[38] Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*. PMLR, 19274–19286.

[39] Rongao Li, Jie Fu, Bo-Wen Zhang, Tao Huang, Zhihong Sun, Chen Lyu, Guang Liu, Zhi Jin, and Ge Li. 2023. TACO: Topics in Algorithmic COde generation dataset. *CoRR* (2023).

[40] Shenggui Li, Yikai Zhu, Chao Wang, Fan Yin, Shuai Shi, Yubo Wang, Yi Zhang, Yingyi Huang, Haoshuai Zheng, and Yineng Zhang. 2025. SpecForge: Train speculative decoding models effortlessly. https://github.com/sgl-project/specforge.

[41] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. [n. d.]. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. In *Forty-first International Conference on Machine Learning*.

[42] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. arXiv:2406.16858 [cs.CL] https://arxiv.org/abs/2406.16858

[43] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. arXiv:2503.01840 [cs.CL] https://arxiv.org/abs/2503.01840

[44] Jenny T Liang, Carmen Badea, Christian Bird, Robert DeLine, Denae Ford, Nicole Forsgren, and Thomas Zimmermann. 2024. Can gpt-4 replicate empirical software engineering research? *Proceedings of the ACM on Software Engineering* 1, FSE (2024), 1330–1353. doi:10.1145/3660767

[45] Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. 2024. Awq: Activation-aware weight quantization for on-device llm compression and acceleration. *Proceedings of machine learning and systems* 6 (2024), 87–100. doi:10.1145/3714983.3714987

[46] Tianyang Liu, Canwen Xu, and Julian McAuley. [n. d.]. RepoBench: Benchmarking Repository-Level Code AutoCompletion Systems. In *The Twelfth International Conference on Learning Representations*.

[47] Anton Lozhkov, Raymond Li, Loubna Ben Allal, Federico Cassano, Joel Lamy-Poirier, Nouamane Tazi, Ao Tang, Dmytro Pykhtar, Jiawei Liu, Yuxiang Wei, Tianyang Liu, Max Tian, Denis Kocetkov, Arthur Zucker, Younes Belkada, Zijian Wang, Qian Liu, Dmitry Abulkhanov, Indraneil Paul, Zhuang Li, Wen-Ding Li, Megan Risdal, Jia Li, Jian Zhu, Terry Yue Zhuo, Evgenii Zheltonozhskii, Nii Osae Osae Dade, Wenhao Yu, Lucas Krauß, Naman Jain, Yixuan Su, Xuanli He, Manan Dey, Edoardo Abati, Yekun Chai, Niklas Muennighoff, Xiangru Tang, Muhtasham Oblokulov, Christopher Akiki, Marc Marone, Chenghao Mou, Mayank Mishra, Alex Gu, Binyuan Hui, Tri Dao, Armel Zebaze, Olivier Dehaene, Nicolas Patry, Canwen Xu, Julian McAuley, Han Hu, Torsten Scholak, Sebastien Paquet, Jennifer Robinson, Carolyn Jane Anderson, Nicolas Chapados, Mostofa Patwary, Nima Tajbakhsh, Yacine Jernite, Carlos Muñoz Ferrandis, Lingming Zhang, Sean Hughes, Thomas Wolf, Arjun Guha, Leandro von Werra, and Harm de Vries. 2024. StarCoder 2 and The Stack v2: The Next Generation. arXiv:2402.19173 [cs.SE] https://arxiv.org/abs/2402.19173

[48] Eric L Melin, Adam J Torek, Nasir U Eisty, and Casey Kennington. 2024. Precision or peril: Evaluating code quality from quantized large language models. *arXiv preprint arXiv:2411.10656* (2024). doi:10.1145/3786175.3788343

[49] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, et al. 2024. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3*. 932–949. doi:10.1145/3620666.3651335

[50] Niklas Muennighoff, Qian Liu, Armel Zebaze, Qinkai Zheng, Binyuan Hui, Terry Yue Zhuo, Swayam Singh, Xiangru Tang, Leandro Von Werra, and Shayne Longpre. [n. d.]. Octopack: Instruction tuning code large language models. In *NeurIPS 2023 workshop on instruction tuning and instruction following*.

[51] NVIDIA. 2024. TensorRT-LLM: A TensorRT Toolbox for Large Language Model Inference. https://github.com/NVIDIA/TensorRT-LLM. High-performance inference library. https://github.com/NVIDIA/TensorRT-LLM

[52] Gabriele Oliaro, Zhihao Jia, Daniel F Campos, and Aurick Qiao. [n. d.]. Suffixdecoding: Extreme speculative decoding for emerging ai applications. In *The Thirty-ninth Annual Conference on Neural Information Processing Systems*.

[53] Jiayi Pan, Xingyao Wang, Graham Neubig, Navdeep Jaitly, Heng Ji, Alane Suhr, and Yizhe Zhang. [n. d.]. Training Software Engineering Agents and Verifiers with SWE-Gym. In *Forty-second International Conference on Machine Learning*.

[54] Li Zhang Peiding Wang, Fang Liu, Yinghao Zhu, Wang Xu, Lin Shi, Xiaoli Lian, Minxiao Li, Bo Shen, and An Fu. [n. d.]. EFFICIENTEDIT: Accelerating Code Editing via Edit-Oriented Speculative Decoding. ([n. d.]).

[55] Andrea Santilli, Silvio Severino, Emilian Postolache, Valentino Maiorca, Michele Mancusi, Riccardo Marin, and Emanuele Rodola. 2023. Accelerating Transformer Inference for Translation via Parallel Decoding. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. Association for Computational Linguistics. doi:10.18653/v1/2023.acl-long.689

[56] Apoorv Saxena. 2023. Prompt Lookup Decoding. https://github.com/apoorvumang/prompt-lookup-decoding/.

[57] Ye Shang, Quanjun Zhang, Chunrong Fang, Siqi Gu, Jianyi Zhou, and Zhenyu Chen. 2025. A large-scale empirical study on fine-tuning large language models for unit testing. *Proceedings of the ACM on Software Engineering* 2, ISSTA (2025), 1678–1700. doi:10.1145/3728951

[58] MK Siam, Md Tausif-Ul-Islam, Md Reshad Romim Khan, Mohammed Ali Hossain, Mushfiqul Amin, Labib Hasan Khan, Niloy Farhan, and Farig Sadeque. 2026. Exploring the Limits of Pruning: Task-Specific Neurons, Model Collapse, and Recovery in Task-Specific Large Language Models. *arXiv preprint arXiv:2604.27115* (2026).

[59] Jiajun Sun, Fengjie Li, Xinzhu Qi, Hongyu Zhang, and Jiajun Jiang. 2025. Empirical Evaluation of Large Language Models in Automated Program Repair. *arXiv preprint arXiv:2506.13186* (2025).

[60] Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. 2023. Stanford Alpaca: An Instruction-following LLaMA model. https://github.com/tatsu-lab/stanford_alpaca.

[61] Qwen Team. 2025. Qwen3 Technical Report. arXiv:2505.09388 [cs.CL] https://arxiv.org/abs/2505.09388

[62] vLLM Team. 2025. vLLM v0.12.0 Release Notes. https://github.com/vllm-project/vllm/releases/tag/v0.12.0. Accessed: 2026-01-27.

[63] Ruiqi Wang, Zezhou Yang, Cuiyun Gao, Xin Xia, and Qing Liao. 2025. An Empirical Study of Knowledge Distillation for Code Understanding Tasks. *arXiv preprint arXiv:2508.15423* (2025).

[64] Xingyao Wang, Boxuan Li, Yufan Song, Frank F Xu, Xiangru Tang, Mingchen Zhuge, Jiayi Pan, Yueqi Song, Bowen Li, Jaskirat Singh, et al. [n. d.]. OpenHands: An Open Platform for AI Software Developers as Generalist Agents. In *The Thirteenth International Conference on Learning Representations*.

[65] Davis Wertheimer, Joshua Rosenkranz, Thomas Parnell, Sahil Suneja, Pavithra Ranganathan, Raghu Ganti, and Mudhakar Srivatsa. 2024. Accelerating Production LLMs with Combined Token/Embedding Speculators. arXiv:2404.19124 [cs.CL] https://arxiv.org/abs/2404.19124

[66] Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. 2024. Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding. In *ACL (Findings)*. doi:10.18653/v1/2024.findings-acl.456

[67] Junjielong Xu, Ying Fu, Shin Hwei Tan, and Pinjia He. 2024. Aligning the Objective of LLM-based Program Repair. *arXiv preprint arXiv:2404.08877* (2024). doi:10.1109/ICSE55347.2025.00169

[68] Chengran Yang, Ting Zhang, Jinfeng Jiang, Xin Zhou, Haoye Tian, Mingzhe Du, Jieke Shi, Junkai Chen, Yikun Li, Eng Lieh Ouh, et al. 2026. SeCuRepair: Semantics-Aligned, Curriculum-Driven, and Reasoning-Enhanced Vulnerability Repair Framework. In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 32108–32123.

[69] John Yang, Carlos E Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir Press. 2024. Swe-agent: Agent-computer interfaces enable automated software engineering. *Advances in Neural Information Processing Systems* 37 (2024), 50528–50652.

[70] Penghui Yang, Cunxiao Du, Fengzhuo Zhang, Haonan Wang, Tianyu Pang, Chao Du, and Bo An. 2025. LongSpec: Long-Context Lossless Speculative Decoding with Efficient Drafting and Verification. In *ES-FoMo III: 3rd Workshop on Efficient Systems for Foundation Models*. doi:10.18653/v1/2026.acl-long.83

[71] Lefan Zhang, Xiaodan Wang, Yanhua Huang, and Ruiwen Xu. [n. d.]. Learning Harmonized Representations for Speculative Sampling. In *The Thirteenth International Conference on Learning Representations*.

[72] Qianhui Zhao, Li Zhang, Fang Liu, Xiaoli Lian, Qiaoyuanhe Meng, Ziqian Jiao, Zetong Zhou, Jia Li, and Lin Shi. [n. d.]. FASTCODER: Accelerating Repository-level Code Generation via Efficient Retrieval and Verification. ([n. d.]).

[73] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric Xing, et al. 2023. Judging llm-as-a-judge with mt-bench and chatbot arena. *Advances in neural information processing systems* 36 (2023), 46595–46623.

[74] Xin Zhou, Kisub Kim, Bowen Xu, DongGyun Han, and David Lo. 2024. Out of sight, out of mind: Better automatic vulnerability repair by broadening input ranges and sources. In *Proceedings of the IEEE/ACM 46th international conference on software engineering*. 1–13. doi:10.1145/3597503.3639222
