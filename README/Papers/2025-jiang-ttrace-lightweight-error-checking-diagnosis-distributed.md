# TTrace: Lightweight Error Checking and Diagnosis for Distributed Training

> **Paper metadata**
>
> - **Authors:** Haitian Jiang, Shaowei Zhu, Zhen Zhang, Zhenyu Song, Xinwei Fu, Zhen Jia, Yida Wang, Jinyang Li
> - **Published:** 2025-06-10
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2506.09280v2`
> - **Source URL:** https://arxiv.org/abs/2506.09280v2
> - **Edition:** arxiv:2506.09280v2
> - **Ingest source:** `README/Papers/pdfs/2025-jiang-ttrace-lightweight-error-checking-diagnosis-distributed.pdf`
> - **PDF SHA-256:** `71b209682a338c246d28a01ef8650b56f302d13d3f2c91aec4b22048dd485391`
> - **HTML SHA-256:** `62873b722841948748d4327c2df872de5981857f6215a36500494aa97a518d1d`
> - **Evidence Digest:** `aa57df401215dbf21fdc2ef3bd051505cb032eb53274fc0d4f08dd67525749aa`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Distributed training is essential for scaling the training of large neural network models, such as large language models (LLMs), across thousands of GPUs. However, the complexity of distributed training programs makes them particularly prone to silent bugs, which do not produce explicit error signals but lead to incorrect training outcomes. Effectively detecting and localizing such silent bugs in distributed training is challenging. Common debugging practices based on monitoring training loss or gradient norm curves are indirect, inefficient, and provide no way to localize bugs.

To address those challenges, we design and implement TTrace, the first systematic differential testing system for detecting and localizing silent bugs in distributed training. TTrace aligns intermediate tensors from distributed training with those from a trusted reference implementation. To properly compare the floating-point values in the corresponding tensors, we propose a novel mathematical analysis that provides a guideline for setting tolerances, enabling TTrace to distinguish bug-induced errors from numerical errors. Experimental results demonstrate that TTrace effectively detects 11 existing bugs and 3 new bugs in the widely used Megatron-LM framework, while requiring fewer than 10 lines of code changes. TTrace is effective in various training recipes, including low-precision recipes involving BF16 and FP8. Notably, a popular open-source training framework has already adopted the method proposed by TTrace in its development workflow.

## 1 Introduction

The field of machine learning (ML) is increasingly driven by scaling to larger models with billions to trillions of parameters [25, 9], which have demonstrated growing capabilities in multiple fields [62, 58]. This pursuit of scale has transformed modern training pipelines into intricate, resource-intensive systems. Various distributed training techniques have been proposed to accommodate the training workload, such as data parallelism [21], tensor parallelism [47], pipeline parallelism [35], and distributed optimizer [44]. Supporting a customizable combination of all these techniques has led to significant implementation complexity in distributed training systems.

These complex distributed training systems introduce new reliability issues in the form of a growing number of silent bugs [63, 49]. Silent bugs [2, 38, 39, 37] refer to bugs that do not produce crashes, hangs, or other explicit error signals, but lead to an incorrect training outcome that is unexpected by the system developer. Such silent bugs may stem from wrong data [2, 39], or incorrect communication operations for cross-device synchronization [38, 37] in the training framework. These bugs may degrade the quality of the trained model, thereby wasting significant training time and massive GPU resources. Therefore, it is critical to detect and localize silent bugs in distributed training programs before the actual training commences.

Figure 1: The loss and gradient norm curve of a correct and buggy training. The bug can only be observed after 4k iterations from training loss curve.

Given a distributed training program, how do we tell whether it is correct? One attractive approach, which is widely adopted in the industry practice, is to do differential testing by comparing the candidate distributed implementation with a trusted reference implementation. Specifically, developers rely on the alignment of loss and gradient norm curve patterns between the reference and candidate runs on a smaller scale model. However, as illustrated in Figure 1, it can take over 4,000 iterations (more than 6 hours) for two curves to show a 3% discrepancy. Furthermore, when the potential issue is detected in this way, the developer still faces the onerous task of manually locating the whereabouts of the silent bug. Recent concurrent works explore verification-based solutions to check the correctness of distributed training, utilizing SMT solvers or graph rewriting on top of graph-based execution plans [30, 63, 53], but they introduce additional deployment challenges (Section 2.2).

Ideally, we want a systematic differential testing solution that can determine if the distributed implementation matches the reference implementation quickly with much fewer resources, e.g., by running a single iteration of stochastic gradient descent (SGD). Furthermore, the testing should be done in a fine-grained way to compare intermediate tensors during the iteration so that one can pinpoint the whereabouts of potential silent bugs.

Developing such a solution faces two primary challenges. The first challenge is to align the tensors between the candidate and reference implementations. Distributed training employs strategies such as tensor and pipeline parallelism to partition data, models, and intermediate results across devices. These sharded tensors can be reordered and physically fragmented in multiple ways, making it difficult to find the correspondence between the candidate implementation and the reference implementation. Secondly, it is non-trivial to determine whether the candidate implementation matches the reference based on the numerical tensor values. As floating-point arithmetic is non-associate due to numerical round-off errors, mathematically equivalent operations with different computation orders in the candidate implementation can generate different numerical results as the reference. And these numerical errors can further accumulate over multiple operations in the deep neural network (DNN) computation. This issue is exacerbated by modern training recipes that employ low-precision floating-point representations (e.g., BF16, FP8). Therefore, estimating these expected numerical errors and distinguishing them from actual bug-induced errors are critical, as strict bit-wise comparison is impossible and using an ad-hoc threshold is unreliable.

In this work, we propose TTrace, a streamlined and user-friendly differential testing system to detect and localize silent bugs in distributed training. To compare a candidate against a reference implementation, in addition to the common practice of initializing model parameters and input data with the same random values, TTrace also ensures: 1) intermediate tensors are automatically collected and aligned with minimal user annotations, enabling bug detection and localization on the PyTorch module granularity (addressing challenge #1); 2) intermediate tensor values are compared using novel and reliable criteria based on input perturbations to the reference model (addressing challenge #2).

Developers working with the widely adopted distributed training framework Megatron-LM can easily integrate TTrace with the framework, requiring **fewer than 10 lines of Python code**, along with annotations specifying the sharding dimensions of the model and the intended distributed training strategy. In addition to framework users, framework maintainers responsible for testing pipelines can make use of TTrace and its methodology to guard against changes that may affect numerical stability and correctness. Notably, the maintainers of one of the leading open-source frameworks have already adopted this methodology.

In summary, this work makes the following contributions:

- •

We identify the silent bug as a pain point in distributed training by collecting and reproducing a taxonomy of real silent bugs from the widely used Megatron-LM framework.

- •

We implement TTrace, to the best of our knowledge, _the first_ system that enables detection and localization of silent bugs in diverse practical training settings, including the emerging FP8 precision.

- •

We proposed a novel method to systematically estimate the threshold to differentiate the numerical errors from bug-induced errors in distributed training.

- •

We conducted comprehensive evaluations and validated the effectiveness of TTrace by finding 11 existing silent bugs and 3 new silent bugs in Megatron-LM.

## 2 Motivation, Challenges and Our Approach

In this section, we will first discuss the current industry practice to debug distributed training based on ad-hoc differential testing and its limitations. We then examine recent work proposing verification-based methods and explain why they are harder for adoption than differential testing. Next, we explain the challenges of performing systematic differential testing and briefly discuss how we address them.

### 2.1 Industry Practice: Ad-Hoc Debugging

As discussed in Section 1, the predominant industry practice for training bug detection is based on differential testing that compares a distributed implementation’s output to that of a simpler, trusted reference implementation. However, what to compare as well as the criteria for detection is currently done in an ad-hoc manner. Specifically, developers pick a few metrics related to training quality for comparison (e.g., loss rate and gradient norm) and rely on subjective judgment to determine whether there is sufficient deviation to indicate bugs. While intuitive, such ad-hoc debugging is extremely inefficient. It can take many thousands of iterations for training quality of a buggy implementation to noticeably differ from the reference run (Figure 1), leading to tremendous time and compute resource waste.

Furthermore, once a bug is suspected, localizing it requires tedious manual work: extracting intermediate tensor values and comparing them with their counterparts in the reference implementation. Any sufficiently large difference is viewed as a clue to narrow the location of the bug. First, the developer must determine how the distributed implementation corresponds semantically to the reference version to decide _which intermediate tensors to compare_ – a mapping that varies across framework configurations and model architectures. This effort is difficult to reuse or share, since there is no principled way to explicitly record such correspondences. Even after identifying which tensors to compare, extracting their values is nontrivial – printing, setting breakpoints, or implementing custom comparison logic is complicated by the opacity of AutoGrad systems in modern training frameworks.

Second, after tackling the engineering challenge of obtaining intermediate tensor values, developers face another daunting problem: what are the correct criteria for comparing them to identify a meaningful difference? This question has existed since the introduction of floating-point numbers, but has recently become much more challenging due to the adoption of low-precision data types like BF16 [18] and FP8 [33, 25, 40] in large-scale training. These formats inherently introduce larger numerical variation between implementations. Most developers are aware that comparing tensor values requires some combination of absolute and relative tolerance to avoid false alarms or missed bugs. Yet even experienced developers may struggle when actually implementing these criteria.

### 2.2 Challenges in Verification-Based Methods

The difficulty of debugging for distributed training has motivated several recent verification-based solutions [30, 63, 53]. These works, which are concurrent with our own, aim to prove semantic equivalence of the computation graphs generated in the distributed and single-device settings. One major benefit of these works is that they can produce a proof artifact that formally establishes the correctness of the computation graph if verification succeeds. Nevertheless, there are challenges in adopting these methods in production.

TrainVerify [30] symbolizes the graph-based execution plans from the auto-parallel frameworks, then converts them into logical formulas, and verifies their mathematical equivalence using SMT solvers. Their workflow has several limitations, which may make it challenging to deploy in production for any distributed training environment. First, implementation and maintenance cost may be high: users of TrainVerify need to implement and maintain a separate code base from the parallelization framework itself to convert the model and its execution plan into a symbolic data flow graph for verification, along with code that interprets symbolic operators by emitting SMT formulas that accurately describe the operator semantics given all possible combinations of parameters; additionally many distributed frameworks (e.g., Megatron-LM) do not provide out-of-the-box the lineage metadata required by TrainVerify to establish the proof targets. Secondly, the “parallelization equivalence” established by TrainVerify on the computation graphs may not actually guarantee desired behavior in training, since it does not rule out bugs that exist on a lower-level than the computation graphs, such as misuse of custom kernels [39], or issues due to numerical instability of mathematically equivalence expressions since the verification is based on real variables. Finally, localizing issues to specific components may be challenging if the SMT solver based approach fails to prove the equivalence of two expressions.

By contrast, differential testing is intuitive for the developers, and it has several advantages compared to these verification-based solutions. First, under differential testing, the framework code and kernels being executed in the debugging process is usually the same as what will be executed during the actual training process. This can save the developers from efforts in writing and maintaining separate specification required for verification. Additionally, executing the actual code directly can potentially expose GPU kernel-related issues and other low-level problems that are abstracted away in order for verification to be tractable. Second, once a bug is successfully reproduced and fixed by differential testing, the developers can usually transform their debugging code to a test in an automated pipeline to prevent regression.

### 2.3 How TTrace Addresses the Challenges of Ad-Hoc Debugging?

TTrace extends the ad-hoc debugging procedure described in Section 2.1 in a systematic way with its challenges addressed. Here we give an overview for how TTrace addresses the two main challenges: 1) In order to compare intermediate tensors between the two programs, how to map each tensor in the distributed training to its counterpart in the reference implementation? 2) As training involves floating point operations, how to distinguish expected numerical errors from bug-induced errors?

#### 2.3.1 Challenge #1: Mapping of Semantics

To align the distributed candidate with the reference, we need to build up the mapping of neural network layers and the tensor shards in distributed training to their reference counterparts. Building such mapping is challenging for two reasons. On one hand, different layers or data batches in the model can be partitioned across GPUs using techniques like pipeline parallelism (PP) and data parallelism (DP), so we may need to collect and rearrange the tensors to restore the correct ordering of layers and batches in the single-device reference implementation.

On the other hand, tensors can also be partitioned in the distributed implementation under techniques like tensor parallelism [47] (TP), sequence parallelism [20] (SP), and context parallelism [27] (CP). TTrace assembles tensor shards according to the particular parallelization strategies to compare tensors. It achieves this by building a **tensor canonical mapping** system to set up the alignment. The mapping system uses a user-provided, intuitive annotation scheme for developers to specify the semantics of the distributed training framework to construct such tensor canonical mapping, as will later be illustrated in the step-by-step description in Section 3.

#### 2.3.2 Challenge #2: “Expected” Numerical Errors

The second challenge is to _differentiate numerical errors from bug-induced errors_. Existing solutions sidestep this by casting all tensors to higher precisions like FP32 or converting all computations to operate on finite fields [55], thereby reducing numerical errors to make bug-induced errors more apparent. Implementing these methods in training frameworks can be difficult, since widely-used kernels like FlashAttention [6] have hard-coded optimizations that relies on BF16 and FP8 data types.

To address this challenge in a way that is non-intrusive to the framework internals and lower-level implementations, TTrace proposes an empirical numerical error tolerance estimation procedure to distinguish bug-induced errors from numerical errors. The procedure is backed by theoretical derivations on the expected growth of numerical errors as more neural network layers are stacked together, based on the assumptions that these layers are locally smooth. Under this assumption, TTrace uses a **perturbation-based FP error estimation** technique to estimate the “expected” accumulation of numerical errors. Our criteria for comparing tensors uses relative differences of Frobenius norms of tensors [8], i.e., $\text{rel\_err}(A,B)=\|A-B\|/\|A\|$. The norm is used since it can be calculated regardless the tensor dimension and is less sensitive to individual entries. When sampling the perturbation in the error estimation procedure, the notion of machine epsilon ($\varepsilon_{\text{mch}}$) or machine precision is also used: for a datatype, the machine epsilon refers to the relative error of the round-off error (difference between a number and its representation in that floating-point format). Intuitively, to simulate numerical errors for different data types, perturbations with different magnitudes should be used according to the precisions of those data types. We detail the technique in Section 4.5 and Section 5.

## 3 Overview of TTrace Workflow

Figure 2: The system overview of TTrace.

Figure 2 illustrates the system overview of TTrace. In this section, we describe how various components of TTrace work together to detect and localize a silent bug step by step.

Figure 3: Example annotation clips for a GPT model. Module annotations specify which input/output tensors to trace. The numbers specify the tensor dimensions being partitioned by the particular parallelism.

##### Step 1. User annotates the model.

This step identifies which tensors TTrace should trace and how they are partitioned. As shown in Figure 3, _parameter annotations_ (left) describe how weights are partitioned, such as the word embeddings being sharded along the first dimension. Simultaneously, _module annotations_ (right) specify the target input/output activation tensors to trace and their respective parallel dimensions. TTrace uses these specifications to compute a **tensor canonical mapping** (Section 4.1), allowing it to align and compare tensors between the reference and candidate implementations.

Figure 4: The root cause of the bug in the case study.

##### Step 2. TTrace estimates the expected numerical errors in the model.

To distinguish numerical errors from bug-induced errors, TTrace estimates the tolerance of expected numerical errors for the given model using the reference implementation (Section 4.5). The tolerance is later used to compare candidate and reference tensors in the **equivalence checker** (Section 4.4).

##### Step 3. TTrace runs candidate and reference.

TTrace executes the reference and candidate implementations for a single training iteration, repspectively. It employs a **consistent distributed tensor generator** (Section 4.2) to ensure identical inputs and a **trace collector** (Section 4.3) to capture target activations and gradients during the forward and backward propagation.

##### Step 4. TTrace conducts differential testing to detect bugs.

TTrace compares the reference and candidate traces. It generates a report quantifying the discrepancies, and marks values that exceed the error tolerance computed in step 2. This allows the users to pinpoint exactly which tensors in the candidate implementation diverge from the reference.

##### Step 5. TTrace rewrites module inputs to localize bugs.

A bug in an early layer often leads to cascading errors, causing all subsequent tensors to diverge from the reference (Figure 9a). To isolate the root cause, TTrace performs _module-wise testing_ (Section 4.3) by rewriting input tensors. TTrace utilizes the **consistent distributed tensor generator** (Section 4.2) to rewrite inputs for every module during execution, ensuring the reference and candidate to consume identical inputs. This decoupling prevents error from propagating further and eliminates accumulated numerical deviations. For example, Figure 4, the root cause for Figure 9a, is a tensor parallelism bug in the word embedding module. It normally cascades through the model. While with module-wise testing, TTrace curbs the discrepancy to the faulty module, allowing for precise localization.

## 4 System Design

### 4.1 Canonical Mapping

To compare tensors in the candidate and reference implementations, it is essential to establish a rigorous correspondence between the tensors. The notion of a _logical full tensor_ in the candidate (distributed) runs is useful for the discussion. Such a tensor is assembled from multiple physical shards on multiple devices, and is expected to match a physical tensor in the non-sharded reference trace (see Figure 6). We therefore need to solve two problems with the mapping: 1) how to uniquely identify a tensor in the reference trace or a logical full tensor in the candidate trace; and 2) how to map the local tensor shards in the candidate trace to their corresponding logical full tensors.

For the first problem, we introduce a _canonical identifier_ to uniquely identify tensors under non-sharding parallelism strategies, such as DP and PP, distinguishing logical full tensors that are physically separated by data batches or pipeline stages. This identifier is a composite key consisting of the iteration number, micro-batch index, tensor type, and the canonical module name. Each component targets a specific parallel dimension. Specifically, the micro-batch index aligns parallel data batches in the candidate under DP with sequential gradient accumulation steps in the reference. Meanwhile, the canonical module name handles PP by mapping stage-local layer indices (which typically reset to 0) back to global layer indices in the model, as illustrated in Figure 5.

Figure 5: Illustration of the layer index mapping in pipeline parallelism and virtual pipeline parallelism for canonical module name. Each colored box is one layer. The purple example means layer 0 in the 2nd virtual pipeline of the 1st pipeline stage maps to layer 4 in the reference.

Figure 6: Illustration for canonical shard mapping.

For the second problem, we maintain a data structure called _canonical shard mapping_ to handle the parallelism strategies that shard the tensors. It record the mapping from the slices in local shards to those in the corresponding logical full tensor, as shown in Figure 6. A tensor shard on one device can consist of multiple non-contiguous slices in the logical full tensor, e.g., striped attention in context parallelism. In this example, we use the shards from the two ranks to compose the full tensor according to the mapping, and then compare with the physical full tensor from the reference run. When merging the shards into the full tensor, TTrace will check to ensure that there is no overlap or omission.

Unlike auto-parallelization systems including nnScaler [24] where the tensor mapping are generated when making the parallelization plan, common manually parallelized frameworks like Megatron-LM lacks such mapping information. TTrace uses the user-provided tensor annotations to infer the canonical shard mapping. For example, in Figure 3, the annotation for the parameters and the input or output activations contain the dimensions on which particular parallelism strategies split. The mapped slice is inferred from the sharding dimension, parallel rank, and the semantic of the framework.

Developers can extend TTrace with new parallelization strategies by providing a function that maps the parallelization ranks to shard mappings. In practice, this process requires minimal implementation overhead; existing support for parallelism strategies (e.g., PP, TP, SP, CP) typically comprises approximately 30 lines of code each.

For large models where a single-device reference implementation is not available, we run the reference implementation with pipeline parallelism. Similar to the candidate implementation, the canonical mappings can be established for the reference to facilitate precise comparison with the candidate. More details regarding the rationale and scalability of the reference implementation can be found in Section 6.4.

### 4.2 Consistent Tensor Generator

As demonstrated in Section 3, we need to generate the _same_ tensor as input to the candidate and reference modules in order to compare their behavior to identify bugs, as well as when localizing bugs in candidates with the rewriting functionality. These inputs include the model parameters, the input data to the neural networks, and the rewritten intermediate tensors. If we randomly generate a tensor for the reference, we have to ensure that the same logical full tensor is generated for the candidate, with each rank holding its corresponding shard. To achieve this, we use the hash of the tensor’s canonical identifier as the seed for the random number generator. This produces the same tensor for the reference implementation and the corresponding logical full tensor for the candidate. The actual distributed tensors supplied to the candidate are then extracted from the generated logical full tensor as slices or shards, based on the shape and slice information from the canonical mapping in Section 4.1. In addition to generating consistent input tensors to the modules, this mechanism can also be used to generate consistent main gradients to examine the optimizer behavior in the candidate and reference implementations.

### 4.3 Trace Collector and Tensor Rewrites

The trace collector interfaces with the training framework and the underlying deep learning framework to intercept and record tensor values for comparison. We prioritize a non-intrusive design with minimal user code modifications leveraging PyTorch’s native APIs: activations and their gradients are collected through module hooks; parameter gradients are collected through tensor hooks; the main gradients (high-precision accumulator in mixed-precision training) and parameters are collected before and after the optimizer step.

Beyond raw tensor values, canonical identifiers, and shard mappings, we also record auxiliary metadata in the trace, such as the name and class of the module producing the tensor, to facilitate the checking and bug localization process. The traces are stored in the main memory and persisted to disk when the training ends.

As introduced in Step 5 (Section 3), the tensor rewrite functionality extends this infrastructure to enable active bug localization via module-wise testing. It utilizes the same underlying hook-based instrumentation architecture as the trace collector. However, instead of recording tensors, it overwrites the inputs to each module with tensors produced by the consistent distributed tensor generator (Section 4.2), without altering the computation graph. This ensures that corresponding modules in the reference and candidate implementations consume identical inputs. Consequently, this mechanism isolates the computation of each module, preventing the errors from propagating to downstream computations, thereby enabling precise bug localization.

Figure 7: Illustration for trace collector and tensor rewrites in forward and backward propagation

### 4.4 Equivalence Checker

After capturing the traces from both the candidate and reference executions, TTrace uses the equivalence checker to determine whether the two traces are equivalent. The process involves two stages. First, it aggregates the distributed tensor shards to reconstruct the corresponding logical full tensors, enabling direct comparison with the reference tensors. Second, it performs differential testing on the merged tensors and compares the error between the reference and candidate against the dynamic numerical error tolerances obtained in Section 4.5.

##### Tensor merger and consistency check.

The merger utilizes the canonical shard mapping (Section 4.1) stored in the traces to reconstruct the logical full tensors from the distributed tensor shards. Crucially, this process also enforces consistency among the tensor shards and reports potential bugs. For example, tensor shards that are replicated across devices must hold equivalent values, e.g., in standard data parallel, the main gradients from each rank must be same. If the merger detects a discrepancy among replicas, such as divergent gradient caused by a missing `all-reduce`, it immediately flags the specific tensor and reports the bug with its location.

##### Differential testing.

Given the merged traces from the reference and the candidate, the equivalence checker performs differential testing on them. First, it computes the differences between the reference and the candidate. It then compares the differences against the expected numerical error tolerance obtained in step 2 in Section 3. If the difference exceeds the tolerance threshold, the checker identifies the deviation as a bug, and localizes the bug by the location of the particular tensor where the violation occurred.

### 4.5 Perturbation-Based Error Estimation

TTrace proposes a novel method of using perturbation responses of models to estimate expected numerical errors at various program locations. The estimated errors are provided to the equivalence checker (Section 4.4) that compares tensors, in order to reliably distinguish benign numerical deviations from actual implementation bugs, without relying on static tolerances. Let $\hat{F_{L}}(X)$ denote the numerical implementation of a $L$-layer neural network function $F$ with input tensor $X$, and let $\hat{H_{L}}$ represent the distributed candidate implementation under test. During the estimation, we sample a small perturbation $\Delta X$ at random to the input $X$ with $\|\Delta X\|=\mathcal{O}(\varepsilon_{\text{mch}})$. We then measure the induced difference between $\hat{F_{L}}(X+\Delta X)$ and $\hat{F_{L}}(X)$ as $L$ changes to serve as a guideline for what the expected numerical errors look like. For a detailed theoretical justification of why this perturbation-based method effectively estimates numerical errors, please refer to Section 5.2.

During the checking phase, the differential testing calculates the actual difference between $\hat{F_{L}}(X)$ and $\hat{H_{L}}(X)$, and compares this observed difference against the estimation. We conclude that $\hat{H_{L}}$ probably contains bugs if the observed difference between $\hat{H_{L}}(X)$ and $\hat{F_{L}}(X)$ significantly exceeds or deviates in pattern from the perturbation difference between $\hat{F_{L}}(X+\Delta X)$ and $\hat{F_{L}}(X)$ in the reference implementation. An empirical evaluation of this strategy across popular Transformer architectures is detailed in Section 6.

## 5 Error Tolerance Analysis

To effectively detect silent bugs, one must distinguish between _expected tensor differences_ (inherent to FP semantics) from differences caused by logical errors. However, analytically tracking the accumulation of internal round-off errors to compare a distributed implementation against a reference is computationally intractable. It can also be shown that the familiar method of setting through experience absolute/relative tolerances as estimations of the expected errors can be highly inaccurate (Section 6.5). To address this, we introduce a **perturbation-based proxy** to estimate these errors. Our core insight is that a network’s sensitivity to internal round-off errors is structurally equivalent to its sensitivity to input perturbations. Since both error sources propagate through the same computation graph, they are governed by the same layer-wise smoothness conditions.

In this section, we provide the theoretical grounding for this proxy. We first estimate error bounds within the forward and backward propagation (Section 5.1) and prove that Pre-LayerNorm Transformer layers are likely well-conditioned at random initialization. We then justify why the input perturbation based method described in Section 4.5 can serve as a reliable criteria for detecting bugs (Section 5.2).

### 5.1 Analysis of Expected Numerical Errors

For this analysis, we denote the underlying function that a neural network is computing as a function on real-valued tensors $Y=f_{l}(X)$. Let $F_{L}$ denote the composition of $L$ layers: $F_{L}=f_{L}\circ f_{L-1}\circ\dots\circ f_{1}$. We recursively define the intermediate tensors as $Y_{0}=X$, $Y_{l}=f_{l}(X_{l-1})$. Correspondingly, we let $\hat{f_{l}}$ and $\hat{F_{L}}$ denote the FP implementation of $f_{l}$ and $F_{L}$, respectively, with $\hat{Y_{l}}$ representing the FP tensor corresponding to $Y_{l}$.

Our analysis relies on the smoothness properties of the neural network layer functions. We assume each $f_{l}$ is locally Lipschitz continuous upon initialization. For the specific case of Pre-LN Transformers, we derive a bound on the layer-wise Lipschitz constant resulted from random initialization.

###### Theorem 1 (Smoothness of Transformer Layers at Initialization).

_A Pre-LN transformer layer $f\_{l}$ is well-conditioned with high probability under standard initialization: its Lipschitz constant scales as $C\_{l}\approx 1+\mathcal{O}(l^{-\frac{1}{2}})$._

Regarding the FP implementation $\hat{f_{l}}$, we assume that the implementations, whether distributed or not, are stable. Formally, we assume the local relative error is on the order of machine epsilon. Based on the above assumptions regarding smoothness and FP error characteristics, we derive the following bound on the accumulated error of activations:

###### Theorem 2 (Expected Activation Difference Bound).

_Let $F=f\_{L}\circ\dots\circ f\_{1}$ be the actual underlying function the neural network is computing, and $\hat{F}=\hat{f}*{L}\circ\dots\circ\hat{f}*{1}$ be a reasonable FP implementation of $F$, where ${Y}*{l}$ and $\hat{{Y}}*{l}$ are their intermediate activations. A probabilistic bound on the expected relative difference of the difference norm when comparing the final outputs is:_

$$
\mathbb{E}\left[\frac{\left\lVert\hat{{Y}}_{l}-{Y}_{l}\right\rVert}{\left\lVert{Y}_{l}\right\rVert}\right]\lessapprox\mathcal{O}\left(\eta\cdot\sqrt{l}\cdot\varepsilon_{\text{mch}}\right)
$$

_where $\eta$ is a constant related to numerical stability of the FP implementation of each layer $\hat{f\_{l}}$._

We prove another theorem on the expected relative difference of gradient norms in transformers as follows. Future work is needed to generalize this analysis to other neural network architectures.

###### Theorem 3 (Expected Gradient Difference Bound).

_Let $G_{{W}^{l}}$ and $\hat{G}_{{W}^{l}}$ be the ideal and FP gradients for a parameter matrix ${W}^{l}$ in layer $l$ of a transformer with $L$ layers in total. Given the additional assumption that the backward propagation is numerically stable, the expected relative difference norm of the gradient is bounded by_

$$
\mathbb{E}\left[\frac{\|\hat{G}^{{W}^{l}}-G^{{W}^{l}}\|}{\|G^{{W}^{l}}\|}\right]\lessapprox\mathcal{O}\left(\sigma\cdot\sqrt{\frac{L}{l}}\cdot\varepsilon_{\text{mch}}\right)
$$

_where $\sigma$ is a constant related to the numerical stability of the back propagation implementation of each layer._

Table 1: List of silent bugs discovered by TTrace. The first 11 are existing bugs collected from the issue list of Megatron-LM and TransformerEngine. The last 3 are found by TTrace when doing sweep tests for the newest releases of them.

| ID  | New | Type | Description                            | Impact                   | Issue | Fix       |
| --- | --- | ---- | -------------------------------------- | ------------------------ | ----- | --------- |
| 1   | ✗   | WD   | TP: wrong embedding mask               | Wrong forward, gradients | N/A   | pull/80   |
| 2   | ✗   | WD   | AR: wrong input                        | Wrong gradients          | 371   | `fc2c81d` |
| 3   | ✗   | WD   | CP: wrong loss scaling                 | Wrong gradients          | 673   | `0c2cd58` |
| 4   | ✗   | WD   | DP: wrong loss scaling                 | Wrong gradients          | 906   | `3bdcbbb` |
| 5   | ✗   | WC   | ZeRO: embedding and LM-head untied     | Wrong parameter update   | 656   | `db2040f` |
| 6   | ✗   | MC   | SP: router weights not synchronized    | Wrong gradients          | 599   | pull/619  |
| 7   | ✗   | WC   | TP: wrong FP8 communication group      | Wrong forward, gradients | 335   | pull/442  |
| 8   | ✗   | WD   | AR: wrong tensor by FP8 cast           | Wrong loss               | 539   | pull/646  |
| 9   | ✗   | WC   | ZeRO: parameter update failure         | No parameter update      | 663   | `75120db` |
| 10  | ✗   | WD   | PP: wrong stage division               | Wrong model get trained  | 468   | `8e98a72` |
| 11  | ✗   | WC   | TP: wrong gradients with overlap       | Wrong gradients          | 1616  | pull/1554 |
| 12  | ✓   | MC   | SP: layernorm weights not synchronized | Wrong gradients          | 1446  | pull/1528 |
| 13  | ✓   | WD   | CP: wrong attention gradients          | Wrong gradients          | 1557  | pull/1539 |
| 14  | ✓   | WC   | TP+CP: wrong layernorm gradients       | Wrong gradients          | 1677  | N/A       |

**WD: Wrong Data  WC: Wrong Communication  MC: Missing Communication  AR: Activation Recomputation**

**Issue: The numbers are issue IDs for the bugs; N/A means the bug is not reported in an issue.**

**Fix: The hex string means the fixing commit id; the numbers are the fixing pull requests; N/A means the bug has not been fixed yet.**

### 5.2 The Input Perturbation Proxy

Complementing the theoretical bounds derived above, we now justify why the input perturbation method (Section 4.5) effectively distinguishes bugs from numerical errors.

Let $\hat{F}(X)$ be the reference FP implementation and $\hat{H}(X)$ be the distributed candidate implementation. We aim to determine if the observed discrepancy $\|\hat{H}(X)-\hat{F}(X)\|$ is permissible. By the triangle inequality, this discrepancy is bounded by the sum of their individual deviations from the ideal real-valued function $F(X)$:

$$
\|\hat{H}(X)-\hat{F}(X)\|\leq\underbrace{\|\hat{H}(X)-F(X)\|}_{\text{candidate error}}+\underbrace{\|F(X)-\hat{F}(X)\|}_{\text{reference error}}
$$

If the candidate $\hat{H}$ is a correct and numerically stable FP implementation of $F$, its forward error must satisfy the same theoretical bounds as the reference implementation derived in Theorem 2. Consequently, the permissible difference between the two implementations is effectively on the same order as the expected forward error of the neural network.

Calculating the forward errors relative to the real-valued $F$ exactly is impossible for either the reference or candidate. However, based on the smoothness property (Theorem 1), the accumulation of the forward error induced by internal round-off is structurally similar to the error induced by an input perturbation of size $\varepsilon_{\text{mch}}$. Therefore, we use the _perturbation response_ of the reference implementation, $\|\hat{F}(X+\Delta X)-\hat{F}(X)\|$, as an empirical proxy to estimate the magnitude of term $\|F(X)-\hat{F}(X)\|$, which is valid due to the local Lipschitz continuous and numerical stability assumptions. This explains our practical decision rule in Section 4.5: if the observed difference $\|\hat{H}(X)-\hat{F}(X)\|$ exceeds the magnitude of the perturbation response $\|\hat{F}(X+\Delta X)-\hat{F}(X)\|$, there is likely a logical error in the candidate implementation $\hat{H}$.

## 6 Implementation and Evaluation

TTrace is implemented in about 4000 lines of Python code. The differential testing module is written in about 200 lines of C++ code to bypass the Python global interpreter lock and enable parallel execution. The implementation is built atop PyTorch, leveraging its hook mechanism and AutoGrad system. To evaluate the practicality and effectiveness of TTrace, we focus on the following research questions (RQ).

- •

**RQ1**: Can TTrace discover silent bugs, including previously unknown bugs, in distributed training frameworks? (Section 6.2 - Section 6.3)

- •

**RQ2**: How efficient is TTrace compared to current debugging practices discussed in Section 1, and can it scale to large models? (Section 6.4)

- •

**RQ3**: Why is dynamic error tolerance estimation necessary? (Section 6.5)

- •

**RQ4**: How accurate is the error tolerance estimation, and can it distinguish bug-induced errors from numerical errors? (Section 6.6)

### 6.1 Experimental Setup

We evaluate TTrace targeting Megatron-LM and TransformerEngine. The default software versions used in our experiments are: CUDA: 12.4, cuDNN: 9.8.0, PyTorch: 2.4.1, Megatron-LM: 0.11.0, TransformerEngine: 1.13.0. Our default hardware testbed is an Amazon EC2 p5en.48xlarge machine with 8 NVIDIA H200 GPUs. We tested GPT-based language models, including GPT, Llama, and MoE models.

We selected Megatron-LM [36] as our primary target because it is one of the most widely-used production-ready training frameworks. It has been adopted and adapted by major technology companies for large model training, such as NVIDIA [36], Microsoft [34], Amazon [3], ByteDance [17].

### 6.2 Detected Silent Bugs

Table 1 shows the silent bugs that TTrace discovered. We collected the silent bugs from the issue page of Megatron-LM and TransformerEngine. Although most of the silent bugs are typically resolved by engineers during the development stage, we found 11 silent bugs and reproduced them using the corresponding history commits. TTrace was able to discover all of them. The types and impact of these bugs are described in Table 1. These bugs will cause the training to have unintended behaviors and cause consequences like degraded model accuracy.

We also conducted a sweep test on different combinations of 4D parallelism (DP, PP, TP, CP) together with the additional techniques of sequence parallelism and virtual pipeline parallelism on the latest stable releases of Megatron-LM and TransformerEngine. TTrace successfully detected 3 new silent bugs during the test. They have all been confirmed by NVIDIA developers, and 2 of them have already been fixed.

##### False positive and false negative.

In our experiments, TTrace did not raise any false alarms. As theoretically derived in Section 5 and empirically validated in Section 6.5, our method yields accurate estimations of numerical errors under mild assumptions that are realistic in actual model architectures. Therefore, TTrace is unlikely to attribute discrepancies arising from numerical errors to actual bugs, unless the architecture is not locally smooth or the reference implementation itself is not numerically stable, which can also make the actual training challenging even without bugs.

It is theoretically possible for TTrace to miss bugs that cause deviations at the magnitude of numerical errors in each SGD iteration, but the accumulated effect of such deviations may eventually cause training to diverge. TTrace can also miss bugs that cannot be reliably reproduced when running one iteration of training. We have not found reports of these bugs to MegatronLM nor encountered such bugs in our experiments.

##### Categorization of Silent Bugs

We refer to the bugs using the ID listed in Table 1. Bug 1 corresponds to the running example discussed in Section 3. We categorize the detected silent bugs into three types:

- •

**Wrong Data (WD)**: The input tensor for an operation deviates from what is expected. This includes the input being stale (bug 2); incorrectly scaled (bug 3, 4); or in a mismatched layout (bug 13), etc.

- •

**Wrong Communication (WC)**: The order or pattern of the collective communication is incorrect, resulting in an erroneous output tensor. Examples include an incorrect communication order (bug 5), misconfigured communication groups (bug 7), or a wrong communication pattern when computation-communication overlapping is enabled (bug 9), etc.

- •

**Missing Communication (MC):** One or more collective communication operations are omitted, leaving the result tensor in an incorrect state. A representative example is a missing all-reduce, which causes the tensor to remain a partial sum (bug 6, 12).

### 6.3 Case Studies on New Bugs

In this section, we highlight TTrace’s ability to uncover subtle silent bugs in training frameworks (RQ1) through case studies on the new bugs discovered.

Bug 12 results in wrong gradients for normalization layers weights. When sequence parallel (SP) is enabled, the normalization layers must conduct an all-reduce across SP ranks to gather the gradients from different sequence partitions. This reduction should occur explicitly after the forward and backward computations and prior to the weight update. However, due to a flag misconfiguration, this all-reduce operation was skipped, leaving the gradient to be incomplete. This bug is hard to find by other methods because it is a manual step outside of the forward and backward computation graph. TTrace identified it by detecting inconsistencies among ranks when merging the main gradients.

Bug 13 corrupts the gradients of self-attention activations when context parallelism is enabled. In this case, the forward and backward computations of self-attention are performed using customized kernels. The bug arose because the implementation failed to ensure memory contiguity for the input tensor before passing it to the kernel, causing the kernel to operate on an invalid memory layout. This bug is elusive as it does not directly affect the parameter gradients, and it involves calling a custom kernel. TTrace pinpointed the root cause to the backward computation implementation by localizing the error to the outputs of the attention gradient module.

Bug 14 generates erroneous parameter gradients for layer normalization when both tensor parallel (TP) and context parallel (CP) are enabled in FP8 training. The gradients are wrongly scaled by the tensor parallel size due to the use of an improper reduction operator during communication. Note that this bug is discovered during our comprehensive sweep of parallelism configurations, and it is not present when using TP or CP alone, or during BF16 training. This highlights the potential of TTrace to serve as a component in the automated testing pipeline to catch bugs that occur only with specific configurations.

### 6.4 System Efficiency and Scalability

##### Efficiency

To address RQ2, we conducted the time cost comparison experiment for TTrace against the common debugging practice mentioned in Section 1. We will refer to it as _naïve approach_ in the following text. We use bug 1 [2] as an example. The naïve approach requires training both the reference and candidate implementation until the loss values diverge significantly. As shown in Figure 1, it took more than 4000 iterations for the loss curve to exhibit a 3% relative error. However, TTrace only need to run for one single iteration. We measured the time spent on training the reference for the corresponding iterations because it is the bottleneck. It took the naïve approach 6 hours and 40 minutes, while TTrace only needs 54 seconds to identify the bug.

##### Large reference models

If the code path of the candidate implementation is independent of the tensor sizes in the training framework code, correctness of such framework code can be checked with a down-scaled model against a single-device reference implementation. In our evaluation, all bugs we discovered in Table 1 can be reproduced and diagnosed using a down-scaled model whose reference implementation fits on a single device. However, there are cases where the framework code path may vary depending on the model size. TTrace provides a way to run the reference implementation through pipeline parallelism (PP) to support reference models that do not fit in the memory of a single device.

We adopt PP because it is less error-prone and its semantics remain the same as a single-device execution at every pipeline stage. Specifically, our PP implementation employs the pipelining functionality provided natively by PyTorch, without additional system optimizations such as activation checkpointing or computation-communication overlap, thereby minimizing potential sources of implementation bugs. Moreover, the implementation follows the same code path regardless of model size or tensor dimensions, and we validated this PP implementation by cross-checking its outputs with those of a single-device reference on smaller models. A further advantage of PP is that it preserves identical numerical computation to the single-device execution, since each module fits within a single GPU’s memory and no operator partitioning or computation reordering is introduced.

Table 2: The time for TTrace reference execution on models beyond single-device capacity.

| Model class | Llama 3 |     |      | DeepSeek V3 |      |      |
| ----------- | ------- | --- | ---- | ----------- | ---- | ---- |
| Model size  | 8B      | 70B | 405B | 16B         | 236B | 671B |
| Time (mins) | 1.8     | 7.2 | 17.1 | 2.8         | 15.2 | 22.7 |

Table 2 shows the tracing times for the pipelined references of models that do not fit on a single device. The overheads mostly come from the device to host memory movement. Notice that the candidate implementations usually run faster than the reference implementations due to optimizations or more parallelisms enabled. Even for the DeepSeek V3 671B, one of the largest open source language models, the tracing time of TTrace remains reasonable.

Figure 8: The estimated numeric error tolerance estimation curves regarding layers. We restricted our attention to $L\leq 128$ since most popular transformer architectures have less than 128 layers [9, 25], and Transformers can suffer from _rank collapse_ if the number of layers is too large [56]. The y-axis is the relative error normalized by the machine precision of BF16. The line of machine precision of BF16 is plotted to show the order of magnitude. Note that FP8 curves are normalized by the machine precision of BF16 because the mixed-precision recipe stores the tensors in BF16.

Figure 9: Comparison of bug-induced errors, estimated FP round-off errors obtained through input perturbation, and the actual observed FP round-off errors in the distributed candidate run. The y-axis is normalized by the machine epsilon of BF16. In Figure 9a (forward propagation), we reproduce bug 1, which affects the embedding layer. Consequently, the errors are most significant in the first few layers. In Figure 9b and 9c (backward propagation), we reproduce bug 11, which involves incorrect communication. This causes the gradients to be erroneous across every layer. It is clear from this figure that bug-induced errors are usually much larger than the numerical errors, even when there is a large number of layers.

### 6.5 Ablations for Dynamic Error Estimation

In this section, we address RQ3 by demonstrating the necessity of dynamic error tolerance estimation. We first show in Figure 8 that our estimated numerical errors are influenced by multiple aspects, including the number of layers, data type, and model architecture. This offers an intuition that our tolerance estimation procedure offers a more fine-grained criteria than a statically determined error tolerance, which may be inappropriate in comparing the intermediate tensors. These curves also provide an empirical validation for Theorem 1 that the transformer layers are likely locally smooth at initialization, and also the growth of bounds presented in Section 5.

We then show in Table 3 that setting the correct static tolerances when comparing tensor values is indeed challenging, as different choices either introduce false positives, or false negatives, or both when applying these criteria to the traces TTrace collected for the bugs in Table 1. We evaluate various combinations of absolute (`atol`) and relative (`rtol`) tolerances in `torch.allclose`, including the PyTorch defaults and looser values popular in practice. In contrast, no false positive or false negative was observed using the dynamic tolerance estimation from TTrace.

Table 3: Comparison of false positives and false negatives for TTrace’s dynamic error tolerance estimation versus the baseline `torch.allclose` fixed tolerance. The results correspond to the bug set in Table 1, ‘-’ denotes no occurrence among these bugs.

|                             | `atol`    | `rtol`    | False positive | False negative |
| --------------------------- | --------- | --------- | -------------- | -------------- |
| Baseline                    | 0         | $10^{-5}$ | Yes            | -              |
| Baseline                    | $10^{-8}$ | $10^{-5}$ | Yes            | Yes            |
| Baseline                    | $10^{-5}$ | $10^{-2}$ | Yes            | Yes            |
| Baseline                    | $10^{-2}$ | $10^{-1}$ | -              | Yes            |
| TTrace tolerance estimation |           |           | -              | -              |

### 6.6 Efficacy of Numerical Error Estimation

We address RQ4 by demonstrating TTrace’s numerical error tolerance estimation accurately capture the characteristics of the numerical errors in distributed training, and that the numerical errors can indeed be distinguished from actual bugs. In Figure 9, the numerical error (estimation) curves are obtained from the tolerance estimation in Section 4.5. The numerical error (distributed) curves are produced by the difference between the reference and a correctly implemented context parallel candidate. In both BF16 and FP8 scenarios, the proximity between the estimation and the real numerical errors indicates our method can accurately reflect the behaviors of numerical errors. For both data types, the bug-induced errors are approximately two orders of magnitude larger (100$\varepsilon$) than both the estimated and observed numerical ($\approx\varepsilon$). This significant margin demonstrates that TTrace’s dynamic error tolerance can effectively distinguish bug-induced errors from numerical errors.

## 7 Related Work

##### ML system correctness and verification.

Extensive research targets ML system correctness through testing frameworks [59, 16] and compilers [46, 32] using API fuzzing [41, 11, 52, 54, 57, 60, 61] or graph generation [29, 28, 23, 51, 31] with differential testing being a popular building block. Parallel to testing, there is increasing popularity in techniques like verified graph rewrites or compilation [15, 1, 26], and equivalence analysis for computational graphs (e.g., Scalify [63], GraphGuard [53]), which aim to prove semantic consistency in the compilation or parallelization process. However, verification methods struggle to deal with bugs that exist on a lower level than their abstractions and the high maintenance cost of the bridge between implementation and specification. The rewrite-based verification method also needs to handle the cost of adding new rules and making sure the rules are correct. Sharing a similar purpose to our work, TrainCheck[16] synthesizes variants from distributed execution traces and use them to find silent bugs in training. Using a different approach, TTrace relies on a reference implementation to perform fine-grained differential testing on execution traces to find bugs. It is also worth mentioning that Universal Checkpointing (UCP) [22] models distributed semantics for state consolidation rather than debugging, but its spirit is similar to our canonical tensor mapping procedure.

##### FP semantics.

As low-bit FP data types like FP16 becomes more popular, there are emerging works characterizing the numerical effects of FP operations. On the theory side, there are works studying distribution of errors or bounds on the errors induced by FP operations [5, 14, 13] from a probabilistic point of view, often with simplifying assumptions on the actual FP hardware behaviors. More rigorous modeling of the FP semantics [10, 48, 7] is possible yet expensive, making it challenging to scale to practical models. Our work does not directly require precise modeling of FP differences, yet our technique and theoretical derivations assume numerical stability of the single-device and distributed FP implementation of neural network computations.

##### Sensitivity, smoothness, and robustness.

Lipschitz properties characterize how the output of a neural network changes in response to input perturbations [45, 43]. It is a desirable property to ensure training stability [43] and robustness against adversarial attacks [50]. In the context of transformers, it is well-known that the standard dot-product transformer is not Lipschitz continuous [19], yet we can still derive bounds on Lipschitz constants of transformer layers assuming compactly supported input [19, 4] or local smoothness properties [12]. There are also works studying Lipschitz continuous variants of transformers [19, 42, 12]. Our work does not aim to perform a comprehensive study on Lipschitz constants in neural networks, yet we rely on the ideal and FP implementations of neural networks having certain smoothness properties, which makes it possible to distinguish between expected FP differences and incorrect computations.

## 8 Conclusion

We present TTrace, the first system designed to systematically detect and localize silent bugs in diverse practical training settings. TTrace collects intermediate tensors from distributed training in a fine-grained manner and compares them against those from a trusted single-device reference implementation. We conduct a principled study of how to distinguish FP round-off errors from bug-induced errors in distributed training, and propose a novel thresholding method grounded in theoretical analysis. TTrace detected 14 silent bugs, including 3 new ones, in the widely used Megatron-LM framework.

## References

[1] J. Arora, S. Lu, D. Jain, T. Xu, F. Houshmand, P. M. Phothilimthana, M. Lesani, P. Narayanan, K. S. Murthy, R. Bodik, A. Sabne, and C. Mendis (2025) TensorRight: Automated Verification of Tensor Graph Rewrites. Artifact for "TensorRight: Automated Verification of Tensor Graph Rewrites" 9 (POPL), pp. 29:832–29:863. External Links:
[2] AWS (2023) [Bugfix] shard embedding hooks. Note: `https://github.com/awslabs/slapo/pull/80`
[3] AWS (2023) Amazon sagemaker model training. Note: `https://aws.amazon.com/sagemaker-ai/train/`
[4] V. Castin, P. Ablin, and G. Peyré (2024) How Smooth Is Attention?. arXiv. Note: arXiv:2312.14820 [cs] version: 2 External Links:
[5] F. Dahlqvist, R. Salvia, and G. A. Constantinides (2019) A probabilistic approach to floating-point arithmetic. In 2019 53rd Asilomar Conference on Signals, Systems, and Computers, pp. 596–602.
[6] T. Dao, D. Fu, S. Ermon, A. Rudra, and C. Ré (2022) Flashattention: fast and memory-efficient exact attention with io-awareness. Advances in neural information processing systems 35, pp. 16344–16359.
[7] A. Das, I. Briggs, G. Gopalakrishnan, S. Krishnamoorthy, and P. Panchekha (2020) Scalable yet rigorous floating-point error analysis. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis, SC ’20, Atlanta, Georgia, pp. 1–14. External Links:
[8] J. W. Demmel (1997) Applied numerical linear algebra. SIAM.
[9] A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, A. Letman, A. Mathur, A. Schelten, A. Yang, A. Fan, et al. (2024) The llama 3 herd of models. arXiv preprint arXiv:2407.21783.
[10] E. Goubault (2001) Static Analyses of the Precision of Floating-Point Operations. In Static Analysis, P. Cousot (Ed.), Berlin, Heidelberg, pp. 234–259 (en). External Links:
[11] Q. Guo, X. Xie, Y. Li, X. Zhang, Y. Liu, X. Li, and C. Shen (2020) Audee: automated testing for deep learning frameworks. In 2020 35th IEEE/ACM International Conference on Automated Software Engineering (ASE), Vol. , pp. 486–498. External Links:
[12] A. J. Havens, A. Araujo, H. Zhang, and B. Hu (2024) Fine-grained Local Sensitivity Analysis of Standard Dot-Product Self-Attention. (en). External Links:
[13] N. J. Higham and T. Mary (2019) A new approach to probabilistic rounding error analysis. SIAM journal on scientific computing 41 (5), pp. A2815–A2835.
[14] I. C. Ipsen and H. Zhou (2020) Probabilistic error analysis for inner products. SIAM journal on matrix analysis and applications 41 (4), pp. 1726–1741.
[15] Z. Jia, O. Padon, J. Thomas, T. Warszawski, M. Zaharia, and A. Aiken (2019) TASO: optimizing deep learning computation with automatic generation of graph substitutions. In Proceedings of the 27th ACM Symposium on Operating Systems Principles, Huntsville Ontario Canada, pp. 47–62 (en). External Links:
[16] Y. Jiang, Z. Zhou, B. Xu, B. Liu, R. Xu, and P. Huang (2025) Training with confidence: catching silent errors in deep learning training with automated proactive checks. In Proceedings of the 19th USENIX Conference on Operating Systems Design and Implementation, OSDI ’25, USA. External Links:
[17] Z. Jiang, H. Lin, Y. Zhong, Q. Huang, Y. Chen, Z. Zhang, Y. Peng, X. Li, C. Xie, S. Nong, et al. (2024) MegaScale: scaling large language model training to more than 10,000 GPUs. In 21st USENIX Symposium on Networked Systems Design and Implementation (NSDI 24), pp. 745–760.
[18] D. Kalamkar, D. Mudigere, N. Mellempudi, D. Das, K. Banerjee, S. Avancha, D. T. Vooturi, N. Jammalamadaka, J. Huang, H. Yuen, et al. (2019) A study of bfloat16 for deep learning training. arXiv preprint arXiv:1905.12322.
[19] H. Kim, G. Papamakarios, and A. Mnih (2021) The Lipschitz Constant of Self-Attention. arXiv. Note: arXiv:2006.04710 [stat] External Links:
[20] V. A. Korthikanti, J. Casper, S. Lym, L. McAfee, M. Andersch, M. Shoeybi, and B. Catanzaro (2023) Reducing activation recomputation in large transformer models. Proceedings of Machine Learning and Systems 5, pp. 341–353.
[21] S. Li, Y. Zhao, R. Varma, O. Salpekar, P. Noordhuis, T. Li, A. Paszke, J. Smith, B. Vaughan, P. Damania, et al. PyTorch distributed: experiences on accelerating data parallel training. Proceedings of the VLDB Endowment 13 (12).
[22] X. Lian, S. A. Jacobs, L. Kurilenko, M. Tanaka, S. Bekman, O. Ruwase, and M. Zhang (2025) Universal checkpointing: a flexible and efficient distributed checkpointing system for Large-Scale DNN training with reconfigurable parallelism. In 2025 USENIX Annual Technical Conference (USENIX ATC 25), pp. 1519–1534.
[23] K. Lin, X. Song, Y. Zeng, and S. Guo (2023) DeepDiffer: Find Deep Learning Compiler Bugs via Priority-guided Differential Fuzzing. In 2023 IEEE 23rd International Conference on Software Quality, Reliability, and Security (QRS), pp. 616–627. Note: ISSN: 2693-9177 External Links:
[24] Z. Lin, Y. Miao, Q. Zhang, F. Yang, Y. Zhu, C. Li, S. Maleki, X. Cao, N. Shang, Y. Yang, et al. (2024) nnScaler: constraint-guided parallelization plan generation for deep learning training. In 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24), pp. 347–363.
[25] A. Liu, B. Feng, B. Xue, B. Wang, B. Wu, C. Lu, C. Zhao, C. Deng, C. Zhang, C. Ruan, et al. (2024) Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437.
[26] A. Liu, G. Bernstein, A. Chlipala, and J. Ragan-Kelley (2024) A Verified Compiler for a Functional Tensor Language. A Verified Compiler for a Functional Tensor Language 8 (PLDI), pp. 160:320–160:342. External Links:
[27] H. Liu, M. Zaharia, and P. Abbeel (2024) RingAttention with blockwise transformers for near-infinite context. In The Twelfth International Conference on Learning Representations, External Links:
[28] J. Liu, J. Lin, F. Ruffy, C. Tan, J. Li, A. Panda, and L. Zhang (2023) Nnsmith: generating diverse and valid test cases for deep learning compilers. In Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2, pp. 530–543.
[29] J. Liu, Y. Wei, S. Yang, Y. Deng, and L. Zhang (2022) Coverage-guided tensor compiler fuzzing with joint ir-pass mutation. Proc. ACM Program. Lang. 6 (OOPSLA1). External Links:
[30] Y. Lu, Y. Miao, C. Tan, P. Huang, Y. Zhu, X. Zhang, and F. Yang (2025) TrainVerify: equivalence-based verification for distributed llm training. In Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles, pp. 237–253.
[31] H. Ma, Q. Shen, Y. Tian, J. Chen, and S. Cheung (2023) Fuzzing Deep Learning Compilers with HirGen. In Proceedings of the 32nd ACM SIGSOFT International Symposium on Software Testing and Analysis, ISSTA 2023, New York, NY, USA, pp. 248–260. External Links:
[32] H. Ma (2023) A Survey of Modern Compiler Fuzzing. arXiv. Note: arXiv:2306.06884 [cs] External Links:
[33] P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, et al. (2022) Fp8 formats for deep learning. arXiv preprint arXiv:2209.05433.
[34] Microsoft (2023) Megatron deepspeed. Note: `https://github.com/deepspeedai/Megatron-DeepSpeed`
[35] D. Narayanan, A. Harlap, A. Phanishayee, V. Seshadri, N. R. Devanur, G. R. Ganger, P. B. Gibbons, and M. Zaharia (2019) PipeDream: generalized pipeline parallelism for dnn training. In Proceedings of the 27th ACM symposium on operating systems principles, pp. 1–15.
[36] D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley, M. Patwary, V. Korthikanti, D. Vainbrand, P. Kashinkunti, J. Bernauer, B. Catanzaro, et al. (2021) Efficient large-scale language model training on gpu clusters using megatron-lm. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis, pp. 1–15.
[37] NVIDIA (2023) [BUG] switchmlp router weights are not synchronized within the tensor parallelism group. Note: `https://github.com/NVIDIA/Megatron-LM/issues/599`
[38] NVIDIA (2025) [BUG] weight gradients with transformerengine v2.1 don’t match those with transformerengine v1.12. Note: `https://github.com/NVIDIA/TransformerEngine/issues/1616`
[39] NVIDIA (2025) [BUG] wrong attention gradient when context parallelism is on. Note: `https://github.com/NVIDIA/TransformerEngine/issues/1557`
[40] NVIDIA (2025) Transformer engine. Note: `https://github.com/NVIDIA/TransformerEngine`Accessed: 2025-04-01
[41] H. V. Pham, T. Lutellier, W. Qi, and L. Tan (2019) CRADLE: cross-backend validation to detect and localize bugs in deep learning libraries. In 2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE), Vol. , pp. 1027–1038. External Links:
[42] X. Qi, J. Wang, Y. Chen, Y. Shi, and L. Zhang (2023) LipsFormer: Introducing Lipschitz Continuity to Vision Transformers. arXiv. Note: arXiv:2304.09856 [cs] External Links:
[43] X. Qi, J. Wang, and L. Zhang (2023) Understanding Optimization of Deep Learning via Jacobian Matrix and Lipschitz Constant. arXiv. Note: arXiv:2306.09338 [cs] External Links:
[44] S. Rajbhandari, J. Rasley, O. Ruwase, and Y. He (2020) Zero: memory optimizations toward training trillion parameter models. In SC20: International Conference for High Performance Computing, Networking, Storage and Analysis, pp. 1–16.
[45] K. Scaman and A. Virmaux (2019) Lipschitz regularity of deep neural networks: analysis and efficient estimation. arXiv. Note: arXiv:1805.10965 [stat] External Links:
[46] Q. Shen, H. Ma, J. Chen, Y. Tian, S. Cheung, and X. Chen (2021) A comprehensive study of deep learning compiler bugs. In Proceedings of the 29th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering, ESEC/FSE 2021, New York, NY, USA, pp. 968–980. External Links:
[47] M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, and B. Catanzaro (2019) Megatron-lm: training multi-billion parameter language models using model parallelism. arXiv preprint arXiv:1909.08053.
[48] A. Solovyev, M. S. Baranowski, I. Briggs, C. Jacobsen, Z. Rakamarić, and G. Gopalakrishnan (2018) Rigorous Estimation of Floating-Point Round-Off Errors with Symbolic Taylor Expansions. ACM Trans. Program. Lang. Syst. 41 (1), pp. 2:1–2:39. External Links:
[49] F. Tambon, A. Nikanjam, L. An, F. Khomh, and G. Antoniol (2024) Silent bugs in deep learning frameworks: an empirical study of keras and tensorflow. Empirical Software Engineering 29 (1), pp. 10.
[50] Y. Tsuzuku, I. Sato, and M. Sugiyama (2018) Lipschitz-margin training: scalable certification of perturbation invariance for deep neural networks. External Links:
[51] H. Wang, J. Chen, C. Xie, S. Liu, Z. Wang, Q. Shen, and Y. Zhao (2023) MLIRSmith: Random Program Generation for Fuzzing MLIR Compiler Infrastructure. In 2023 38th IEEE/ACM International Conference on Automated Software Engineering (ASE), pp. 1555–1566. Note: ISSN: 2643-1572 External Links:
[52] Z. Wang, M. Yan, J. Chen, S. Liu, and D. Zhang (2020) Deep learning library testing via effective model generation. In Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering, ESEC/FSE 2020, New York, NY, USA, pp. 788–799. External Links:
[53] Z. Wang, D. Ding, H. Zhu, H. Lin, and A. Panda (2025) Verify distributed deep learning model implementation refinement with iterative relation inference. arXiv preprint arXiv:2508.09505.
[54] A. Wei, Y. Deng, C. Yang, and L. Zhang (2022) Free lunch for testing: fuzzing deep-learning libraries from open source. ICSE ’22, New York, NY, USA, pp. 995–1007. External Links:
[55] M. Wu, X. Cheng, S. Liu, C. Shi, J. Ji, M. K. Ao, P. Velliengiri, X. Miao, O. Padon, and Z. Jia (2025) Mirage: a multi-level superoptimizer for tensor programs. In Proceedings of the 19th USENIX Conference on Operating Systems Design and Implementation, OSDI ’25, USA. External Links:
[56] X. Wu, A. Ajorlou, Y. Wang, S. Jegelka, and A. Jadbabaie (2024) On the Role of Attention Masks and LayerNorm in Transformers. arXiv. Note: arXiv:2405.18781 [cs] External Links:
[57] C. Yang, Y. Deng, J. Yao, Y. Tu, H. Li, and L. Zhang (2023) Fuzzing automatic differentiation in deep-learning libraries. In Proceedings of the 45th International Conference on Software Engineering, ICSE ’23, pp. 1174–1186. External Links:
[58] L. Yang, Z. Zhang, Y. Song, S. Hong, R. Xu, Y. Zhao, W. Zhang, B. Cui, and M. Yang (2023) Diffusion models: a comprehensive survey of methods and applications. ACM Computing Surveys 56 (4), pp. 1–39.
[59] X. Zhang, W. Jiang, C. Shen, Q. Li, Q. Wang, C. Lin, and X. Guan (2025) Deep learning library testing: definition, methods and challenges. ACM Comput. Surv. 57 (7). External Links:
[60] X. Zhang, J. Liu, N. Sun, C. Fang, J. Liu, J. Wang, D. Chai, and Z. Chen (2021) Duo: Differential Fuzzing for Deep Learning Operators. IEEE Transactions on Reliability 70 (4), pp. 1671–1685. Note: Conference Name: IEEE Transactions on Reliability External Links:
[61] X. Zhang, N. Sun, C. Fang, J. Liu, J. Liu, D. Chai, J. Wang, and Z. Chen (2021) Predoo: precision testing of deep learning operators. In Proceedings of the 30th ACM SIGSOFT International Symposium on Software Testing and Analysis, Virtual Denmark, pp. 400–412 (en). External Links:
[62] W. X. Zhao, K. Zhou, J. Li, T. Tang, X. Wang, Y. Hou, Y. Min, B. Zhang, J. Zhang, Z. Dong, et al. (2023) A survey of large language models. arXiv preprint arXiv:2303.18223.
[63] K. S. Zulkifli, W. Qian, S. Zhu, Y. Zhou, Z. Zhang, and C. Lou (2025) Verifying semantic equivalence of large models with equality saturation. In Proceedings of the 5th Workshop on Machine Learning and Systems, pp. 82–89.
