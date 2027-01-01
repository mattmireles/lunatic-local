# XAMT: Cross-Framework API Matching for Testing Deep Learning Libraries

> **Paper metadata**
>
> - **Authors:** Bin Duan, Ruican Dong, Naipeng Dong, Dan Dongseong Kim, Guowei Yang
> - **Published:** 2025-10-21; first posted to arXiv 2025-08-18
> - **Venue:** 2025 IEEE 36th International Symposium on Software Reliability Engineering (ISSRE)
> - **Identifier:** `DOI 10.1109/issre66568.2025.00030; arXiv:2508.12546v1`
> - **Source URL:** https://doi.org/10.1109/issre66568.2025.00030
> - **Edition:** doi:10.1109/issre66568.2025.00030+arxiv:2508.12546v1
> - **Ingest source:** `README/Papers/pdfs/2025-duan-xamt-cross-framework-api-matching-testing.pdf`
> - **PDF SHA-256:** `cd30515862aa8d15dacab8ac42ebaa778b822ddb3d0594d093acdbbc22fa4853`
> - **HTML SHA-256:** `ea445e56a2f5bc7e4de3d4dbef80b7da17a35093c83f5585866594a21fe09cb1`
> - **Evidence Digest:** `a76800e30751a39b908bcc504282a3a13d91245ec5e6cc099169f25f6761126c`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Deep learning powers critical applications such as autonomous driving, healthcare, and finance, where the correctness of underlying libraries is essential. Bugs in widely used deep learning APIs can propagate to downstream systems, causing serious consequences. While existing fuzzing techniques detect bugs through intra-framework testing across hardware backends (CPU vs. GPU), they may miss bugs that manifest identically across backends and thus escape detection under these strategies. To address this problem, we propose Xamt, a cross-framework fuzzing method that tests deep learning libraries by matching and comparing functionally equivalent APIs across different frameworks. Xamt matches APIs using similarity-based rules based on names, descriptions, and parameter structures. It then aligns inputs and applies variance-guided differential testing to detect bugs. We evaluated Xamt on five popular frameworks, including PyTorch, TensorFlow, Keras, Chainer, and JAX. Xamt matched 839 APIs and identified 238 matched API groups, and detected 17 bugs, 12 of which have been confirmed. Our results show that Xamt uncovers bugs undetectable by intra-framework testing, especially those that manifest consistently across backends. Xamt offers a complementary approach to existing methods and offers a new perspective on the testing of deep learning libraries.

###### Index Terms:

Fuzzing, Deep Learning Libraries

(Footnote *: footnotetext: Corresponding author.)

## I Introduction

Deep learning has become integral to real-world systems in domains such as autonomous driving [28, 4], healthcare [24, 3], and finance [18, 32]. These applications depend heavily on the correctness of deep learning libraries, whose APIs are widely used for model construction, training, and inference [30]. Considering their widespread use and impact on downstream applications, implementation bugs in deep learning library APIs, such as incorrect outputs, unstable gradients, or silent logic flaws, can propagate into model behavior and lead to significant errors in real-world systems.

To detect such bugs, recent efforts apply fuzzing techniques [21, 38], which aim to uncover edge-case errors by generating diverse and often unexpected inputs, and applying oracle-based reasoning to detect anomalies. For deep learning libraries, fuzzing techniques are typically divided into model-level fuzzing and API-level fuzzing. Model-level fuzzing [17, 16, 34] focuses on generating or mutating entire DNN models and observing their behavior under various inputs. In contrast, API-level fuzzing [35, 10] directly targets individual APIs within deep learning libraries, systematically exploring their parameter space to reveal abnormal behaviors. These approaches have proven effective in exposing a variety of bugs.

However, despite their successes, most existing approaches share a fundamental limitation: their oracles mainly rely on intra-framework differential testing across backends (CPU vs. GPU). The key insight of these strategies lies that discrepancies between different backend outputs indicate potential bugs of the tested APIs. However, not all bugs manifest as output differences across different backends. To detect bugs that persist even when CPU and GPU outputs appear identical, relying solely on backend comparisons is insufficient.

To address this problem, this paper proposes Xamt, a cross-framework fuzzing method that matches functionally equivalent APIs from different deep learning libraries and compares their behavior to detect bugs. Xamt begins by matching API groups using similarity-based matching rules derived from official documentation, considering API names, natural language descriptions, and parameter structures. Once matched, it aligns the parameter interfaces of each group and generates valid test inputs that respect the expected types and shapes. Then, a variance-guided differential fuzzing strategy is applied, which iteratively mutates these inputs to explore and amplify the output divergence. Discrepancies are detected using three oracles: crash, NaN, and output inconsistency across frameworks. Compared to existing intra-framework methods, Xamt can detect bugs that manifest identically on CPU vs GPU.

Fig. 1: Overview of Xamt.

We evaluated Xamt on five widely used deep learning frameworks: PyTorch [25], TensorFlow [2], Keras [7], Chainer [31], and JAX [5]. In total, Xamt matched 839 APIs, resulting in 238 matched API groups. Xamt achieved good cross-framework compatibility, and detected 17 bugs from five frameworks, of which 12 have been confirmed. These bugs exhibit consistent behaviors between CPU and GPU, making them undetectable by existing intra-framework testing methods.

In summary, this paper makes the following contributions:

- •

**Idea**. We introduce Xamt, a cross-framework fuzzing approach that matches and compares the behavior of functionally equivalent APIs. Xamt identifies functionally equivalent APIs from official documentation and applies variance-guided differential testing to detect potential bugs.

- •

**Tool**. We implement Xamt as a modular testing framework that includes API matching, parameter alignment, input generation, and differential fuzzing. Xamt extracts API names, descriptions, and signatures from official documentation to form equivalence groups, generates valid inputs, and applies variance-guided mutation with crash, NaN, and inconsistency oracles. All code is publicly available.

- •

**Evaluation**. We evaluate Xamt on five popular deep learning frameworks. Xamt matched 839 APIs and identified 238 functionally equivalent API groups, and detected 17 bugs, 12 of which have been confirmed.

## II Approach

Fig. 1 shows an overview of Xamt. We begin by collecting official API documentation from five mainstream deep learning frameworks and extracting structured API information, including API names, descriptions, and parameters. Based on this, in Section II-A, we propose three similarity-based matching rules: API name, description, and parameter similarity. In Section II-B, based on the three rules defined in the previous section, we match functionally equivalent APIs across different frameworks and group these equivalent APIs together. Subsequently, we align the input parameters for each API group to ensure that all frameworks receive consistent and valid inputs. Next, in Section II-C, Xamt generates consistent input seeds and invokes all matched APIs. To uncover behavioral inconsistencies, Xamt applies variance-guided differential testing, which iteratively mutates valid inputs to maximize output divergence across frameworks. Outputs are evaluated using three oracles, crash, NaN, and inconsistency, to detect abnormal behaviors in Section II-D.

### II-A _Defining Similarity-Based Matching Rules_

Fig. 2: Matching Rules.

To improve the reliability of API matching for functionally equivalent APIs across frameworks, we define three similarity-based matching rules to quantify the degree of correspondence between APIs: _API Name Similarity_, _Description Similarity_, and _Parameter Similarity_, as shown in Fig 2. Each of these metrics captures a different aspect of the API. API names provide intuitive initial matching clues due to standard naming conventions in frameworks; descriptions capture functional semantics that might not be reflected directly by names; and parameter structures ensure precise structural alignment at the implementation level. By measuring API similarity from these three perspectives, we aim to accurately match functionally equivalent APIs across different frameworks.

#### II-A1 API Name Similarity

This similarity measures the lexical similarity between API names in frameworks. API names often reflect their core functionality, but naming conventions can differ significantly across libraries. Therefore, we normalize API names by converting them to lowercase and removing framework-specific namespace prefixes. We then compute their normalized edit distance to define the similarity score:

$$
{SIM_{APIName}}=1-\frac{d(a,b)}{\max({len}(a),{len}(b))} \tag{1}
$$

where $a$ and $b$ are the normalized API names, and $d(a,b)$ is the Levenshtein distance [20], defined as the minimum number of single-character edits (insertions, deletions, or substitutions) required to transform $a$ into $b$. A score closer to 1 indicates higher lexical similarity, which often correlates with conceptual consistency across frameworks.

As shown in the Figure 2, all five frameworks use the identical function name `argsort`. Accordingly, the similarity score between every pair is 1. This case demonstrates that even across diverse libraries, consistent naming can offer a reliable cue for functional equivalence.

#### II-A2 Description Similarity

This similarity estimates the semantic equivalence of APIs by comparing their descriptions in natural language, which are typically extracted from official documentation and reflect the intended behavior of each API. To assess the semantic similarity of API descriptions, we adopt Sentence-BERT [29], a Transformer-based model that encodes sentences into dense embeddings while preserving contextual semantics. Each API description is converted into a high-dimensional vector:

$$
{Vector}_{x}=\text{Sentence-BERT}({Description}_{x}) \tag{2}
$$

Semantically similar sentences produce embeddings that are closely positioned in the vector space. Therefore, the cosine similarity between these vectors provides an effective measure of semantic equivalence between API descriptions:

$$
SIM_{Des}=\frac{{Vector}_{a}\cdot{Vector}_{b}}{\|{Vector}_{a}\|\,\|{Vector}_{b}\|} \tag{3}
$$

where ${Vector_{a}}$ and ${Vector_{b}}$ are the vector representations of the API descriptions from different frameworks. A higher similarity score implies a closer semantic relationship, suggesting that the APIs may provide similar or related functionalities. As illustrated in Figure 2, the `argsort` API has functionally consistent descriptions across frameworks. Although phrasing differs, all descriptions express the same core functionality, returning the indices that would sort the input tensor along a specified axis. Sentence-BERT embeddings yield high cosine similarity scores (ranging from 0.908 to 0.949), confirming strong semantic alignment across implementations.

#### II-A3 Parameter Similarity

This similarity quantifies the structural alignment between APIs by comparing their functional input parameters. Functionally equivalent APIs typically share similar parameter interfaces. However, practical implementations frequently differ due to variations in design choices and auxiliary configuration parameters. For example, as illustrated in Figure 2, the `argsort` function in PyTorch and TensorFlow includes multiple control-related parameters such as `descending`, `stable`, and `direction`, whereas the same API in Keras, Chainer, and JAX accepts only two input functional parameters. Despite this discrepancy, the core computational logic of the function, sorting tensor elements along a given axis, remains the same. To enable meaningful comparison of core functionality, it is therefore necessary to filter out such auxiliary parameters, which we refer to as control-related parameters. These auxiliary parameters generally do not affect the core computational semantics of the API. Instead, they control secondary aspects such as naming conventions, device placement, data types, reproducibility, logging, or training behaviors. Since these parameters typically have default initial values, we filter them out to focus exclusively on functional equivalence. We construct a control parameter filter list based on a comparative review of official documentation in all five frameworks. Table I summarizes the representative categories and keywords used for filtering.

TABLE I: Common Categories and Examples of Control-Related API Parameters.

| **Category**                          | Example Keywords                                                         |
| ------------------------------------- | ------------------------------------------------------------------------ |
| **Naming**                            | `name`, `layer_name`, `op_name`                                          |
| **Device and Execution Control**      | `device`, `jit`, `compile`, `layout`, `autocast`                         |
| **Data Type and Shape Configuration** | `dtype`, `output_dtype`, `input_shape`, `output_shape`, `validate_shape` |
| **Stability and Reproducibility**     | `seed`, `stable`, `deterministic`                                        |
| **Logging and Debugging**             | `verbose`, `debug`, `log_level`                                          |
| **Sorting and Direction Control**     | `direction`, `ascending`, `descending`                                   |

After filtering out control-related parameters, we compare the functional signatures of each API pair by analyzing the number of remaining functional parameters and their corresponding types. We compute parameter similarity based on two dimensions: _Count Similarity_ and _Type Similarity_.

_Count Similarity_ measures the degree to which the two APIs define a comparable number of functional parameters. Let $n_{1}$ and $n_{2}$ denote the number of functional parameters in API A and API B, respectively. The count similarity is defined as:

$$
{SIM_{Count}}=1-\frac{|n_{1}-n_{2}|}{\max(n_{1},n_{2})} \tag{4}
$$

_Type Similarity_ is assessed by defining a unified abstract type space (e.g., `Tensor`, `int`, `bool`) that enables type-level comparison across frameworks. To facilitate cross-framework comparisons, we map framework-specific parameter types to a unified abstract type space, as shown in Table II. For instance, PyTorch’s `Tensor`, TensorFlow’s `Tensor`, and JAX’s `Array` are all abstracted as `Tensor`. For each matched parameter pair, we assign a type compatibility score $S_{i}$, where $S_{i}=1$ if the types are identical or deemed compatible, and $S_{i}=0$ if no valid match is found. The overall type similarity is the normalized average of matched scores:

TABLE II: Example of Equivalent Parameter Types Mapping.

| **Type**   | PyTorch  | TensorFlow | Keras    | Chainer    | JAX     |
| ---------- | -------- | ---------- | -------- | ---------- | ------- |
| **Tensor** | `Tensor` | `Tensor`   | `Tensor` | `Variable` | `Array` |
| **Shape**  | `List`   | `Tuple`    | `Tuple`  | `Sequence` | `List`  |

$$
{SIM_{Type}}=\frac{\sum_{i=1}^{k}S_{i}}{\max(n_{1},n_{2})} \tag{5}
$$

We compute the final similarity score as a weighted combination of count and type similarities:

$$
SIM_{Param}={SIM_{Count}}+{SIM_{Type}} \tag{6}
$$

As shown in Figure 2, `argsort` across all five frameworks are aligned to a normalized signature `(Tensor, int) $\rightarrow$ Tensor`, yielding both count and type similarity scores of 1. Differences in auxiliary parameters, e.g., `descending`, `stable`, are excluded during preprocessing. This example demonstrates that filtering control-related parameters and applying equivalent parameter type mappings can effectively unify structurally different yet functionally equivalent APIs.

These matching rules collectively form a unified basis for evaluating API equivalence. Each rule captures a complementary aspect, ranging from naming consistency and semantic alignment to structural compatibility. In the following section, we leverage these matching rules to systematically identify and select the best-matched API candidates.

### II-B _Matching APIs_

#### II-B1 Matching Functionally Equivalent APIs

To match functionally equivalent APIs, we adopt a multi-stage strategy that sequentially applies API name, description, and parameter similarity. APIs passing all stages are grouped into functionally equivalent API groups, which form the basis for input generation and differential testing.

_Stage 1: Candidate Retrieval via API Name Similarity._ We compute the normalized Levenshtein distance-based name similarity $SIM_{APIName}$ (Eq. 1) between the reference API and all candidates in the target framework. Candidates with $SIM_{APIName}\geq 0.5$ are retained for further evaluation, while those below this threshold are discarded. The 0.5 cutoff is widely used in approximate string matching [9, 15], effectively filtering out unrelated APIs. Besides candidates with identical or near-identical names, we retain those with partial lexical overlap (e.g., `softmax_cross_entropy` vs. `crossentropy_loss`) to avoid excluding functionally similar APIs due to naming differences. All remaining candidates proceed to semantic evaluation via description similarity.

_Stage 2: Semantic Filtering via Description Similarity._ For each candidate retrieved in Stage 1, we compute its description similarity $SIM_{Des}$ (Eq. 3) with the reference API using Sentence-BERT embeddings and cosine similarity. We then rank all candidates based on their similarity scores. To identify strong semantic matches, we retain the top-ranked candidates that show a clear similarity advantage over others in the list. Specifically, if the top candidate exhibits a large relative margin compared to the following one, it is treated as the best match. Otherwise, the top-3 candidates are preserved for structural verification. This ranking-based strategy avoids reliance on fixed thresholds and naturally adapts to the semantic closeness observed in the candidate pool.

_Stage 3: Structural Verification via Parameter Similarity._ For each remaining candidate, we apply our parameter-based structural verification. Control-related parameters are removed based on a predefined list summarized in Table I. We then compute parameter similarity $SIM_{Param}$ (Eq. 6), which captures both the number and type compatibility of functional parameters. A match is confirmed if $SIM_{Param}=2$, indicating exact structural equivalence. If $SIM_{Param}<2$, it suggests a mismatch in the functional input parameters, which may result in divergent behavior or altered semantics. We discard these candidates to ensure strict functional equivalence, maintain input consistency, and avoid potential false positives in subsequent fuzz testing.

This pipeline preserves the explainability and extensibility of rule-based approaches while leveraging semantic embedding and structural alignment to enhance reliability.

#### II-B2 Aligning Input Parameters

Once functionally equivalent APIs are matched across frameworks, it is critical to align their input parameters to ensure consistency. Differences in parameter names, ordering, and type annotations, even for logically identical APIs, can lead to mismatched inputs or unintended behavior. We adopt an alignment strategy:

_Type Filtering._ We first eliminate control-related parameters by referencing the predefined control-parameter list presented in Table I. This filtering process is automated by scanning parameter names against predefined keywords, ensuring only parameters influencing core computational functionality remain. Retained parameters are subsequently mapped to a unified type space (see Table II), enabling precise cross-framework comparisons.

_Name Normalization and Positional Alignment._ To address inconsistencies in naming conventions, parameter names are first normalized to a canonical form using a manually curated alias mapping. Examples of common normalizations include:

- •

`dim`, `axis`, `axes` $\rightarrow$ `axis`

- •

`x`, `values`, `input` $\rightarrow$ `input`

Indexed parameters such as `tensor1`, `tensor2` are consolidated under a unified naming scheme.

We designate the parameter ordering of PyTorch APIs as the canonical signature. After name normalization, candidate API parameters from other frameworks are aligned to this canonical order by matching normalized parameter names, ensuring compatibility in parameter types, and resolving ambiguity by prioritizing exact name correspondence. If ambiguity persists, such as when multiple parameters share the same abstract type, positional proximity in the original signature is used as a secondary matching criterion. For instance, `torch.matmul(input, other)` aligns with `jax.numpy.matmul(a, b)` by matching `input` to `a` and `other` to `b`, reflecting both semantic intent and positional correspondence.

Through these steps, this strategy helps to match APIs from different frameworks to receive consistent input.

### II-C _Fuzzing_

#### II-C1 Input Seed Generation

Xamt generates input seeds for each matched API group using a unified parameter format:

- •

_Tensor_: Synthetic tensors are generated as multi-dimensional arrays using normal distributions. The shapes are randomly sampled from valid dimensions (e.g., 1D to 4D) to simulate realistic input scenarios, and tensors are cast into framework-native types (e.g., `torch.Tensor`, `tf.Tensor`, `jax.Array`) with numerical precision float32 or float64. To assess numerical robustness, edge-case values (`NaN`, `Inf`, extremely small or large floats) are also injected.

- •

_Value Scalar_: Scalar parameters representing tunable hyperparameters are generated as floating-point numbers uniformly sampled within a bounded range from $[0.0,1.0]$, to prevent instability due to overflow or underflow.

- •

_Index Scalar_: Parameters that serve as dimension indices are selected based on the rank of the associated tensor, ensuring valid and meaningful indexing across frameworks.

- •

_Shape_: Shape-related parameters are generated as integer lists or tuples that align with the dimensionality of the associated tensors, ensuring validity and compatibility across frameworks.

- •

_Boolean Flag_: Boolean inputs are evaluated with both `True` and `False` to observe behavioral differences.

To enrich the diversity of generated inputs, we apply combinatorial testing principles by systematically varying parameter combinations, particularly for APIs with multiple arguments. For example, for the `argsort` API, we test both stable and unstable sorting modes with different axis values, and include edge cases such as empty tensors and tensors with repeated elements. All inputs are first converted into a unified intermediate representation (e.g., NumPy arrays and Python native types) and then translated into each framework’s format. This representation helps mitigate inconsistencies introduced by framework-specific tensor initialization mechanisms, promoting comparable test conditions across APIs.

#### II-C2 Variance-Guided Differential Fuzzing

After aligning matched APIs and generating consistent input seeds, we apply variance-guided differential testing to uncover behavioral inconsistencies. The core idea is to iteratively mutate inputs in a way that increases output divergence among functionally equivalent APIs. Given a matched group of APIs $\{A_{1},A_{2},\dots,A_{n}\}$, each API is treated as a black-box function with $m$ input arguments. Let $\mathbf{x}=(x^{(1)},x^{(2)},\dots,x^{(m)})$ denote a complete input tuple, where each $x^{(j)}$ satisfies the type, shape, and semantic constraints of the corresponding parameter. These constraints are derived from API signatures and normalized during the alignment phase.

Our goal is to identify valid inputs $\mathbf{x}$ that trigger maximal behavioral divergence across the APIs. For each such input, we execute all APIs and observe their outputs.

To compute output variance $\sigma^{2}(\mathbf{x})$, we first standardize each API’s output by flattening multi-dimensional tensors into vectors and then compute element-wise variance. Specifically, we calculate the mean across APIs and the variance as:

$$
\mu(\mathbf{x})=\frac{1}{n}\sum_{i=1}^{n}A_{i}(\mathbf{x}),\quad\sigma^{2}(\mathbf{x})=\frac{1}{n}\sum_{i=1}^{n}\left(A_{i}(\mathbf{x})-\mu(\mathbf{x})\right)^{2} \tag{7}
$$

where $A_{i}(\mathbf{x})\text{ is output of API }A_{i}\text{ on input }\mathbf{x}$, $\sigma^{2}(\mathbf{x})$ serves as a quantitative proxy for behavioral inconsistency. A higher variance indicates greater divergence among the outputs of semantically equivalent APIs.

To guide input mutation, we construct a deviation vector:

$$
\mathbf{d}(\mathbf{x})=\left[A_{1}(\mathbf{x})-\mu(\mathbf{x}),\dots,A_{n}(\mathbf{x})-\mu(\mathbf{x})\right], \tag{8}
$$

which indicates the direction in output space where APIs differ most significantly. We employ gradient-free perturbation strategies by adding scaled random noise aligned with $\mathbf{d}(\mathbf{x})$, systematically toggling boolean flags, and adjusting scalar inputs, to generate a mutated input $\mathbf{x}^{\prime}$. Each perturbation maintains the shape, type, and semantic validity of the input parameters. Our goal is to generate a mutated input $\mathbf{x}^{\prime}$ that increases the output variance. If the new input increases variance, it is accepted; otherwise, it is accepted with a small probability (simulated annealing) to escape local optima. If no improvement is observed after a predefined number of iterations, we reinitialize the input seed to escape stagnant regions of the input space and resume exploration. This feedback-driven mutation process iteratively explores high-divergence regions of the input space, allowing for the discovery of discrepancies under black-box assumptions.

### II-D _Oracles_

In this section, we define the oracles to detect abnormal behaviors and inconsistencies during the execution of functionally equivalent deep learning APIs across frameworks.

#### II-D1 Crash

This oracle detects unexpected crashes during API execution. These include aborts, segmentation faults, assertion failures, and memory violations. Crashes typically indicate low-level bugs or implementation defects. If an API from one framework crashes while others execute successfully under the same input, the test case is marked as exposing a framework-specific vulnerability.

#### II-D2 NaN

This oracle checks whether any API returns a `NaN` (Not-a-Number) value during computation. `NaN` values usually arise from invalid mathematical operations (e.g., division by zero, numerical overflows). An input is flagged if only a subset of the APIs return `NaN`, indicating inconsistent numerical reliability across frameworks. Such discrepancies may silently compromise model correctness or downstream behavior.

#### II-D3 Inconsistency

This oracle detects behavioral inconsistencies among APIs that are expected to be functionally equivalent. For a given input, we collect the outputs from all matched APIs and compute their variance using the metric $\sigma^{2}(x)$ in Section II-C2. A high variance implies that the APIs produce noticeably different results under the same input.

These three oracles allow Xamt to comprehensively test for crashes, numerical instability, and inconsistency, enabling deeper insight into the reliability of deep learning APIs.

## III Evaluation

### III-A _Research Questions_

We aim to investigate the following research questions:

- **RQ1:**

What is the effectiveness of cross-framework matching for functionally equivalent APIs?

- **RQ2:**

How do the fuzzing configurations Xamt affect its effectiveness?

- **RQ3:**

How does Xamt compare with existing methods?

- **RQ4:**

How effective is Xamt in detecting bugs?

For RQ1, we evaluate the effectiveness of our similarity-based matching rules in identifying functionally equivalent APIs across deep learning frameworks. We analyze the number and distribution of matched API groups. To evaluate accuracy, we test all matched API groups by executing them with aligned inputs and ensuring they produce consistent outputs across frameworks. For RQ2, we evaluate how Xamt’s configuration influences its testing effectiveness. We examine two factors: (1) the number of input generation iterations and its effect on line-level code coverage, and (2) the fuzzing strategy by comparing our variance-guided approach with a random input baseline under the same number of iterations. For RQ3, we evaluate how Xamt compares with existing testing approaches for deep learning libraries in terms of code coverage and bug detection. For RQ4, we investigate the effectiveness of Xamt in detecting inconsistencies across frameworks through differential testing. We report the number and types of identified inconsistencies, including crashes, `NaN` values, and high output differences. We also present case studies of real bugs discovered in popular frameworks to demonstrate the practical impact of Xamt.

### III-B _Experimental Setup_

**Targeted Deep learning libraries.** This study evaluates five widely used deep learning frameworks, PyTorch, TensorFlow, Keras, Chainer, and JAX, covering diverse computational paradigms: static (TensorFlow), dynamic (PyTorch, Chainer), functional (JAX), and declarative high-level (Keras). These frameworks are widely adopted in academic and industrial settings, making them ideal for assessing the reliability and consistency of deep learning infrastructure. We designate PyTorch as the reference baseline due to its mature ecosystem and comprehensive documentation, comparing the behavior of functionally equivalent APIs in other frameworks against it under unified input conditions.

All frameworks are installed within a shared Python environment (Python 3.9.20) with consistent dependencies, including NumPy (1.26.4) and SciPy (1.13.1). The framework versions evaluated are: PyTorch 2.2.1, TensorFlow 2.16.1, Keras 3.6.0, Chainer 7.8.1, and JAX 0.4.26. We selected these versions because they can be installed together in a single environment without causing configuration conflicts. All APIs are invoked with logically equivalent inputs, first serialized into a unified intermediate form and then converted to framework-specific tensor types. Although our methodology is framework-agnostic and extendable to libraries like PaddlePaddle and MXNet, we restrict our evaluation to the five frameworks above. Preliminary tests showed that PaddlePaddle and MXNet introduced severe dependency conflicts (e.g., with protobuf, jaxlib, TensorFlow 2.x), making them infeasible for co-installation. Focusing on interoperable frameworks ensures reproducibility without relying on containerized environments.

**Targeted APIs.** We focus on 554 APIs defined under the torch and torch.nn namespaces, covering commonly used tensor creation, neural network construction, mathematical operations, reductions, and activation functions. These APIs serve as a practical baseline for cross-framework matching for two reasons: they capture core deep learning functionalities that are commonly used in libraries, and foundational operations like these are more likely to have counterparts in other frameworks, enhancing broader compatibility.

**Baselines.** We considered several recent approaches but excluded them due to technical limitations. TitanFuzz [10] could not be included because its large language model(LLM) backend is inaccessible, making it impossible to run on compatible framework versions. FuzzGPT [11] is not available. TensorScope [13] depends on translation-based testing, but its released code is incomplete as it is not runnable. As a result, we selected FreeFuzz [35] and DeepREL [12] as baselines, both of which offer open-source implementations and support API-level fuzzing for PyTorch and TensorFlow. Since these tools only support these two frameworks, our comparison is limited to PyTorch and TensorFlow for fairness.

**Testing budget.** For the experiment, we use Xamtto generate 500 test cases per API, and evaluate the efficacy of the test of Xamt.

**Hyperparameter.** During the matching stage, we set the relative margin threshold in _Stage 2_ to 0.3 and keep all the top-3 candidates whenever the margin falls below this threshold. During variance-guided differential fuzzing, input mutations without improvement are limited to 20 consecutive trials before reinitialization occurs. We empirically determine an acceptance threshold: a new input is considered improved only if it increases output variance $\sigma^{2}(x)$ by at least 0.001, balancing exploration and computational efficiency. An output variance threshold of $\sigma^{2}(x)\geq 0.1$ is selected based on preliminary empirical analyses, effectively distinguishing genuine behavioral inconsistencies while avoiding excessive false positives.

**Environment.** We use a 64-core PC with 96GB RAM and run on an NVIDIA RTX 6000ADA GPU.

### III-C _Metrics_

**Matched APIs.** We provide statistics on the number of matched API groups and the total number of APIs involved, demonstrating the effectiveness of our similarity-based matching rules.

**Code Coverage.** We measure code coverage using both Python-level line coverage (Coverage.py [1]) and native backend C++ code coverage (`GCOV` [27]). Coverage.py captures execution paths in Python-level APIs, whereas GCOV ensures the inclusion of underlying C++ implementations used by many deep learning operations. Employing both tools guarantees comprehensive coverage across all framework components, aligning with established practices in library fuzzing studies [16].

**Detected bugs.** Following prior studies [38, 10], we count bugs identified as instances of three oracles. Each detected bug is reviewed to confirm reproducibility, thus ensuring the reliability of reported bugs.

## IV Result Analysis

### IV-A _RQ1: What is the effectiveness of cross-framework matching for functionally equivalent APIs?_

#### IV-A1 Matched API Groups Across Frameworks

We begin by examining the distribution of functionally equivalent API groups matched across the five frameworks. In total, Xamt identified **238 matched API groups**, each containing semantically equivalent APIs from at least two frameworks. These groups collectively involve **839 individual APIs** across all frameworks. As shown in Table III, PyTorch appears in all matched groups due to its role as the reference baseline, while TensorFlow and Chainer exhibit strong coverage with 226 and 200 matched APIs, respectively. In contrast, Keras and JAX have lower participation rates, which can be attributed to their relatively smaller API surface or higher-level abstraction layers. This distribution highlights the varying degrees of functional overlap between frameworks and the practical constraints in achieving uniform cross-framework equivalence.

To further analyze the structure and overlap of these matched API groups, we visualize their distribution across different framework combinations. Figure 3 illustrates the distribution of matched API groups across different combinations of frameworks using an UpSet-style plot. Each bar at the top represents the size of the intersection, the number of functionally equivalent APIs, shared by the combination of frameworks indicated by the connected black dots below.

TABLE III: Matched APIs Across Frameworks

|       | **PyTorch** | **TensorFlow** | **Keras** | **Chainer** | **JAX** | **Total** |
| ----- | ----------- | -------------- | --------- | ----------- | ------- | --------- |
| #APIs | 238         | 226            | 101       | 200         | 74      | 839       |

Fig. 3: Functionally Equivalent API Group Matched.

The leftmost five bars show the total number of matched APIs involving each individual framework: PyTorch (238), TensorFlow (226), Chainer (200), Keras (101), and JAX (74). These values confirm that PyTorch is involved in all 238 API groups, serving as the reference baseline in our matching process. The bars from the sixth represent intersections across two or more frameworks. For example, there are 82 API groups that are matched across three frameworks, PyTorch, TensorFlow, and Chainer, while 52 API groups are matched across all five frameworks.

Notably, to increase the confidence of functional equivalence, our design favors API groups that involve multiple frameworks. This makes it easier to cross-validate the consistency of behavior across multiple implementations. In practice, this goal is largely achieved: only 35 of the 238 matched API groups contain two APIs, while the remaining 203 groups involve three or more frameworks. This high degree of multi-framework alignment supports the reliability of the matched results and downstream differential testing.

#### IV-A2 Behavioral Verification of Matched APIs

To validate the correctness of the matched API groups produced by Xamt, we conducted behavior-based verification. For each group of functionally equivalent APIs, we generated semantically consistent input seeds using the unified parameter alignment strategy and executed all matched APIs with the same inputs across frameworks. We then compared the outputs using numerical equivalence checks. If all matched APIs produced consistent results on multiple test cases, we considered the match to be functionally valid.

**Behavioral validation showed all 238 matched API groups consistently produced highly similar outputs across 10 randomly generated input samples.** The maximum observed difference, calculated as the absolute deviation by element, was less than 0.001, confirming functional equivalence at a numerical precision level sufficient for practical use. This behavior-driven validation demonstrates the reliability of our similarity-based matching approach and provides evidence that matched APIs not only share structural similarities but also exhibit similar output across frameworks.

### IV-B _RQ2: How do the fuzzing configurations Xamt affect its effectiveness?_

We investigate how the following two key configurations influence Xamt’s effectiveness.

#### IV-B1 Generation Times on Testing Effectiveness

Fig. 4: Code Coverage Trend Analysis Across Frameworks.

We demonstrate the effectiveness of Xamt by analyzing how varying the number of generated test cases impacts code coverage across five deep learning frameworks: PyTorch, TensorFlow, Keras, Chainer, and JAX. As illustrated in Figure 4, the x-axis indicates the number of test cases generated per API (ranging from 100 to 600), while the y-axis represents the percentage of line coverage.

JAX starts with the highest initial coverage and shows steady growth before plateauing. PyTorch follows a similar gradual growth pattern, though with a lower initial coverage. TensorFlow, Keras, and Chainer exhibit comparable growth trends, initially increasing at a steady rate, but stabilizing around 500 test cases.

Overall, **the coverage growth for all frameworks begins to stabilize after approximately 500 test cases per API**, suggesting this number provides a cost-effective balance between test case generation efforts and coverage gains. Therefore, we adopt 500 test cases as the optimal configuration.

#### IV-B2 Comparison with Random Input Generation Strategy

Fig. 5: Compare with Variance-Guided and Random Strategy.

To evaluate the impact of test generation strategies on code coverage, we compare Xamt’s variance-guided strategy with a purely random generation baseline, both configured to generate 500 test cases per API. The results are shown in Figure 5, where each bar pair represents the coverage achieved on a specific framework.

Compared to random input generation, Xamt’s variance-guided strategy consistently achieved higher line coverage across all frameworks. Specifically, the feedback-driven mutations of inputs based on observed behavioral variance enabled deeper exploration of execution paths, significantly outperforming the random baseline.

For bug detection, we compared the baseline with our variance-guided strategy described in Section II-C. **Under the same budget of generating 500 test cases per API group, the baseline was able to uncover only 9 bugs. In contrast, our divergence-amplified testing strategy successfully detected 17 bugs**. This demonstrates that guiding input mutation towards maximizing behavioral divergence improves bug detection effectiveness compared to random input generation.

### IV-C _RQ3: How does Xamt compare with existing methods?_

#### IV-C1 Code Coverage

We compare Xamt with two fuzzing-based testing methods, FreeFuzz, and DeepREL, on their ability to explore the execution space of deep learning frameworks. Since all baselines are designed specifically for PyTorch and TensorFlow, we restrict our comparison to these two frameworks to ensure a fair and consistent evaluation. This ensures that differences in framework compatibility do not bias the results. Table IV presents the code coverage achieved by each method. **In both PyTorch and TensorFlow, Xamt consistently outperforms all baselines in terms of code coverage**. This improvement stems from our differential testing input mutation strategy, which adaptively explores semantically meaningful paths based on behavioral divergence, enabling deeper and more diverse execution.

TABLE IV: Comparison with Existing Methods.

|               | **PyTorch** |       | **TensorFlow** |       |
| ------------- | ----------- | ----- | -------------- | ----- |
| **Method**    | Coverage    | Bugs  | Coverage       | Bugs  |
| FreeFuzz [35] | 13.82%      | 0     | 20.15%         | 1     |
| DeepREL [12]  | 13.91%      | 0     | 21.65%         | 1     |
| **Xamt**      | **20.01%**  | **3** | **22.80%**     | **5** |

#### IV-C2 Bug Detection

To further compare with existing approaches, we applied FreeFuzz and DeepREL to the 8 API cases in PyTorch and TensorFlow where Xamt detected bugs. Both methods only identified one crash bug in TensorFlow, failing to detect the rest. Most of these bugs exhibit no noticeable output differences between CPU and GPU, making them undetectable by intra-framework testing that relies on backend-induced discrepancies. Other backend-based methods share this limitation, as they depend on hardware-level variation to expose bugs. In contrast, **Xamt*complements existing approaches by leveraging a cross-framework oracle to uncover bugs that remain hidden under prior methods.***

### IV-D _RQ4: How effective is Xamt in detecting bugs?_

As shown in Table V, a total of 17 bugs were detected across the five major deep learning frameworks. These include 2 crash-related bugs, 8 bugs involving unexpected NaN outputs, and 7 inconsistency bugs where functionally equivalent APIs produced divergent results. Among them, TensorFlow and JAX exhibited the highest number of bugs (5), followed by PyTorch (3), Keras (2), and Chainer (2).

Out of the 17 cases, 12 were confirmed by the developers of these frameworks, three inconsistencies were considered acceptable differences, and two cases (involving the Chainer framework) received no response. All NaN bugs and most of the Inconsistency bugs were successfully confirmed. Through manual validation, we confirmed that no false positives among these.

The inconsistent output example in Listing 1 was triggered by applying the `argsort` API to an input array containing signed zeros, extremely small denormalized values, as well as large and negative floating-point numbers. This bug was caused by inconsistencies across frameworks when sorting elements with equal or nearly equal values. Previous testing methods that focused on identifying inconsistencies within different computational platforms could not detect such bugs, which can only be revealed through cross-framework comparison. We manually confirmed that modifying any single value in the array (e.g., replacing `-0.0` with `0.0`) does not eliminate the inconsistency, indicating that the bug originates from the behavior of the internal sorting algorithm. This inconsistency has been reported and confirmed.

TABLE V: Bugs Detected and Confirmed

| **Framework** | **Crash** | **NaN** | **Incon** | **Detected** | **Confirmed** |
| ------------- | --------- | ------- | --------- | ------------ | ------------- |
| PyTorch       | 0         | 1       | 2         | 3            | 2             |
| TensorFlow    | 1         | 2       | 2         | 5            | 4             |
| Keras         | 0         | 1       | 1         | 2            | 2             |
| Chanier       | 0         | 1       | 1         | 2            | 0             |
| JAX           | 1         | 3       | 1         | 5            | 4             |
| Total         | 2         | 8       | 7         | 17           | 12            |

⬇

1 `input_data``=``np``.``array``([``-0.0,``1.401298464324817``e``-45,``1.100000023841858,``-0.0,``5.960464477539063``e``-08,``-2.0000000135803223,``1000000.0,``722801.375,``0.0,``-1.100000023841858],``dtype``=``np``.``float32``)`

2 `dim``=``0`

3 `pytorch_result``=``torch``.``argsort``(``input_data``,``dim``)`

4 `tensorflow_result``=``tf``.``argsort``(``input_data``,``dim``)`

5 `keras_result``=``keras``.``argsort``(``input_data``,``dim``)`

6 `chainer_result``=``chainer``.``argsort``(``input_data``,``dim``)`

7 `jax_result``=``jax``.``argsort``(``input_data``,``dim``)`

⬇

1 `output``:`

2 `PyTorch``result``:``[5``9``0``3``8``1``4``2``7``6]`

3 `TensorFlow``result``:``[5``9``0``1``3``8``4``2``7``6]`

4 `Keras``result``:``[5``9``0``1``3``8``4``2``7``6]`

5 `Chainer``result``:``[5``9``0``1``3``8``4``2``7``6]`

6 `JAX``result``:``[5``9``0``1``3``8``4``2``7``6]`

Listing 1: Inconsistent Example 1

⬇

1 `input_data``=``complex``(``float``(``’nan’``),``float``(``’nan’``))`

2 `pytorch_result``=``torch``.``angle``(``input_data``)`

3 `tensorflow_result``=``tf``.``math``.``angle``(``input_data``)`

4 `jax_result``=``jax``.``numpy``.``angle``(``input_data``)`

⬇

1 `output``:`

2 `PyTorch``result``:``nan`

3 `TensorFlow``result``:``0.0`

4 `JAX``result``:``nan`

Listing 2: Inconsistent Example 2

The inconsistent output example in Listing 2 was triggered by setting both the real and imaginary parts of a complex number to NaN, and invoking the `angle` API. This input was designed to test how frameworks handle undefined or extreme behavior. The bug results from inconsistent _NaN propagation semantics_: while PyTorch and JAX correctly propagate the NaN result, TensorFlow returns `0.0`, silently masking the invalid input. We manually verified that modifying either the real or imaginary part to a finite value changes the output across frameworks, confirming that the inconsistency only occurs under specific NaN combinations. We reported this bug, and it has since been confirmed.

All of these bugs originate from flaws in the API implementations, even though these APIs are supposed to be functionally equivalent across different frameworks. **We verified that such NaN and Inconsistency bugs produce identical outputs across GPU and CPU, rendering them undetectable by previous methods that rely solely on backend-level discrepancies**. This demonstrates the effectiveness of our approach in uncovering previously undetected bugs.

## V Threats to Validity

The primary internal threat to validity lies in the correctness of Xamt’s matching algorithm implementation. To mitigate this, we conducted code-level validation to ensure that the similarity-based matching logic was accurately implemented as intended. We also performed targeted sanity checks to verify that key components, such as similarity computations and filtering stages, behaved as expected. To mitigate cross-framework nondeterminism, we fix random seeds, disable nondeterministic kernels whenever possible, and repeat each experiment three times to compute the average results. During the matching stage, we retain control parameters that can affect numerical outcomes, such as dtype and shape, by normalizing them to a common precision or generating shapes from the abstract type space, ensuring semantic comparability across different frameworks.

The external threat to validity concerns the generalizability of our findings across deep learning frameworks. Due to compatibility constraints with Python and dependency libraries, we included as many frameworks as possible. Ultimately, we selected five representative deep learning libraries and focused on testing their commonly used APIs.

## VI Related Work

Deep learning has become integral to real-world applications, making the correctness of deep learning library APIs critical. Therefore, ensuring the correctness of APIs in these libraries is crucial. Researchers have applied various bug finding techniques to analyze them [40, 39, 41, 43, 23, 42]. One popular method is fuzzing [36], generating a large number of inputs and feeding them into the libraries to find potential bugs. Existing approaches consist of fuzzing for deep learning frameworks[8], compilers[37], computational graphs[33], and APIs[12]. The focus of this paper is on fuzzing the functionality of deep learning APIs, which can be divided into two types: model-level fuzzing and API-level fuzzing.

Model-level fuzzing targets to generate a variety of complete models and then compare different model outputs to detect potential bugs. CRADLE [26] is one of the earliest works on model-level fuzzing, which detects inconsistencies by running existing models on Keras [7]. Then, to have more diverse models, LEMON [34] and AUDEE [17] further extended the idea of CRADLE by applying predefined mutation rules on the seed model and inputs. Recently, Muffin [16] applied a top-down approach to generate models for bug detection. NNSmith [22] utilizes symbolic constraint solving and gradient-based search to achieve high-quality model synthesis. Although existing model-level fuzzing techniques can find bugs, due to differences in inputs and outputs (such as type or size) of different APIs, model-level mutation and generation rules are mostly limited to a certain extent that maintains specific inputs and outputs, resulting in a limited number of APIs covered. On the other hand, API-level fuzzing focuses on testing individual APIs by generating a variety of different inputs for each target API. FreeFuzz [35] is one of the earliest API-level fuzzing techniques, which learns valid inputs for each target API by mining open source code snippets and applying mutations to generate different inputs to test the target API. Similarly, DocTer [38] mines input constraints from documentation by learning extraction rules for manually annotated API parameters, and then generates inputs based on the extracted constraints to detect crashes. DeepREL [12] further leverages relational APIs and automatic differentiation as test oracles to enable more efficient API-level fuzzing of deep learning libraries. However, these techniques can only detect bugs in individual APIs and are unable to test for bugs that occur in the interaction of multiple APIs. Titanfuzz [10] uses LLM for fuzzing deep learning libraries and learns API constraints to facilitate deep learning computations, which use mathematical operations or type conversion APIs to modify the inputs or outputs of the target API and test the computational dependencies between APIs. FuzzGPT [11] hypothesizes that historically bug-inducing programs may contain code components crucial to uncovering edge cases, which reconstruct and embed them in new code contexts to expose vulnerabilities [6, 19].

Despite these advances, these approaches primarily rely on differences arising from hardware backends (CPU vs. GPU). As a result, these methods typically miss bugs that affect implementations equally across different hardware configurations, such as algorithmic errors or numerical inconsistencies inherent to the framework’s implementation logic. TensorScope [13] identifies converting APIs by mining the internal logic and parameter rules from model converters, focusing on API behaviors observed in model transformation scenarios, which reported bugs often stem from converter-induced errors (e.g., low-precision handling, mismatched parameters), not the native APIs themselves, making it more suitable for evaluating model portability than implementation correctness. Additionally, TensorScope’s reliance on model converters makes it limited to frameworks that have available converters. In contrast, our method directly uses official documentation to match APIs based on name, description, and parameter similarity, without relying on any external tools. By focusing on the native implementation of APIs across different libraries, our approach enables native and framework-agnostic testing that is not restricted by the availability or maintenance of model converters. As a result, our methodology can be adapted to a wider range of frameworks, providing high portability across libraries.

## VII Limitation

Our design adopts three oracles, Crash, NaN, and Inconsistency, to detect abnormal behaviors, yet some incorrect behaviors may escape these checks. The detected bugs indicate reliability issues that can cause silent failures and unstable model behavior, which are critical in safety-sensitive domains such as autonomous driving and facial recognition. A limitation of Xamt is that common-mode bugs, which refer to identical flawed logic shared by multiple frameworks, may evade detection by cross-framework oracles; integrating metamorphic relations or high-precision reference checks is a promising direction to address such cases in future work. Furthermore, runtime scales approximately with the number of matched API groups and tests per API; Xamt parallelizes across groups and can trade detection power for speed by tuning parallelism and the number of generated tests. Our evaluation currently targets APIs under the torch and torch.nn namespaces; expanding it to other namespaces or frameworks could improve the generalizability of the results. Additionally, our strict API matching prevents incorrect matches and avoids manual intervention. However, it may also filter out some functionally equivalent APIs that differ in naming conventions or parameter designs. A potential future enhancement is to leverage large language models to perform more accurate documentation extraction and matching, as demonstrated in VistaFuzz [14]. Finally, our cross-framework testing complements existing intra-framework fuzzing approaches. While intra-framework methods effectively detect bugs exposed by CPU–GPU discrepancies, Xamt targets bugs that produce consistent outputs across hardware but are incorrect. Existing methods enhance input diversity within frameworks, whereas Xamt broadens the testing space across frameworks, making the two approaches complementary for improving deep learning library reliability.

## VIII Conclusion

This paper presents Xamt, a cross-framework fuzzing method that tests deep learning libraries by matching and comparing functionally equivalent APIs across different frameworks. Xamt identifies equivalent APIs across frameworks using similarity-based rules derived from documentation and generates consistent inputs for differential testing. By comparing outputs under shared inputs, Xamt effectively uncovers inconsistencies and implementation bugs that are difficult to detect through intra-framework testing. We evaluated Xamt on five widely-used deep learning libraries, PyTorch, TensorFlow, Keras, Chainer, and JAX, covering 839 APIs and identifying 238 groups of functionally equivalent APIs. Xamt detected 17 bugs, 12 of which have been confirmed, demonstrating its effectiveness in revealing bugs. These results highlight the potential of cross-framework fuzzing to improve the reliability of deep learning infrastructure.

## References

[1] Coverage.py, 2022.
[2] Martín Abadi, Paul Barham, Jianmin Chen, Zhifeng Chen, Andy Davis, Jeffrey Dean, Matthieu Devin, Sanjay Ghemawat, Geoffrey Irving, Michael Isard, Manjunath Kudlur, Josh Levenberg, Rajat Monga, Sherry Moore, Derek G. Murray, Benoit Steiner, Paul A. Tucker, Vijay Vasudevan, Pete Warden, Martin Wicke, Yuan Yu, and Xiaoqiang Zheng. Tensorflow: A system for large-scale machine learning. In _12th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_, pages 265–283, 2016.
[3] Mahsa Arabahmadi, Reza Farahbakhsh, and Javad Rezazadeh. Deep learning for smart healthcare—a survey on brain tumor detection from medical imaging. _Sensors_, 22(5):1960, 2022.
[4] Daniel Bogdoll, Maximilian Nitsche, and J Marius Zöllner. Anomaly detection in autonomous driving: A survey. In _Proceedings of the IEEE/CVF conference on computer vision and pattern recognition_, pages 4488–4499, 2022.
[5] James Bradbury, Roy Frostig, Peter Hawkins, Matthew Johnson, Chris Leary, Dougal Maclaurin, George Necula, Adam Paszke, Jake VanderPlas, Skye Wanderman-Milne, and Qiao Zhang. Jax: Composable transformations of python+numpy programs. `https://github.com/google/jax`, 2018.
[6] Junjie Chen, Guancheng Wang, Dan Hao, Yingfei Xiong, Hongyu Zhang, and Lu Zhang. History-guided configuration diversification for compiler test-program generation. In _2019 34th IEEE/ACM International Conference on Automated Software Engineering (ASE)_, pages 305–316. IEEE, 2019.
[7] Francois Chollet et al. Keras, 2015.
[8] Neophytos Christou, Di Jin, Vaggelis Atlidakis, Baishakhi Ray, and Vasileios P Kemerlis. $\{$IvySyn$\}$: Automated vulnerability discovery in deep learning frameworks. In _32nd USENIX Security Symposium (USENIX Security 23)_, pages 2383–2400, 2023.
[9] William W. Cohen, Pradeep Ravikumar, and Stephen E. Fienberg. A comparison of string distance metrics for name-matching tasks. _IJCAI-2003 Workshop on Information Integration on the Web_, 2003.
[10] Yinlin Deng, Chunqiu Steven Xia, Haoran Peng, Chenyuan Yang, and Lingming Zhang. Large language models are zero-shot fuzzers: Fuzzing deep-learning libraries via large language models. In _Proceedings of the 32nd ACM SIGSOFT international symposium on software testing and analysis_, pages 423–435, 2023.
[11] Yinlin Deng, Chunqiu Steven Xia, Chenyuan Yang, Shizhuo Dylan Zhang, Shujing Yang, and Lingming Zhang. Large language models are edge-case fuzzers: Testing deep learning libraries via fuzzgpt. _arXiv preprint arXiv:2304.02014_, 2023.
[12] Yinlin Deng, Chenyuan Yang, Anjiang Wei, and Lingming Zhang. Fuzzing deep-learning libraries via automated relational api inference. In _Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_, pages 44–56, 2022.
[13] Zizhuang Deng, Guozhu Meng, Kai Chen, Tong Liu, Lu Xiang, and Chunyang Chen. Differential testing of cross deep learning framework $\{$APIs$\}$: Revealing inconsistencies and vulnerabilities. In _32nd USENIX Security Symposium (USENIX Security 23)_, pages 7393–7410, 2023.
[14] Bin Duan, Tarek Mahmud, Meiru Che, Yan Yan, Naipeng Dong, Dan Dongseong Kim, and Guowei Yang. Harnessing llms for document-guided fuzzing of opencv library. _arXiv preprint arXiv:2507.14558_, 2025.
[15] Jérôme Euzenat and Pavel Shvaiko. _Ontology Matching_. Springer, 2013.
[16] Jiazhen Gu, Xuchuan Luo, Yangfan Zhou, and Xin Wang. Muffin: Testing deep learning libraries via neural architecture fuzzing. In _Proceedings of the 44th International Conference on Software Engineering_, pages 1418–1430, 2022.
[17] Qianyu Guo, Xiaofei Xie, Yi Li, Xiaoyu Zhang, Yang Liu, Xiaohong Li, and Chao Shen. Audee: Automated testing for deep learning frameworks. In _Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering_, pages 486–498, 2020.
[18] James B Heaton, Nick G Polson, and Jan Hendrik Witte. Deep learning for finance: deep portfolios. _Applied Stochastic Models in Business and Industry_, 33(1):3–12, 2017.
[19] Christian Holler, Kim Herzig, and Andreas Zeller. Fuzzing with code fragments. In _21st USENIX Security Symposium (USENIX Security 12)_, pages 445–458, 2012.
[20] Vladimir I Levenshtein. Binary codes capable of correcting deletions, insertions, and reversals. _Soviet physics doklady_, 10(8):707–710, 1966.
[21] Jun Li, Bodong Zhao, and Chao Zhang. Fuzzing: a survey. _Cybersecurity_, 1(1):1–13, 2018.
[22] Jiawei Liu, Jinkun Lin, Fabian Ruffy, Cheng Tan, Jinyang Li, Aurojit Panda, and Lingming Zhang. Nnsmith: Generating diverse and valid test cases for deep learning compilers. In _Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2_, pages 530–543, 2023.
[23] Tarek Mahmud, Meiru Che, and Guowei Yang. Acid: an api compatibility issue detector for android apps. In _Proceedings of the ACM/IEEE 44th International Conference on Software Engineering: Companion Proceedings_, pages 1–5, 2022.
[24] Riccardo Miotto, Fei Wang, Shuang Wang, Xiaoqian Jiang, and Joel T Dudley. Deep learning for healthcare: review, opportunities and challenges. _Briefings in bioinformatics_, 19(6):1236–1246, 2018.
[25] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban Desmaison, Andreas Kopf, Edward Yang, Zachary DeVito, Martin Raison, Alykhan Tejani, Sasank Chilamkurthy, Benoit Steiner, Lu Fang, Junjie Bai, and Soumith Chintala. Pytorch: An imperative style, high-performance deep learning library. In _Advances in Neural Information Processing Systems_, volume 32, 2019.
[26] Hung Viet Pham, Thibaud Lutellier, Weizhen Qi, and Lin Tan. Cradle: cross-backend validation to detect and localize bugs in deep learning libraries. In _2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE)_, pages 1027–1038. IEEE, 2019.
[27] GNU Project. _Using gcov with GCC 12.1_. Free Software Foundation, Boston, MA, USA, 2023.
[28] Qing Rao and Jelena Frtunikj. Deep learning for self-driving cars: Chances and challenges. In _Proceedings of the 1st international workshop on software engineering for AI in autonomous systems_, pages 35–38, 2018.
[29] Nils Reimers and Iryna Gurevych. Sentence-bert: Sentence embeddings using siamese bert-networks. In _Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, pages 3982–3992, 2019.
[30] Amitojdeep Singh, Sourya Sengupta, and Vasudevan Lakshminarayanan. Explainable deep learning models in medical image analysis. _Journal of imaging_, 6(6):52, 2020.
[31] Seiya Tokui, Kenta Oono, Shohei Hido, and Justin Clayton. Chainer: A next-generation open source framework for deep learning. In _Proceedings of Workshop on Machine Learning Systems (LearningSys) in NIPS_, 2015.
[32] Yalla Venkateswarlu, K Baskar, Anupong Wongchai, Venkatesh Gauri Shankar, Christian Paolo Martel Carranza, José Luis Arias Gonzáles, and AR Murali Dharan. An efficient outlier detection with deep learning-based financial crisis prediction model in big data environment. _Computational Intelligence and Neuroscience_, 2022, 2022.
[33] Jiannan Wang, Thibaud Lutellier, Shangshu Qian, Hung Viet Pham, and Lin Tan. Eagle: creating equivalent graphs to test deep learning libraries. In _Proceedings of the 44th International Conference on Software Engineering_, pages 798–810, 2022.
[34] Zan Wang, Ming Yan, Junjie Chen, Shuang Liu, and Dongdi Zhang. Deep learning library testing via effective model generation. In _Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_, pages 788–799, 2020.
[35] Anjiang Wei, Yinlin Deng, Chenyuan Yang, and Lingming Zhang. Free lunch for testing: Fuzzing deep-learning libraries from open source. In _Proceedings of the 44th International Conference on Software Engineering_, pages 995–1007, 2022.
[36] Mingyuan Wu, Ling Jiang, Jiahong Xiang, Yuqun Zhang, Guowei Yang, Huixin Ma, Sen Nie, Shi Wu, Heming Cui, and Lingming Zhang. Evaluating and improving neural program-smoothing-based fuzzing. In _Proceedings of the 44th International Conference on Software Engineering_, pages 847–858, 2022.
[37] Dongwei Xiao, Zhibo Liu, Yuanyuan Yuan, Qi Pang, and Shuai Wang. Metamorphic testing of deep learning compilers. _Proceedings of the ACM on Measurement and Analysis of Computing Systems_, 6(1):1–28, 2022.
[38] Danning Xie, Yitong Li, Mijung Kim, Hung Viet Pham, Lin Tan, Xiangyu Zhang, and Michael W Godfrey. Docter: documentation-guided fuzzing for testing deep learning api functions. In _Proceedings of the 31st ACM SIGSOFT International Symposium on Software Testing and Analysis_, pages 176–188, 2022.
[39] Guowei Yang, Antonio Filieri, Mateus Borges, Donato Clun, and Junye Wen. Advances in symbolic execution. _Advances in Computers_, 113:225–287, 2019.
[40] Guowei Yang, Rui Qiu, Sarfraz Khurshid, Corina S Păsăreanu, and Junye Wen. A synergistic approach to improving symbolic execution using test ranges. _Innovations in Systems and Software Engineering_, 15:325–342, 2019.
[41] Qiusong Yang, Mingshu Li, Qing Wang, Guowei Yang, Jian Zhai, Juan Li, Lishan Hou, and Yun Yang. An algebraic approach for managing inconsistencies in software processes. In _International Conference on Software Process_, pages 121–133. Springer, 2007.
[42] Qiuping Yi, Junye Wen, and Guowei Yang. Summary-guided incremental symbolic execution. In _Proceedings of the ACM/IEEE 42nd International Conference on Software Engineering: Companion Proceedings_, pages 310–311, 2020.
[43] Qiuping Yi and Guowei Yang. Feedback-driven incremental symbolic execution. In _2022 IEEE 33rd International Symposium on Software Reliability Engineering (ISSRE)_, pages 505–516. IEEE, 2022.
