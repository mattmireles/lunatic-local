# Testing Deep Learning Library APIs via Cross-Framework Differential Fuzzing

> **Paper metadata**
>
> - **Authors:** Bin Duan, Ruican Dong, Naipeng Dong, Dan Dongseong Kim, Guowei Yang
> - **Published:** 2026-08-12
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2608.11886v2`
> - **Source URL:** https://arxiv.org/abs/2608.11886v2
> - **Edition:** arxiv:2608.11886v2
> - **Ingest source:** `README/Papers/pdfs/2026-duan-testing-deep-learning-library-apis-cross.pdf`
> - **PDF SHA-256:** `eea51bb10bc5fb332b2090e01de6947ff05c0155498b86cffbbadac09e1826dc`
> - **HTML SHA-256:** `2c7916ad220b759a77a9f63851f5aace7ab21ff2f15cd1fc02992d0338ba7651`
> - **Evidence Digest:** `e6dc206c2d2155b024924e308d6105da61b3a989e3df952af666c2b49fa1cc53`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Deep learning libraries underpin many safety- and reliability-critical applications, yet existing API-level testing techniques often rely on intra-library properties or CPU–GPU differential oracles and may miss defects that behave consistently across hardware backends. We present Xamt, a cross-framework differential fuzzing approach for deep learning library APIs. Xamtconstructs and tests execution-validated groups of APIs intended to implement equivalent operations across seven libraries. It uses explicit API aliases and parameter-role normalization to construct candidate correspondences and validates them through pairwise execution and a group-level behavioral check on canonical ordinary inputs. The resulting groups are explored using variance-guided differential fuzzing with ordinary, boundary, and non-finite inputs. Crash and inconsistency oracles flag executions exhibiting abnormal termination or inconsistent outputs for subsequent reproduction and analysis. Across the seven libraries, Xamt constructs 676 execution-validated groups containing 2,563 matched APIs. Among these, Xamt identifies 72 independently reproduced discrepancy cases, including 4 crash cases and 68 output inconsistencies. Among the 72 developer reports, 25 have been confirmed, including 23 that have been fixed.

###### Index Terms:

Deep learning libraries, API matching, differential testing, fuzzing

(Footnote *: footnotetext: Corresponding author.)

## I Introduction

Deep learning has become integral to real-world systems in domains such as autonomous driving [1, 2], healthcare [3, 4], and finance [5, 6]. These applications depend heavily on deep learning libraries, whose APIs provide the building blocks for model construction, training, and inference. Implementation defects in these APIs, including incorrect numerical results, inconsistent handling of non-finite values, and silent logic errors, can propagate to downstream models and compromise the reliability of deployed systems.

Recent studies apply fuzzing to detect bugs in deep learning libraries by generating diverse inputs and using test oracles to identify abnormal behavior [7, 8]. Existing techniques can be broadly divided into model-level and API-level testing. Model-level fuzzing [9, 10, 11] generates or mutates complete neural networks and observes their behavior under different execution settings. API-level fuzzing [12, 13] directly explores the input domains of individual library APIs. Both directions have revealed defects in widely used deep learning infrastructure.

Despite these advances, many existing approaches rely on intra-library properties or differential oracles, particularly comparisons between CPU and GPU executions. Such oracles are effective when a defect manifests differently across hardware backends, but they provide no disagreement signal when an implementation produces the same divergent result on both CPU and GPU. Consequently, an API may behave consistently across backends while still returning an incorrect result. Cross-framework testing provides a complementary perspective by comparing independently implemented APIs intended to perform the same operation.

To address this problem, we present Xamt, a cross-framework differential fuzzing approach for deep learning library APIs. Xamt constructs candidate correspondences using explicit API aliases and parameter-role normalization, aligns library-specific interfaces through shared logical inputs, and retains supported correspondences after pairwise and group-level execution validation. It then applies variance-guided fuzzing over ordinary, boundary, and non-finite inputs.

We evaluate Xamt on PyTorch, TensorFlow, Keras, JAX, MindSpore, PaddlePaddle, and Chainer. Across these seven libraries, Xamt constructs 676 execution-validated cross-library groups spanning 74 distinct library combinations and containing 2,563 matched APIs. The testing campaign identifies 72 independently reproduced discrepancy cases, including four Crash cases and 68 output inconsistencies. Among the 72 developer reports, 25 have been confirmed, including 23 that have already been fixed. Moreover, among the 50 CPU–GPU-applicable cases in the backend-replay subset, none produces an observable backend disagreement. These results show that the same triggering inputs provide no CPU–GPU disagreement signal under the evaluated configurations.

This article is an extended version of our earlier paper presented at IEEE ISSRE [14]. The extension has two parts. Methodologically, Xamt removes the designated-reference-library requirement through API aliases and parameter-role normalization, adds pairwise and group-level execution validation of candidate correspondences, and broadens input generation to include boundary and non-finite values. Experimentally, we expand the evaluation from five to seven libraries and add analyses of matching quality, fixed-input CPU–GPU replay, method-level rediscovery by existing baselines, TensorScope correspondence coverage, component contributions, and testing-budget sensitivity.

Fig. 1: Overview of Xamt.

## II Approach

Fig. 1 presents an overview of Xamt. First, Xamt collects callable APIs from the configured namespaces of the seven target libraries and normalizes their operation names and parameter roles. APIs with the same normalized operation name are placed into candidate groups, while coarse namespace-derived categories are used only to exclude obvious semantic mismatches. Second, Xamt aligns their input parameters and validates each supported cross-library API pair through actual execution on canonical-operation-specific ordinary inputs. Pairs that execute successfully and produce consistent outputs are connected to form candidate components, which are further validated at the group level. Third, Xamt generates consistent inputs and applies variance-guided differential fuzzing within a fixed time budget. Finally, Crash and Inconsistency oracles flag executions exhibiting abnormal termination or inconsistent outputs for subsequent reproduction and analysis.

### II-A _Defining API Matching Rules_

We introduce explicit API aliases and parameter-role normalization to accommodate library-specific naming and interface differences and to reduce ambiguous matches. These rules are constructed by comparing API names, signatures, and parameter descriptions in the official documentation of the seven target libraries and consolidating recurring library-specific variants.

#### II-A1 API Name Normalization and Aliases

API names often reflect their core functionality, but different libraries may use substantially different names for the same operation. Xamt first converts API names from camel case to lowercase underscore-separated identifiers, normalizes special characters and dimension suffixes, and removes configured library and namespace prefixes. Version- and backend-specific suffixes, such as `_v2` and `_eager_fallback`, are also removed when applicable.

After syntactic normalization, Xamt applies a curated alias mapping that converts library-specific names into common operation names. We construct the mapping by comparing API names, callable signatures, parameter descriptions, and operation semantics in the official documentation of the seven target libraries. An alias is retained only when the corresponding APIs implement the same canonical operation within an identifiable shared semantic domain. Table I presents representative examples. For example, `torch.clamp` and `tensorflow.clip_by_value` are both normalized to `clip`, while `torch.unsqueeze` and `jax.numpy.expand_dims` are normalized to `expand_dims`. These mappings allow corresponding APIs to enter the same candidate group even when their original names have limited lexical similarity.

TABLE I: Representative API Name Aliases Used by Xamt.

| **Normalized Name** | **Library-Specific Names**              |
| ------------------- | --------------------------------------- |
| `concatenate`       | `cat`, `concat`                         |
| `clip`              | `clamp`, `clip_by_value`                |
| `arccos`            | `acos`                                  |
| `sum`               | `reduce_sum`                            |
| `matmul`            | `mm`                                    |
| `expand_dims`       | `unsqueeze`                             |
| `transpose`         | `permute`                               |
| `linear`            | `dense`, `fully_connected`              |
| `batch_norm`        | `batch_normalization`, `batchnorm`      |
| `silu`              | `swish`                                 |
| `sigmoid`           | `expit`                                 |
| `mse_loss`          | `mean_squared_error`, `mse`             |
| `kl_divergence`     | `kullback_leibler_divergence`, `kl_div` |
| `inv`               | `matrix_inverse`, `inverse`             |

The alias mapping is used to construct candidate correspondences and does not by itself establish semantic equivalence. For APIs with different supported domains, parameter encodings, state, or default behaviors, the corresponding invocation recipe restricts execution to a shared semantic domain and translates the logical inputs into library-specific calls. A candidate correspondence is retained only after it passes execution validation.

#### II-A2 Parameter Roles

Functionally equivalent APIs may expose the same logical inputs through different parameter names, positions, and calling conventions. Xamt therefore normalizes framework-specific parameter names into common semantic roles. The mapping contains 111 parameter-name aliases covering 24 roles. For example, `dim`, `axis`, and `axes` are mapped to `axis`, while `input`, `x`, and `values` are mapped to a data-operand role. Parameters that affect the tested operation, including data operands, axes, shapes, data types, dimension-retention flags, stability options, execution modes, and ordering options, are retained as shared logical inputs. Parameters with related but different encodings are translated by library-specific adapters. In contrast, 15 invocation- or execution-control parameters, such as `name`, `out`, `device`, `requires_grad`, `jit`, and `layout` are not treated as shared logical inputs.

TABLE II: Representative Parameter Roles Used by Xamt.

| **Role**          | **Representative Parameter Names**     |
| ----------------- | -------------------------------------- |
| `data`            | `input`, `x`, `values`, `lhs`, `mat1`  |
| `axis`            | `dim`, `axis`, `axes`                  |
| `shape`           | `shape`, `size`, `output_shape`        |
| `dtype`           | `dtype`, `output_dtype`                |
| `keepdim`         | `keepdim`, `keepdims`                  |
| `order_direction` | `descending`, `ascending`, `direction` |
| `training`        | `training`, `train`, `is_training`     |

When multiple parameters of an API share the same general role, Xamt first uses normalized-name correspondence and then parameter position to distinguish them. Unrecognized parameters are retained using their normalized names rather than being silently discarded. The resulting roles are used to construct common logical inputs and translate them into library-specific invocations. For example, matrix-multiplication recipes restrict APIs such as `mm` to compatible two-dimensional inputs when required, while transpose and permutation APIs are invoked through operation-specific dimension mappings. Stateful operations, including dense layers and batch normalization, are compared only when their weights, statistics, and execution modes can be explicitly aligned; otherwise, the corresponding invocation is skipped. A semantic role identifies a family of logically related parameters rather than implying direct name substitution. Repeated data operands retain their identities through normalized parameter names and positions. Parameters with inverse encodings, such as `ascending` and `descending`, are translated by library-specific adapters rather than being assigned the same Boolean value.

### II-B _Matching APIs_

#### II-B1 Constructing Candidate API Groups

Xamt automatically discovers public callable APIs through runtime reflection over the configured namespaces of the seven target libraries. For each API, it records the fully qualified name, callable signature, default values, normalized operation name, coarse operation category, and parameter roles. Private symbols, unavailable objects, and objects that cannot be invoked directly are excluded.

After syntactic normalization and alias resolution, APIs are initially grouped according to their normalized operation names. A coarse operation category derived from namespace and name information is used only to reject obvious semantic mismatches. A static candidate group therefore contains APIs that share the same normalized operation name, have compatible coarse categories, and originate from at least two target libraries. For example, `torch.clamp` and `tensorflow.clip_by_value` enter the same candidate group because both are normalized to `clip`.

This initial grouping constructs broad candidates rather than declaring functional equivalence. Name normalization and coarse filtering identify APIs that may implement the same operation, while parameter alignment and execution validation determine whether they can be invoked under common logical inputs and retained in an execution-validated API group.

#### II-B2 Aligning Input Parameters

For each candidate group, Xamt aligns API parameters using the normalized roles defined in Table II. Parameters assigned to the same role represent the same logical input even when their original names, positions, or encodings differ. When multiple parameters share a role, exact normalized-name correspondence is preferred, and the original parameter order is used to resolve any remaining ambiguity.

Xamt implements input adaptation in two layers. First, a shared input represented by NumPy arrays and Python-native values is converted into each library’s native representation using library-specific tensor constructors and data-type mappings. The implementation uses `torch.tensor`, `tf.constant`, `jnp.array`, `paddle.to_tensor`, `ms.Tensor`, and `keras.ops.convert_to_tensor`; Chainer directly accepts NumPy arrays. Second, Xamt constructs executable calls using deterministic invocation recipes indexed by canonical operation. Each recipe specifies the shared validation inputs, framework-specific parameter names and ordering, required additional arguments, and supported calling forms for that operation. These recipes handle differences such as `axis` versus `dim`, positional versus keyword arguments, and library-specific mandatory parameters. Qualified-API overrides further handle exceptional interfaces, including redirected APIs, legacy least-squares functions, CTC loss functions, and function-based control-flow operators. For example, the same logical inputs for matrix multiplication are bound to `input` and `other` in `torch.matmul`, but to `a` and `b` in `jax.numpy.matmul`. Similarly, a shared reduction axis may be passed through `dim` in PyTorch and `axis` in TensorFlow or JAX. If no supported common invocation can be constructed, the adapter raises a `SkipCall` condition with an explicit reason, and the corresponding API pair is classified as SKIP during execution validation.

#### II-B3 Execution-Based Pair Validation

APIs with the same normalized operation name may still differ in semantics, parameter interpretation, or supported input domains. Xamt therefore enumerates every cross-library API pair within each candidate group and validates each pair through actual execution. The same logical input is used for every supported cross-library pair in the candidate group. Boundary and non-finite values are excluded from this stage because they are explored separately during fuzzing rather than treated as evidence of an incorrect correspondence. For the canonical input, Xamt executes both APIs and normalizes scalar, tensor, array, tuple, and list outputs. Output comparison proceeds over the normalized structure. Two outputs are non-equivalent if their structures or shapes differ. For aligned numerical outputs, Xamt first compares their element-wise NaN masks and then their infinity masks and infinity signs. If these masks agree, identically positioned non-finite elements are excluded and the remaining finite elements are compared using the absolute tolerance $\tau=10^{-3}$. Outputs containing only identically positioned and signed non-finite values are treated as equivalent.

The validation outcomes are mutually exclusive. A pair is marked as SKIP when no supported common invocation can be constructed. For a supported invocation, it is marked as REJECT if input conversion or API execution does not complete normally, or if both APIs execute successfully but produce non-equivalent outputs. A pair is marked as PASS only when both APIs execute successfully and produce equivalent outputs. Only PASS pairs are used to construct execution-validated API groups, while SKIP and REJECT pairs do not create group edges. Each API execution is isolated so that an abnormal worker termination does not interrupt the remaining validation process.

#### II-B4 Constructing Executable API Groups

After pairwise validation, Xamt represents each API as a node and each PASS pair as an undirected edge. It applies union–find to the PASS edges and retains connected components that contain APIs from at least two target libraries. REJECT and SKIP pairs do not create edges.

Because pairwise PASS relationships are not necessarily transitive, a connected component may contain APIs that are linked through intermediate members but do not agree directly. Xamt therefore reruns all APIs in each component on the same canonical validation input used during pairwise validation. A component is retained as an execution-validated API group only when all members execute successfully and produce mutually consistent outputs; otherwise, the component is excluded from subsequent fuzzing. The retained components form the execution-validated API groups used by the subsequent differential fuzzing stage.

### II-C _Fuzzing_

After aligning and validating the API groups, Xamt generates common input seeds and applies variance-guided differential fuzzing to explore behavioral differences among execution-validated APIs intended to implement the same operation. Each group is tested until its configured time budget is exhausted; the specific budget is presented in the experimental setup.

#### II-C1 Input Seed Generation

Xamt generates input seeds using a unified parameter representation:

- •

_Tensor_: Synthetic tensors are generated as multidimensional arrays with valid ranks and shapes and are converted into each library’s native tensor representation.

- •

_Value Scalar_: Floating-point and integer values are sampled from ranges supported by the corresponding operation.

- •

_Index Scalar_: Dimension and index values are constrained by the rank or size of the associated tensor.

- •

_Shape_: Shape-related parameters are generated as integer lists or tuples compatible with their associated tensors.

- •

_Boolean Flag_: Boolean parameters are assigned supported true or false values.

All inputs are first represented as NumPy arrays and Python-native values and are then translated by the library-specific adapters. This common representation ensures that all APIs in a group receive the same numerical values and logically equivalent parameter settings.

In addition to ordinary numerical values, Xamt includes boundary and non-finite values in the input-generation and mutation pools. Representative boundary values include signed zeros, small-magnitude values, extreme finite values, and values near operation-specific limits. NaN, positive infinity, and negative infinity are injected only when the corresponding input type supports non-finite values. Boundary and non-finite injections are performed at configurable intervals.

#### II-C2 Variance-Guided Differential Fuzzing

Given an execution-validated group of APIs $\{A_{1},A_{2},\ldots,A_{n}\}$ intended to implement the same operation, Xamt supplies all APIs with the same logical input $\mathbf{x}$. Output structures and non-finite values are first processed according to Section II-D. Only executions whose outputs have identical structures, shapes, and non-finite masks are assigned a search-guidance score. Let $\mathbf{y}_{i}$ denote the finite elements returned by API $A_{i}$, let $\bar{\mathbf{y}}$ denote their element-wise mean, and let $m$ denote the number of finite output elements. Xamt computes the scale-normalized disagreement score as

$$
S(\mathbf{x})=\frac{\frac{1}{n}\sum_{i=1}^{n}\left\|\mathbf{y}_{i}-\bar{\mathbf{y}}\right\|_{2}^{2}}{\left\|\bar{\mathbf{y}}\right\|_{2}^{2}+m\epsilon},\qquad\bar{\mathbf{y}}=\frac{1}{n}\sum_{i=1}^{n}\mathbf{y}_{i}, \tag{1}
$$

where $\epsilon$, a small stabilizing constant, is the machine epsilon of the normalized output type. The score is used only to guide input exploration and is not used as the final discrepancy oracle.

Starting from a valid seed, Xamt mutates tensor elements, scalar values, indices, shapes, and Boolean parameters while preserving their types and structural constraints. Ordinary, boundary, and non-finite values are selected from the corresponding mutation pools when applicable.

A mutated input is considered improved when it increases the guidance score by at least $\Delta_{\mathrm{score}}$. When no improvement is observed for $R$ consecutive mutations, Xamt generates a new valid seed and resumes exploration. Every execution is independently examined by the Crash and Inconsistency oracles. Executions with different output structures, shapes, or non-finite masks are processed directly by the Inconsistency oracle and are not assigned a guidance score.

### II-D _Oracles_

During differential execution, Xamt applies two oracles to flag individual executions that exhibit abnormal termination or inconsistent outputs.

#### II-D1 Crash

The crash oracle detects unexpected crashes during API execution, including aborts, segmentation faults, assertion failures, and memory violations. If an API from one library crashes while at least one other API in the same group executes successfully under the same logical input, the test case is marked as a crash discrepancy.

#### II-D2 Inconsistency

The inconsistency oracle performs pairwise output comparison among all successfully executed APIs in a group. An input is flagged when any pair produces different normalized structures or shapes, different element-wise NaN masks, different infinity masks, or different infinity signs at aligned positions. When the NaN and infinity masks agree, identically positioned non-finite elements are excluded and the remaining finite elements are compared using the absolute tolerance $\tau$. A finite-value mismatch that exceeds this tolerance is also reported as an output inconsistency. Thus, inconsistent NaN generation or propagation is treated as part of the unified Inconsistency oracle rather than as a separate category. The normalized disagreement score in Section II-C2 guides mutation selection but does not determine whether an execution is inconsistent.

## III Evaluation

### III-A _Research Questions_

We evaluate Xamt by answering the following five research questions:

**RQ1:** What cross-library API groups does Xamt construct through execution-based validation?

**RQ2:** How does the testing scope of Xamt compare with the preliminary evaluation?

**RQ3:** How effective is Xamt in identifying cross-library discrepancies?

**RQ4:** To what extent do the detected cases complement existing API-level differential-testing designs?

**RQ5:** How do the individual components of Xamt contribute to its overall effectiveness?

For RQ1, we characterize the complete matching and execution-validation funnel over all seven target libraries. For RQ2, we characterize how the journal extension broadens the testing scope of Xamt beyond the preliminary evaluation in terms of supported libraries, matched APIs, API groups, and library combinations. For RQ3, we report validated discrepancy cases across the seven libraries, including their behavioral categories, affected APIs, and developer-report status. For RQ4, we assess complementarity through CPU–GPU replay, baseline rediscovery, and TensorScope correspondence coverage. For RQ5, we evaluate execution-based matching validation, extended input generation, variance-guided fuzzing, and the per-group testing budget.

### III-B _Experimental Setup_

**Targeted Libraries.** We evaluate seven numerical and deep learning libraries: PyTorch 2.12.0, TensorFlow 2.21.0, Keras 3.14.1 (evaluated using the tensorflow backend), JAX 0.10.1, MindSpore 2.9.0, PaddlePaddle 3.3.1, and Chainer 7.8.1. All matching and validation runs are performed on CPUs using fixed deterministic inputs.

**Testing Budget.** Unless otherwise stated, each execution-validated group is fuzzed for 60 seconds of wall-clock time, corresponding to an aggregate group-level fuzzing budget of approximately 12 hours for the 676 groups.

**Environment.** Experiments ran on Ubuntu 24.04.3 LTS with an AMD Ryzen Threadripper PRO 7985WX CPU, 502 GiB DDR5 memory, and 2 NVIDIA RTX 6000 Ada GPUs.

**Parameter Settings.** After explicit comparison of output structures and non-finite masks, aligned finite output elements are compared using an absolute tolerance of $\tau=10^{-3}$, consistent with the numerical criterion used in the preliminary evaluation. A mutation is considered improved when it increases the normalized disagreement score by at least $\Delta_{\mathrm{score}}=0.001$, and the current search is restarted after $R=20$ consecutive non-improving mutations.

### III-C _Metrics_

**Matched APIs and Groups.** Following the reporting convention of the preliminary study, we report the numbers of static candidate groups, evaluated cross-library pairs, final execution-validated groups, and matched APIs contained in the final groups.

**Code Coverage.** Code coverage has been widely adopted in software testing and recent deep learning library testing studies [10, 13, 12]. Following prior deep learning library fuzzing work, we use line coverage as the coverage metric.

**Discrepancy Cases.** Following previous works [8, 13], we report the number of distinct cases detected.

## IV Result Analysis

### IV-A _RQ1: What cross-library API groups does Xamt construct through execution-based validation?_

#### IV-A1 Matching and Validation Funnel

We first examine how the matching pipeline constructs execution-validated cross-library API groups. As shown in Table III, name normalization, alias resolution, category filtering, and parameter-role alignment produce 765 static candidate groups. These groups represent potential correspondences rather than validated functional equivalence. Xamt then enumerates and processes 20,202 cross-library API pairs. Among them, 11,591 are classified as PASS, 7,163 as SKIP, and 1,448 as REJECT. Only PASS pairs are retained as edges for group construction. Union–find over the PASS edges, followed by the group-level consistency check, produces 676 final execution-validated groups containing 2,563 matched APIs. Following the reporting convention of the preliminary study, we report both the number of matched API groups and the total number of APIs contained in these groups. A group may contain APIs from multiple libraries and may include multiple equivalent API variants; therefore, the number of matched APIs is larger than the number of groups.

TABLE III: Matching and Execution-Validation Funnel.

| **Stage**                        | **Count** |
| -------------------------------- | --------- |
| Static candidate groups          | 765       |
| Cross-library pairs validated    | 20,202    |
| PASS                             | 11,591    |
| SKIP                             | 7,163     |
| REJECT                           | 1,448     |
| Final execution-validated groups | 676       |
| Matched APIs                     | 2,563     |

#### IV-A2 Matched APIs Across Libraries

Table IV reports the number of APIs from each library retained in the final execution-validated groups. PyTorch contributes 480 matched APIs, followed by MindSpore with 441, PaddlePaddle with 431, JAX with 379, Keras with 331, TensorFlow with 293, and Chainer with 208. These counts follow the same matched-API reporting convention as the preliminary evaluation. Because the matching process does not require a designated reference library, a final group may contain APIs from any combination of at least two target libraries.

TABLE IV: Matched APIs Across the Seven Libraries.

|       | **PyTorch** | **MindSpore** | **Paddle** | **JAX** | **Keras** | **TensorFlow** | **Chainer** |
| ----- | ----------- | ------------- | ---------- | ------- | --------- | -------------- | ----------- |
| #APIs | 480         | 441           | 431        | 379     | 331       | 293            | 208         |

#### IV-A3 Composition of Execution-Validated Groups

Figure 2 shows the 25 most frequent library combinations among the 74 combinations observed in the 676 execution-validated groups. The seven rows represent MindSpore, PaddlePaddle, PyTorch, JAX, TensorFlow, Keras, and Chainer. Each column represents one exact combination of these libraries: blue dots indicate the participating libraries, vertical lines connect the libraries belonging to the same combination, and the bar above reports the number of API groups with that combination. The final groups span 74 distinct combinations of the seven target libraries. Among the 676 groups, 232 contain APIs from two libraries, while 444 contain APIs from three or more libraries. Thus, 65.7% of the final groups include at least three library implementations. Multi-library groups provide additional implementations for differential comparison, whereas two-library groups retain operations available in only a limited subset of the target libraries.

Fig. 2: Distribution of API groups across library combinations.

#### IV-A4 Effect of Execution Validation

Pairwise validation separates the 20,202 candidate pairs into three outcomes. PASS pairs provide behavioral evidence for group construction, while SKIP pairs indicate that no supported common invocation can be constructed. The 1,448 REJECT outcomes comprise 1,264 invocations that do not complete normally and 184 successful executions that produce non-equivalent outputs on the canonical validation input. We separately examine the 184 output mismatches using the same finding-retention procedure applied to fuzzing candidates. None provides sufficient evidence for retention because the differences arise from unsuitable candidate correspondences, incompatible supported domains, parameter or default semantics, or acceptable numerical variation. The PASS relationships are used to construct connected components, which are then examined by the group-level consistency check. This process produces the 676 final execution-validated groups used for subsequent fuzzing. The group-level check serves as a safeguard against non-transitive pairwise agreement. As with any input-based validation, these checks do not establish semantic equivalence over the complete input domain.

We also manually audit 50 PASS, 50 REJECT, and 50 SKIP pairs. The audit finds that 100% of the PASS pairs are semantically comparable and that 96% of the REJECT pairs are correctly excluded. Among the audited SKIP pairs, 62% are caused by unsupported invocation recipes, 30% by the absence of a common input domain, and 8% by other interface or environment limitations.

**Answer to RQ1.** Across seven libraries, Xamt constructs 676 cross-library groups that pass the configured pairwise and group-level execution checks. The final groups contain 2,563 matched APIs and span 74 library combinations. Pairwise validation produces 11,591 PASS, 7,163 SKIP, and 1,448 REJECT outcomes, and 444 groups contain APIs from at least three libraries.

### IV-B _RQ2: How does the testing scope of Xamt compare with the preliminary evaluation?_

#### IV-B1 Expansion of the Testing Scope

We compare the API-level testing scope of the preliminary and extended evaluations of Xamt. As shown in Table V, the preliminary evaluation used PyTorch as the reference library and constructed 238 cross-library groups containing 839 matched APIs across five libraries. The journal extension removes the designated-reference-library requirement, expands the target set to seven libraries, and constructs 676 execution-validated groups containing 2,563 matched APIs. These groups span 74 distinct library combinations.

TABLE V: Expansion of the API-Level Testing Scope of Xamt.

| **Evaluation** | **Libraries** | **Matched APIs** | **Groups** |
| -------------- | ------------- | ---------------- | ---------- |
| ISSRE          | 5             | 839              | 238        |
| Extended       | 7             | 2,563            | 676        |

These figures describe the expanded evaluation scope of the same approach rather than a comparison between two independent techniques.

#### IV-B2 Code Coverage

To preserve comparability with the preliminary evaluation, we report line coverage under the same aggregate testing budget of 12 hours. Table VI presents the results for the five libraries shared by both evaluations, together with the MindSpore and PaddlePaddle results included only in the journal extension.

For the five shared libraries, the extended evaluation reports consistently higher line coverage. PyTorch coverage increases from 19.97% to 25.18%, TensorFlow from 22.19% to 26.74%, Keras from 24.22% to 29.63%, JAX from 28.98% to 33.91%, and Chainer from 25.45% to 28.42%. The corresponding increases range from 2.97 to 5.41 percentage points. Across the five libraries, the average line coverage increases from 24.16% in the preliminary evaluation to 28.78% in the extended evaluation, an absolute improvement of 4.62 percentage points. The journal extension additionally reports 18.76% coverage for MindSpore and 21.53% for PaddlePaddle.

The preliminary and extended evaluations retain the same variance-guided fuzzing strategy and use the same total testing budget of 12 hours. The reported coverage improvement should therefore not be interpreted as evidence of a newly introduced search algorithm. Because the two evaluations use different library versions and API universes, the comparison reflects the combined effects of the expanded matching scope, input domain, and evaluated API set rather than the isolated contribution of any single component.

TABLE VI: Line Coverage under the Same 12-Hour Total Testing Budget.

| **Library**  | **ISSRE** | **Extended** | $\Delta$ |
| ------------ | --------- | ------------ | -------- |
| PyTorch      | 19.97%    | 25.18%       | +5.21%   |
| TensorFlow   | 22.19%    | 26.74%       | +4.55%   |
| Keras        | 24.22%    | 29.63%       | +5.41%   |
| JAX          | 28.98%    | 33.91%       | +4.93%   |
| Chainer      | 25.45%    | 28.42%       | +2.97%   |
| MindSpore    | –         | 18.76%       | –        |
| PaddlePaddle | –         | 21.53%       | –        |

**Answer to RQ2.** Under the same total testing budget of 12 hours, the journal extension broadens the evaluation of Xamt from five to seven libraries, increases the number of matched APIs from 839 to 2,563 , and increases the number of cross-library groups from 238 to 676. The resulting groups span 74 library combinations and no longer depend on a designated reference library. For the five shared libraries, the average line coverage increases from 24.16% in the preliminary evaluation to 28.78% in the extended evaluation, corresponding to an absolute improvement of 4.62 percentage points.

### IV-C _RQ3: How effective is Xamt in identifying cross-library discrepancies?_

#### IV-C1 Discrepancy Categories

We classify the independently reproduced discrepancy cases by their observed behavior: abnormal process termination or output inconsistency. As shown in Table VII, four cases trigger abnormal process termination and 68 involve output inconsistencies, including differences in output structures, shapes, non-finite masks, infinity signs, or finite values.

The four Crash cases were discovered during fuzzing and represent abnormal worker termination rather than handled API exceptions. The Inconsistency cases involve materially different outputs produced by APIs retained in the same execution-validated group.

TABLE VII: Validated Discrepancy Cases by Oracle Category.

| **Category** | **Crash** | **Inconsistency** | **Total** |
| ------------ | --------- | ----------------- | --------- |
| **#Cases**   | 4         | 68                | 72        |

Each retained case is independently reproduced before inclusion in the final results. We examine its triggering input, API semantics, and observed outputs using official API specifications and, when applicable, numerical references such as NumPy or SciPy. When no independent numerical reference is available, we report the reproducible behavioral discrepancy without treating majority behavior alone as definitive ground truth.

#### IV-C2 Developer Reporting Status

We submitted 72 developer reports for the validated discrepancies. Table VIII summarizes their current status by library. Fixed reports are included in the Confirmed column because the corresponding issues have been accepted and addressed by the developers. The replication package provides the complete list of developer-report links  (Footnote 1: `https://github.com/beanduan22/SupXamt/tree/main`).

Overall, 25 reports have been confirmed, including 23 that have already been fixed. Another 41 reports remain pending, while six have other dispositions. Pending and other reports are not treated as maintainer-confirmed defects. In particular, all 27 MindSpore reports remain pending and are therefore not counted as confirmed defects. Every retained case has nevertheless been independently reproduced and examined as described above.

TABLE VIII: Current Developer-Reporting Status of the Validated Discrepancies.

| **Library**  | **Reports** | **Confirmed** | **Fixed** | **Pending** | **Other** |
| ------------ | ----------- | ------------- | --------- | ----------- | --------- |
| PyTorch      | 7           | 5             | 5         | 0           | 2         |
| TensorFlow   | 5           | 5             | 3         | 0           | 0         |
| Keras        | 7           | 7             | 7         | 0           | 0         |
| JAX          | 12          | 7             | 7         | 1           | 4         |
| PaddlePaddle | 12          | 1             | 1         | 11          | 0         |
| Chainer      | 2           | 0             | 0         | 2           | 0         |
| MindSpore    | 27          | 0             | 0         | 27          | 0         |
| Total        | 72          | 25            | 23        | 41          | 6         |

Output inconsistency is the dominant category, accounting for 68 of the 72 cases. These cases include structural, non-finite-mask, infinity-sign, and finite-value disagreements. The four Crash cases show that the testing process can also expose abnormal process termination. Developer responses currently provide external confirmation for 25 reports, although most recently submitted reports remain pending.

#### IV-C3 Representative Fixed Cases

Here, we present three representative discrepancies that were fixed after reporting. They illustrate different implementation problems, including incorrect boundary handling, inconsistent comparison semantics, and unintended propagation of non-finite values.

⬇

1 `x``=``np``.``nextafter``(`

2 `np``.``float32``(1.0),`

3 `np``.``float32``(0.0)`

4 `)`

5 `tensorflow_result``=``tf``.``math``.``erfinv``(``x``)`

⬇

1 `output``:`

2 `TensorFlow``result``:``inf`

3 `Reference``result``:``3.8325071`

Listing 1: Incorrect Boundary Result in TensorFlow

The discrepancy in Listing 1 is triggered by the largest representable `float32` value below 1. TensorFlow returns `inf`, whereas the reference returns a finite result. This case reveals incorrect numerical handling near the boundary of the valid input domain. The issue was reported to TensorFlow and has been fixed.

⬇

1 `x``=``np``.``array``(`

2 `[``np``.``nan``,``np``.``inf``,``-``np``.``inf``],`

3 `dtype``=``np``.``float32`

4 `)`

5 `keras_result``=``keras``.``ops``.``isclose``(``x``,``x``)`

⬇

1 `output``:`

2 `Keras``result``:``[``False``False``False``]`

3 `Reference``result``:``[``False``True``True``]`

Listing 2: Incorrect Infinity Comparison in Keras

The discrepancy in Listing 2 shows that Keras incorrectly treats identical positive and negative infinities as unequal. Although `NaN` is expected to remain unequal to itself, matching infinity values should be considered equal. The issue concerns comparison semantics rather than numerical tolerance and has been fixed by the developers.

⬇

1 `c``=``np``.``array``([``np``.``nan``,``np``.``inf``,``-0.0])`

2 `r``=``np``.``array``([``np``.``nan``,``2.0,``3.0])`

3

4 `jax_result``=``jax``.``scipy``.``linalg``.``toeplitz``(``c``,``r``)`

⬇

1 `output``:`

2 `JAX``result``:`

3 `[[``nan``nan``nan``]``[``nan``nan``nan``]``[``nan``nan``nan``]]`

4 `Reference``result``:`

5 `[[``nan``2.0``3.0]``[``inf``nan``2.0]``[-0.0``inf``nan``]]`

Listing 3: Incorrect NaN Propagation in JAX

The discrepancy in Listing 3 shows that JAX propagates a local `NaN` value across the entire Toeplitz matrix. In contrast, the reference preserves the expected matrix structure and confines non-finite values to positions determined by the input vectors. This incorrect propagation behavior was reported and subsequently fixed.

These fixed cases illustrate three distinct forms of incorrect behavior: a finite boundary input producing infinity, incorrect Boolean comparison semantics for infinity values, and excessive propagation of `NaN` across an output matrix. They demonstrate that the detected discrepancies are not limited to small numerical deviations, but also include clear violations of expected API behavior.

**Answer to RQ3.** Xamt identifies 72 validated discrepancy cases, including four Crash cases and 68 output inconsistencies. Among the 72 submitted reports, 25 have been confirmed, including 23 that have been fixed; 41 remain pending and six have other dispositions.

### IV-D _RQ4: To what extent do the detected cases complement existing API-level differential-testing designs?_

We examine complementarity at three levels. First, fixed-input backend replay determines whether the triggering inputs already provide a direct CPU–GPU disagreement signal. Second, method-level rediscovery evaluates whether FreeFuzz and DeepREL can expose the same underlying defects using their own input-generation strategies and native oracle sets. Third, a correspondence-scope audit determines whether TensorScope can represent the cross-library relations witnessing the detected cases. These analyses characterize different forms of complementarity and do not establish that a defect is unreachable under every possible input or configuration.

#### IV-D1 Oracle-Level Comparison with CPU–GPU Differential Testing

We replay the fixed triggering inputs for the 60 cases included in the existing backend-replay dataset on the CPU and GPU implementations of the affected APIs whenever both backends support the input. These cases are a subset of the unified Inconsistency category. Output structures and non-finite values are processed using the same rules as the main Inconsistency oracle. All 60 replayed cases produce a cross-library disagreement. Among them, 50 support both CPU and GPU execution, but none of the fixed inputs produces an observable backend disagreement. The remaining 10 cases involve MindSpore APIs for which a compatible GPU execution is unavailable. This fixed-input replay shows that the evaluated inputs provide no signal to a CPU–GPU differential oracle; it does not establish that a complete backend-differential testing technique using its own input-generation strategy could never expose the same defects through other inputs.

#### IV-D2 Method-Level Rediscovery

We run FreeFuzz and DeepREL on the affected APIs supported by their original workflows, using their own input-generation strategies and native oracle sets. A case is considered rediscovered when a baseline-generated test exposes the same underlying defect, even through a different input or observable symptom. Two authors independently examine each candidate; unresolved root-cause attributions are classified as inconclusive.

TABLE IX: Defect-Level Rediscovery by Existing Baselines.

| **Baseline** | **Applicable** | **Rediscovered** | **Not Rediscovered** | **Inconclusive** |
| ------------ | -------------- | ---------------- | -------------------- | ---------------- |
| FreeFuzz     | 15             | 2                | 12                   | 1                |
| DeepREL      | 11             | 1                | 9                    | 1                |

As shown in Table IX, FreeFuzz rediscovered 2 of the 15 applicable defects, while DeepREL rediscovered 1 of the 11 applicable defects. The remaining applicable defects were not rediscovered under the evaluated versions and testing budgets, except for one inconclusive attribution for each baseline. Cases outside their supported frameworks, APIs, or relational-oracle scopes are treated as not applicable rather than unsuccessful rediscovery. These results indicate that Xamt complements the evaluated baselines within their supported testing scopes.

#### IV-D3 Correspondence-Scope Comparison with TensorScope

TensorScope derives directed counterpart relations from the registries and conversion handlers of eight model converters. A source API may correspond to either one destination API or an ordered composition of multiple destination APIs. Its matching scope is therefore bounded by the frameworks and conversion rules represented in the examined converter ecosystem. In contrast, Xamt does not require a converter path and constructs multi-library groups that are checked through pairwise and group-level execution before fuzzing. TensorScope covers TensorFlow, TensorFlow Lite, ONNX Runtime, MindSpore, PyTorch, and PaddlePaddle; JAX and Chainer are outside its framework matrix, and no explicit Keras API-side correspondence registry is included.

We audit the 72 independently reproduced discrepancy cases against the converter registries and handlers identified by TensorScope. For each case, we identify the API pair or pairs that actually witness the disagreement and check whether the required relation is represented directly or through an intermediate ONNX path. A case is _fully represented_ when at least one witnessing correspondence, including its required operation and parameter relation, is available; _partially represented_ when relevant operations appear but the complete witnessing correspondence is unavailable; and _not represented_ when none of its witnessing correspondences can be constructed from the examined conversion rules.

TABLE X: TensorScope Representation of the 72 Cases.

| **Representation**    | **Cases** | **Percentage** |
| --------------------- | --------- | -------------- |
| Fully represented     | 7         | 9.7%           |
| Partially represented | 22        | 30.6%          |
| Not represented       | 43        | 59.7%          |
| Total                 | 72        | 100.0%         |

As shown in Table X, only 7 of the 72 cases (9.7%) are fully represented in TensorScope’s converter-derived correspondence scope. Another 22 cases (30.6%) are partially represented, while 43 cases (59.7%) involve witnessing correspondences that cannot be constructed from the examined converter registries and handlers. Overall, 65 cases (90.3%) are not fully represented. This substantial scope difference arises from API relations involving libraries outside TensorScope’s framework matrix, explicit Keras API-side interfaces, and operations or parameter mappings absent from the examined conversion rules. This result characterizes matching applicability rather than end-to-end detection effectiveness. A fully represented case may still require a triggering input that TensorScope does not generate, whereas a not-represented case cannot be tested through the same cross-framework relation without extending its converter-derived correspondence scope.

**Answer to RQ4.** The analysis shows complementarity at three levels. None of the fixed triggering inputs of the 50 CPU–GPU-applicable cases in the backend-replay subset produces a backend-disagreement signal. FreeFuzz and DeepREL rediscover 2 of 15 and 1 of 11 applicable defects, respectively, under the evaluated configurations. In addition, only 7 of the 72 cases are fully represented in TensorScope’s converter-derived correspondence scope, while 22 are partially represented and 43 are not represented.

### IV-E _RQ5: How do the individual components of Xamt contribute to its overall effectiveness?_

TABLE XI: Component Analysis and Tolerance Sensitivity.

| **(a) Execution Validation** |                         |         |                     |
| ---------------------------- | ----------------------- | ------- | ------------------- |
| **Configuration**            | **Groups**              | **Raw** | **Raw/100 Groups**  |
| Full Xamt                    | 676                     | 109     | 16.1                |
| w/o Execution Validation     | 765                     | 194     | 25.4                |
| **(b) Input Generation**     |                         |         |                     |
| **Configuration**            | **Avg. Coverage**       | **Raw** | **Reference Cases** |
| Full Xamt                    | 26.31%                  | 109     | 72/72               |
| w/o Extended Inputs          | 25.63%                  | 78      | 50/72               |
| Random Mutation              | 24.47%                  | 73      | 47/72               |
| **(c) Oracle Tolerance**     |                         |         |                     |
| **Tolerance**                | **Inconsistency Cases** |         | **Change**          |
| $10^{-4}$                    | 68                      |         | 0                   |
| $10^{-3}$                    | 68                      |         | –                   |
| $10^{-2}$                    | 60                      |         | -8                  |

For the component analyses in RQ5, each tested API group receives the same wall-clock budget of 60 seconds. This per-group budget controls the testing opportunity assigned to each group across configurations. Because different configurations may contain different numbers of groups, their aggregate runtimes may differ.

#### IV-E1 Contribution of Execution-Based Matching Validation

We examine whether execution-based validation reduces unsuitable API correspondences supplied to fuzzing. The full configuration applies pairwise execution validation and the group-level consistency check, producing 676 execution-validated groups. The ablated configuration skips both validation stages and directly tests all 765 static candidate groups. Both configurations use the same extended input generation, variance-guided fuzzing, test oracles, and per-group budget of 60 seconds. As shown in Table XI, the full configuration produces 109 raw discrepancy candidates, corresponding to 16.1 candidates per 100 tested groups. Without execution validation, the number increases to 194, or 25.4 candidates per 100 groups. Execution validation therefore reduces the density of downstream candidates requiring reproduction and examination by filtering unsuitable correspondences before fuzzing. This analysis evaluates its candidate-filtering role rather than its effect on the final retained-case set.

#### IV-E2 Contribution of Extended Input Generation

We evaluate the contribution of boundary and non-finite inputs by retaining the same execution-validated groups, variance-guided search, mutation operators, test oracles, initial seeds, and 60-second per-group budget, while restricting input generation and mutation to ordinary finite values. We use the 72 discrepancy cases identified by the full configuration as a fixed reference set and report how many of their triggering conditions are reached under each ablated configuration. As shown in Table XI, removing extended inputs decreases the average line coverage from 26.31% to 25.63% and reaches 50 of the 72 reference cases. Among the 22 cases not reached, 20 require boundary or non-finite triggering values, while the remaining two are not reached within the testing budget. These results show that extended inputs primarily improve the exploration of boundary and non-finite behaviors.

#### IV-E3 Contribution of Variance-Guided Fuzzing

We compare variance-guided fuzzing with random mutation. The Random Mutation configuration uses the same execution-validated groups, initial seeds, complete input domain, mutation operators, test oracles, and 60-second per-group budget. It differs only in that structurally valid mutations are explored without prioritization based on the normalized disagreement score. As shown in Table XI, random mutation achieves an average line coverage of 24.47% and reaches 47 of the 72 reference cases, compared with 26.31% and 72 cases for the full configuration. These results indicate that the disagreement-guided strategy improves both code exploration and the ability to reach the triggering conditions of the reference cases.

#### IV-E4 Sensitivity to the Oracle Tolerance

We replay the fixed triggering inputs of the 68 Inconsistency cases using the absolute tolerance $\tau\in\{10^{-4},10^{-3},10^{-2}\}$, where $10^{-3}$ is the default value used in the main evaluation. This analysis changes only the finite-output comparison threshold and does not rerun the fuzzing process. Mask-level and infinity-sign discrepancies are independent of the finite-value tolerance. As shown in Table XI, all 68 cases remain classified as inconsistencies at $10^{-4}$ and the default $10^{-3}$, while 60 cases remain at $10^{-2}$. Thus, 88.2% of the cases remain detectable under the most permissive evaluated tolerance, indicating that most findings are not artifacts of a narrowly selected threshold.

$30$

$60$

$120$

$25.75$

$26$

$26.25$

$26.5$

Budget per Group (s)

Line Coverage (%)

Fig. 3: Sensitivity of total testing budget.

#### IV-E5 Sensitivity to the Testing Budget

We compare three per-group testing budgets: 30, 60, and 120 seconds. Fig. 3 shows that the line coverage increases from 25.75% at 30 seconds to 26.31% at 60 seconds and 26.41% at 120 seconds. Increasing the budget from 30 to 60 seconds adds 0.56 percentage points, whereas increasing it from 60 to 120 seconds adds only 0.10 percentage points. We therefore use 60 seconds per group as the default budget.

**Answer to RQ5.** Execution validation reduces the density of raw discrepancy candidates from 25.4 to 16.1 per 100 tested groups. Under the same 60-second per-group budget, the full configuration achieves an average line coverage of 26.31%, compared with 25.63% without extended inputs and 24.47% under random mutation. Without extended inputs and under random mutation, 50 and 47 of the 72 reference cases are reached, respectively. The budget analysis shows that coverage largely stabilizes beyond 60 seconds per group.

## V Related Work

### V-A _Testing Deep Learning Libraries_

The reliability of deep learning libraries has been studied through testing, program analysis, differential execution, and fuzzing [15, 16, 17, 18, 19, 20, 21]. Existing testing techniques target different abstraction levels, including complete deep learning models [22], compiler and backend implementations [23], computational graphs [24], and individual library APIs [25]. Our work focuses on API-level testing, but is also related to model-level and cross-framework differential testing.

Model-level testing generates or mutates complete neural networks and observes their execution across libraries, backends, or configurations. CRADLE [26] detects inconsistencies by executing existing models through different deep learning libraries. LEMON [11] and AUDEE [9] improve model diversity by mutating seed models and their inputs, while Muffin [10] generates models through a top-down construction process. NNSmith [27] combines symbolic constraint solving with gradient-guided search to synthesize executable models.

These techniques exercise interactions among multiple operators and can expose model-level failures. However, a generated model must maintain compatible tensor shapes, types, and operator dependencies, which may limit direct exploration of the input domains of individual APIs. In contrast, API-level testing can target a specific operation and systematically vary its arguments without embedding it in a complete model.

### V-B _API-Level Fuzzing_

API-level fuzzing directly generates inputs for individual library APIs. FreeFuzz [12] mines valid API invocations from open-source programs and mutates the observed inputs to expose unexpected behavior. DocTer [8] extracts input constraints from API documentation and generates constraint-aware tests, particularly for crash detection. DeepREL [25] identifies related APIs within a library and uses relational and automatic-differentiation properties as test oracles.

Recent approaches further employ large language models to generate executable test programs. TitanFuzz [13] uses a language model to generate and mutate deep learning programs while preserving API dependencies and input constraints. FuzzGPT [28] reuses patterns from historical bug-triggering programs to generate tests that exercise uncommon behaviors [29, 30]. These approaches improve input and program diversity, but generally test APIs using intra-library properties, exceptions, backend differences, or execution relations rather than systematically comparing implemented equivalents across multiple libraries.

Many deep learning library testing techniques use intra-library differential oracles, including comparisons between CPU and GPU executions. Such comparisons are effective when a defect manifests differently across hardware backends, but provide no disagreement signal when an implementation produces the same divergent result on both devices. In RQ4, we replay the fixed Xamt triggering inputs under a CPU–GPU differential oracle. None of the 50 applicable output inconsistencies produces an observable backend disagreement, showing that these cross-library discrepancies are not exposed by CPU–GPU comparison under the evaluated configurations.

### V-C _Cross-Framework Differential Testing_

Cross-framework differential testing compares independently implemented operations that are expected to provide equivalent functionality. It complements intra-library testing by providing additional implementations as behavioral references. The central challenge is constructing comparable API groups and translating a shared logical input into compatible library-specific invocations. TensorScope [31] extracts directed counterpart relations and parameter mappings from model-converter registries and handlers. A source API may correspond to either one destination API or an ordered composition of multiple destination APIs. Its correspondence scope is therefore bounded by the frameworks and conversion rules represented in the examined converter ecosystem. In contrast, Xamt does not require a converter path and retains multi-library correspondences after pairwise and group-level execution validation. RQ4 quantitatively examines the extent to which the witnessing relations of the Xamt cases are represented by TensorScope’s converter-derived scope.

## VI Threats to Validity

**Internal Validity.** Errors in API aliases, parameter-role mappings, invocation recipes, or library-specific adapters may incorrectly include or exclude API correspondences. We mitigate this threat by checking the curated mappings against official documentation, testing representative operation categories, and validating supported correspondences through execution on shared logical inputs. Nevertheless, execution validation is input-dependent: each supported pair is checked using one deterministic operation-specific ordinary input and is therefore not proven equivalent over the complete input domain. Fuzzing results may also be affected by randomness and library-level nondeterminism. In a post-hoc audit, we re-executed 100 sampled groups on a second ordinary validation input: 100 remained mutually consistent. We fix random seeds and use deterministic CPU execution whenever possible, but a finite testing budget cannot guarantee that every reachable discrepancy is exposed. The comparison in RQ2 uses the same aggregate 12-hour budget as the preliminary evaluation, whereas the component analyses in RQ5 use the same 60-second per-group budget. Finally, the cross-library oracles identify observable disagreements but do not independently determine which implementation is incorrect.

**External Validity.** Our evaluation covers seven libraries and may not generalize to other libraries, versions, namespaces, hardware backends, or programming languages. The evaluated API set is limited to public callable objects in the configured namespaces, and some APIs cannot be tested because no cross-library counterpart or supported common invocation can be constructed. The findings are also specific to the evaluated software versions and environment. In addition, Keras is evaluated using the TensorFlow backend, so the corresponding implementations are not fully independent. Extending the invocation recipes, validation inputs, target libraries, Keras backends, and hardware environments would improve generalizability.

## VII Conclusion

This paper presents Xamt, a cross-framework differential fuzzing approach for deep learning library APIs. Xamt constructs candidate API correspondences through explicit API aliases and parameter-role normalization, retains supported correspondences after pairwise and group-level execution validation, and applies variance-guided fuzzing over ordinary, boundary, and non-finite inputs. Across seven libraries, Xamt constructs 676 execution-validated groups containing 2,563 API members. The evaluation retains 72 distinct discrepancy cases, including four involving abnormal process termination and 68 involving output inconsistencies. Among the 72 submitted reports, 25 have been confirmed, including 23 that have been fixed. The results demonstrate that cross-library comparison exposes API-level discrepancies that provide no CPU–GPU disagreement signal under the evaluated fixed inputs and configurations.

## References

[1] Q. Rao and J. Frtunikj (2018) Deep learning for self-driving cars: chances and challenges. In Proceedings of the 1st international workshop on software engineering for AI in autonomous systems, pp. 35–38.
[2] D. Bogdoll, M. Nitsche, and J. M. Zöllner (2022) Anomaly detection in autonomous driving: a survey. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 4488–4499.
[3] R. Miotto, F. Wang, S. Wang, X. Jiang, and J. T. Dudley (2018) Deep learning for healthcare: review, opportunities and challenges. Briefings in bioinformatics 19 (6), pp. 1236–1246.
[4] M. Arabahmadi, R. Farahbakhsh, and J. Rezazadeh (2022) Deep learning for smart healthcare—a survey on brain tumor detection from medical imaging. Sensors 22 (5), pp. 1960.
[5] J. B. Heaton, N. G. Polson, and J. H. Witte (2017) Deep learning for finance: deep portfolios. Applied Stochastic Models in Business and Industry 33 (1), pp. 3–12.
[6] Y. Venkateswarlu, K. Baskar, A. Wongchai, V. Gauri Shankar, C. Paolo Martel Carranza, J. L. A. Gonzáles, and A. Murali Dharan (2022) An efficient outlier detection with deep learning-based financial crisis prediction model in big data environment. Computational Intelligence and Neuroscience 2022.
[7] J. Li, B. Zhao, and C. Zhang (2018) Fuzzing: a survey. Cybersecurity 1 (1), pp. 1–13.
[8] D. Xie, Y. Li, M. Kim, H. V. Pham, L. Tan, X. Zhang, and M. W. Godfrey (2022) DocTer: documentation-guided fuzzing for testing deep learning api functions. In Proceedings of the 31st ACM SIGSOFT International Symposium on Software Testing and Analysis, pp. 176–188.
[9] Q. Guo, X. Xie, Y. Li, X. Zhang, Y. Liu, X. Li, and C. Shen (2020) Audee: automated testing for deep learning frameworks. In Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering, pp. 486–498.
[10] J. Gu, X. Luo, Y. Zhou, and X. Wang (2022) Muffin: testing deep learning libraries via neural architecture fuzzing. In Proceedings of the 44th International Conference on Software Engineering, pp. 1418–1430.
[11] Z. Wang, M. Yan, J. Chen, S. Liu, and D. Zhang (2020) Deep learning library testing via effective model generation. In Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering, pp. 788–799.
[12] A. Wei, Y. Deng, C. Yang, and L. Zhang (2022) Free lunch for testing: fuzzing deep-learning libraries from open source. In Proceedings of the 44th International Conference on Software Engineering, pp. 995–1007.
[13] Y. Deng, C. S. Xia, H. Peng, C. Yang, and L. Zhang (2023) Large language models are zero-shot fuzzers: fuzzing deep-learning libraries via large language models. In Proceedings of the 32nd ACM SIGSOFT international symposium on software testing and analysis, pp. 423–435.
[14] B. Duan, R. Dong, N. Dong, D. D. Kim, and G. Yang (2025) XAMT: cross-framework api matching for testing deep learning libraries. In 2025 IEEE 36th International Symposium on Software Reliability Engineering (ISSRE), Vol. , pp. 191–202. External Links:
[15] G. Yang, R. Qiu, S. Khurshid, C. S. Păsăreanu, and J. Wen (2019) A synergistic approach to improving symbolic execution using test ranges. Innovations in Systems and Software Engineering 15, pp. 325–342.
[16] G. Yang, A. Filieri, M. Borges, D. Clun, and J. Wen (2019) Advances in symbolic execution. Advances in Computers 113, pp. 225–287.
[17] Q. Yang, M. Li, Q. Wang, G. Yang, J. Zhai, J. Li, L. Hou, and Y. Yang (2007) An algebraic approach for managing inconsistencies in software processes. In International Conference on Software Process, pp. 121–133.
[18] Q. Yi and G. Yang (2022) Feedback-driven incremental symbolic execution. In 2022 IEEE 33rd International Symposium on Software Reliability Engineering (ISSRE), pp. 505–516.
[19] T. Mahmud, M. Che, and G. Yang (2022) ACID: an api compatibility issue detector for android apps. In Proceedings of the ACM/IEEE 44th International Conference on Software Engineering: Companion Proceedings, pp. 1–5.
[20] Q. Yi, J. Wen, and G. Yang (2020) Summary-guided incremental symbolic execution. In Proceedings of the ACM/IEEE 42nd International Conference on Software Engineering: Companion Proceedings, pp. 310–311.
[21] M. Wu, L. Jiang, J. Xiang, Y. Zhang, G. Yang, H. Ma, S. Nie, S. Wu, H. Cui, and L. Zhang (2022) Evaluating and improving neural program-smoothing-based fuzzing. In Proceedings of the 44th International Conference on Software Engineering, pp. 847–858.
[22] N. Christou, D. Jin, V. Atlidakis, B. Ray, and V. P. Kemerlis (2023) $\{$ivysyn$\}$: Automated vulnerability discovery in deep learning frameworks. In 32nd USENIX Security Symposium (USENIX Security 23), pp. 2383–2400.
[23] D. Xiao, Z. Liu, Y. Yuan, Q. Pang, and S. Wang (2022) Metamorphic testing of deep learning compilers. Proceedings of the ACM on Measurement and Analysis of Computing Systems 6 (1), pp. 1–28.
[24] J. Wang, T. Lutellier, S. Qian, H. V. Pham, and L. Tan (2022) EAGLE: creating equivalent graphs to test deep learning libraries. In Proceedings of the 44th International Conference on Software Engineering, pp. 798–810.
[25] Y. Deng, C. Yang, A. Wei, and L. Zhang (2022) Fuzzing deep-learning libraries via automated relational api inference. In Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering, pp. 44–56.
[26] H. V. Pham, T. Lutellier, W. Qi, and L. Tan (2019) CRADLE: cross-backend validation to detect and localize bugs in deep learning libraries. In 2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE), pp. 1027–1038.
[27] J. Liu, J. Lin, F. Ruffy, C. Tan, J. Li, A. Panda, and L. Zhang (2023) Nnsmith: generating diverse and valid test cases for deep learning compilers. In Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2, pp. 530–543.
[28] Y. Deng, C. S. Xia, C. Yang, S. D. Zhang, S. Yang, and L. Zhang (2023) Large language models are edge-case fuzzers: testing deep learning libraries via fuzzgpt. arXiv preprint arXiv:2304.02014.
[29] J. Chen, G. Wang, D. Hao, Y. Xiong, H. Zhang, and L. Zhang (2019) History-guided configuration diversification for compiler test-program generation. In 2019 34th IEEE/ACM International Conference on Automated Software Engineering (ASE), pp. 305–316.
[30] C. Holler, K. Herzig, and A. Zeller (2012) Fuzzing with code fragments. In 21st USENIX Security Symposium (USENIX Security 12), pp. 445–458.
[31] Z. Deng, G. Meng, K. Chen, T. Liu, L. Xiang, and C. Chen (2023) Differential testing of cross deep learning framework $\{$apis$\}$: revealing inconsistencies and vulnerabilities. In 32nd USENIX Security Symposium (USENIX Security 23), pp. 7393–7410.
