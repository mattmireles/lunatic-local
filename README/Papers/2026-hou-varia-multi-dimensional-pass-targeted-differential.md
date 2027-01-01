# Varia: Multi-Dimensional and Pass-Targeted Differential Testing of Machine Learning Compilers

> **Paper metadata**
>
> - **Authors:** Chenxi Hou, Zhihao Yao, Hui Peng
> - **Published:** 2026-12-20
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.32772v1`
> - **Source URL:** https://arxiv.org/abs/2612.32772v1
> - **Edition:** arxiv:2612.32772v1
> - **Ingest source:** `README/Papers/pdfs/2026-hou-varia-multi-dimensional-pass-targeted-differential.pdf`
> - **PDF SHA-256:** `4b07500450149824504a1640a498af286048b6f96d2a6504296955dd303f63f7`
> - **HTML SHA-256:** `74c43e6ea937bb6ad59333cabca571e69a72d621c0961fe5465e3fa12ba2940a`
> - **Evidence Digest:** `f4cf4c1d22c6669f06e76322aa2e96f7d231936de4c4e1c33ebd73340602cb8a`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers](./2022-liu-nnsmith-generating-diverse-valid-test-cases.md) — cited in references (DOI 10.1145/3575693.3575707)
- **Papers:** [Coverage-Guided Tensor Compiler Fuzzing with Joint IR-Pass Mutation](./2022-liu-coverage-guided-tensor-compiler-fuzzing-joint.md) — cited in references (DOI 10.1145/3527317)
- **Papers:** [Fuzzing Deep Learning Compilers with HirGen](./2023-ma-fuzzing-deep-learning-compilers-hirgen.md) — cited in references (DOI 10.1145/3597926.3598053)
- **Papers:** [DESIL: Detecting Silent Bugs in MLIR Compiler Infrastructure](./2025-suo-desil-detecting-silent-bugs-mlir-compiler.md) — cited in references (DOI 10.1145/3763161)
- **Papers:** [WhiteFox: White-Box Compiler Fuzzing Empowered by Large Language Models](./2024-yang-whitefox-white-box-compiler-fuzzing-empowered.md) — cited in references (DOI 10.1145/3689736)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

Journal: PACMSE7

## Abstract.

Machine learning compilers must preserve program behavior across sequences of graph transformations and device-specific transformations. Testing these transformations requires inputs that satisfy their triggering conditions, survive earlier lowering steps, and expose failures when embedded in larger computations. We present Varia, a white-box, pass-targeted differential testing approach instantiated for XLA. Varia generates programs in StableHLO, a portable compiler interface that closely mirrors XLA’s internal HLO optimization pipeline. It combines snippets lifted from pass unit tests with snippets generated from source-derived requirements, and composes them through insertion, signature extension, and chaining. Our configuration-aware execution exercises option-gated passes, while differential checks compare StableHLO and explicitly translated HLO across CPU, CUDA, and XLA’s interpreter, supplemented by compile-only checks. With a budget of 32,200 computation graphs per configuration, Varia covers up to 204,950 XLA source lines and triggers 138 of the 161 target passes (85.7%). Under matched language-model configurations, Varia achieves up to 63.8% higher line coverage and triggers up to 53 more passes than WhiteFox, a source-guided LLM-based fuzzer. Compared with NNSmith, a constraint-based graph generator, it achieves up to 79.0% higher line coverage and triggers up to 78 more passes. Across the project, Varia found 58 unique XLA program failures and identified 51 transformation passes that caused numerical discrepancies. Eight program failures involved memory-safety issues, including heap use-after-free and out-of-bounds reads and writes. We have responsibly disclosed these findings to Google. These results highlight the value of testing translation, transformation passes, and backend execution together to improve ML compiler reliability and security.

###### Keywords:

compiler testing, machine learning compilers, XLA, StableHLO, differential testing, graph synthesis

## 1. Introduction

Machine learning (ML) compilers translate tensor programs into efficient implementations for CPUs, GPUs, and other accelerators. Their optimizations determine how operators are lowered to device code through a sequence of transformation passes, including algebraic simplification, fusion, and scheduling. A defect in this process may reject a valid model, crash the compiler or executable, or silently change its result. These failures can compromise the correctness of both model training and inference, even when the model implementation itself is correct (Jiang et al., 2025; Liu et al., 2023). XLA is a particularly important compilation infrastructure shared across multiple ML frameworks (OpenXLA, 2024; OpenXLA, 2026a), including JAX (JAX, 2026), TensorFlow (OpenXLA, 2025), and PyTorch via PyTorch/XLA (PyTorch/XLA, 2026).

Generating valid computation graphs is an necessary first step toward testing an ML compiler. Tools such as NNSmith (Liu et al., 2023) and GenCoG (Wang et al., 2023) encode operator constraints to construct graphs that reach compilation. Validity alone, however, does not ensure that a graph exercises a particular optimization. A pass may require a specific combination of operations, tensor shapes, attributes, and uses of intermediate values. Earlier passes may remove that combination before the target pass sees it. Testing optimization logic therefore requires control over both the triggering pattern and the context in which it reaches the compiler.

Recent work addresses this problem from two directions. WhiteFox (Yang et al., 2024) uses large language models (LLMs) to derive triggering requirements from optimization source code and generate programs satisfying these requirements. OATest (Shen et al., 2026) extracts optimization-aware patterns from compiler tests and repeatedly composes them into seed graphs. Both approaches provide valuable sources of pass-relevant inputs, but applying these ideas to XLA raises three fundamental challenges.

First, the choice of fuzzing entry point affects which inputs can reach the optimization pipeline. For example, when fuzzing starts from a frontend framework, its internal implementation may not support expressing every legal compiler input, and its internal checks may prevent the fuzzer from uncovering bugs in the compiler. Generating StableHLO snippets directly avoids these frontend-specific constraints and reduces dependence on frontend lowering while retaining StableHLO-to-HLO translation under test. StableHLO also provides a common interface for multiple frontends. Conversely, generating XLA’s internal HLO directly omits this shared input interface and its translation logic. Second, neither source-derived generation nor test reuse is sufficient by itself. LLMs may fail to produce valid triggering programs; the generated programs may require specialized execution conditions or lose a triggering pattern when translated. Pass unit tests contain pass-triggering patterns, but these patterns are written in XLA’s internal IR. Reusing them at the shared-IR level requires lifting and canonicalization, which per our study, reduce pass coverage from 138 to 124. Third, reaching a pass is only part of the testing problem. Its behavior depends on the computation graph pattern and enabled compiler options, and testing a single path may miss bugs that are only triggered along a particular representation path, on a specific backend, or under certain execution flags.

We propose Varia, a white-box, LLM-assisted, pass-targeted differential testing approach that addresses these challenges together. We distinguish a _shared IR_, a compiler input representation used by multiple frontends, from an _internal IR_, the compiler-specific representation transformed by optimization passes. Choosing a suitable shared IR as the fuzzing entry point preserves a realistic compiler input path while remaining close to the optimization pipeline. In the XLA instantiation, StableHLO is the shared IR, and HLO is the internal IR. Because transformation passes operate on HLO while realistic inputs enter through StableHLO, Varia lifts developer-written HLO test patterns into StableHLO. This makes the triggering patterns reusable and exercises translation in both directions: lifting translates HLO to StableHLO, while fuzzing the computation graph translates StableHLO to HLO.

Varia builds a dual-source snippet corpus from pass unit tests and LLM-generated StableHLO programs. It keeps only snippets that compile and execute successfully and trigger their target passes after lowering to HLO. It then uses three composition modes for stitching snippets into seed graphs, other snippets, or previously composed programs, depending on how a snippet consumes and produces values. For insertion, type-aware pairing selects a base with a tensor value compatible with a snippet input. Random pairing is used either when no match is found or when it is chosen independently to explore more combinations. Type conversions and shape adaptations help connect values with incompatible types or shapes. Varia further uses _configuration-aware pass activation_ to enable the compiler options required by target passes. It alternates between mutually exclusive options across iterations so that competing optimization paths can be tested. Finally, Varia uses a _multi-dimensional differential test oracle_ to compare executions of the same composed program across its shared and internal IR representations and supported backends. Additional compile-only checks separate compilation outcomes from execution outcomes. The oracle records crashes, differences in success or failure, and output discrepancies, together with the test inputs, logs, and outputs needed for diagnosis.

Our evaluation compares Varia with NNSmith (Liu et al., 2023) and a WhiteFox (Yang et al., 2024) configuration targeting the same 161-pass catalog. At a common budget of 32,200 graphs per configuration, Varia triggers up to 138 of the 161 target passes (85.7%). Under matched LLM configurations, we achieves up to 63.8% higher XLA line coverage and triggers up to 53 more passes than WhiteFox. Compared with NNSmith, we achieves up to 79.0% higher line coverage and triggers up to 78 more passes.

Across the project, Varia found 58 unique XLA program failures and identified 51 transformation passes that caused numerical discrepancies. Eight program failures involved memory-safety issues, including heap use-after-free and out-of-bounds reads and writes. We have responsibly disclosed these findings to Google through the XLA GitHub issue tracker. At the time of writing, 13 issues related to program failures had been marked as fixed.

Our work makes the following contributions:

- •

To the best of our knowledge, the first pass-targeted XLA testing approach that generates and stitches programs directly in StableHLO while also testing their translation to HLO.

- •

A dual-source snippet corpus that lifts developer-written HLO pass tests into StableHLO and complements them with source-guided LLM generation, validating pass activation after translation.

- •

Diversified graph stitching that varies base selection, snippet wrapping, and composition mode to exercise pass-triggering patterns in different contexts.

- •

Configuration-aware pass activation that exercises option-gated and mutually exclusive transformation paths.

- •

A multi-dimensional differential oracle that compares results across representations and backends and checks compilation separately from execution.

- •

Across the project, Varia finds 58 previously unknown unique XLA program failures and 51 transformation passes causing numerical discrepancies; 8 program failures involve memory-safety issues.

## 2. Background and Motivation

### 2.1. XLA’s Compilation Boundary

StableHLO defines a versioned tensor operation set and serves as a portability layer between ML frameworks and compilers (OpenXLA, 2026a). It is supported by multiple ML frameworks such as JAX, TensorFlow, and PyTorch, as well as compilers such as XLA and IREE (OpenXLA, 2026a; IREE, 2019).

Its operations include tensor reshaping, reductions, and structured control flow. XLA imports these programs into HLO, applies target-independent and backend-specific transformations, and generates executable code (OpenXLA, 2024). StableHLO and HLO are related representations, but internal HLO can carry implementation-specific structure and metadata that do not have a direct StableHLO counterpart.

A StableHLO module contains functions and operations whose operands and results are in static single assignment (SSA) form. Tensor types specify element types, ranks, and dimensions, and a valid composition must preserve these types, resolve symbols, and respect SSA dominance and scoping rules. Operations with nested regions impose additional constraints. For example, a reduction body has a prescribed signature and semantic requirements on how values are combined. Passing an IR verifier indicates structural well-formedness, but it does not establish every value-dependent precondition or numerical property (OpenXLA, 2026b).

### 2.2. Pass Invocation and Pass Activation

An optimization pipeline may invoke a pass on many inputs without applying its transformation. We distinguish _invocation_, meaning that control reaches the pass, from _activation_, meaning that the pass reports a change to the module. The latter is the operational definition of a triggered pass in this work. It is stronger than invocation coverage, although it does not show that every rewrite rule inside the pass has been exercised.

A target pass activates only when its required pattern survives lowering to the internal IR and earlier transformations in the composed program, and when the compiler configuration enables that pass. Activation in an isolated unit test therefore does not guarantee activation after composition or under a different configuration.

OATest extracts patterns from compiler tests and inserts them into new graph contexts, but reports that some synthesized tests fail to trigger their target optimizations after random pattern insertion (Shen et al., 2026). WhiteFox derives input requirements from optimization source code and uses runtime feedback to guide generation (Yang et al., 2024). For its TensorFlow-XLA tests, HLO-level triggering requirements must be expressed through frontend operations and survive frontend lowering. Passing frontend checks alone therefore does not establish target-pass activation. For Varia, these dependencies motivate validating actual module changes in the compilation pipeline and enabling the compiler options required by the target passes.

### 2.3. Reaching Target Passes

Consider a snippet containing a tensor reshape followed by a reduction, and a base program containing intermediate tensors of several shapes. Inlining the snippet at a compatible edge can expose its operations to surrounding simplification and fusion. Placing the same operations in a called function first exposes a procedure interface, and appending their results to the return makes them observable through a different use structure. If an earlier transformation folds the reduction or removes its unused result, the intended pass may no longer activate. If the relevant backend transformation is option-gated, changing graph structure alone cannot enable it.

Dynamic analysis of the compiler may trigger these conditions, since test generation can supply inputs where such examples are absent or do not survive translation. OATest extracts optimization patterns from compiler tests and places them in new graph contexts to exercise optimization interactions (Shen et al., 2026). In Varia, the main challenge is reaching internal HLO optimizations through the shared StableHLO interface. A triggering pattern must survive translation and preceding transformations, remain effective in the composed graph, and be tested under a configuration that enables the target pass.

### 2.4. Detecting Inconsistent Behavior

Connecting a snippet to a base program can change the computation, so the base program’s output cannot serve as the expected output of the composed program. This motivates us to compare executions of the _same composed program_ across StableHLO and translated HLO, and across CPU, GPU, and interpreter backends. We record compilation and execution crashes, differences in success or failure, and numerical differences beyond the tolerances.

## 3. Design

**1  Dual-source snippet corpus construction**

Pass unit tests

Pass source code

**Extract and lift**

HLO tests to StableHLO

**LLM generation**

Analyze requirements

generate StableHLO

**Replay**

check execution and pass activation

**Snippet corpus**

repair with compiler errors and activation status

**2  Diversified graph stitching**

**Base**

seed, snippet, or merged-corpus graph

**+**

**Snippet**

from the corpus

**Stitch (Fig. 2) + MLIR verification**

insert / extend / chain; inline or function call

corpus expansion: keep unique stitched graphs

**3  Multi-dimensional differential test oracle**

**StableHLO**

**HLO**

explicit translation

$\rightarrow$_failure_

**Configuration-aware pass activation**

normal options on; conflict options alternate

Execute: CPU / CUDA / interpreter

for both representations

Compile only: HLO on CPU / GPU

$\rightarrow$ _failure_

**Compare results**

$\rightarrow$ _mismatch_

Figure 1. Overview of Varia.

As shown in Figure 1, Varia’s testing pipeline involves building a corpus of pass-associated snippets, stitching them into larger programs, and checking the resulting programs with a multi-dimensional differential oracle. We describe each stage in the following subsections.

### 3.1. Key Concepts

- •

_Shared IR_: the representation in which Varia generates and stitches programs. It provides a common interface for computation graphs originating from different frontend frameworks, such as JAX, TensorFlow, and PyTorch. A compiler accepts this representation and lowers it to its internal IR. The choice of shared IR depends on the specific compiler; for XLA, the shared IR is StableHLO.

- •

_Internal IR_: the compiler-specific representation analyzed and transformed by the transformation passes. It is produced by lowering the Shared IR. For example, the internal IR of XLA is HLO, which is lowered from StableHLO.

- •

_Snippet_: a small, valid computation graph represented in the shared IR and crafted to trigger a specific transformation pass. Our snippets come from two sources: those extracted from the compiler’s pass unit tests and those generated by an LLM.

- •

_Seed_: a larger, valid computation graph produced by a model generator and represented in the shared IR.

- •

_Merged corpus_: a pool of composed programs that grows during a run. Each unique computation graph produced by stitching is added to it and may be reused as a base in later iterations.

- •

_Base_: the computation graph into which a snippet is stitched in a given composition. A base may be a seed, a snippet, or a program from the merged corpus.

### 3.2. Dual-Source Snippet Corpus Construction

To obtain computation graphs in the shared IR that trigger transformation passes, Varia constructs its snippet corpus from two complementary sources: _Unit Test Snippet Extraction_ and _LLM-Generated Snippets_. Unlike prior approaches that use a single primary source of pass-relevant patterns (Yang et al., 2024; Shen et al., 2026), these two paths cover complementary failure cases and reduce the dependence on any one source of pass-triggering computation graphs.

#### 3.2.1. Unit Test Snippet Extraction

The first source of the snippet corpus is the compiler’s transformation pass unit tests, which contain pass-relevant computation graph patterns written in the internal IR. For XLA, these computation graph patterns are written in HLO. These computation graphs are designed to trigger the specific pass and are an ideal source of snippets. Directly using them for composition is not feasible because they are represented in the compiler-specific internal IR, while Varia operates on the shared IR, which is also used to represent frontend-generated inputs to the compiler. Therefore, Varia lifts these computation graphs into the shared IR.

To obtain these snippets, Varia extracts these computation graphs from the unit tests and lifts them into the shared IR using the compiler’s translation tool. The lifted snippets are then canonicalized and validated to ensure that they remain valid and trigger the targeted pass after translation. If no compiler translation tool is available for the internal IR, lifting is unsupported or fails, or the lifted snippet is not executable, Varia filters out the snippet and does not include it in the corpus. Importantly, the lifting process can also expose failures, such as when a graph executes successfully before lifting but fails to execute afterward due to errors introduced during lifting.

Canonicalization is required because the translation tool may produce shared IR containing deprecated operations or dialects. Some operations cannot be lifted directly. For example, the StableHLO lifted by XLA’s translation tool may contain operations that belong to the deprecated MLIR-HLO (MHLO) dialect. Varia filters out such snippets as part of canonicalization because snippets in the corpus should be inputs that frontends can generate.

Therefore, extraction leaves several gaps. For example, a translation tool may be unavailable, a pass may have no associated test cases, a captured module may not be independently executable, or the lift may discard information needed by the optimization. These gaps motivate us to supplement the unit-test-derived corpus with a second source of pass-targeting snippets generated by an LLM.

#### 3.2.2. LLM-Generated Snippets

For each pass, an analysis stage reads the implementation and summarizes its triggering requirements. An LLM-based generation stage uses that summary to produce a Shared IR (i.e., StableHLO) module directly. Each candidate is compiled and executed, and is accepted only if it passes verification and actually triggers the targeted pass. Error-guided input mutation has been shown to improve fuzzing efficiency (Peng et al., 2023). Varia returns compiler errors to the model in a repair prompt containing the previous candidate and diagnostic information, and the model then revises the snippet until it succeeds or an attempt budget is exhausted.

The two paths have complementary advantages. Unit-test extraction reuses developer-written, high-confidence triggering patterns at low generation cost, but it depends on both test availability and a successful lift. LLM generation produces snippets directly in the Shared IR and therefore provides an alternative when a pass has no unit test, an extracted test is not executable, the lift fails, or the triggering condition is lost during lifting. Direct generation still passes through the compiler’s normal lowering path, so Varia verifies that the generated program reaches and triggers the target pass. Combining their validated outputs yields a _dual-source_ corpus that combines the fidelity of test reuse with the reach and adaptability of LLM generation.

### 3.3. Diversified Graph Stitching

Varia varies three axes during composition: the base, snippet wrapping, and the composition mode, extending source-guided generation for individual optimizations (Yang et al., 2024) with explicit snippet composition. Embedding each snippet into a larger context lets several transformation passes interact and diversifies graph structure.

OATest demonstrates the effectiveness of composing optimization patterns into seed contexts, using compatible-value reuse or newly created bridge nodes to connect patterns and contexts (Shen et al., 2026). Varia explores additional composition choices through signature extension and chaining, snippet-to-snippet composition, and explicit selection between inlining and function calls. We call this multi-axis scheme _diversified graph stitching_. By randomizing the three axes, it produces structurally more varied programs than a single fixed strategy, increasing the potential for finding bugs.

#### 3.3.1. Base Selection and Type Adaptation

As shown in the top panel of Figure 2, Varia’s scheduler first randomly selects a pass and an associated snippet from the snippet corpus. It then chooses either a snippet base or a base from the union of the seeds and the merged corpus. Selecting a pass before selecting a snippet helps distribute snippet selections more evenly across passes. Snippet-to-snippet composition also provides smaller contexts than repeated insertion into an already large graph.

**(a) Base selection**

or

snippet

seed

merged corpus

**(b) Snippet wrapping**

inline

function call

$B_{1}$

snippet operations

$B_{2}$

$B_{1}$

call $f$

$B_{2}$

$f$: snippet operations

**(c) Composition mode**

insertion

signature extension

chaining

$B_{1}$

$M$

$B_{2}$

$A$

$S$

$B$

$S$

$\langle r_{B},r_{S}\rangle$

$B$

$A$

$S$

$\langle r^{\prime}_{B},r_{S}\rangle$

merge into a downstream value

reuse or add inputs; append results

replace selected base results

$B$: base  $S$: snippet  $A$: adapter  $M$: merge

Figure 2. Three axes of graph stitching: (a) base selection, (b) snippet wrapping, and (c) composition mode. $r_{B}$ and $r_{S}$ denote base and snippet results; $r_{B}^{\prime}$ denotes the base results not replaced by snippet results.

For insertion, base selection can use an index of eligible tensor edges. The scheduler searches the selected base-pool category for a base having an edge whose type exactly matches one of the snippet’s inputs, then one with equal element type and element count. It samples a compatible base when one is available, otherwise falling back to a random base. A separate random choice bypasses the index, retaining exploration of bases that require adaptation.

Within a selected graph, connection candidates are considered in three tiers: identical tensor type, identical element type and element count, and identical element count. Adapter operations convert element types, reshape tensors, and adjust element counts using broadcasting and slicing. A reverse, transpose, or slice may additionally vary a source value before adaptation. Varia falls back to constants when a usable data dependency cannot be established. These operations satisfy interface constraints yet they can change values and numerical conditioning.

#### 3.3.2. Snippet Wrapping

As shown in the middle panel of Figure 2, Varia randomly chooses between inlining a snippet at the selected location and materializing it as a function invoked by the base. Varying the wrapping further diversifies program structure and, by exercising procedure-boundary optimizations such as inlining, surfaces potential bugs that a single, fixed wrapping would miss.

#### 3.3.3. Composition Modes

As shown in the bottom panel of Figure 2, Varia composes the snippet into the base program using one of three structurally distinct modes for each stitch: insertion, signature extension, and chaining. These modes vary how snippet inputs are supplied and how their results are merged or returned, generating diverse computation graphs while keeping the graph valid. This variation exercises different compiler pass interactions, thereby increasing the potential for discovering diverse types of bugs.

##### Insertion.

Insertion taps an internal data-flow edge of the base without breaking it. Varia selects a _seam_, a statically shaped tensor value and one of its consumers. The seam value pairs with a snippet input of compatible type. The seam value is routed into that input while the consumer keeps reading the original value, so the base’s data flow is preserved rather than replaced. The snippet’s remaining inputs are supplied, in order of preference, by compatible values already available at the insertion point, transformed variants of the seam value, or constants. On the output side, each snippet output is merged into a downstream value, which keeps its original tensor type. So the merge is nondestructive, with at least one consumed whenever none matches directly. Snippet outputs that match no downstream value or base output are left unconsumed, which we deliberately retain to exercise the compiler’s dead-code elimination.

For insertion, Varia additionally chooses the base in one of two ways (Section 3.3.1): global matching or no matching, with the choice made at random for each stitch. Varia’s global matching, which searches the entire base pool for a type-compatible base, extends the set of composition choices beyond the pattern insertion studied in prior work (Shen et al., 2026).

##### Signature Extension.

Signature extension attaches the snippet before the base’s return. Each snippet input reuses a base function argument of identical type when one exists, and otherwise creates a _new_ argument, extending the base’s input signature. Snippet results are appended to the return, updating the function signature. When the snippet is inlined into the base, an additional seam rewires one of its operands to consume an intermediate value of the base, preferring an exact type match and otherwise adapting a randomly chosen one. This mode makes the snippet results explicit outputs regardless of whether an existing output slot matches.

##### Chaining.

Chaining connects the base’s outputs to the snippet’s inputs. Each snippet input is bound to a base output, preferring a matching type. When a compatible type does not exist, it falls back to a transformed base output or a constant. The snippet outputs replace compatible base return values, restricted to the slots that fed the snippet when such slots exist, with at least one output routed even when none matches. Therefore, the snippet consumes the base’s results and runs after it whenever such a data dependency is established. Snippet outputs that find no remaining type-compatible base output are left unrouted, and they again become dead code that we retain to exercise the compiler’s dead-code elimination. When the snippet takes no arguments, it instead runs independently and its final outputs are merged into base outputs, preferring type-compatible slots.

### 3.4. Configuration-Aware Pass Activation

Some passes are gated by compiler options. Compiler configuration spaces can be large: OpenTuner’s example GCC autotuner tunes 176 compiler flags (Ansel et al., 2014), while Cummins et al. consider 122 optimization passes in LLVM 10 (Cummins et al., 2023). Machine learning compilers also expose pass-gating options. For example, XLA exposes more than 10 optional flags that can enable or disable the transformation passes we target. Prior approaches construct pass-relevant inputs through source-guided generation or test-pattern reuse (Yang et al., 2024; Shen et al., 2026). These input-generation strategies alone cannot activate a pass that is disabled by the selected compiler configuration.

Varia dynamically enables these pass-gating configurations during testing. Because some options are mutually exclusive (i.e., enabling one disables the pass guarded by another), we cannot simply enable every option at once. Varia addresses this challenge by classifying the governing options into three classes and handling each differently:

- •

_Normal_ options do not force any other pass off, so Varia keeps every such option enabled for the entire run.

- •

_Conflict_ options are mutually exclusive, so enabling one necessarily disables the pass guarded by another. For example, in XLA, an experimental convolution-fusion setting enables a path that competes with the conventional convolution rewrite path. Varia alternates between the two according to iteration parity.

- •

_Snippet-scoped_ options are enabled only while the code snippet targeting their corresponding pass is present. This provides fine-grained, per-snippet control over individual options, for instance, confining an option with broad effects to exactly the compositions that require it. Note that no options in our current implementation fall into this category, so we reserve it for future use that requires per-snippet control.

Through configuration-aware pass activation, Varia may trigger more optimization passes and achieve higher combinatorial randomness for detecting potential failures. Our ablation study shows that, without configuration-aware pass activation, Varia would have missed 5 failures and failed to identify 7 transformation passes that cause numerical discrepancies (Section 5.5.3).

### 3.5. Corpus Expansion

After recording a test, Varia adds each textually unique composed module to the merged corpus, using a content hash for duplicate detection. The corpus thus expands over the course of a run, allowing later stitches to build upon earlier composed programs. The rationale behind this corpus expansion is to potentially trigger more transformation passes and to achieve higher combinatorial randomness for detecting potential failures. In this design, a composed program can be stitched over multiple rounds, accumulating snippets from various passes to greatly diversify the program combinations.

### 3.6. Multi-Dimensional Differential Test Oracle

Rather than relying on a single comparison tied to one device or optimization setting, Varia cross-checks every computation graph along several dimensions. ML compilers accept programs in a Shared IR and lower them to an internal optimization IR. When the compiler accepts both representations, Varia submits the original Shared IR program and a separately translated internal IR program through their respective input paths. It also executes the program across the available compilation backends, devices, and reference implementation, and compares the results across combinations expected to preserve program semantics. The concrete representations and execution targets depend on the compiler implementation.

Let $P$ be a composed StableHLO program. The direct path submits $P$ to XLA’s StableHLO input, whose loader converts it to HLO. The explicit path first invokes `hlo-translate`, which runs target-independent StableHLO optimizations and emits an HLO module $T(P)$; Varia then submits $T(P)$ through XLA’s HLO input. Both paths use the same downstream HLO compiler and backend, so their comparison probes the different ingestion and pre-HLO processing workflows. For a supported backend $b$, configuration $c$, and concrete input $x$, the intended relation is

$$
E(P,b,c,x)\simeq E(T(P),b,c,x), \tag{1}
$$

where $E$ includes compilation and execution and $\simeq$ is the comparison policy below. Backend comparisons additionally relate $E(P,b_{1},c,x)$ and $E(P,b_{2},c,x)$ when both executions implement the same supported semantics.

Varia further separates _compilation_ from _execution_ by compiling a program without running it, thereby surfacing bugs in which compilation succeeds but execution fails (or vice versa), or in which compilation outcomes differ across devices.

This multi-dimensional oracle broadens the comparisons used in prior work. For instance, WhiteFox compares optimized configurations with unoptimized or minimally optimized configurations within a compiler pipeline (Yang et al., 2024), while OATest compares results across different optimization settings and CPU/CUDA devices (Shen et al., 2026). Varia explicitly places translation between the shared IR and internal IR under test and adds comparisons between compile-only and compile-and-run paths.

#### 3.6.1. Test Oracle

##### Failure

Failures refer to differences across execution paths in whether a program can be translated, compiled, or executed successfully, or to crashes in any path. Timeouts without crashes are recorded but not treated as failures, since whether a timeout occurs depends on the graph size, execution backend, and timeout setting. Cases involving only errors due to unsupported or unimplemented operations, with no crashes, are also recorded but not treated as failures, since support depends on backend capabilities.

##### Mismatch

Mismatches refer to numerical discrepancies between the outputs of different execution paths. Varia compares output values across different backends or execution paths. For floating-point outputs other than BF16 and FP8, it reports a mismatch when the difference exceeds both the absolute and relative tolerances. The default absolute and relative tolerances are both $10^{-3}$. Integer and Boolean outputs must match exactly, while BF16 and FP8 outputs are compared using a tolerance measured in units in the last place (ULPs), with a default threshold of four ULPs. Output structure, shapes, and element types must also match.

## 4. Implementation

We implement Varia in Python using MLIR’s Python bindings for graph manipulation. StableHLO is the shared IR, and HLO is the internal IR transformed by XLA.

##### Pass catalog and corpus construction.

The catalog contains 161 target passes that can be triggered in a single-GPU setup across the CPU, CUDA, and interpreter execution targets: 86 platform-independent, 64 GPU-specific, and 11 CPU-specific passes. Each entry maps a pass class to its implementation, runtime pass names, applicable backends, and, when available, a test target and enabling flags.

For unit-test extraction, Varia instruments `HloPassInterface::Run`, the base class method invoked when HLO passes execute, to collect the HLO modules received by the corresponding target passes during unit-test execution and record whether each pass modifies its input module. The extracted modules are translated to StableHLO and checked for executability and target-pass activation.

The LLM pipeline separately analyzes pass source code, generates snippets, and revises them using compiler feedback, with a common interface supporting different model providers.

##### Seed generation and scheduling.

Our seed generator uses NNSmith (Liu et al., 2023) to construct a model, exports it through PyTorch/XLA to StableHLO, and checks the exported module with `stablehlo-opt` for validity. The default configuration sets a maximum of ten graph nodes to control the size of the graph. By default, the scheduler balances snippet sources, selects composition modes uniformly, and enables function wrapping and indexed-pairing bypass, each with equal probability. Failed stitching attempts are retried up to ten times. MLIR verification rejects structurally invalid compositions before execution. In our experiments, among 506 recorded stitching attempts, 500 yielded graphs that passed MLIR verification, while six (1.2%) failed to yield a verifier-valid graph.

##### Execution and result collection.

We invoke `run_hlo_module` with either StableHLO input or HLO produced beforehand by `hlo-translate`. Compile-only checks use the translated HLO without running the computation, while interpreter experiments use XLA’s HLO interpreter. These execution modes share the same compilation infrastructure. For each test case, we record relevant intermediate representations, outputs, logs, and backend-specific status information to support subsequent failure analysis. Varia invokes each execution path separately and saves its argument/result literals.

## 5. Evaluation

In this section, we report the evaluation results for the XLA instantiation of Varia. We compare its effectiveness in detecting program failures, its code coverage, and its target-pass coverage with those of NNSmith and WhiteFox. We also conduct ablation studies to assess the contribution of each key component. Across the project, Varia found 58 unique XLA program failures and 51 transformation passes that caused numerical discrepancies (Table 1(b)). Of these, 56 were identified during the evaluation phase reported in this section, and the remaining 2 were found during earlier development iterations. At the time of writing, 13 issues involving program failures had been marked as fixed, and 92 issues remained confirmed and open. The remaining 4 issues were closed without a fix: 2 because the program failures were deemed low priority, and 2 because the numerical discrepancies caused by transformation passes were deemed intended behavior.

### 5.1. Research Questions and Setup

We evaluate Varia to answer the following research questions:

- •

_RQ1_: How effective is the XLA instantiation of Varia at finding program failures in XLA compared with state-of-the-art ML compiler testing approaches?

- •

_RQ2_: Compared with state-of-the-art ML compiler fuzzers, how effective is the XLA instantiation of Varia in terms of XLA code coverage and target-pass coverage?

- •

_RQ3_: How much does each key component of Varia contribute to its effectiveness?

### 5.2. Evaluation Setup

We evaluate the XLA instantiation of Varia using XLA commit `6f1f2d9`, StableHLO commit `e6f81eb`, and TensorFlow commit `59e3222`. All experiments run on a machine with an Intel i9-14900HX CPU, 32 GB of RAM, and an NVIDIA RTX 4060 Laptop GPU. We set a 30-second timeout for each computation graph on each backend during fuzzing. As described in Section 4, Varia uses NNSmith (Liu et al., 2023) to generate the initial seed pool. For snippet generation, we evaluate three models: Gemini 3 Flash Preview (Google, 2026a), Gemini 3.1 Flash-Lite (Google, 2026b), and DeepSeek-V4-Pro-Preview (DeepSeek-AI, 2026).

#### 5.2.1. Evaluation Metrics

##### Code coverage

: We measure the number of source lines and LLVM coverage regions executed within XLA.

##### Pass coverage

: We measure the number of unique transformation passes triggered by at least one test, out of the 161 cataloged passes (see Section 4).

##### Program Failure

: Failures are grouped by root cause based on stack traces or error raise sites. During grouping, we also rerun the test cases, and exclude the failures that cannot be reproduced from the failure count. Issues caused by the environment (such as out-of-memory GPU errors) or the program itself (such as unsupported operations, documented restrictions, or invalid inputs) are not counted. Failures whose root causes remain unclear are also excluded from the count but are still reported to Google. Finally, we rerun failures under AddressSanitizer (ASan) (Serebryany et al., 2012) to detect potential memory-safety issues.

##### Pass Causing Numerical Discrepancy

: We disable, one at a time, each pass that modified the module in the original run and rerun the test case to check whether the numerical discrepancy persists. If disabling a pass causes a crash or prevents execution, we do not disable that pass and skip to the next pass. If the discrepancy disappears, we attribute it to the disabled pass. Test cases for which the responsible pass cannot be identified are still reported to Google but excluded from our count of passes. Additionally, before attributing a numerical discrepancy to a pass, we execute the HLO module translated from StableHLO. We classify the discrepancy as translation-related if the issue does not reproduce when we replace StableHLO execution with HLO execution, or if the two modules produce different results. We report such discrepancies to Google because StableHLO-to-HLO translation is an explicit target of our differential oracle (Section 3.6), but exclude them from the discrepant-pass count. We omit this check for the baselines below because they generate TensorFlow programs rather than StableHLO modules directly.

#### 5.2.2. Baselines.

We compare Varia with NNSmith (Liu et al., 2023), which generates graphs from operator constraints, and WhiteFox (Yang et al., 2024), which targets optimizations through source-guided LLM generation. To keep the compiler revision consistent, we build TensorFlow against the same XLA revision used by Varia. Following their original oracles, NNSmith compares XLA results against TensorFlow eager execution (as in its released TensorFlow support), while WhiteFox compares the optimized program with its unoptimized counterpart. During evaluation, both baselines run their generated programs on the GPU backend. Each configuration has a reported budget of 32,200 computation graphs. NNSmith generates this number directly. WhiteFox uses 20 iterations with ten cases per target pass, yielding 32,200 graphs in total. For comparability, we restrict coverage measurement to XLA, since TensorFlow serves as the frontend required by the baselines and is outside the compiler-under-test boundary.

### 5.3. RQ1: Program Failure Findings

During our evaluation, Varia found 56 unique XLA program failures and identified 51 transformation passes that caused numerical discrepancies. Eight program failures involved memory-safety issues, including heap use-after-free and out-of-bounds reads and writes.

During the evaluation, WhiteFox and NNSmith respectively found 1 and 5 XLA program failures, and 5 and 0 TensorFlow program failures. They also identified 7 and 16 transformation passes that caused numerical discrepancies, respectively.

Table 1. Program failure and numerical-discrepancy findings. Panels (b) and (c) cover both project development and evaluation. TF denotes TensorFlow; N/A indicates that TensorFlow is outside Varia’s testing scope. Discrepant passes are transformation passes that caused numerical discrepancies.

| _(a) Findings during evaluation_   |                  |         |                   |         |
| ---------------------------------- | ---------------- | ------- | ----------------- | ------- |
|                                    | Program failures |         |                   |         |
| Configuration                      | XLA              | TF      | Discrepant passes | Total   |
| _Varia_                            |                  |         |                   |         |
| Gemini 3 Flash Preview             | 35               | N/A     | 41                | 76      |
| DeepSeek-V4-Pro-Preview            | 36               | N/A     | 35                | 71      |
| Gemini 3.1 Flash-Lite              | 31               | N/A     | 32                | 63      |
| Lifting failures (LLM-independent) | 12               | N/A     | N/A               | 12      |
| **Total**                          | **56**           | **N/A** | **51**            | **107** |
| _WhiteFox_                         |                  |         |                   |         |
| Gemini 3 Flash Preview             | 0                | 1       | 2                 | 3       |
| DeepSeek-V4-Pro-Preview            | 0                | 2       | 4                 | 6       |
| Gemini 3.1 Flash-Lite              | 1                | 2       | 3                 | 6       |
| **Total**                          | **1**            | **5**   | **7**             | **13**  |
| NNSmith                            | 5                | 0       | 16                | 21      |

| _(b) Findings by Varia_   |          |                                                                                                         |
| ------------------------- | -------- | ------------------------------------------------------------------------------------------------------- |
| Category                  | Findings | Observed behavior                                                                                       |
| Transformation passes     | 51       | Cross-backend output discrepancies that disappear when the pass is disabled.                            |
| Translation and lifting   | 15       | StableHLO-to-HLO translation failures and failures after lifting executable unit-test HLO to StableHLO. |
| Compilation and execution | 42       | Compilation failures or aborts, and execution failures on the CPU, GPU, or interpreter.                 |
| Compiler toolchain        | 1        | CPU execution failures caused by profiling instrumentation in JIT bitcode.                              |
| **Total**                 | **109**  |                                                                                                         |

| _(c) Program failures involving memory-safety issues found by Varia_ |                  |
| -------------------------------------------------------------------- | ---------------- |
| Memory-safety issue type                                             | Program failures |
| Heap use-after-free                                                  | 2                |
| Out-of-bounds read                                                   | 4                |
| Out-of-bounds write, out-of-bounds read                              | 1                |
| Heap use-after-free, out-of-bounds read                              | 1                |
| **Total**                                                            | **8**            |

_Note:_ In (a), the Total column sums the separately deduplicated program-failure and discrepant-pass counts. Total rows deduplicate each category across models. Varia’s 56 XLA program failures include 12 LLM-independent failures exposed during unit-test lifting, a stage absent from the baselines; (a) therefore compares complete-workflow findings. In (b), program failures are deduplicated by identified root cause, and each discrepant pass is counted once. The counts exclude program failures that cannot be reproduced or whose root causes remain unclear, numerical discrepancies without an identifiable responsible pass, and translation-related numerical discrepancies. In (c), combined labels identify failures involving both issue types, and each failure is counted once.

##### Case study 1: GPU-only compilation crash.

Varia generated a valid StableHLO module whose reduction contains a `dot_general` alongside comparisons and selects. The same module compiles and executes on CPU, but CUDA compilation aborts. Varia’s multi-dimensional oracle records both outcomes, exposing this GPU-specific compilation failure. The GPU pipeline fuses the dot inside the reducer, but the reduction emitter cannot lower that nested fusion.

##### Case study 2: Out-of-bounds read during StableHLO-to-HLO translation.

Varia generated another valid StableHLO module containing a `stablehlo.convert` from a small complex-valued constant to `f32`. When XLA translates the module to HLO, it first runs a target-independent StableHLO optimization pipeline. Its constant folder incorrectly handles the complex-to-float conversion as an integer-to-float conversion, yielding an invalid bit width. In one run, MLIR consequently attempted an out-of-bounds read of about 12 TB. Because Varia explicitly tests StableHLO-to-HLO translation, it detects this failure before any backend executes the program.

##### Answer to RQ1.

Varia found 56 unique XLA program failures across its complete workflow, including 12 LLM-independent failures exposed during unit-test lifting. The baselines have no corresponding lifting stage. With these 12 excluded, Varia still found 44 unique XLA program failures, compared with 1 for WhiteFox and 5 for NNSmith. Thus, the difference persists even without lifting-related findings. These findings also support the value of testing from the shared IR. Direct HLO input would miss the translation and lifting failures.

### 5.4. RQ2: Code and Pass Coverage

Table 2. XLA coverage comparison after 32,200 graphs per configuration.

| Configuration           | Lines   | Regions | Passes      |
| ----------------------- | ------- | ------- | ----------- |
| _Varia_                 |         |         |             |
| Gemini 3 Flash Preview  | 204,950 | 181,436 | 138 (85.7%) |
| DeepSeek-V4-Pro-Preview | 203,701 | 180,582 | 136 (84.5%) |
| Gemini 3.1 Flash-Lite   | 202,628 | 179,186 | 135 (83.9%) |
| _WhiteFox_              |         |         |             |
| Gemini 3 Flash Preview  | 134,522 | 119,339 | 87 (54.0%)  |
| DeepSeek-V4-Pro-Preview | 124,369 | 110,160 | 84 (52.2%)  |
| Gemini 3.1 Flash-Lite   | 127,522 | 114,094 | 82 (50.9%)  |
| NNSmith                 | 114,512 | 104,460 | 60 (37.3%)  |

Three side-by-side cumulative-coverage plots compare Varia, WhiteFox, and NNSmith. Varia finishes with 202,628--204,950 covered lines, 179,186--181,436 covered regions, and 135--138 of 161 target passes, above all baselines.

Figure 3. Coverage over 32,200 graphs: (a) XLA line coverage, (b) XLA region coverage, and (c) triggered target XLA passes. Solid, dashed, and dotted curves denote Varia, WhiteFox, and NNSmith, respectively.Three side-by-side cumulative-coverage plots compare Varia, WhiteFox, and NNSmith. Varia finishes with 202,628–204,950 covered lines, 179,186–181,436 covered regions, and 135–138 of 161 target passes, above all baselines.

#### 5.4.1. Code coverage.

We measure cumulative source-level line and region coverage within XLA over the aforementioned common 32,200-graph budget.

As shown in Figures 3 and 2, under matched LLM configurations, Varia achieves up to 63.8% higher line coverage and 63.9% higher region coverage than WhiteFox. Compared with NNSmith, it achieves up to 79.0% higher line coverage and 73.7% higher region coverage.

Two design choices contribute to Varia’s coverage gain. First, its oracle additionally tests StableHLO-to-HLO translation, XLA interpreter execution, the CPU backend, and compilation without execution. Our AQ4 (Section 5.5.4) reports failures in each of these dimensions. Even without stitching, 500 NNSmith-generated seeds exported through PyTorch/XLA to StableHLO (Sections 4 and 5.5.2) cover a mean of 124,728 lines and 106,913.5 regions, exceeding the coverage achieved in NNSmith’s 32,200-graph TensorFlow run (Tables 2 and 4). Second, with the oracle and graph budget fixed, stitching increases line coverage by 44.2% and region coverage by 45.2%. Although the interpreter is not a production backend, its correctness as a reference implementation still matters, and 9 findings in AQ4 involved it.

#### 5.4.2. Pass coverage.

We define pass coverage as the number and fraction of the 161 in-scope HLO transformation passes that are triggered by at least one test.

Under the same graph budget, Varia triggers up to 53 more passes than WhiteFox under matched LLM configurations and up to 78 more passes than NNSmith (Figures 3 and 2). These correspond to maximum pass-coverage gains of 32.9 and 48.4 percentage points, respectively.

#### 5.4.3. Answer to RQ2.

Under the same graph budget, Varia achieves higher XLA line, region, and pass coverage than both baselines.

### 5.5. RQ3: Component Ablation

We answer the following ablation questions (AQs) to assess the effectiveness of the key components of Varia:

- •

_AQ1_: Does combining unit-test snippets and LLM-generated snippets improve pass coverage compared with using either source alone?

- •

_AQ2_: Does diversified graph stitching improve testing effectiveness?

- •

_AQ3_: Does configuration-aware pass activation improve testing effectiveness?

- •

_AQ4_: Does the multi-dimensional differential test oracle improve program failure detection?

#### 5.5.1. AQ1: Dual-Source Snippet Corpus Construction.

Dual-source snippet corpus construction addresses gaps in unit-test-derived snippets. When a pass lacks unit tests or its test inputs cannot be lifted to the shared IR, LLM-generated snippets provide a complementary source. Combining the two sources can increase the number of target passes triggered during snippet generation and provide a more diverse corpus for subsequent fuzzing. This broader initial pass coverage could help the fuzzer exercise more transformation passes and potentially uncover more program failures.

Table 3. Pass coverage during snippet corpus construction, measured over 161 target passes. UT denotes the lifted unit-test snippet corpus. Passes unique to a source are not covered by the other source. Combined coverage counts the union of both sources; gains are relative to the 124-pass UT corpus.

| _(a) Unit-test snippet corpus_ |                |
| ------------------------------ | -------------- |
| Stage                          | Covered passes |
| Extracted HLO                  | 138            |
| Canonical StableHLO            | 124            |

| _(b) Dual-source snippet corpus_ |                       |                      |                     |                        |                   |
| -------------------------------- | --------------------- | -------------------- | ------------------- | ---------------------- | ----------------- |
| Model                            | Passes covered by LLM | Passes unique to LLM | Passes unique to UT | Combined pass coverage | Pass gain over UT |
| Gemini 3 Flash Preview           | 124                   | 10                   | 10                  | 134 (83.2%)            | +10               |
| DeepSeek-V4-Pro-Preview          | 113                   | 5                    | 16                  | 129 (80.1%)            | +5                |
| Gemini 3.1 Flash-Lite            | 89                    | 4                    | 39                  | 128 (79.5%)            | +4                |

Table 3(a) shows that relying on unit-test-derived snippets alone results in a loss of coverage for 14 passes during snippet corpus construction. This loss arises from program failures during lifting and from lifted modules that retain deprecated MHLO operations. We filter out the latter because they do not conform to standard StableHLO and would not be produced by frontends.

Table 3(b) shows that the two snippet sources are complementary. LLM-generated snippets cover up to 10 passes absent from the lifted unit-test corpus, while the unit-test corpus covers up to 39 passes absent from the corresponding LLM corpus. Combining the sources covers up to 134 passes (83.2%), demonstrating improved pass coverage over either source alone.

Before stitching and fuzzing, the LLM-generated StableHLO corpora alone trigger 124, 113, and 89 target passes for Gemini 3 Flash Preview, DeepSeek-V4-Pro-Preview, and Gemini 3.1 Flash-Lite, respectively. WhiteFox’s full fuzzing runs with the corresponding models trigger 87, 84, and 82 passes from the same 161-pass catalog (Tables 3 and 2). Both approaches use LLMs to generate computation graphs containing pass-triggering patterns, but Varia’s snippets, generated directly in a shared IR close to the compiler’s internal IR, trigger more target passes. These results highlight the value of choosing an appropriate shared IR for pass-targeted compiler testing.

#### 5.5.2. AQ2: Diversified Graph Stitching.

To evaluate the effectiveness of diversified graph stitching, we ran each configuration twice and report the mean across the two runs. In each run, we tested 500 seed graphs without stitching and 500 stitched graphs. For stitching, we used snippets extracted from unit tests and those generated by Gemini 3 Flash Preview.

Table 4. Effect of diversified graph stitching (mean of two runs, 500 graphs per configuration). Lines and regions measure XLA code coverage; passes count triggered target XLA passes. Percentage gains use the without-stitching mean as the baseline.

| Configuration         | Graphs | Lines                | Regions              | Passes  | Program failures | Discrepant passes |
| --------------------- | ------ | -------------------- | -------------------- | ------- | ---------------- | ----------------- |
| Without stitching     | 500    | 124,728              | 106,913.5            | 57      | 0                | 0.5               |
| With stitching        | 500    | 179,797.5            | 155,214              | 132.5   | 9                | 6                 |
| _Gain from stitching_ | —      | _+55,069.5 (+44.2%)_ | _+48,300.5 (+45.2%)_ | _+75.5_ | _+9_             | _+5.5_            |

Table 4 shows that, under the same 500-graph budget, stitching raises mean XLA line coverage from 124,728 to 179,797.5 (+44.2%) and mean region coverage from 106,913.5 to 155,214 (+45.2%). The mean number of triggered target passes increases from 57 to 132.5, a gain of 75.5 passes. The stitched graphs also expose a mean of 9 program failures and 6 discrepant passes per run, compared with 0 and 0.5, respectively, without stitching.

#### 5.5.3. AQ3: Configuration-Aware Pass Activation.

Configuration-aware pass activation enables transformation passes that are disabled by default, including those associated with experimental or optional features. For each evaluation finding, we reran the corresponding test cases twice with these optional features disabled. If a finding appeared in either run, we did not count it as missed. Five program failures and seven transformation passes causing numerical discrepancies would be missed if configuration-aware pass activation were disabled. These results demonstrate the effectiveness of configuration-aware pass activation in exposing program failures and numerical discrepancies that would otherwise remain undetected.

#### 5.5.4. AQ4: Multi-Dimensional Differential Test Oracle.

The multi-dimensional differential test oracle detects program failures across different backends and in the lowering process. For each program failure found during evaluation, except for lifting failures, we reran the corresponding test cases twice. We counted a dimension as involved if a finding was observed in that dimension in either run; we classified that dimension as the only one involved if the test case completed cleanly in both runs in every other dimension in which it could run. Of the findings obtained in our evaluation, 3 involved translation, 31 involved the GPU backend, 23 involved the CPU backend, 9 involved the interpreter, 12 involved CPU compilation without execution, and 24 involved GPU compilation without execution. These counts overlap because an issue may involve multiple dimensions. Of these findings, 3 involved only translation, 2 involved only the GPU backend, 3 involved only the CPU backend, 2 involved only the interpreter, 0 involved only CPU compilation without execution, and 0 involved only GPU compilation without execution. Our findings highlight the value of testing multiple compilation and execution paths, both for exposing issues across these paths and for using results from correctly behaving paths to help localize, diagnose, and resolve failures in other paths.

## 6. Threats to Validity

##### Internal validity.

The aggregate coverage results in our evaluation do not account for input diversity, execution-path multiplicity, and other execution characteristics. This is a standard limitation of coverage-based fuzzing. Varia enables optional XLA flags and alternates between mutually exclusive flags across iterations during fuzzing; therefore, some findings may depend on these flags. Excluding timeouts and errors related to unsupported operations or resource exhaustion may cause bugs to be missed. Computation graphs that exhibit program failures or numerical discrepancies are added to the merged corpus and reused, potentially exposing the same failure repeatedly. This reuse allows us to explore whether further composition of failing programs can aggravate existing failures or expose additional ones. Repeated failures are grouped during evaluation.

##### Oracle validity.

Differential testing detects disagreements between execution paths rather than proving the correctness of the program under test. The execution paths share XLA components and may agree on the same wrong behavior. Program failures or numerical discrepancies may also depend on hardware, drivers, or nondeterministic execution and may not be consistently reproducible across systems or repeated runs. The numerical tolerances also affect the results: loosening them may hide discrepancies, while tightening them may cause benign differences to be reported as discrepancies. Computation graphs that use random number generation cannot be compared against the interpreter because it does not implement the required operations. Detection may also depend on the input values, so failures triggered only by particular values may be missed.

##### Evaluation validity.

Our evaluation establishes two facts: the reported program failures occur with error stack traces and failure signals, and disabling the identified pass eliminates the discrepancy in the tested programs. Whether a reported failure or numerical discrepancy is fixed or marked as `won’t fix` depends on how the maintainers classify it, for example as intended behavior. Numerical discrepancies may reflect intended behavior, hardware-specific behavior, or program semantics and do not necessarily indicate bugs in the compiler under test. Nevertheless, the corresponding test cases remain useful for investigating the reported behavior and identifying potential bugs.

##### External validity.

Our evaluation is based on specific versions of XLA and TensorFlow and uses one machine with a fixed hardware configuration and a single GPU. We also evaluate snippet generation with three LLMs, and its effectiveness may vary with model availability, model choice, model versions, prompts, and sampling settings.

## 7. Related Work

### 7.1. Constraint-based graph generation

NNSmith generates diverse, valid models using lightweight operator specifications and searches for inputs that avoid floating-point exceptional values (Liu et al., 2023). GenCoG uses a domain-specific language and constraint solving to generate computation graphs for TVM (Wang et al., 2023). These techniques address the problem of reaching compilation with valid graphs. Varia, using NNSmith as a seed provider, creates snippets associated with transformation passes, along with methods for composing them. Varia’s focus is on reaching and exercising specific optimizations, rather than generating valid graphs in general. Under the same 32,200-graph budget, Varia achieves up to 79.0% higher XLA line coverage and triggers up to 78 more passes than NNSmith (Section 5.4).

### 7.2. Source-guided optimization testing

WhiteFox separates the analysis of optimization source code from the generation of triggering programs and feeds successful tests back into generation using an example-selection policy (Yang et al., 2024). It compares optimized executions with unoptimized or minimally optimized executions and also detects crashes and differences in compilation status.

Varia generates StableHLO snippets directly, reducing frontend constraints while testing translation from StableHLO to HLO. Its LLM-generated corpora trigger more target passes before stitching and fuzzing than WhiteFox’s full fuzzing runs with corresponding models (Tables 3 and 2). These results highlight the value of choosing an appropriate shared IR for pass-targeted compiler testing.

Varia uses source-derived triggering requirements to guide LLM generation and constructs its StableHLO corpus from both LLM-generated snippets and lifted unit-test inputs. Given the risks of accepting LLM-generated tests without independent checks (Yao and Liu, 2026), Varia separates input generation from the differential checks used to assess compiler behavior. Varia further incorporates diversified graph stitching, configuration-aware pass activation, and multi-dimensional differential testing. Under the same graph budget and matched LLM configurations, Varia achieves up to 63.8% higher XLA line coverage and triggers up to 53 more passes than WhiteFox (Section 5.4).

### 7.3. Optimization-aware graph synthesis

OATest extracts patterns from documented tests, distinguishes block and subgraph patterns, and inserts them into seed contexts using compatible-value reuse or bridge nodes (Shen et al., 2026). Varia explores additional composition choices through signature extension and chaining, snippet-to-snippet composition, and explicit selection between inlining and function calls. It also combines lifted unit-test inputs with LLM-generated snippets and incorporates configuration-aware pass activation and a multi-dimensional differential test oracle. Our ablation study evaluates the contributions of the dual-source corpus, graph stitching, configuration-aware pass activation, and the multi-dimensional oracle. PolyJuice uses equality saturation to extract equivalent computation graphs with different levels of complexity and compares their outputs under the same compiler to detect miscompilations (Zhou et al., 2024). However, equivalent graphs may lack the specific patterns required to trigger certain transformation passes. Consequently, some passes may remain untriggered, and finding graphs that trigger them may require a larger fuzzing budget.

### 7.4. IR-level and multi-level compiler testing

Tzer jointly mutates TVM’s low-level IR and pass sequences with coverage feedback (Liu et al., 2022). HirGen generates TVM high-level IR using graph coverage criteria and language features, with metamorphic and differential oracles (Ma et al., 2023). These studies show that directly testing IR and varying program structure can expose bugs missed by model-level generation. MLIRTracer begins at TOSA and directs progressive lowering toward selected downstream dialects (Tong et al., 2025), demonstrating that higher-level inputs can exercise multiple compiler layers. However, Varia targets the StableHLO-to-HLO boundary and XLA’s existing pipeline, using cataloged flags rather than synthesizing arbitrary pass orderings.

### 7.5. Semantic correctness testing

DESIL addresses silent bugs in MLIR by eliminating undefined-behavior-prone constructs, selecting lowering paths, and comparing executions under operation-aware optimization choices (Suo et al., 2025). Formal models of MLIR operations have also been used to detect miscompilations and check whether compiler transformations preserve program behavior (Fehr et al., 2025). Prior work on mobile API validation explored semantic reasoning for correct API usage (Yao et al., 2018; Radhakrishna et al., 2018; Krüger et al., 2018). Because stitching changes the computation, Varia checks complete compilations and executions of the same composed program across StableHLO and HLO input paths and across backends, rather than using the base program as an output oracle.

## 8. Conclusion

We presented Varia, a pass-targeted differential testing approach for XLA at the StableHLO input boundary. The approach combines lifted unit-test snippets with source-guided generation, varies graph composition through three composition modes, and incorporates configuration-aware pass activation and a multi-dimensional differential test oracle. Under the same graph budget, Varia achieves up to 79.0% higher XLA line coverage than NNSmith and up to 63.8% higher line coverage than WhiteFox under matched LLM configurations. It triggers up to 138 of the 161 target passes, covering up to 78 more passes than NNSmith and 53 more than WhiteFox.

During the evaluation, Varia found 56 unique XLA program failures and identified 51 transformation passes that caused numerical discrepancies. Across the project, 8 program failures involved memory-safety issues. These results demonstrate the value of testing at a shared IR and exercising transformation passes across configurations and execution paths to expose reliability and memory-safety issues in ML compilers.

###### Acknowledgements.

We acknowledge the use of Claude Code (Anthropic, 2026) to assist with implementation and evaluation and Codex (OpenAI, 2026) to improve the grammar and readability of this paper. We have thoroughly reviewed and verified all AI-assisted results. We thank Google for providing Google Cloud credits.

## References

- Ansel et al. (2014) Jason Ansel, Shoaib Kamil, Kalyan Veeramachaneni, Jonathan Ragan-Kelley, Jeffrey Bosboom, Una-May O’Reilly, and Saman Amarasinghe. 2014. OpenTuner: An Extensible Framework for Program Autotuning. In _Proceedings of the 23rd International Conference on Parallel Architectures and Compilation_ _(PACT ’14)_. Association for Computing Machinery, New York, NY, USA, 303–316. doi:10.1145/2628071.2628092
- Anthropic (2026) Anthropic. 2026. Claude Code. `https://claude.com/product/claude-code`. Accessed October 1, 2026.
- Cummins et al. (2023) Chris Cummins, Volker Seeker, Dejan Grubisic, Mostafa Elhoushi, Youwei Liang, Baptiste Roziere, Jonas Gehring, Fabian Gloeckle, Kim Hazelwood, Gabriel Synnaeve, and Hugh Leather. 2023. Large Language Models for Compiler Optimization. arXiv:2309.07062 [cs.PL] doi:10.48550/arXiv.2309.07062
- DeepSeek-AI (2026) DeepSeek-AI. 2026. DeepSeek-V4 Preview: Entering the Era of Affordable Million-Token Context. `https://deepseek.com/en/news/v4-preview/`. Accessed September 18, 2026.
- Fehr et al. (2025) Mathieu Fehr, Yuyou Fan, Hugo Pompougnac, John Regehr, and Tobias Grosser. 2025. First-Class Verification Dialects for MLIR. _Proceedings of the ACM on Programming Languages_ 9, PLDI, Article 206 (2025), 25 pages. doi:10.1145/3729309
- Google (2026a) Google. 2026a. Gemini 3 Flash Preview. `https://ai.google.dev/gemini-api/docs/models/gemini-3-flash-preview`. Accessed September 30, 2026.
- Google (2026b) Google. 2026b. Gemini Models. `https://ai.google.dev/gemini-api/docs/models`. Accessed September 18, 2026.
- IREE (2019) IREE. 2019. IREE. `https://iree.dev/`. Accessed September 26, 2026.
- JAX (2026) JAX. 2026. JAX Documentation. `https://docs.jax.dev/en/latest/index.html`. Accessed September 26, 2026.
- Jiang et al. (2025) Yuxuan Jiang, Ziming Zhou, Boyu Xu, Beijie Liu, Runhui Xu, and Peng Huang. 2025. Training with Confidence: Catching Silent Errors in Deep Learning Training with Automated Proactive Checks. In _19th USENIX Symposium on Operating Systems Design and Implementation (OSDI 25)_. USENIX Association, Boston, MA, 313–329. `https://www.usenix.org/conference/osdi25/presentation/jiang`
- Krüger et al. (2018) Stefan Krüger, Johannes Späth, Karim Ali, Eric Bodden, and Mira Mezini. 2018. CrySL: An Extensible Approach to Validating the Correct Usage of Cryptographic APIs. In _32nd European Conference on Object-Oriented Programming (ECOOP 2018)_ _(Leibniz International Proceedings in Informatics (LIPIcs), Vol. 109)_. Schloss Dagstuhl – Leibniz-Zentrum für Informatik, Dagstuhl, Germany, 10:1–10:27. doi:10.4230/LIPIcs.ECOOP.2018.10
- Liu et al. (2023) Jiawei Liu, Jinkun Lin, Fabian Ruffy, Cheng Tan, Jinyang Li, Aurojit Panda, and Lingming Zhang. 2023. NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers. In _Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2_ _(ASPLOS 2023)_. Association for Computing Machinery, New York, NY, USA, 530–543. doi:10.1145/3575693.3575707
- Liu et al. (2022) Jiawei Liu, Yuxiang Wei, Sen Yang, Yinlin Deng, and Lingming Zhang. 2022. Coverage-Guided Tensor Compiler Fuzzing with Joint IR-Pass Mutation. _Proceedings of the ACM on Programming Languages_ 6, OOPSLA1, Article 73 (2022), 26 pages. doi:10.1145/3527317
- Ma et al. (2023) Haoyang Ma, Qingchao Shen, Yongqiang Tian, Junjie Chen, and Shing-Chi Cheung. 2023. Fuzzing Deep Learning Compilers with HirGen. In _Proceedings of the 32nd ACM SIGSOFT International Symposium on Software Testing and Analysis_ _(ISSTA 2023)_. Association for Computing Machinery, New York, NY, USA, 248–260. doi:10.1145/3597926.3598053
- OpenAI (2026) OpenAI. 2026. Codex. `https://openai.com/codex/`. Accessed December 19, 2026.
- OpenXLA (2024) OpenXLA. 2024. XLA Architecture. `https://openxla.org/xla/architecture`. Accessed September 18, 2026.
- OpenXLA (2025) OpenXLA. 2025. XLA: Optimizing Compiler for Machine Learning. `https://openxla.org/xla/tf2xla`. Accessed September 29, 2026.
- OpenXLA (2026a) OpenXLA. 2026a. StableHLO: A Backward-Compatible ML Compute Opset. `https://github.com/openxla/stablehlo`. Accessed September 18, 2026.
- OpenXLA (2026b) OpenXLA. 2026b. StableHLO Specification. `https://openxla.org/stablehlo/spec`. Accessed September 18, 2026.
- Peng et al. (2023) Hui Peng, Zhihao Yao, Ardalan Amiri Sani, Dave (Jing) Tian, and Mathias Payer. 2023. GLeeFuzz: Fuzzing WebGL Through Error Message Guided Mutation. In _32nd USENIX Security Symposium (USENIX Security 23)_. USENIX Association, Anaheim, CA, 1883–1899. `https://www.usenix.org/conference/usenixsecurity23/presentation/peng`
- PyTorch/XLA (2026) PyTorch/XLA. 2026. PyTorch/XLA Documentation. `https://docs.pytorch.org/xla/master/index.html`. Accessed September 26, 2026.
- Radhakrishna et al. (2018) Arjun Radhakrishna, Nicholas V. Lewchenko, Shawn Meier, Sergio Mover, Krishna Chaitanya Sripada, Damien Zufferey, Bor-Yuh Evan Chang, and Pavol Černý. 2018. DroidStar: Callback Typestates for Android Classes. In _Proceedings of the 40th International Conference on Software Engineering_ _(ICSE ’18)_. Association for Computing Machinery, New York, NY, USA, 1160–1170. doi:10.1145/3180155.3180232
- Serebryany et al. (2012) Konstantin Serebryany, Derek Bruening, Alexander Potapenko, and Dmitriy Vyukov. 2012. AddressSanitizer: A Fast Address Sanity Checker. In _2012 USENIX Annual Technical Conference (USENIX ATC 12)_. USENIX Association, Boston, MA, 309–318. `https://www.usenix.org/conference/atc12/technical-sessions/presentation/serebryany`
- Shen et al. (2026) Qingchao Shen, Zan Wang, Haoyang Ma, Yongqiang Tian, Lili Huang, Zibo Xiao, Junjie Chen, and Shing-Chi Cheung. 2026. Optimization-Aware Test Generation for Deep Learning Compilers. In _Proceedings of the 48th IEEE/ACM International Conference on Software Engineering_ _(ICSE ’26)_. Association for Computing Machinery, New York, NY, USA, 3787–3799. doi:10.1145/3744916.3773216
- Suo et al. (2025) Chenyao Suo, Jianrong Wang, Yongjia Wang, Jiajun Jiang, Qingchao Shen, and Junjie Chen. 2025. DESIL: Detecting Silent Bugs in MLIR Compiler Infrastructure. _Proceedings of the ACM on Programming Languages_ 9, OOPSLA2, Article 383 (2025), 27 pages. doi:10.1145/3763161
- Tong et al. (2025) Weiyuan Tong, Zixu Wang, Zhanyong Tang, Jianbin Fang, Yuqun Zhang, and Guixin Ye. 2025. Directed Testing in MLIR: Unleashing Its Potential by Overcoming the Limitations of Random Fuzzing. _Proceedings of the ACM on Software Engineering_ 2, FSE, Article FSE102 (2025), 23 pages. doi:10.1145/3729372
- Wang et al. (2023) Zihan Wang, Pengbo Nie, Xinyuan Miao, Yuting Chen, Chengcheng Wan, Lei Bu, and Jianjun Zhao. 2023. GenCoG: A DSL-Based Approach to Generating Computation Graphs for TVM Testing. In _Proceedings of the 32nd ACM SIGSOFT International Symposium on Software Testing and Analysis_ _(ISSTA 2023)_. Association for Computing Machinery, New York, NY, USA, 904–916. doi:10.1145/3597926.3598105
- Yang et al. (2024) Chenyuan Yang, Yinlin Deng, Runyu Lu, Jiayi Yao, Jiawei Liu, Reyhaneh Jabbarvand, and Lingming Zhang. 2024. WhiteFox: White-Box Compiler Fuzzing Empowered by Large Language Models. _Proceedings of the ACM on Programming Languages_ 8, OOPSLA2, Article 296 (2024), 27 pages. doi:10.1145/3689736
- Yao and Liu (2026) Zhihao Yao and Sichao Liu. 2026. Failure Modes of Standalone LLM-Based Test Generation. In _2026 20th IIAI International Congress on Advanced Applied Informatics (IIAI-AAI)_. International Institute of Applied Informatics, 505–510.
- Yao et al. (2018) Zhihao Yao, Saeed Mirzamohammadi, Ardalan Amiri Sani, and Mathias Payer. 2018. Milkomeda: Safeguarding the Mobile GPU Interface Using WebGL Security Checks. In _Proceedings of the 2018 ACM SIGSAC Conference on Computer and Communications Security_ _(CCS ’18)_. Association for Computing Machinery, New York, NY, USA, 1455–1469. doi:10.1145/3243734.3243772
- Zhou et al. (2024) Chijin Zhou, Bingzhou Qian, Gwihwan Go, Quan Zhang, Shanshan Li, and Yu Jiang. 2024. PolyJuice: Detecting Mis-compilation Bugs in Tensor Compilers with Equality Saturation Based Rewriting. _Proceedings of the ACM on Programming Languages_ 8, OOPSLA2 (2024), 1309–1335. doi:10.1145/3689757
