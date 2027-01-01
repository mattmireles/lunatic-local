# NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers

> **Paper metadata**
>
> - **Authors:** Jiawei Liu, Jinkun Lin, Fabian Ruffy, Cheng Tan, Jinyang Li, Aurojit Panda, Lingming Zhang
> - **Published:** first posted to arXiv 2022-07-26
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `DOI 10.1145/3575693.3575707; arXiv:2207.13066v2`
> - **Source URL:** https://doi.org/10.1145/3575693.3575707
> - **Edition:** doi:10.1145/3575693.3575707+arxiv:2207.13066v2
> - **Ingest source:** `README/Papers/pdfs/2022-liu-nnsmith-generating-diverse-valid-test-cases.pdf`
> - **PDF SHA-256:** `0e297c1b5859fcd7b90b8cb2f741ed3a89b90f2aac81c64c3eeff0ea50082f41`
> - **HTML SHA-256:** `ff536528985beca37cac1fd5b39e71234b484dab8aa5a2b0cb7757b94bf88049`
> - **Evidence Digest:** `35ec6c50dec8102531158190d7147147997fd1869068c6e7e495a27e4e8dfc5d`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Coverage-Guided Tensor Compiler Fuzzing with Joint IR-Pass Mutation](./2022-liu-coverage-guided-tensor-compiler-fuzzing-joint.md) — cited in references (DOI 10.1145/3527317)
- **Papers:** [Fuzzing Deep Learning Compilers with HirGen](./2023-ma-fuzzing-deep-learning-compilers-hirgen.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [Fuzzing Automatic Differentiation in Deep-Learning Libraries](./2023-yang-fuzzing-automatic-differentiation-deep-learning-libraries.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [Productively Deploying Emerging Models on Emerging Platforms: A Top-Down Approach for Testing and Debugging](./2024-feng-productively-deploying-emerging-models-emerging-platforms.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [Fuzzing MLIR Compilers with Custom Mutation Synthesis](./2024-limpanukorn-fuzzing-mlir-compilers-custom-mutation-synthesis.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [The Foundation Cracks: A Comprehensive Study on Bugs and Testing Practices in LLM Libraries](./2025-jiang-foundation-cracks-comprehensive-study-bugs-testing.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [Exploring Robustness of Image Recognition Models on Hardware Accelerators](./2025-louloudakis-exploring-robustness-image-recognition-models-hardware.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [A Tale of Two DL Cities: When Library Tests Meet Compiler](./2025-shen-tale-two-dl-cities-when-library.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [An Empirical Study of Issues in GPU Kernel Libraries for LLM Systems](./2026-gao-empirical-study-issues-gpu-kernel-libraries.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [Varia: Multi-Dimensional and Pass-Targeted Differential Testing of Machine Learning Compilers](./2026-hou-varia-multi-dimensional-pass-targeted-differential.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [TENSURE: Fuzzing Sparse Tensor Compilers (Registered Report)](./2026-mahathevan-tensure-fuzzing-sparse-tensor-compilers-registered.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [Testing Deep Learning Libraries via Neurosymbolic Constraint Learning](./2026-naziri-testing-deep-learning-libraries-neurosymbolic-constraint.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [Tensor-Algebraic Property Skeletons: Guiding Agents to Construct Semantic Oracles for DL Compilers](./2026-qiu-tensor-algebraic-property-skeletons-guiding-agents.md) — cites this paper (DOI 10.1145/3575693.3575707)
- **Papers:** [From Expert Reduction to Behavioral Divergence: Tracing Numerical State through Sparse MoE Inference](./2026-zhu-expert-reduction-behavioral-divergence-tracing-numerical.md) — cites this paper (DOI 10.1145/3575693.3575707)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

*[inlinelist,1]label=(),

Price: 15.00DOI: 10.1145/3575693.3575707asplosb23main-p98-pISBN: 978-1-4503-9916-6/23/03Conference: Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2; March 25–29, 2023; Vancouver, BC, CanadaProceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS ’23), March 25–29, 2023, Vancouver, BC, CanadaCCS: Software and its engineering Software testing and debuggingCCS: Computing methodologies Neural networks

## Abstract.

Deep-learning (DL) compilers such as TVM and TensorRT are increasingly being used to optimize deep neural network (DNN) models to meet performance, resource utilization and other requirements. Bugs in these compilers can result in models whose semantics differ from the original ones, producing incorrect results that corrupt the correctness of downstream applications. However, finding bugs in these compilers is challenging due to their complexity. In this work, we propose a new fuzz testing approach for finding bugs in deep-learning compilers. Our core approach consists of (i) generating diverse yet valid DNN test models that can exercise a large part of the compiler’s transformation logic using light-weight operator specifications; (ii) performing gradient-based search to find model inputs that avoid any floating-point exceptional values during model execution, reducing the chance of missed bugs or false alarms; and (iii) using differential testing to identify bugs. We implemented this approach in NNSmith which has found 72 new bugs for TVM, TensorRT, ONNXRuntime, and PyTorch to date. Of these 58 have been confirmed and 51 have been fixed by their respective project maintainers.

###### Keywords:

Fuzzing, Compiler Testing, Deep Learning Compilers

## 1. Introduction

Deep learning (DL) compilers such as TVM (Chen et al., 2018a), TensorRT (NVIDIA, 2022), and TensorFlow XLA (Abadi et al., 2016) are increasingly being used to deploy deep neural network (DNN) models in many different applications. These compilers optimize DL models to meet desired performance, energy, and resource requirements, allowing their use by interactive or safety-critical applications deployed on a variety of devices. However, as compiler implementations are complex, we must be vigilant about detecting bugs in these systems. Compiler bugs can result in crashes or generating an incorrect executable that produces different results than those intended by the user-specified input model (Footnote 1: As deep-learning models use floating-point operations, a correctly compiled executable model can have close but not identical results as those of the input model. We do not regard this case as a bug.).

In this paper, we develop techniques to _automatically find bugs in deep-learning compilers_. Similar to prior work (Liu et al., 2022; Luo et al., 2021; Wang et al., 2020), we adopt a fuzzing and differential testing based approach: we generate random models, compile them using the compiler being tested, and then compare results obtained from the compiled model with those from a reference implementation. This basic approach faces two main challenges, which are not adequately addressed by prior work. First, how do we generate structurally _diverse_ and _valid_ models? Deep-learning compilers express a model as a computation graph of tensor operators. For better test coverage, we must ensure model diversity, which requires us to generate graphs by combining operators in different ways. However, connecting two arbitrary operators often produces invalid models, which are rejected by deep learning compilers. For example, a compiler will reject any computation graph containing a _MatMul_ (matrix multiplication) operator for which the number of rows in the first input differs from the columns for the second. Therefore, for test efficiency, our graph generation method must also ensure the validity of generated models. Second, given a compiled model, what weights/inputs should we use to run it for differential testing? Naively testing generated models with random or default weights/inputs can easily lead to floating point (FP) exceptional values, _i.e.,_ $NaN$s or infinities ($Inf$s). In such cases, we cannot compare the compiled model with its reference implementation. Therefore, to enable equivalence checking, we must be able to generate computation inputs that can avoid FP exceptional values during model execution.

We develop NNSmith, a tester for deep-learning compilers including TVM (Chen et al., 2018a), ONNXRuntime (Microsoft, 2020), and TensorRT (NVIDIA, 2022), that addresses these two challenges. NNSmith adopts a three-step approach for finding bugs: 1 first, it automatically generates an arbitrary but valid computation graph expressing some model $M_{I}$; 2 it then uses the compiler being tested to produce a compiled model $M_{O}$ from $M_{I}$, and a reference backend to produce an executable model $M_{R}$; and 3 finally it generates random inputs which it passes to $M_{O}$ and $M_{R}$, and compares their outputs.

NNSmith addresses the model and input generation challenges as follows.

**Generating diverse and valid computation graphs:** The computation graph expressing a deep-learning model consists of tensor operators with attributes attached to both the operators and graph edges. Operator attributes specify parameters such as kernel sizes that impact the operator’s semantics, while edge attributes are used to specify input and output tensor types (Footnote 2: A tensor’s type defines its shape and its elements’ data type.). Before proceeding with the actual compilation steps, deep-learning compilers check the validity of the input computation graph, _e.g.,_ whether an operator’s output tensor type matches the expected input tensor type of its downstream operators and whether an operator’s attributes are valid. In order to produce valid graphs, NNSmith aims to capture and ensure the type matching constraints of a computation graph during its generation. To do so, NNSmith requires that users provide a specification for each operator, which specifies the constraints that must be satisfied by the operator’s input tensors/attributes and also indicates the operator’s output tensor type, which NNSmith can use to check the validity of generated graphs. During NNSmith’s incremental graph generation, it inserts one candidate operator at a time by solving for the satisfiability of its type matching constraints given the existing graph. NNSmith uses an existing SMT solver (Moura and Bjørner, 2008) for constraint solving.

**Executing compiled models without FP exceptional values.** In order to meaningfully compare the outputs of a compiled computation graph with those from a reference implementation, NNSmith aims to select computation inputs (aka model weights and inputs) that do not result in $NaN$s or $Inf$s during execution. Instead of random search, NNSmith uses gradient-guided search to efficiently find viable model inputs/weights for 98% of the generated models with negligible overhead.

In addition to addressing the two main challenges above, we designed NNSmith so it can be easily extended to add support for new operators or to work with other deep-learning compilers. We do so by providing users with a framework for writing operator specifications that are needed to ensure graph validity, and by providing a library of common patterns. In our experience, using this framework and library, users can write new operator specifications in a few lines of code. We evaluated the efficacy of our approach by using NNSmith to identify bugs in TVM, ONNXRuntime, TensorRT, and PyTorch.

Over the last seven months, NNSmith found 72 new bugs in these frameworks. Developers have confirmed 58 and fixed 51 of these bugs. Our coverage evaluation also shows that NNSmith outperforms the state-of-the-art fuzzer by 1.8$\times$ for ONNXRuntime and 1.08$\times$ for TVM in _total_ branch coverage, as well as 32.7$\times$ and 10.8$\times$ respectively in _unique_ branches.

## 2. Background

### 2.1. The DNN Computation Graph

Figure 1. Sample DNN graph.

DL frameworks represent a model’s underlying computation as a directed graph of tensor operators. In this work, we focus on DNN inference, where the graph captures the forward NN computation to generate predicted labels or outputs given the model weights and some inputs. For example, the model in Figure 1 is invoked by specifying its inputs (_i.e.,_ input variables `%x0` and `%x1`) and the model weights (_i.e.,_ input variable `%w0`), and the DNN runtime computes the output tensor (`%v2`) from these inputs.

In what follows, we use the term _tensor type_ to refer to both the shape and element type of a tensor. In the DNN computation graph, each edge is marked with the tensor type that corresponds to the output of the edge’s upstream operator, as shown in Figure 1. When instantiating an operator, model developers must specify certain additional attributes that dictate its output tensor type. For example, on line 4 in Figure 1, the `Reshape` operator takes `%v1` as an input tensor and `[62,62,2]` as an attribute indicating the output shape. Because each operator expects its input tensors to be of certain types, it is often invalid to connect two arbitrary operators together by an edge: _e.g.,_ the reshape operator on line 4 is valid if and only if its upstream operator’s output (`%v1`) has $7688$ elements ($62\times 62\times 2$). This is akin to a “type checking error” in traditional programs. We say that a DNN computation graph is valid if and only if all operators in the graph are valid.

### 2.2. DL Compilers

Figure 2. Deep learning compiler workflow and bug finding.

State-of-the-art DL compilers turn a user-specified model, expressed as a DNN computation graph, into an executable implementation. As shown in Figure 2, DL compilers process an input DNN model in two stages during its compilation.

First, DL compilers need to convert an input computation graph into their own internal formats. For interoperability, DL training frameworks typically export trained models to a standardized format such as ONNX (Bai et al., 2019). DL compilers take ONNX models as input and convert them to a compiler-specific Intermediate Representation (IR) that is easier for the compiler to ompimize.

Next, DL compilers invoke various transformation passes which rewrite the input IR into a more efficient version. These passes include: graph-optimization passes that simplify the graph (_e.g.,_ constant folding) or fuse operators (merge _Add_ and _Softmax_ into _BiasSoftmax_) (ONNXRuntime, 2022a); low-level passes that optimize computation using arithmetic simplification and loop tiling/fusion, to reduce computational overheads.

Compiler bugs can occur in both the conversion and transformation phases, but bugs in the later phase are generally harder to identify and debug. To comprehensively detect both kinds of bugs, we need to test using models with a diverse graph structure and tensor operators.

### 2.3. Challenges in Finding DL Compiler Bugs

Differential testing and fuzzing (McKeeman, 1998) is a promising approach for finding DL compiler bugs. As shown in the right part of Figure 2, this approach requires synthesizing random models for compilation, then running the compiled models with random inputs, and finally comparing the generated results with those from a reference implementation.

There are several challenges facing the basic approach of fuzzing and differential testing, which are not addressed by prior work (Luo et al., 2021; Wang et al., 2020; Wei et al., 2022). Next, we illustrate these challenges using concrete examples.

Listing 1: DNN patterns that can expose compiler bugs.

⬇

**def**`M0``():`_# M0 triggers a compiler crash bug!_

`A``=``Conv2d``(...)`_# shape: (1,2,1,48)_

`B``=``Ones``(1,1,48)`_# shape: ( 1,1,48)_

**return**`A``+``B`

**def**`M1``():`_# bug NOT triggered!_

`A``=``Conv2d``(...)`_# shape: (1,2,1,48)_

`B``=``Ones``(1,2,1,``49``)`_# different shape: (1,2,1,49)_

**return**`A``+``B``[:,:,:,``:48``]`_# slice to match (1,2,1,48)_

**def**`M2``():`_# bug NOT triggered!_

`A``=``Conv2d``(...)`_# shape: (1,2,1,48)_

`B``=``Ones``(``1,1,1``)`_# trivial shape: (1,1,1)_

**return**`A``+``B`

**def**`M3``():`_# M3 can trigger a semantic bug_

`Y``=``Conv2d``(``Conv2d``(...),``...)`_# bug lies here_

`Y``=``Pow(Y``,``BIG_NUM``)`_# bug not exposed due to Infs_

**return**`Y`

**Challenge #1: Generating graphs with diverse patterns.** Finding DL compiler bugs requires generating input graphs that contain a variety of operators and connections. Some prior fuzzers (Wei et al., 2022) test only using single-operators and thus are too limiting. LEMON (Wang et al., 2020) and GraphFuzzer (Luo et al., 2021) generate multi-operator computation graphs, but they are restricted to certain types of operators and connections in order to avoid “type check” errors on the generated graphs (detailed in §6.1). These restrictions limit graph diversity, and compromise test coverage.

Listing 1 shows an example model (`M0`) generated by NNSmith which has triggered a layout analysis bug in TVM. LEMON cannot generate this model because `M0` contains non-shape-preserving operators (_e.g.,_ _Conv2d_) and connections (_e.g.,_ broadcasting) which are not supported by LEMON for ensuring graph validity. GraphFuzzer uses a different strategy to guarantee graph validity. Specifically, GraphFuzzer tries to “fix” mismatched tensor shapes in generated graphs through slicing and padding, as illustrated by line 1 in model `M1`. Unfortunately, doing so biases the generated graphs to include many slicing/padding nodes. In our example, the slice operation in `M1` would silence the layout bug found in `M0`.

**Challenge #2: Exploring diverse attributes for operators and edges.** When generating graphs, it is tempting to ignore the need to explore the operator/edge attribute space and rely on some default values. For example, `M2` of Listing 1 uses trivial attributes (_e.g.,_ always 1) to initialize operator `Ones(1,1,1)` (line 1). Unfortunately, the bug found by `M0` will not be triggered by `M2`. Since exploring different attribute values results in diverse output tensor types on edges, it further complicates the task to ensure the validity of generated graphs.

**Challenge #3: Running compiled models to produce numerically valid output.** Using arbitrary inputs and model weights to test a compiled model can result in FP exceptional values (_i.e.,_ $NaN$s and $Inf$s) during execution for differential testing. Such cases occur when the given inputs to some operator are outside of its expected domain, _e.g.,_ feeding _Sqrt_ negative values results in $NaN$s, and feeding $\emph{Pow}$ large base or exponents results in $Inf$s. Larger graphs are particularly prone to encountering FP exceptional values. For example, we have found that $NaN$/$Inf$ occurs in 56.8% of 20-node models generated by NNSmith when using PyTorch’s default weight initializer. Previous testing frameworks did not consider these issues, and consequently up to 41% of their bug reports can be false-alarms because of the undefined/non-deterministic behaviors arising from the $NaN$/$Inf$ (gbftdlie, 2020).

Clearly we should not compare the output of a compiled model to those of the reference implementation if the results themselves contain $NaN$/$Inf$. What about those scenarios with normal final results (aka without any $NaN$/$Inf$) where some internal operator has produced FP exceptional values during graph execution? For example, operator `ArgMax` can output a normal FP value even though one of its upstream operators gives it $NaN$ as input. It is a subtle requirement that we must also exclude these results from differential testing or risk incurring false positives in bug detection. This is because when handling FP exceptional values, otherwise semantically equivalent operators could produce different results. Therefore, to be able to test effectively, we must generate model inputs/weights that avoid FP exceptional values for all operators in the graph. Only then we refer to the model’s output as _numerically valid_. Otherwise, we might miss detecting bugs. As an example, Listing 1’s model `M3` can trigger a semantic bug. However, this bug is not exposed because the execution results in $Inf$ values which are not used for comparison.

## 3. NNSmith’s Design

Figure 3. Overview of NNSmith.

##### Overview of the approach.

Figure 3 shows an overview of NNSmith’s workflow. NNSmith generates random models that are valid, which are then compiled and executed. NNSmith takes as input a compiler’s type checking requirements in the form of operator specifications (§3.1), and then uses an SMT solver to generate graphs and operator attributes that meet these constraints (§3.2). Next, when running a compiled model, NNSmith uses a gradient guided search procedure to find benign weights/inputs so that no FP exceptional values are produced at any step of the execution (§3.3). Finally, NNSmith compares the results obtained from multiple deep learning libraries and compilers to those from a reference implementation to identify bugs.

### 3.1. Modeling DNN Operators

NNSmith generates random DNN models expressed as computational graphs by connecting together different operators. We aim to generate valid graphs that “type check”, _i.e.,_ graphs where each operator’s attributes and input tensor type meet requirements imposed by the compiler.

In order to generate valid graphs, we require users to provide operator specifications that explicitly state the compiler’s requirements for each operator and guarantees about its output. An operator’s specification codifies rules for checking validity and depends on its inputs and attributes: For example, the 2-D convolution operator (_Conv2d_) has several attributes, including a kernel, and takes an image as input. A model that uses a _Conv2d_ operator is valid if the input image is a rank-4 tensor that is larger than the kernel’s size.

Listing 2: Sample specification for the 2D Pooling operator.

⬇

**class**`Pool2d``(``AbsOpBase``):`

`input_type``=`_# [(input#1 types), ...]_

`[(``AbsTensor``(``float32``,``4),``AbsTensor``(``float64``,``4))]`

`output_type``=`_# [(output#1 types), ...]_

`[(``AbsTensor``(``float32``,``4),``AbsTensor``(``float64``,``4))]`

**def**`__init__``(``self``,``kh``,``kw``,``stride``,``pad``):`

`self``.``kh``,``self``.``kw``=``kh``,``kw``...`

**def**`requires``(``self``,``inputs``:``List``[``AbsTensor``]):`

`ih``,``iw``=``inputs``[0].``shape``[-2:]`

**return**`[``self``.``kw``>``0,``self``.``kh``>``0,`

`self``.``stride``>``0,``self``.``pad``>=``0,`

`self``.``kw``<=``2``*``self``.``pad``+``iw``,``...]`

**def**`type_transfer``(``self``,``inputs``:``List``[``AbsTensor``]):`

`n``,``c``,``iw``,``ih``=``inputs``[0].``shape`

`oshape``=``[``n``,``c``,`

`(``h``-``self``.``kh``+``2*``self``.``pad``)``//``self``.``stride``+``1,`

`(``w``-``self``.``kw``+``2*``self``.``pad``)``//``self``.``stride``+``1]`

**return**`[``AbsTensor``(``inputs``[0].``dtype``,``shape``=``oshape``)]`

**def**`infer_input_type``(``self``,``outputs``):`_# §3.2_

**return**`[``AbsTensor``(``outputs``[0].``dtype``,``4)]`

While our implementation includes specifications for common operators (detailed in §4), we designed NNSmith so that it is easy for users to write specification for additional operators. NNSmith specifications are written using symbolic integers and abstract tensors. An abstract tensor is specified by its data type, rank and shape. In our implementation we specify an abstrat tensor’s data type and rank using concrete values, and use symbolic integers to specify its shape. As we will see later in §3.2, NNSmith uses an SMT solver to assign concrete integers to each symbolic integer during graph generation. NNSmith operator specifications provide input and output types (specified using abstract tensors), constraints on inputs and attributes, as well as transfer rules for each operator. Listing 2 shows the operator specification for a 2-D pooling operator (_Pool2d_), and we describe each of part below:

**Inputs and outputs.** An operator’s attributes are inferred from the inputs to its `__init__` function. The class variables `input_type` and `output_type` describe the input and output tensor types respectively (Lines 2 and 2). Programmers specify a list of tuples, each tuple says what data types can be used for an input (or provided as output). In the listing, the _Pool2d_ operator accepts a single rank 4 tensor of 32-bit or 64-bit floats.

**Constraints.** The operator’s `requires` function (Line 2) returns constraints that its inputs and attributes must satisfy as a list of logical predicates. For example, among other constraints, the _Pool2d_ operator requires that the kernel size should be greater than 0 (Line 2).

**Type transfer function.** The operator uses a _type transfer function_ (Line 2) to specify how its output tensor relates to its inputs. For example, on Line 2, _Pool2d_’s type transfer function relates the shape of the operator’s output tensor to its kernel size (`self.kw` and `self.kh`) and its input shapes. Observe that the constraints output by the type transfer function become the input constraints on a downstream operator. These constraints are used to to combine constraints from connected operators in a computation graph, thereby allowing NNSmith to generate valid models.

### 3.2. Model Generation

Given a set of operator specifications, NNSmith generates models that are _topologically diverse_ and whose operators use _diverse attributes_. Below we first detail our approach for generating diverse model topologies and then present our binning based approach to assigning diverse attributes.

**Generating computation graphs.** Our model generation algorithm is designed to ensure that generated computation graphs are fully connected, as is the case with most real-world models. Additionally, it is also designed so that it can generate a rich variety of models, including ones similar to existing multi-modal and multi-task models (He et al., 2017; Baltrušaitis et al., 2018; Radford et al., 2021; Ngiam et al., 2011) that can accept multiple inputs and/or produce multiple outputs.

NNSmith generates connected computation graph by extending an existing graph while maintaining connectivity. It does so by starting with a graph that contains a single _placeholder_ node, and extending it by either (a) adding a new node whose input edges are connected to the output of an existing node (we refer to this as a _forward_ insertion) or (b) replacing an existing placeholder node with an operator node whose input edges are connected to one or more placeholder nodes (we refer to this as _backward_ insertion). In both cases, the node added by NNSmith is picked at random from the set of symbolic operator specifications (_op_) it is provided. Placeholder nodes have one output, and at the end of the graph generation process they are replaced by input nodes or by weights (which are constant inputs). Algorithm 1 shows our graph generation algorithm. We detail the steps taken when inserting a randomly selected operator (_op_) into an existing compute graph below:

1. 1.

_Type matching:_ To insert _op_, NNSmith must first find a feasible insertion point in the current graph. When using forward insertion, this means finding an output edge in the graph whose constraints (as provided by the operator that node represents) satisfy _op_’s input constraints. Similarly, when using backward insertion, this means finding a placeholder node whose output is connected to node(s) whose input constraints are satisfied by _op_’s output constraints. To do so we need to check constraint satisfaction, and we use a SMT solver for this. Rather than invoking an SMT solver for all possible insertion points, we use a simple type matching heuristic to filter out nodes that are obviously infeasible because of incompatible data types or ranks. For example, when using forward insertion for _Where(cond, T, F)_, type matching (Lines 1) will filter out any output edges which are not boolean. 2. 2.

_Constraint solving:_ Next, NNSmith generates constraints for any feasible insertion points that have not been filtered out by its type matching heuristic, and uses an SMT solver to check their satisfiability. NNSmith caches constraints for the current model (in $M.$`solver`) to reduce constraint generation overheads, and uses incremental solving (Bjørner et al., 2018) to reduce time taken for checking constraints (Line 1). 3. 3.

_Node insertion:_ As we stated previously, we use one of two approaches to insert nodes into the graph: forward insertion and backward insertion:

- •

_Forward insertion_ (Line 1) selects one group of plausible tensors ($v$) as the inputs of _op_ (Line 1) and inserts _op_ as their consumer (Line 1) if the insertion constraints are satisfiable (Line 1).

- •

_Backward insertion_ (Line 1) replaces an existing placeholder node with _op_. To do so it first determines a placeholder candidate ($v$) by matching _op_’s output type and the candidate’s type (Line 1—1). Next, it infers _op_’s input type from $v$. If _op_’s input type constraints can be satisfied for the candidate, NNSmith replaces the candidate with _op_ and creates new placeholder nodes (of the inferred types) to act as _op_’s inputs (Lines 1 and 1).

**Algorithm 1** Computation graph generation.

**Input :** Graph $M$; operator to try _op_; global constraints $C$.

**1** **Function** _Solve(_$M$, $C$, op, op’s inputs $v$_)_**:**

**2** $C\leftarrow C\cup op.$`requires`($v$)

**3** **for** _$\forall s\in op.\texttt{type\_transfer}(v)$_ **do**

**4** $C\leftarrow C\cup\{s\mathrm{.shape}_{0}\geq 1,\cdots,s\mathrm{.shape}_{s.rank-1}\geq 1\}$

**5** **return** $M$`.solver.try_add_constraints`($C$)

**6** **Function** _ForwardInsert(_$M$, op*)***:**

**7** $S\leftarrow$ ``TypeMatch(*$M.$`intermediates()`, op.`input_type`*)``

**8** $v\leftarrow$ randomly choose one _input_ combination from $S$

**9** **if** _Solve(_$M$, $\emptyset$, op, $v$_)_ **then**

**10** $M$.`insert_consumer`(v, _op_)

**11** **Function** _BackwardInsert(_$M$, op*)***:**

**12** $S\leftarrow$ ``TypeMatch(*$M.$`placeholders()`, op.`output_type`*)``

**13** $v\leftarrow$ randomly choose one set of *placeholder*s from $S$

**14** `//``Also see infer_input_type in Line 2 of Listing 2`

**15** $p\leftarrow$ new placeholders w.r.t. $\textit{op}.$`infer_input_type`(v)

**16** $o\leftarrow\textit{op}\texttt{.type\_transfer}(p)$

**17** **if** _Solve(_$M$, $\{\forall i\in[0,|v|],v_{i}\mathrm{.shape}=o_{i}\mathrm{.shape}\}$, op, $p$_)_ **then**

**18** $M$.`insert_consumer`(p, _op_)

**19** $M$.`replace_placeholder`(v, _op_)

**Attribute binning.** In addition to topological diversity, attribute diversity is also crucial as discussed in §2.3. We use the solution (model) generated by an SMT solver (Z3 (Moura and Bjørner, 2008) in our implementation) when checking satisfiability for the graph’s constraints to determine attributes. However, we found that the models produced by SMT solvers tend to pick boundary values for integer constraints. For example, when a tensor shape $D$ is constrained so that $\{d_{i}\geq 1;d_{i}\in D\}$, the Z3 SMT solver always returns models where $\{d_{i}=1;d_{i}\in D\}$, limiting the diversity of attributes in generated DNNs.

We address this problem by adding extra constraints (which we call binning constraints) that limit each attribute to a randomly chosen range. Algorithm 2 shows how we generate these binning constraints: We start from an empty set of binning constraints ($C_{b}$ in Line 2), and iterate over each attribute $\alpha$ of each operator _op_ (Line 2-2) in the graph ($M$). Note that this algorithm also considers placeholders as operators, and uses placeholder tensor shape as attributes for these operators. The binning constraints for each attribute are generated by randomly choosing from one of $k$ bins, where the $i^{th}$ bin represents the range $[2^{i-1},2^{i})$ (when $i<k$, the last bin represents the range $[2^{k-1},\infty)$), and limiting the attribute to a subset of the bin’s range. To do so, we randomly pick a bin (Line 2) for each $(\textit{op},\alpha)$, and sample two integers (_i.e.,_ $l$ and $r$) from it (Line 2). We then add $l\leq\alpha\leq r$ as the binning constraints for the $(\textit{op},\alpha)$ pair. We use bins with exponential ranges (Line 2) because, in practice, systems are more sensitive to changes in smaller values, e.g., changing a variable from 0 to 1 generally has larger effect on the output than changes from 30 to 31. Our approach of dividing ranges in exponential buckets is inspired by how AFL (Zalewski, 2018) coarsely records the hit counts for execution tuples (Google, 2019). We allow operators to provide a different, more specialized strategy, for attribute binning, and in this case we simply use the provided constraints ($C^{*}$ in Line 2) instead (details in §4).

Adding extra binning constraints to the graph’s constraints can produce an unsatisfiable constraint system, leading to a situation where we can find no attributes for a valid graph. We avoid this situation by adding constraints _only_ after a graph has been generated (Paragraph 2 in §3.2) and _only_ when doing so does not impact satisfiability. Specifically, if the solver fails to find a satisfiable assignment after adding $C_{b}$ to the graph’s constraints, we randomly drop half of the constraints and retry, until it succeeds (Line 2).

**Algorithm 2** Attribute binning.

**Input :** Graph $M$; global constraints $C$; # bins $k$.

**1** **Function** _SampleFromBin(_$i$, $k$_)_**:**

**2** **if** _$i\neq k$_ **then**

**3** $b,t\sim\mathrm{Uniform}(i-1,i)$ where $b<t$ and $b,t\in\mathbb{R}$

**4** **return** ($\lfloor 2^{b}\rfloor,\lfloor 2^{t}\rfloor$)

**5** **else**

**6** **return** $(2^{k-1},\infty)$

**7** **Function** _AttrBinning(_$M$, $C$, $k$_)_**:**

**8** $C_{b}\leftarrow\emptyset$ `//``Binning constraints to apply`

**9** **for** _$\textit{op}\in M$_ **do**

**10** **for** _$\alpha\in\textit{op}$_ **do**

**11** **if** _no specialization for $(\textit{op},\alpha)$_ **then**

**12** $i\leftarrow$ random integer $\in[1,k]$ `//``Randomly pick a bin`

**13** $l,r\leftarrow$ `SampleFromBin(*$i$, $k$*)`

**14** $C_{b}\leftarrow C_{b}\cup\{l\leq\alpha\leq r\}$

**15** **else**

**16** $C_{b}\leftarrow C_{b}\cup C^{*}(\textit{op},\alpha)$ `//``The last paragraph of §4`

**17** **while** _$\neg M$`.solver.try_add_constraints($C_{b}$)`_ **do**

**18** $C_{b}\leftarrow$ randomly select $\frac{|C_{b}|}{2}$ constraints in $C_{b}$

### 3.3. Improving Numeric Validity with Gradients

Next, NNSmith generates inputs and weights that can be used to test the generated models. We initially considered using randomly selected numbers. However, we found that the generated graphs produce FP exceptional values, including _NaN_ (not a number) and _Inf_ (infinite number). For example, when generating 20-operator graphs, FP exceptional values occur in 56.8% of generated graphs if we use random weights and inputs.

This is because some operators, which we refer to as _vulnerable operators_ (Yan et al., 2021), produce real (_e.g.,_ $\sqrt{x}$ returns $NaN$ if $x<0$) or stable (_e.g.,_ $x^{y}$ returns $Inf$ for large $x$ and $y$) results only for a subset of their input domain. If a vulnerable operator’s input lies outside of this domain, the operator outputs an FP exceptional value, which propagates through the model and impacts the model’s output, preventing us from comparing model outputs during differential testing. Table 1 lists examples of vulnerable operators we encountered in our evaluation.

| **Operator** | **Domain**                                 | **Violation** | **Loss functions**                                                    |
| ------------ | ------------------------------------------ | ------------- | --------------------------------------------------------------------- |
| _Asin_(X)    | $\|X\|\leq 1$                              | _NaN_         | $\mathcal{L}(\|X\|-1\leq 0)$                                          |
| _Div_(X, Y)  | $\|Y\|>0$                                  | _NaN_         | $\mathcal{L}(\|Y\|>0)$                                                |
| _Pow_(X, Y)  | $\left\{{X>0\atop Y\log(X)\leq 40}\right.$ | _NaN_/_Inf_   | $\left\{{\mathcal{L}(X>0)\atop\mathcal{L}(Y\log(X)-40\leq 0)}\right.$ |
| _Log2_(X)    | $X>0$                                      | _NaN_         | $\mathcal{L}(X>0)$                                                    |

Table 1. Representative vulnerable operators.

| **Tensor Ineq.** | **Loss function $\mathcal{L}$**      |
| ---------------- | ------------------------------------ |
| $f(X)\leq 0$     | $\sum_{x\in X}\max(f(x),0)$          |
| $f(X)<0$         | $\sum_{x\in X}\max(f(x)+\epsilon,0)$ |

Table 2. Tensor inequality to loss function conversions.

One way to address this problem is to use additional heuristics to extend and fix vulnerable operators. For example, changing _Div_(x, y) to _Div_(x, |y|+$\epsilon$) ensures that the _Div_ operator is safe. However, this requires changing operator inputs, which limits graph diversity as discussed in §2.3. We thus propose an alternate approach, where we use a gradient-search algorithm to find inputs that ensure that the model’s output is numerically valid. Our approach is inspired by GRIST (Yan et al., 2021), though that work has the _opposite_ goal: it aims to find inputs that result in FP exceptional values.

At a high-level, our approach associates a set of loss functions with each operator. When selecting inputs, NNSmith starts with random inputs, and then iteratively refines these inputs so that no operator in the graph produces an FP exceptional value. In each iteration, NNSmith identifies the first operator in the model that produces an FP exceptional value. It then uses the set of loss functions associated with the operators to compute new model inputs and uses these for the next iteration. The algorithm terminates when no FP exceptional values are found. We provide details below:

**Loss functions for avoiding FP exceptional values.** NNSmith associates a set of loss functions with each operator, which our input search algorithm (Algorithm 3) uses to update inputs to avoid FP exceptional values. Users can specify loss functions for each operator, and below we describe our approach to producing loss functions.

As we noted above, vulnerable operators produce valid outputs (_i.e.,_ outputs that are not FP exceptional values) when inputs are drawn from a particular domain, and this domain can be expressed (or approximated) by the conjunction of a few (usually one or two) inequality predicates on the operator’s input. We refer to this conjunction of inequality predicates as the operator’s _tensor inequalities_. For example, the $Sqrt(X)$ operator takes a tensor $X$ as input, and is numerically valid if and only if $X\geq 0$ (_i.e.,_ all elements of $X$ are positive). Similarly, the $Pow(X,Y)$ operator’s numerically valid domain can be under-approximated as $X\geq 0\wedge Y\log(X)\leq 40$, which requires that all elements of $X$ be positive to avoid $NaN$s (since $Y$ might contain fractional elements) and bounds $Y\log(X)$ to avoid outputs that are too large (and would be represented by infinity)  (Footnote 3: We constrain the logarithm instead of directly using the power function to ensure that the loss function does not generate a FP exceptional value.). We associate a loss function with each predicate in an operator’s tensor inequality. We do so by first rewriting each predicate so that it is either of the form $f(X)<0$ or $f(X)\leq 0$, and then use the formulas in Table 2 to convert this cannonical form to a scalar loss. We show examples of the loss functions produced in this manner in Table 1. When an operator produces invalid outputs, the search algorithm picks which loss function to use by finding a predicate that is violated by the operator’s current input and using the loss function associated with it. For simplicity, our design assumes that a loss function is positive if and only if its associated predicate is violated by the operator’s input, allowing us to use any positive loss function associated with the operator (Line 3) without evaluating its associated predicate.

**Proxy derivative.** Given a vulnerable operator’s loss, NNSmith uses gradient propagation to compute changes to the model inputs and weights. Doing so requires computing gradients (derivatives) for each operator in the graph (Line 3). However, some operators are either undifferentiable for some inputs (_e.g.,_ _Floor_, _Ceil_, and other operators cannot be differentiated at integers) or have zero gradient in some region (_e.g.,_ _ReLU_ has gradient 0 for all negative inputs), and this prevents backward propagation. For these functions, we use _Proxy Derivative Functions_ (Bengio et al., 2013) instead of actual derivatives during gradient propagation.

Given an operator $F$ whose gradient is $0$ in region $\mathbb{U}$ we use $\frac{dF(x)}{dx}(x\in\mathbb{U})=\alpha$ as the derivative. We set $\alpha$’s sign based on the overall trend of the function, _e.g.,_ we use a positive $\alpha$ for _ReLU_ because it is monotonic. Similar to _LeakyReLU_ (Xu et al., 2015), we choose a small magnitude for $\alpha$, thus avoiding large discrepancies between the proxy and the actual derivative. On the other hand, if the operator $F$ cannot be differentiated in the region $U$, we use the closest left-derivative instead.

**Algorithm 3** Gradient-guided value search.

**1** **Function** _GradSearch(*DNN $M$, learning rate $\mu$*)_**:**

**2** $\langle X,W\rangle\leftarrow$ randomly initialized inputs and weights

**3** **OUTER**:**while** _time budget not exhausted_ **do**

**4** **for** _operator $F\_{i}$ in `TopologicalSort`($M$)_ **do**

**5** $I_{i}\leftarrow$ input to $F_{i}$

**6** $O_{i}\leftarrow F_{i}(I_{i})$

**7** **if** _$\exists$ NaN/Inf $\in O\_{i}$_ **then**

**8** $\mathcal{L}\leftarrow$ first positive loss functions of $F_{i}$

**9** $\langle X,W\rangle\leftarrow\langle X,W\rangle-\mu\nabla_{\langle X,W\rangle}\mathcal{L}(I_{i})$

**10** **if** _$\langle X,W\rangle\text{ not changed}$_ **then** `//``Zero gradients`

**11** $\langle X,W\rangle\leftarrow$ randomly initialized values

**12** **else if** _$\exists$ NaN/Inf $\in\langle X,W\rangle$_ **then**

**13** Replace NaN/Inf with random values

**14** **continue** **OUTER** `//``Go to Line 3`

**15** **return** $\langle X,W\rangle$

**16** **raise** failed to find viable $\langle X,W\rangle$

**Search process.** The overall input search algorithm (Algorithm 3) proceeds as follows: Given a model $M$ and time budget $T$, we first randomly initialize inputs and weights $\langle X,W\rangle$ (Line 3) used by the first iteration of the search algorithm (Line 3). In each iteration, we find the first operator (in topological order, Line 3) that produces an FP exceptional value (Line 3). We use its loss function as an optimization objective (Line 3) to tune $\langle X,W\rangle$. If the gradient is neither zero nor a FP exceptional values then we move on to the next iteration (Line 3), otherwise we restart the search with a different initial value (Line 3 and 3). The algorithm throws an exception (Line 3) if it does not terminate within the time budget.

Because loss functions can vary by orders-of-magnitude across operators, we use Adam (Kingma and Ba, 2014), an adaptive learning rate scheduling algorithm, to set the learning rate. We also reset the learning rate whenever we switch the loss functions used for optimization (as would be the case when an iteration finds a different operator). While this design can lead to a scenario where optimizing for one operator leads to another producing invalid outputs and vice-versa, we found that this to be rare in practice (it occurred less than 1% of the time). We found that the most common reason for the search algorithm failing was that the model has no valid inputs.

## 4. Implementation

NNSmith is implemented in 5157 lines of Python code. Consistent with Algorithm 1, NNSmith outputs a symbolic graph and its SMT solution for being valid with the help of the Z3 (Moura and Bjørner, 2008) solver. We then concretize the symbolic graph by invoking the materialized PyTorch functors in the topological order, and export the model to the deployment-friendly ONNX (Bai et al., 2019) format using PyTorch’s exporter. We also use PyTorch to implement our algorithm for finding model inputs/weights that result in numerically valid output (§3.3).

Since DL compilers vary in operator and data type support, we infer the set of operators supported by the compiler being tested by trying to compile single-operator models with different data types. We use this information when generating graphs, so as to avoid “_Not-Implemented_” errors.

When verifying outputs from the compiled model, we regard PyTorch’s results as the oracle. We use PyTorch as the reference backend over compiler cross-checking because: 1) Obtaining results from PyTorch is a “_free_” lunch which is a by-product of gradient-based value searching; 2) Current DL compilers support different operator sets or data types, implying that cross-checking is limited to the common set of their support matrices; and 3) PyTorch’s results are more trustworthy for being a better-tested interpreter, which has been used to produce oracles in many downstream compilers. In rare cases value inconsistency (1 out of 72 in our bug finding) can happen in PyTorch’s converter which makes it unclear whether the bug comes from the converter or the compiler. Therefore, for better fault localization, if the compiler and PyTorch disagree on the model outputs, we further compare it with the compiler “O0” mode at an extra cost of re-compilation. If the “O0” mode also disagrees with the optimized model, we then are confident the compiler’s optimization must be wrong.

We wrote operator specifications in NNSmith using information obtained from framework documentation (PyTorch, 2021) and source code (ONNXRuntime, 2022b). To simplify this task, we implemented several meta types including, unary/binary, reduce and broadcast that further reduce the amount of code needed to specify an operator. Using these, we found that we could implement 59 (out of 73) operator specification within 4 lines of code. Furthermore, even for the most complex specification, which was for _Conv2d_, the `requires` function has 9 inequalities and the `type_transfer` function is only 7 lines of code (formatted by PEP8 (Rossum et al., 2013)) that can be quickly implemented in a few minutes. Furthermore, these specifications can be written once and then shared by all compilers that can accept ONNX models as input.

Regarding the $C^{*}$ in attribute binning (Line 2 in Algorithm 2), our current implementation uses the following default settings: 1) we add one extra bin that contains only one integer “0” for the “padding” attribute in _Conv2d_, for that padding can also be 0; 2) similarly, for the “padding” attribute in _ConstPad_, _ReplicatePad_, and _ReflectPad_, we add both the 0-bin and negative bins that for supporting zero and negative padding; 3) we specifically handle for the indexing ranges (_i.e.,_ “start” and “end” attributes) in _Slice_ to make sure the range is valid to its input tensor shape.

## 5. Evaluation

### 5.1. Experimental Setup

**Metrics.** We mainly target the following metrics for evaluation:

- •

_Code coverage_: Following prior fuzzing work (Böhme et al., 2022; Böhme et al., 2017; Wei et al., 2022), we trace source-level branch coverage for both the entire systems and their pass-only components, measuring 1) _total_ coverage counts all hit branches; and 2) _unique_ coverage counts unique branches (“hard” branches) that other baselines cannot cover.

- •

_Bug counting_: Following prior work (Weimer, 2006; Wei et al., 2022; Liu et al., 2022), we use the number of independent patches as the number of detected bugs, except that we directly count the number of bug reports for closed-source systems (_i.e.,_ TensorRT) and unfixed ones.

**Baselines.** We compare NNSmith with both the state-of-the-art general DNN model generators (LEMON and GraphFuzzer) and fuzzer specifically designed for TVM (_i.e.,_ Tzer).

- •

LEMON (Wang et al., 2020) is a mutation-based model generator that mutates pre-trained Keras (Google, 2015) models (Wang et al., 2021). We convert Keras models into ONNX, to reuse the same differential testing and evaluation framework of NNSmith for fair comparison;

- •

GraphFuzzer (Luo et al., 2021) generates models by randomly connecting nodes from a block corpus. While LEMON is limited to shape-preserving unary operators, GraphFuzzer also supports non-unary operators by aligning input tensor shapes with slicing/padding and uses specific attributes to create shape-preserving instances for a few non-shape-preserving operators such as _Conv2d_. As its implementation is not open-sourced, for a fair comparison, we reimplemented its main design, _e.g.,_ stitching operators via padding/slicing, by replacing NNSmith’s specification-based node insertion.

- •

Tzer (Liu et al., 2022) is a coverage-guided and mutation-based fuzzer targeting TVM’s low-level IR. As DNNs generated by NNSmith can also be lowered to low-level IR, we compare Tzer with NNSmith to see if NNSmith can well cover low-level optimizations as Tzer.

**Systems under test.** NNSmith finds bugs in the following commonly used compilers:

- •

ONNXRuntime (ONNXRuntime, 2022a) (by Microsoft) is a graph-optimized DNN library for ONNX models, with over 130 source files on various graph optimizations. Like many runtime-based frameworks (_e.g.,_ PyTorch), though ONNXRuntime enables optimizations, the optimized graph will still be directly mapped into pre-compiled kernel functions (_i.e.,_ no code generation). To evaluate pass-only coverage, only files under `onnxruntime/core/optimizer` are instrumented;

- •

TVM (Chen et al., 2018a) is an end-to-end compiler for deploying DNNs on various platforms. In addition to 61 graph-level passes, TVM also performs up to 58 low-level optimizations to generate highly optimized target code. As a front end, ONNX models will be converted into TVM’s graph-level IR to perform further optimization. TVM also has a much higher coverage upper limit (_i.e.,_ 116k) than ONNXRuntime (_i.e.,_ 65k) given its higher capability/complexity. For pass-only instrumentation, we consider files in all `transfroms` folders.

- •

TensorRT (NVIDIA, 2021) is a compiler and runtime highly optimized for NVIDIA GPUs and has been used by more than 350k developers across 27.5k companies. Since TensorRT is closed-sourced, we exclude it for coverage evaluation.

**Experimental configuration.** The testbed hardware configurations include: 1) Intel 10700k CPU (16 threads); 2) 64 GB memory (3200 Mhz); and 3) 2TB NVMe SSD. The operating system is Ubuntu 20.04 and targeted DL systems are compiled by Clang 14 under release mode. Except that we performed bug findings on various latest compiler versions over the last tenvspace months, the default software versions used in evaluation are: ONNXRuntime v1.12 (`c556f5`), TVM v0.8 (`9ab3a1`), TensorRT v8.4 and PyTorch v1.13 (`dev20220615`).

When evaluating NNSmith, for Algorithm 1 we choose between forward and backward at every insertion randomly with equal probability. For the binning approach we use $k=7$ bins (§3.2) to ensure a decent amount of attribute diversity while keeping the models small for fuzzing efficiency. For the gradient search, the initial learning rate is set to be 0.5, $\epsilon$ in the tensor inequality loss function is set to $10^{-10}$. While LEMON does not explicitly control the graph sizes (since it mutates existing models), we set the default generated graph size of NNSmith and GraphFuzzer to be 10. For coverage evaluation, we run fuzzers for 4 hours by default (following Tzer (Liu et al., 2022)) as we observe that code coverage curves generally converge before that point (_e.g.,_ as shown in Figure 4).

### 5.2. End-to-end Coverage Efficiency

(a) ONNXRuntime

(b) TVM

Figure 4. Total branch coverage over time (_all_ files).

(a) ONNXRuntime

(b) TVM

Figure 5. Total branch coverage over test cases (_all_ files).

(a) ONNXRuntime

(b) TVM

Figure 6. Total branch coverage over time (_pass_ files).

(a) ONNXRuntime

(b) TVM

Figure 7. Venn diagram of overall coverage (total coverage shown in parenthesis).

We first compare NNSmith with our graph-level baselines (_i.e.,_ GraphFuzzer and LEMON) in terms of code coverage on TVM and ONNXRuntime (since TensorRT is closed-sourced). Figure 4 shows the coverage growth (_y_ axis) over four hours (_x_ axis). As is shown in the Figure, NNSmith beats the 2nd-best baseline (_i.e.,_ GraphFuzzer) by 1.8$\times$ on ONNXRuntime and by 1.08$\times$ on TVM. NNSmith also achieves a decent percentage of total coverage, _i.e.,_ 17.9% on ONNXRuntime and 18.6% on TVM  (Footnote 4: Note that it is unlikely for NNSmith to achieve perfect overall coverage as there are many other irrelevant components related to debugging, auto-tuning (Zheng et al., 2020; Chen et al., 2018b), etc. For instance, existing Linux kernel fuzzers (Kim et al., 2020) can only achieve 0.8-10.5% coverage.). Figure 5 further shows the number of generated test cases (_x_ axis) within 4 hours and their accumulated total coverage (_y_ axis, consistent to Figure 4). We can observe that with fewer test cases generated within the same time limit (mainly due to the overhead incurred by constraint solving), NNSmith can still achieve higher coverage than the 2nd-best baseline (_i.e.,_ GraphFuzzer), indicating that NNSmith can generate higher-quality test cases. It is also worth noting that LEMON is the slowest technique (_e.g.,_ up to 103$\times$ slower than NNSmith). The reason is that LEMON mutates real-world models which can be very costly to run. We also have similar observations on the pass-only coverage. For example, as shown in Figure 6, NNSmith outperforms GraphFuzzer by 1.85$\times$ on ONNXRuntime and 1.09$\times$ on TVM, showing its effectiveness for testing compiler transformation passes.

Another interesting observation is that NNSmith’s coverage improvement on TVM is relatively smaller than that on ONNXRuntime (1.08$\times$ v.s. 1.8$\times$). This can be inferred by the difference in their fundamental designs. While ONNXRuntime implements over 130 optimization files targeting various specific graph patterns, TVM’s graph-level optimization is more general. For example, TVM’s operator fusion does not check specific operator types, but high-level operator properties such as _injective_, _reduce_, etc. Therefore, TVM’s coverage is less sensitive to the diversity of generated graph patterns.

To show the _unique_ coverage for each studied technique, Figure 7 further breaks down the coverage sets of different fuzzers through Venn diagrams (Wikipedia contributors, 2022). It shows that NNSmith can achieve much higher _unique_ coverage than the 2nd-best baseline (_i.e.,_ LEMON), _e.g.,_ 32.7$\times$ higher on ONNXRuntime and 10.8$\times$ higher on TVM. Despite that GraphFuzzer beats LEMON in total coverage, LEMON contrastingly outperforms GraphFuzzer in unique coverage. This is because LEMON has a different design from NNSmith and GraphFuzzer: it mutates existing _real-world_ models rather than generating new models from scratch, creating different model patterns. Please note that we omitted the _unique_ coverage distribution analysis for pass-only files as it follows a similar pattern as Figure 7.

(a) All files.

(b) Pass-only files.

Figure 8. NNSmith vs. Tzer.

Figure 8 also compares NNSmith against Tzer on TVM (as Tzer is specifically designed for TVM). On all TVM files, NNSmith as a general graph-level fuzzer, can outperform state-of-the-art IR-level TVM-specific fuzzer by 1.4$\times$ in _total_ coverage and 13$\times$ in _unique_ coverage. Interestingly, while other graph-level baselines can at most _exclusively_ cover 117 branches (_i.e.,_ LEMON in Figure 7(b)), Tzer has an _unique_ coverage of 461. This is because Tzer directly manipulates low-level IR and some low-level operations are not exposed at the graph level. Moreover, in terms of pass-only coverage, NNSmith outperforms Tzer even more, e.g., by 123$\times$ in _unique_ coverage, demonstrating the superiority of graph-level fuzzing.

### 5.3. Ablation Study

**Attribute binning.** Figure 9 evaluates the effectiveness of attribute binning from the perspective of redundancy. Note that for implementation convenience we use the type system from TVM’s Relay IR (parsed from ONNX models) to distinguish operators.It shows that within 4 hours, our binning approach achieves 2.07$\times$ _unique_ operator instances, which are distinguished by input types and operator attributes.

Turning to system coverage, as shown in Figure 10, attribute binning improves the _unique_ branch coverage by 2.2$\times$ for ONNXRuntime (Figure 10(a)) and 1.8$\times$ for TVM (Figure 10(b)). The total coverage improvement is relatively subtle (up to 2.3%) as the binning approach aims at covering the hard-to-hit branches whose proportion is expected to be minor. For example, simply importing TVM’s libraries with “`import tvm`” can hit 4015 branches but those branches are unlikely to have bugs.

Figure 9. Normalized unique operator instances tested.

(a) ONNXRuntime

(b) TVM

Figure 10. Impact of attribute binning on coverage.

**Gradient guidance.** Figure 11 evaluates the effectiveness of three input/weight searching methods: 1) Sampling: randomly initializing test case values; 2) Gradient (Proxy Deriv.): searching values via the full gradient-based approach; and 3) Gradient: method two without proxy derivatives. The experiment is conducted on three model groups, each of which contains 512 models of 10, 20 and 30 nodes respectively. Every model has at least one vulnerable operator. The _Sampling_ baseline randomly samples values from the range of $[1,9]$ which is empirically obtained selecting the best one from various tested ranges. For fairness, all methods run on the same groups of models with the same initial weights/inputs generated by the _Sampling_ baseline. We assign different per-model searching timeouts (_i.e.,_ $i\times 8$ms where $i\in[1,8]$) to each method and observe the ratio of models with numeric-valid inputs/weights (_y_-axis) over group-wide average searching time (_x_-axis). Figure 11 shows that our full gradient search improves the numerical validity of _Sampling_ by 1.16-1.34$\times$ as the node size/difficulty grows. Also, the proxy derivative mechanism consistently helps our gradient search achieve higher success rate within shorter amount of time.

We also observe that searching time is negligible compared with model generation time, _e.g.,_ generating a 10-node model costs 83ms on average while our gradient-based searching only takes 3.5ms (**4.2%**) to achieve a success rate of **98%**.

Figure 11. Effectiveness of gradient-based search.

### 5.4. Bug Study

|                            | Transformation | Conversion | Unclassified | Total      |
| -------------------------- | -------------- | ---------- | ------------ | ---------- |
| ONNXRuntime                | 10             | 0          | 2            | 12         |
| TVM                        | 29             | 11         | 0            | 40         |
| TensorRT                   | 4              | 2          | 4            | 10         |
| PyTorch Exporter           | –              | 10         | –            | 10         |
| **Total** (Crash/Semantic) | 43 (34/9)      | 23 (18/5)  | 6 (3/3)      | 72 (55/17) |

Table 3. Bug distribution.

To date, NNSmith has uncovered **72** _new_ bugs as shown in Table 3, where **58** have been _confirmed_ and **51** have been _fixed_. Others are awaiting developer responses. Interestingly, in addition to compiler bugs, since NNSmith generates models through PyTorch ONNX exporter (§4), it also found 10 conversion bugs in PyTorch as a by-product. Among the bugs we found, 17 are semantic bugs (result inconsistencies with PyTorch) and 55 are crash bugs (segmentation faults or exceptions). In total, there are **43** _transformation_ bugs in ONNXRuntime (10), TVM (29) and TensorRT (4), accounting for the majority of the detected bugs (Footnote 5: We classify bugs first based on code inspection (when possible); otherwise, we classify a bug as transformation bug if its individual operators cannot reproduce the issue separately.). We found that most of these were optimization bugs: of the 27 fixed transformation bugs we found, **21** are _optimization_ bugs (and the remaining one is an _unclassified_ bug in TensorRT whose code is not available).

Of the 72 bugs we found, **49** bugs cannot be triggered using the algorithms implemented by LEMON or GraphFuzzer. Of these 31 are transformation bugs and 14 are conversion bugs. LEMON’s algorithms can trigger at most 17 of all bugs we found, while GraphFuzzer’s algorithms can trigger at most 23 of these. The core difference is that these prior approaches limit how non-shape preserving operators are connected in the graph, thus limiting graph diversity. In addition to this theoretical analysis, we also evaluated all tools by running them for four hours under the _same_ setting (_e.g.,_ all on the _default_ compiler versions as shown in § 5.1), NNSmith triggers **38** _unique_ crashes (by error messages) for ONNXRuntime and **13** for TVM, while LEMON triggers none and GraphFuzzer only triggers 1 crash for each of ONNXRuntime and TVM. For instance, the only ONNXRuntime bug detected by GraphFuzzer is the wrong fusion to a double-precision _ReLU-Clip_ connection (element-wise and thus shape-preserving).

We next describe transformation and conversion bugs we found by illustrating prominent bug patterns with examples. We use $\bigstar$ to denote bugs _exclusively_ found by NNSmith.

**Transformation bugs.** _Wrong expression simplification:_ We found 5 such bugs in ONNXRuntime (4) and TVM (1). One bug^★ happens in `FuseMatMulScale` when ONNXRuntime optimizes $(s_{a}\cdot A)@(s_{b}\cdot B)$ to $(s_{a}\cdot s_{b})\cdot(A@B)$ for scalars $s_{a},s_{b}$ and matrices $A,B$ where $@$ denotes _MatMul_. However, when $B$ is a $1\times 1$ matrix, ONNXRuntime can mistake matrix $B$ as a scalar and rewrite it into $(s_{a}\cdot B)\cdot(\underline{A@s_{b}})$, which is illegal as _MatMul_ does not accept scalar inputs, causing a compiler exception. Prior work cannot use the non-shape-preserving _MatMul_ operator, thus missing such bugs. Wrong expression simplification can also lead to _semantic bugs_, which may lead to wrong decisions in downstream AI applications, introducing security threats in critical scenarios (_e.g.,_ self-driving). For example, TVM has a buggy arithmetic optimization pass that switches the order of division and multiplication when rewriting $\lfloor\frac{x\;\mathrm{mod}\;y}{i}\rfloor\times i\;\mathrm{mod}\;z$, simplifying it to $(x\;\mathrm{mod}\;y)\;\mathrm{mod}\;z$ incorrectly.

_Wrong layout analysis:_ Memory layout optimizations in TVM first rewrite layouts of the most beneficial operators (_e.g.,_ _Conv2d_) to efficient ones and then let remaining operators adapt changed layouts. We found 7 layout transformation bugs^★ in TVM, related to non-shape-preserving operators including broadcasting, reduce and slicing, which cannot be handled by prior work. For example, TVM can rewrite NCHW _Conv2d_ to the SIMD-friendly N$\frac{C}{4}$HW4c layout (NCHW4c for short), by packing every 4 elements on C to the new sub-dimension (4c). However, using this optimization when the _Conv2d_ is followed by a _Slice_ operator whose stride for C is greater than one causes TVM to crash. GraphFuzzer cannot find this bug because to ensure shape alignment it always uses a stride of 1.

_Integer type mismatch:_ DL compilers, like traditional compilers (_e.g.,_ LLVM (Lattner, 2002)), leverage IRs to simplify optimization. IR type mismatch can happen if one pass makes wrong assumption for the IR being transformed. This is especially a pain for TVM: we found 9 bugs^★ stopping the compilation due to `int32`-`int64` mismatch and one core TVM developer also admits that _“TVM has a pretty fragile system of using i32 vs i64; I personally experienced it a few times before…”._`int64` is often introduced by shape-related operators (_e.g.,_ shape attributes of _Reshape_ and _BroadcastTo_), which are not supported by prior work as they cannot handle those complicated shape constraints. Since our first bug report on such issues, there have been 12 fixes (7 from us and **5** from followers) within 5 months to resolve similar issues, one of which even blocked models in production. Interestingly, a bug we found also helped the developers find another bug that had previously been diagnosed as the outcome of a flaky test (Luo et al., 2014).

**Conversion bugs.** _Wrong scalar handling_: We found 6 crash bugs^★ triggered when TVM imports _reduce_-like operators with a scalar input. Since these operators are not shape-preserving, prior work cannot trigger such bugs. Similarly in PyTorch, when exporting _Log2_ with a scalar input, the exporter mistakenly sets its output to a rank-1 tensor instead of a scalar, causing a _semantic_ issue. A few days after our report, developers identified **37** other _similar bugs_. Concurrently, NNSmith also identified a subset of these bugs, but in our evaluation we only treat the first bug (_Log2_) as one found by NNSmith.

_Wrong broadcasting:_ Given a 3-way broadcasting operation*Where*$(C_{1\times 1},T_{3\times 1},F_{2})$, a TVM bug^★ causes the lower-ranked tensor $F_{2}$ being ignored during shape inference, resulting in the wrongly inferred shape $3\times 1$, which should be $3\times 2$. This incurs a compiler failure in later phases. Another TVM bug^★ causes an import failure to _MatMul_ with single-rank broadcasting (one input is a vector) and notably, one month after our bug report, real-world TVM users also encountered such issues and pushed for its fix, showing that NNSmith can synthesize real-world model patterns. Prior work cannot detect them since their design are incompatible with broadcasting operations.

_Data type mismatch:_ Operators’ data type supports vary by ONNX versions, which are often mishandled. For example, PyTorch can mistakenly (and silently) export _Clip_ whose data type is `int32` which is not supported by ONNX version 11. Such ill-formed models will be rejected by most compilers; however, it can also be mistakenly compiled by TensorRT, producing unexpected model outputs (_i.e.,_ semantic bugs in TensorRT), due to the wrongly interpreted attributes.

**False alarms.** As we discussed in the introduction, floating point semantics (Priest, 1992; Overton, 2001) mean that even correct optimizations can lead to scenarios where an optimized model’s output differs from the reference output. Consequently, we check output equivalence by checking that the distance between model outputs,when scaled by their overall magnitude is small. However, in some cases valid optimizations can lead to a large relative change in outputs and produce false alarms. For example, when feeding the _Sigmoid_ with a large value, the optimized output can be 1 whereas the reference one is less than (though very close to) $1$. When it provides the input to a _Floor_ operator, the optimized output will differ from the reference output by $1$, To reduce false alarms, we use a high error tolerance in comparison. In addition, false positives share similar structural patterns (_e.g.,_ _Sigmoid_ followed by _Floor_ and _Equal_ for float-pointing inputs) that we can easily filter. Thus it did not cause large trouble for us.

## 6. Related Work

Since the first proposal of fuzzing (Miller et al., 1990), various techniques have been proposed for fuzzing systems of different application domains (Boehme et al., 2021; Li et al., 2018; Manès et al., 2019; Zou et al., 2021; Trippel et al., 2021; Dewey et al., 2014; Luo and Demsky, 2021; Liu et al., 2021; Neal et al., 2021; Theodoridis et al., 2022). In this section, we mainly talk about the most closely related work in DL system fuzzing and compiler fuzzing.

### 6.1. DL System Fuzzing

In recent years, a number of techniques have been proposed to test DL libraries and compilers. As one of the first techniques in this direction, CRADLE (Marcozzi et al., 2019) directly runs existing DNN models on different DL libraries to detect potential inconsistencies via differential testing.Later on, AUDEE (Guo et al., 2020) and LEMON (Wang et al., 2020) further extend CRADLE by applying search-based mutation strategies on the DNN models and their inputs to cover more library code. While AUDEE mainly focuses on mutating layer parameters and weight/input tensors, LEMON further applies more advanced mutation rules, including layer deletions/additions. Meanwhile, to ensure correctness of generated models, LEMON (Wang et al., 2020) only mutates type-preserving operators (or blocks of operators) from the real-world models, to avoid handling type constraints.However, there are many non-shape-preserving operator types, _e.g.,_ even the commonly used _Conv2d_ cannot be completely handled by LEMON. More recently, GraphFuzzer (Luo et al., 2021) allows a slightly larger operator search space using padding/slicing to align unmatched tensor shapes and also specifically controls the attributes of shape-changing operator types to create shape-preserving instances (_e.g.,_ _Conv2d_ with kernel size/stride of 1). However, this design still substantially limits model diversity (as demonstrated in §2.3). The very recent (and concurrent) Muffin work (Gu et al., 2022) shares a similar limitation as GraphFuzzer: it uses “reshaping” layers to align tensor shapes during model generation; in addition, Muffin focuses on finding bugs in traditional DL libraries rather than DL compiler bugs. In this work, we aim to support more diverse/valid model generation for DL compiler fuzzing via a fundamentally different design powered by symbolic constraint solving (Cadar and Sen, 2013) and gradient-driven search.

To complete DL system testing at the model level, researchers have also proposed DL system fuzzing techniques focusing on directly generating or manipulating the low-level model IRs (Pankratz, 2020; Liu et al., 2022). TVMFuzz (Pankratz, 2020) aims to automatically generate arbitrary low-level IRs based on a set of predefined grammar rules for fuzzing the popular TVM compiler (Chen et al., 2018a). The more recent Tzer work (Liu et al., 2022) leverages coverage feedback to perform joint mutation of both the low-level IR and optimization passes for TVM. While Tzer has shown promising results over TVMFuzz, the low-level IR mutation adopted by Tzer can hardly test the graph-level optimizations widely adopted by various DL compilers (as shown in §5.2).

In recent years, researchers have also investigated techniques to fuzz each DL library API in isolation. Since DL APIs are usually exposed in Python, a dynamically typed language, prior techniques, such as Predoo (Zhang et al., 2021), require users to manually set up the function arguments, and can only be evaluated on a limited number of APIs. To address this challenge, FreeFuzz (Wei et al., 2022) dynamically traces API executions from various sources (including documents, developer tests, and model zoos), and generates new tests by mutating traced inputs. More recently, DeepREL (Deng et al., 2022) aims to automatically infer relational APIs (e.g., APIs that return the same values/statuses when given the same inputs), and then leverages such API relations as test oracle for catching more bugs than FreeFuzz.While such API-level testing techniques are adequate for testing first-generation DL libraries (§2.1), they can hardly find bugs in graph-level optimizations (e.g., 86% of the transformation bugs detected by NNSmith require multiple operators to trigger).

### 6.2. Compiler Fuzzing

As one of the most widely studied compiler fuzzing approaches in the literature (Marcozzi et al., 2019), _grammar-based_ techniques (such as Csmith (Yang et al., 2011), jsfunfuzz (Security, 2007), and LangFuzz (Holler et al., 2012)) aim to generate syntactically valid input programs acceptable by the underlying compilers. While effective, it is hard for grammar-based techniques to ensure the semantic correctness of the generated programs to cover deep code paths, and highly specialized analyses have to be employed for specific languages. Therefore, various _mutation-based_ techniques (Le et al., 2014; Donaldson et al., 2017; Sun et al., 2016; Le et al., 2015; Zhang et al., 2017) have also been proposed for fuzzing compilers via mutating existing seed input programs.Moreover, given the advances in DL, researchers have also proposed _learning-based_ techniques for compiler fuzzing. DeepSmith (Cummins et al., 2018) and DeepFuzz (Liu et al., 2019) directly leverage recurrent neural networks (RNNs) to generate test programs from scratch, while Montage (Lee et al., 2020) performs mutation-based fuzzing, and replaces code snippets of the seed programs with new code fragments generated by RNNs. More recently, researchers have also leveraged the advanced pre-trained language models (e.g., GPT (Brown et al., 2020)) for more powerful test program generation for compiler fuzzing (Ye et al., 2021). Such existing compiler fuzzing techniques can be potentially applied to the low-level IRs (C-like) for fuzzing DL compilers (Liu et al., 2022). However, they can be hardly directly applied for graph-level DL compiler fuzzing, and our study has also shown the superiority of NNSmith over state-of-the-art IR-level DL compiler fuzzer.

## 7. Conclusion

NNSmith is a tool for generating diverse and valid test cases for deep learning compilers. It creates abstract operator models to ensure the validity of the generated models, and further utilizes incremental graph generation and attribute binning to ensure its diversity. To avoid false alarms and bug escapes, NNSmith leverages gradient search to find inputs that do not introduce NaN/Inf in the computation. NNSmith is easily extensible to support new operators with few lines of code. Lastly, NNSmith is implemented to generate models in the popular format ONNX and is readily applicable to any systems with ONNX support. To date NNSmith has found 72 new bugs in TVM, TensorRT, ONNXRuntime, and PyTorch, 58 of which have been confirmed or fixed, demonstrating its effectiveness.

## Acknowledgments

We thank the ASPLOS reviewers for their insightful comments. We also thank Yuanyi Zhong, Lingfan Yu and Leyuan Wang for insightful discussions in the early stages of the project, Jinjun Peng for helping open-source the project, and the the NYU IT High Performance Computing group for providing computing resources. This work was partially supported by the National Science Foundation grants CCF-2131943 and CCF-2141474, a Google research award, a Meta research award, an AMD research award, and a gift from Microsoft Corporation.

## Appendix A Artifact Appendix

### A.1. Abstract

The artifact contains evidence of bug finding, source code of NNSmith’s prototype, and user-friendly HTML documentation for re-generating the results. Specifically, it includes (1) links to bugs reported by the authors as real-world bug finding evidence, and (2) scripts and code to re-generate main results in § 5. To make artifact evaluation as simple as possible, our artifact is packaged into a pre-built docker image, along with a detailed and friendly HTML documentation. To fully evaluate the artifact, a X86-CPU platform with docker access is needed, with approximately 21 hours of machine time and 1 hour of manual inspection time.

### A.2. Artifact check-list (meta-information)

- •

**Run-time environment:** Linux.

- •

**Hardware:** X86 CPU.

- •

**Metrics:** C++ source-level branch coverage.

- •

**How much disk space required (approximately)?:** 256GB.

- •

**How much time is needed to prepare workflow (approximately)?:** A few minutes to install and import the docker container image.

- •

**How much time is needed to complete experiments (approximately)?:** About 21 hours of machine time and 1 hour of manual inspection time.

- •

**Publicly available?:** Yes.

- •

**Code licenses (if publicly available)?:** Apache-2.

- •

**Archived (provide DOI)?:** 10.5281/zenodo.7222132

### A.3. Description

#### A.3.1. How to access.

The artifact can be downloaded from `https://zenodo.org/record/7222132`.

#### A.3.2. Hardware dependencies.

A computer with X86 CPU and disk space of over 256 gigabytes.

#### A.3.3. Software dependencies.

Docker.

### A.4. Installation

There are two common ways to install the docker image:

To directly install the docker image from the Docker Hub (`https://hub.docker.com/repository/docker/ganler/nnsmith-asplos23-ae`)repository: `docker pull ganler/nnsmith-asplos23-ae`

To import the image locally from the Zenodo repository (`https://zenodo.org/record/7222132`):

`tar xf NNSmith-ASPLOS23-Artifact.tar.gz`

`export IMG=ganler/nnsmith-asplos23-ae:latest`

`cat nnsmith-ae.tar | docker import - $IMG`

### A.5. Experiment workflow

Please open `html/index.html` in your browser or use the online documentation (`http://nnsmith-asplos.rtfd.io/`) for detailed installation and evaluation steps.

The overall logical workflow of experiments includes:

1. 1.

Install and run the docker image. 2. 2.

Running NNSmith and baselines on instrumented TVM and ONNXRuntime for 4 hours each to get code coverage reports. 3. 3.

Visualize coverage in coverage trends and Venn diagram.

### A.6. Evaluation and expected results

All instructions and steps to reproduce our experimental results are in the artifact documentation (`html/index.html` or `http://nnsmith-asplos.rtfd.io/`).

The steps for main experiments are included in the “Evaluating artifact” chapter which re-generates results in § 5.2 and § 5.4. We also include instructions to re-generate non-main experiments (_i.e.,_ ablation study in § 5.3) in the “Read more” chapter.

## References

- Abadi et al. (2016) Martín Abadi, Paul Barham, Jianmin Chen, Zhifeng Chen, Andy Davis, Jeffrey Dean, Matthieu Devin, Sanjay Ghemawat, Geoffrey Irving, Michael Isard, et al. 2016. Tensorflow: A system for large-scale machine learning. In _12th USENIX symposium on operating systems design and implementation (OSDI 16)_. 265–283.
- Bai et al. (2019) Junjie Bai, Fang Lu, Ke Zhang, et al. 2019. ONNX: Open Neural Network Exchange. `https://github.com/onnx/onnx`.
- Baltrušaitis et al. (2018) Tadas Baltrušaitis, Chaitanya Ahuja, and Louis-Philippe Morency. 2018. Multimodal machine learning: A survey and taxonomy. _IEEE transactions on pattern analysis and machine intelligence_ 41, 2 (2018), 423–443.
- Bengio et al. (2013) Yoshua Bengio, Nicholas Léonard, and Aaron C. Courville. 2013. Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation. _ArXiv_ abs/1308.3432 (2013).
- Bjørner et al. (2018) Nikolaj Bjørner, Leonardo de Moura, Lev Nachmanson, and Christoph M Wintersteiger. 2018. Programming Z3. In _International Summer School on Engineering Trustworthy Software Systems_. Springer, 148–201.
- Boehme et al. (2021) Marcel Boehme, Cristian Cadar, and Abhik Roychoudhury. 2021. Fuzzing: Challenges and Reflections. _IEEE Softw._ 38, 3 (2021), 79–86.
- Böhme et al. (2017) Marcel Böhme, Van-Thuan Pham, Manh-Dung Nguyen, and Abhik Roychoudhury. 2017. Directed greybox fuzzing. In _Proceedings of the 2017 ACM SIGSAC Conference on Computer and Communications Security_. 2329–2344.
- Böhme et al. (2022) Marcel Böhme, László Szekeres, and Jonathan Metzman. 2022. On the Reliability of Coverage-Based Fuzzer Benchmarking. In _44th IEEE/ACM International Conference on Software Engineering, ser. ICSE_, Vol. 22.
- Brown et al. (2020) Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. 2020. Language models are few-shot learners. _Advances in neural information processing systems_ 33 (2020), 1877–1901.
- Cadar and Sen (2013) Cristian Cadar and Koushik Sen. 2013. Symbolic execution for software testing: three decades later. _Commun. ACM_ 56, 2 (2013), 82–90.
- Chen et al. (2018a) Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Yan, Haichen Shen, Meghan Cowan, Leyuan Wang, Yuwei Hu, Luis Ceze, et al. 2018a. TVM: An automated end-to-end optimizing compiler for deep learning. In _13th USENIX Symposium on Operating Systems Design and Implementation (OSDI 18)_. 578–594.
- Chen et al. (2018b) Tianqi Chen, Lianmin Zheng, Eddie Yan, Ziheng Jiang, Thierry Moreau, Luis Ceze, Carlos Guestrin, and Arvind Krishnamurthy. 2018b. Learning to optimize tensor programs. _Advances in Neural Information Processing Systems_ 31 (2018).
- Cummins et al. (2018) Chris Cummins, Pavlos Petoumenos, Alastair Murray, and Hugh Leather. 2018. Compiler fuzzing through deep learning. In _Proceedings of the 27th ACM SIGSOFT International Symposium on Software Testing and Analysis_. 95–105.
- Deng et al. (2022) Yinlin Deng, Chenyuan Yang, Anjiang Wei, and Lingming Zhang. 2022. Fuzzing Deep-Learning Libraries via Automated Relational API Inference. In _Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ (Singapore, Singapore) _(ESEC/FSE 2022)_. Association for Computing Machinery, New York, NY, USA, 44–56. `https://doi.org/10.1145/3540250.3549085`
- Dewey et al. (2014) Kyle Dewey, Jared Roesch, and Ben Hardekopf. 2014. Language fuzzing using constraint logic programming. In _Proceedings of the 29th ACM/IEEE international conference on Automated software engineering_. 725–730.
- Donaldson et al. (2017) Alastair F Donaldson, Hugues Evrard, Andrei Lascu, and Paul Thomson. 2017. Automated testing of graphics shader compilers. _Proceedings of the ACM on Programming Languages_ 1, OOPSLA (2017), 1–29.
- gbftdlie (2020) gbftdlie. 2020. Found Result Inconsistency in Graph-based Fuzz Testing. `https://github.com/gbftdlie/Graph-based-fuzz-testing/blob/master/BugDetails_DCF.md`.
- Google (2015) Google. 2015. Keras. `https://keras.io`.
- Google (2019) Google. 2019. More about AFL – Detecting new behaviors. `https://afl-1.readthedocs.io/en/latest/about_afl.html#detecting-new-behaviors`.
- Gu et al. (2022) Jiazhen Gu, Xuchuan Luo, Yangfan Zhou, and Xin Wang. 2022. Muffin: Testing Deep Learning Libraries via Neural Architecture Fuzzing. In _Proceedings of the 44th International Conference on Software Engineering_ (Pittsburgh, Pennsylvania) _(ICSE ’22)_. Association for Computing Machinery, New York, NY, USA, 1418–1430. `https://doi.org/10.1145/3510003.3510092`
- Guo et al. (2020) Qianyu Guo, Xiaofei Xie, Yi Li, Xiaoyu Zhang, Yang Liu, Xiaohong Li, and Chao Shen. 2020. Audee: Automated testing for deep learning frameworks. In _2020 35th IEEE/ACM International Conference on Automated Software Engineering (ASE)_. IEEE, 486–498.
- He et al. (2017) Kaiming He, Georgia Gkioxari, Piotr Dollár, and Ross Girshick. 2017. Mask r-cnn. In _Proceedings of the IEEE international conference on computer vision_. 2961–2969.
- Holler et al. (2012) Christian Holler, Kim Herzig, and Andreas Zeller. 2012. Fuzzing with code fragments. In _21st USENIX Security Symposium (USENIX Security 12)_. 445–458.
- Kim et al. (2020) Kyungtae Kim, Dae R Jeong, Chung Hwan Kim, Yeongjin Jang, Insik Shin, and Byoungyoung Lee. 2020. HFL: Hybrid Fuzzing on the Linux Kernel.. In _NDSS_.
- Kingma and Ba (2014) Diederik P. Kingma and Jimmy Ba. 2014. Adam: A Method for Stochastic Optimization. `https://doi.org/10.48550/ARXIV.1412.6980`
- Lattner (2002) Chris Arthur Lattner. 2002. _LLVM: An infrastructure for multi-stage optimization_. Ph. D. Dissertation. University of Illinois at Urbana-Champaign.
- Le et al. (2014) Vu Le, Mehrdad Afshari, and Zhendong Su. 2014. Compiler validation via equivalence modulo inputs. _ACM Sigplan Notices_ 49, 6 (2014), 216–226.
- Le et al. (2015) Vu Le, Chengnian Sun, and Zhendong Su. 2015. Finding deep compiler bugs via guided stochastic program mutation. _ACM SIGPLAN Notices_ 50, 10 (2015), 386–399.
- Lee et al. (2020) Suyoung Lee, HyungSeok Han, Sang Kil Cha, and Sooel Son. 2020. Montage: A Neural Network Language Model-Guided JavaScript Engine Fuzzer. In _29th USENIX Security Symposium (USENIX Security 20)_. 2613–2630.
- Li et al. (2018) Jun Li, Bodong Zhao, and Chao Zhang. 2018. Fuzzing: a survey. _Cybersecurity_ 1, 1 (2018), 1–13.
- Liu et al. (2022) Jiawei Liu, Yuxiang Wei, Sen Yang, Yinlin Deng, and Lingming Zhang. 2022. Coverage-Guided Tensor Compiler Fuzzing with Joint IR-Pass Mutation. _Proc. ACM Program. Lang._ 6, OOPSLA1, Article 73 (apr 2022), 26 pages. `https://doi.org/10.1145/3527317`
- Liu et al. (2021) Sihang Liu, Suyash Mahar, Baishakhi Ray, and Samira Khan. 2021. PMFuzz: Test Case Generation for Persistent Memory Programs. In _Proceedings of the 26th ACM International Conference on Architectural Support for Programming Languages and Operating Systems_ (Virtual, USA) _(ASPLOS 2021)_. Association for Computing Machinery, New York, NY, USA, 487–502. `https://doi.org/10.1145/3445814.3446691`
- Liu et al. (2019) Xiao Liu, Xiaoting Li, Rupesh Prajapati, and Dinghao Wu. 2019. DeepFuzz: Automatic Generation of Syntax Valid C Programs for Fuzz Testing. _Proceedings of the AAAI Conference on Artificial Intelligence_ 33, 01 (Jul. 2019), 1044–1051. `https://doi.org/10.1609/aaai.v33i01.33011044`
- Luo et al. (2014) Qingzhou Luo, Farah Hariri, Lamyaa Eloussi, and Darko Marinov. 2014. An empirical analysis of flaky tests. In _Proceedings of the 22nd ACM SIGSOFT international symposium on foundations of software engineering_. 643–653.
- Luo et al. (2021) Weisi Luo, Dong Chai, Xiaoyue Run, Jiang Wang, Chunrong Fang, and Zhenyu Chen. 2021. Graph-based Fuzz Testing for Deep Learning Inference Engines. In _2021 IEEE/ACM 43rd International Conference on Software Engineering (ICSE)_. IEEE, 288–299.
- Luo and Demsky (2021) Weiyu Luo and Brian Demsky. 2021. C11Tester: A Fuzzer for C/C++ Atomics. In _Proceedings of the International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS 2021)_ (Virtual).
- Manès et al. (2019) Valentin Jean Marie Manès, HyungSeok Han, Choongwoo Han, Sang Kil Cha, Manuel Egele, Edward J Schwartz, and Maverick Woo. 2019. The art, science, and engineering of fuzzing: A survey. _IEEE Transactions on Software Engineering_ (2019).
- Marcozzi et al. (2019) Michaël Marcozzi, Qiyi Tang, Alastair F Donaldson, and Cristian Cadar. 2019. Compiler fuzzing: How much does it matter? _Proceedings of the ACM on Programming Languages_ 3, OOPSLA (2019), 1–29.
- McKeeman (1998) William M McKeeman. 1998. Differential testing for software. _Digital Technical Journal_ 10, 1 (1998), 100–107.
- Microsoft (2020) Microsoft. 2020. ONNX Runtime: cross-platform, high performance ML inferencing and training accelerator. `https://onnxruntime.ai/`.
- Miller et al. (1990) Barton P Miller, Louis Fredriksen, and Bryan So. 1990. An empirical study of the reliability of UNIX utilities. _Commun. ACM_ 33, 12 (1990), 32–44.
- Moura and Bjørner (2008) Leonardo de Moura and Nikolaj Bjørner. 2008. Z3: An efficient SMT solver. In _International conference on Tools and Algorithms for the Construction and Analysis of Systems_. Springer, 337–340.
- Neal et al. (2021) Ian Neal, Andrew Quinn, and Baris Kasikci. 2021. Hippocrates: Healing persistent memory bugs without doing any harm. In _Proceedings of the 26th ACM International Conference on Architectural Support for Programming Languages and Operating Systems_. 401–414.
- Ngiam et al. (2011) Jiquan Ngiam, Aditya Khosla, Mingyu Kim, Juhan Nam, Honglak Lee, and Andrew Y Ng. 2011. Multimodal deep learning. In _ICML_.
- NVIDIA (2021) NVIDIA. 2021. https://nvidianews.nvidia.com/news/nvidia-inference-breakthrough-makes-conversational-ai-smarter-more-interactive-from-cloud-to-edge.
- NVIDIA (2022) NVIDIA. 2022. _NVIDIA TensorRT_. `https://developer.nvidia.com/tensorrt`
- ONNXRuntime (2022a) ONNXRuntime. 2022a. Graph Optimizations in ONNX Runtime. `https://onnxruntime.ai/docs/performance/graph-optimizations.html`.
- ONNXRuntime (2022b) ONNXRuntime. 2022b. Symbolic Shape Inference in ONNXRuntime. `https://github.com/microsoft/onnxruntime/blob/master/onnxruntime/python/tools/symbolic_shape_infer.py`.
- Overton (2001) Michael L Overton. 2001. _Numerical computing with IEEE floating point arithmetic_. SIAM.
- Pankratz (2020) David Pankratz. 2020. TVMFuzz: Fuzzing Tensor-level Intermediate Representation in TVM. `https://github.com/dpankratz/TVMFuzz`.
- Priest (1992) Douglas M. Priest. 1992. _On Properties of Floating Point Arithmetics: Numerical Stability and the Cost of Accurate Computations_. Technical Report. UC Berkeley.
- PyTorch (2021) PyTorch. 2021. Conv2d — PyTorch 1.11.0 documentation. https://pytorch.org/docs/1.11/generated/torch.nn.Conv2d.html.
- Radford et al. (2021) Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. 2021. Learning transferable visual models from natural language supervision. In _International Conference on Machine Learning_. PMLR, 8748–8763.
- Rossum et al. (2013) Guido Rossum, Barry Warsaw, and Nick Coghlan. 2013. _PEP 8 – Style Guide for Python Code_. `https://peps.python.org/pep-0008/`
- Security (2007) Mozilla Security. 2007. jsfunfuzz. `https://github.com/MozillaSecurity/funfuzz`.
- Sun et al. (2016) Chengnian Sun, Vu Le, and Zhendong Su. 2016. Finding compiler bugs via live code mutation. In _Proceedings of the 2016 ACM SIGPLAN International Conference on Object-Oriented Programming, Systems, Languages, and Applications_. 849–863.
- Theodoridis et al. (2022) Theodoros Theodoridis, Manuel Rigger, and Zhendong Su. 2022. Finding missed optimizations through the lens of dead code elimination. In _Proceedings of the 27th ACM International Conference on Architectural Support for Programming Languages and Operating Systems_. 697–709.
- Trippel et al. (2021) Timothy Trippel, Kang G Shin, Alex Chernyakhovsky, Garret Kelly, Dominic Rizzo, and Matthew Hicks. 2021. Fuzzing hardware like software. _arXiv preprint arXiv:2102.02308_ (2021).
- Wang et al. (2020) Zan Wang, Ming Yan, Junjie Chen, Shuang Liu, and Dongdi Zhang. 2020. Deep learning library testing via effective model generation. In _Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_. 788–799.
- Wang et al. (2021) Zan Wang, Ming Yan, Junjie Chen, Shuang Liu, and Dongdi Zhang. 2021. The implementation repository of LEMON: Deep Learning Library Testing via Effective Model Generation. https://github.com/Jacob-yen/LEMON.
- Wei et al. (2022) Anjiang Wei, Yinlin Deng, Chenyuan Yang, and Lingming Zhang. 2022. Free Lunch for Testing: Fuzzing Deep-Learning Libraries from Open Source. In _Proceedings of the 44th International Conference on Software Engineering_ (Pittsburgh, Pennsylvania) _(ICSE ’22)_. Association for Computing Machinery, New York, NY, USA, 995–1007. `https://doi.org/10.1145/3510003.3510041`
- Weimer (2006) Westley Weimer. 2006. Patches as better bug reports. In _Proceedings of the 5th international conference on Generative programming and component engineering_. 181–190.
- Wikipedia contributors (2022) Wikipedia contributors. 2022. Venn diagram — Wikipedia. `https://en.wikipedia.org/wiki/Venn_diagram` [Online; accessed 3-July-2022].
- Xu et al. (2015) Bing Xu, Naiyan Wang, Tianqi Chen, and Mu Li. 2015. Empirical evaluation of rectified activations in convolutional network. _arXiv preprint arXiv:1505.00853_ (2015).
- Yan et al. (2021) Ming Yan, Junjie Chen, Xiangyu Zhang, Lin Tan, Gan Wang, and Zan Wang. 2021. Exposing Numerical Bugs in Deep Learning via Gradient Back-Propagation. In _Proceedings of the 29th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ (Athens, Greece) _(ESEC/FSE 2021)_. Association for Computing Machinery, New York, NY, USA, 627–638. `https://doi.org/10.1145/3468264.3468612`
- Yang et al. (2011) Xuejun Yang, Yang Chen, Eric Eide, and John Regehr. 2011. Finding and understanding bugs in C compilers. In _Proceedings of the 32nd ACM SIGPLAN conference on Programming language design and implementation_. 283–294.
- Ye et al. (2021) Guixin Ye, Zhanyong Tang, Shin Hwei Tan, Songfang Huang, Dingyi Fang, Xiaoyang Sun, Lizhong Bian, Haibo Wang, and Zheng Wang. 2021. Automated conformance testing for JavaScript engines via deep compiler fuzzing. In _Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation_. 435–450.
- Zalewski (2018) Michal Zalewski. 2018. American Fuzzing Lop (AFL). `https://lcamtuf.coredump.cx/afl/`.
- Zhang et al. (2017) Qirun Zhang, Chengnian Sun, and Zhendong Su. 2017. Skeletal program enumeration for rigorous compiler testing. In _Proceedings of the 38th ACM SIGPLAN Conference on Programming Language Design and Implementation_. 347–361.
- Zhang et al. (2021) Xufan Zhang, Ning Sun, Chunrong Fang, Jiawei Liu, Jia Liu, Dong Chai, Jiang Wang, and Zhenyu Chen. 2021. Predoo: precision testing of deep learning operators. In _Proceedings of the 30th ACM SIGSOFT International Symposium on Software Testing and Analysis_. 400–412.
- Zheng et al. (2020) Lianmin Zheng, Chengfan Jia, Minmin Sun, Zhao Wu, Cody Hao Yu, Ameer Haj-Ali, Yida Wang, Jun Yang, Danyang Zhuo, Koushik Sen, et al. 2020. Ansor: Generating $\{$High-Performance$\}$ Tensor Programs for Deep Learning. In _14th USENIX Symposium on Operating Systems Design and Implementation (OSDI 20)_. 863–879.
- Zou et al. (2021) Yong-Hao Zou, Jia-Ju Bai, Jielong Zhou, Jianfeng Tan, Chenggang Qin, and Shi-Min Hu. 2021. $\{$TCP-Fuzz$\}$: Detecting Memory and Semantic Bugs in $\{$TCP$\}$ Stacks with Fuzzing. In _2021 USENIX Annual Technical Conference (USENIX ATC 21)_. 489–502.
