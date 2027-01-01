# TorchProbe: Fuzzing Dynamic Deep Learning Compilers

> **Paper metadata**
>
> - **Authors:** Qidong Su, Chuqin Geng, Gennady Pekhimenko, Xujie Si
> - **Published:** 2023; first posted to arXiv 2023-10-30
> - **Venue:** Lecture Notes in Computer Science; Programming Languages and Systems
> - **Identifier:** `DOI 10.1007/978-981-99-8311-7_15; arXiv:2310.20078v1`
> - **Source URL:** https://doi.org/10.1007/978-981-99-8311-7_15
> - **Edition:** doi:10.1007/978-981-99-8311-7_15+arxiv:2310.20078v1
> - **Ingest source:** `README/Papers/pdfs/2023-su-torchprobe-fuzzing-dynamic-deep-learning-compilers.pdf`
> - **PDF SHA-256:** `ba313e3e62c3e186c36d39d3b271b96564fd5ae505b66e08f58dfa5f02086b6d`
> - **Evidence Digest:** `de0227bf2da4053c30b49bb352cbacc2233bfd008d91a1f6782f140a458af8f6`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# TorchProbe: Fuzzing Dynamic Deep Learning Compilers

Qidong Su<sup>1,2</sup>, Chuqin Geng<sup>1,3,4</sup>, Gennady Pekhimenko<sup>1,2</sup>, and Xujie Si<sup>⋆1,2,4</sup>

1 University of Toronto

2 Vector Institute

3 McGill University

4 Mila - Quebec AI Institute

{qdsu, pekhimenko, six}@cs.toronto.edu chuqin.geng@mail.mcgill.ca

**Abstract.** Static and dynamic computational graphs represent two distinct approaches to constructing deep learning frameworks. The former prioritizes compiler-based optimizations, while the latter focuses on programmability and user-friendliness. The recent release of PyTorch 2.0, which supports compiling arbitrary deep learning programs in Python, signifies a new direction in the evolution of deep learning infrastructure to incorporate compiler techniques in a more dynamic manner and support more dynamic language features like dynamic control flows and closures. Given PyTorch’s seamless integration with Python, its compiler aims to support arbitrary deep learning code written in Python. However, the inherent dynamism of Python poses challenges to the completeness and robustness of the compiler. While recent research has introduced fuzzing to test deep learning compilers, there is still a lack of comprehensive analysis on how to test dynamic features. To address this issue, we propose several code transformations to generate test cases involving dynamic features. These transformations preserve the program’s semantics, ensuring that any discrepancy between the transformed and original programs indicates the presence of a bug. Through our approach, we have successfully identified twenty previously unknown bugs in the PyTorch compiler and its underlying tensor compiler Triton.

**Keywords:** Debugging · Software engineering · Deep learning

## 1 Introduction

Deep Learning (DL) has recently achieved significant success in various critical fields such as vision [23,20], natural language processing [18,42,11], and autonomous driving [15]. This progress has led to the emergence of numerous algorithms, model architectures, and applications, necessitating highly flexible infrastructure. Python, with its highly dynamic features, has become the de facto standard programming language in the DL community. It is favored for its expressiveness, flexibility, and rich ecosystem. Popular DL frameworks like TensorFlow [7] and PyTorch [44] provide their programming interfaces as domain-specific languages (DSLs) embedded in Python.

However, executing high-level DL code efficiently in Python remains a challenging problem. Training and inference of deep learning models are known to be time and resource-consuming, particularly given the increasing number of parameters. Hardware vendors offer various accelerators such as GPUs [41,28], TPUs [26], and NPUs [36,2,25,31,6,1] to address this issue. These accelerators typically have distinct specifications, architectures, and programming models. Therefore, effectively mapping DL tasks onto the underlying hardware is crucial for maximizing the utilization of accelerators.

To bridge the gap between abstract deep neural network descriptions and the low-level hardware instructions of accelerators, the concept of ”deep learning compilers”[32] has been introduced. The typical workflow of a deep learning compiler involves three steps: 1) writing high-level DL code in Python, 2) converting the DL model into an intermediate representation (IR) provided by the compiler, and 3) calling the DL compiler to generate optimized code. However, while Python itself is a highly flexible language, the IRs in DL compilers are usually more restricted as they rely on compile-time information to enable more optimization opportunities. For instance, static computational graphs allow for more advanced graph-level optimizations e.g., operator fusion [40,29]. Another example is fixing the shape of tensors involved in computations, which facilitates finding optimal configurations for the generated code, such as tiling size [13].

The misalignment in expressiveness between Python and deep learning compilers poses challenges and requires more manual intervention and engineering effort, hindering the widespread application of compiler techniques. TorchScript [17], the first-generation compiler of PyTorch, provides an intermediate representation (IR) that is incompatible with Python. As a result, users are faced with the options of either rewriting their code in a constrained subset of Python (scripting) or tracing the code’s execution trajectory, which only captures partial information of the original code (tracing). On the other hand, Torch.fx [47], the second-generation compiler, offers an IR compatible with Python but requires the code to be purely functional.

In response to this issue, a recent trend in deep learning compiler development is to support more dynamic features, enabling the seamless application of compiler techniques within the original Python language. The newly released PyTorch 2.0 [60] includes a compiler component that facilitates the automatic optimization of _any_ Python code through a simple API called `torch.compile`. This compiler component modifies the process of launching a Python function by analyzing the bytecode generated by the Python interpreter. It identifies code snippets that can be optimized, performs compiler optimizations on them, and caches the optimized code for future reuse. Given that deep learning tasks often involve high levels of repetition, this strategy can yield significant performance improvements in many scenarios.

However, the implementation of the new PyTorch compiler is complex and intertwined with the original Python interpreter, DL frameworks and libraries, and heterogeneous hardware. This complexity introduces the risk of potential bugs in the implementation, many of which may remain hidden and only manifest in specific corner cases. Manually creating test cases as a solution requires significant engineering effort and can only cover a limited range of possible inputs. Therefore, an automated testing framework that generates test cases for dynamic deep learning compilers would expedite the process of bug detection and enhance the robustness of the infrastructure. While previous works have utilized _fuzzing_ techniques on DL infrastructures to identify bugs, they focus on static computational graphs [34,22,58,38,21], and the exploration of how to effectively fuzz dynamic deep learning compilers is still an area that lacks comprehensive analysis, to the best of our knowledge.

To address these challenges, we present a novel fuzzing framework called TorchProbe. This framework is designed to generate test cases that cover dynamic features such as control flows, in-place tensor mutation, list comprehension, and nested functions. For each generated test case, we perform three checks: 1) ensuring that the compiler can generate optimized code without encountering errors, 2) verifying that the optimized code can be executed successfully, and 3) validating that the output produced by the optimized code remains consistent with the original program.

To ensure the meaningfulness of the tests, it is crucial that they are both logically and numerically valid, capable of producing valid output even before being optimized by the compiler. For instance, the test cases should be free of numerical errors (e.g., division by zero) and undefined behaviors like `INFINITY` and `NaN` in floating-point numbers. Furthermore, the introduction of control flows can potentially lead to programs that never terminate, such as infinite loops.

To ensure the validity of the test cases, we employ two types of program mutation to generate new test cases based on a “seed” program: _Equivalent Mutation_ and _Equivalence Modulo Inputs_ (EMI) [51]. We ensure that the test cases generated through these mutations always produce the same output as the seed program if the compiler processes them correctly. In our approach, we convert the computational graphs generated by an existing fuzzer NNSmith [34] into straight-line code, which serves as the seed program. Since the methods for guaranteeing the validity of computational graphs have been extensively studied in prior works [38,34], we can ensure the validity of the mutated programs.

Moreover, these mutations are composable. Each mutation introduces more dynamic language features, and their composition enlarges the detected program space, which potentially exposes more bugs. A simple illustrative example is as follows in Figure 1, where we derive a test case from one line of tensor declaration via several steps of program mutations. PyTorch compiler crashed on this program because it failed to handle hoisting, closures, and graph breaks correctly. One core developer of PyTorch refers to this bug as _‘a lot of fun for a PL nerd’_ .

The program mutations presented in this paper represent merely _one potential methodology_ for generating valid test cases. It’s important to note the validity of test cases does not necessarily rely on the equivalence. While equivalence-based program mutations can generate valid test cases, there exist huge numbers of valid test cases that are not covered by it. This work did not investigate how to synthesize valid test cases beyond equivalent program mutations, which is a vast space to explore for future works.

Fig. 1: An example of constructing more sophisticated test cases from a seed program. This test case triggers the PyTorch compiler to crash because it does not handle hoisting well.

We summarize the main contributions of this work as follows:

1. We observe the problem of how to automatically detect bugs in the emerging dynamic deep learning compilers, which aim to support more dynamic language features than previous ones.

2. We design novel program mutations to automatically generate test cases specifically for dynamic language features such as control flows, data mutation, and closure.

3. We find twenty previously undiscovered bugs in the latest compiler of PyTorch and its underlying backend compiler Triton. All of them are confirmed by the community, twelve of them have already been fixed, and five test cases have been integrated as unit tests.

## 2 Background

In this section, we introduce related background including the recent development of deep learning compilers and automatic testing techniques for deep learning systems.

### 2.1 Deep Learning Program and Systems

Deep learning applications differ from generic programs in several aspects, with the most significant one being their high computation intensity. DL code often involves heavy computations such as matrix multiplications and convolutions, which require a large number of floating-point operations. Running unoptimized DL tasks on regular hardware leads to unacceptable slowness.

To tackle this challenge, a domain-specific hardware-software stack has been established, encompassing accelerators, libraries, runtimes, frameworks, and languages. Hardware accelerators like GPUs, TPUs, and NPUs offer beneficial features for DL applications, such as highly parallel SIMT programming models and dedicated circuits for matrix multiplications [4]. However, new hardware also poses challenges for upper-level software. Developing high-performance code that is optimized for specialized hardware demands expertise in computer architecture and significant engineering effort. To address this, numerous solutions have been proposed.

_High-performance Libraries_ One solution is to use high-performance math libraries provided by hardware vendors. Hardware vendors often provide highly specialized and optimized libraries for their hardware products, such as cuBLAS [3] and cuDNN [14] for NVIDIA GPUs, and MKL-DNN [57] for Intel CPUs. These libraries contain many commonly used operators in the form of parallel functions called _kernels_. Most of them are written in C/C++ or assembly languages to provide high performance.

_Deep Learning Frameworks_ While high-performance libraries provide superior performance, their programming interface is not sufficiently friendly to DL researchers. Therefore, deep learning frameworks such as TensorFlow and PyTorch are invented for better user interface and programmability. A common abstraction of DL frameworks is _computational graphs_, which we elaborate on in Section 2.2.

### 2.2 Computational Graphs

Computational graphs are a widely used abstraction in deep learning programs, providing benefits in automatic differentiation and performance optimization. These graphs represent the data flow of DL programs, with nodes representing operators and edges representing data dependencies.

There are two types of computational graphs: static and dynamic. They are categorized based on when and how they are constructed.

_Static Graph_ Many frameworks such as Caffe [24], Theano [10], and early versions of Tensorflow [7] adopt static computation graphs. When writing DL programs, users explicitly describe the computational graph using the primitives provided by the framework. The computational graph is not executed until it is fully constructed (or _define-then-run_). The advantage of static graphs is that the framework can obtain complete information about the computational graph before the program is executed, which enables optimizations based on graph analysis [29], such as constant folding, common sub-expression elimination, and operator fusion.

_Dynamic Graph_ While static graphs provide opportunities for various optimizations, the define-then-run programming interface is not aligned with the imperative programming paradigm and other well-known matrix libraries such as `numpy` [55], which imposes additional demands on users. PyTorch [44] and TensorFlow Eager [8] adopt another strategy called dynamic graphs. In PyTorch, the code of forward propagation is similar to imperative numpy code. When an operator is called, its computation will be triggered immediately, and it will also be book-kept by a _tape_, which constructs the computational graph on the fly (or _define-by-run_). The computational graph is later used in the backward propagation. While dynamic graphs provide a better programming interface, it makes performance optimizations more challenging [47].

Fig. 2: An example of computational graph and its corresponding PyTorch code.

### 2.3 Deep Learning Compilers

Compilers play an important role in many layers of the DL software stack. The CUDA compiler `nvcc` compiles CUDA code into lower-level binary code. Tensor compilers such as Halide [46], TVM [12], and Hidet [19] translate high-level mathematical tensor expressions into efficient kernels for different target hardware. This process is called _scheduling_, which is finished either manually or automatically. Triton is an intermediate language between CUDA and other loop-based tensor compilers, providing a programming model at the tile level.

Generally speaking, most DL compilers work on two distinct levels, namely the graph level and operator (or kernel) level. They take computational graphs as inputs, divide them into smaller subgraphs, and generate efficient kernels for each subgraph.

However, there is a misalignment between the language which DL researchers use and the frontend language used by the DL compilers. While a lot of DL researchers write programs in Python, most DL compilers take static graphs as their input. So it is necessary to convert the DL models to formats that can be accepted by DL compilers. Some examples of these formats are ONNX [5] and TorchScript [17]. The conversion is far from seamless due to different operator sets and implementation details.

The PyTorch community provides several solutions to ease the process of translating PyTorch code into compilable formats. TorchScript [17] is a language designed for DL model deployment. There are two methods to convert PyTorch code into TorchScript namely scripting and tracing. Scripting requires users to write in a subset of Python, which will be later parsed and translated into TorchScipt directly. Tracing is to actually run the code and record which operators are launched, and the recorded trace is later translated into TorchScript. Both scripting and tracing have weaknesses. Scripting does not support all language features of Python so users often need to rewrite the code, while tracing loses many key information such as control flows.

`Torch.fx` [47] is purely functional language designed for compiling PyTorch code, which is equivalent to computational graphs. Users can translate PyTorch code into torch.fx via symbolic tracing. However, many language features are still not supported. Figure 3 shows two examples that torch.fx cannot handle.

Fig. 3: Two examples of PyTorch code that torch.fx fails to trace, as it is a purely functional language design.

### 2.4 Dynamic Deep Learning Compilers

The recently released PyTorch 2.0 [60] adopts a new strategy of compilation, which is called _TorchDynamo_. The workflow of the PyTorch compiler is shown in Figure 4. While computational graphs cannot represent all PyTorch programs, TorchDynamo analyzes the bytecode generated by the Python interpreter and capture _partial_ computational graphs and translate them into torch.fx graphs. Therefore, a Python function might be broken down into multiple partial graphs, and the parts which cannot be compiled will be executed as normal Python code by the interpreter. In this manner, TorchDynamo has the ability to support _arbitrary_ Python code.

Captured computational graphs will be compiled by one of the _backend_ compilers in a Just-in-time way and cached for future reuse. Since DL tasks are repetitive, the compiled code has a high chance to be reused. Every time one function is called, TorchDynamo will check whether it has already been compiled and the conditions of reuse are satisfied (called _guards_, e.g. the shape of the input tensors is not changed), and will execute the compiled version if all requirements are met, which leads to substantial speedup.

Fig. 4: Overview of the compiler of PyTorch 2.0 – TorchDynamo. TorchDynamo analyzes bytecode and captures partial computational graphs. It translates these graphs into torch.fx graphs, which can be compiled by backend compilers like TensorRT in a Just-in-Time manner.

TorchDynamo now supports many backend compilers including TorchInductor, TVM [12], TensorRT [56], and ONNX [5]. The official backend compiler is TorchInductor, which can generate high-performance CPU kernels, or relies on the Triton [53] intermediate language to generate GPU kernels.

### 2.5 Fuzzing Deep Learning Systems

As deep learning is applied to many critical scenarios, how to guarantee the robustness of deep learning systems has become an important topic. Fuzzing as an automatic testing technique has been introduced to detect bugs in DL systems. NNSmith [34] generates random valid computational graphs and input data to check if the tested DL system can produce expected outputs. A more detailed discussion about related work is included in Section 5.

## 3 Approach

This section presents our proposed deep learning fuzzer for testing dynamic deep learning compilers.

### 3.1 Overview

Figure 5 illustrates the overall workflow of our fuzzer. Let _L_ be the language space of all possible programs, which specifically refers to code written in Python and PyTorch in our case. Let _I_ be the input space which includes all possible input data, e.g. tuples of tensors.

A correctly implemented compiler should guarantee that the optimized code should generate the same output as the original code. More formally, let ⟦_P_⟧(_x_)

Fig. 5: The TorchProbe workflow involves translating input computational graphs into Python code, which serves as seed programs. These seed programs undergo numerical-equivalence mutations to create corresponding mutated programs. Finally, we verify if the compiler can produce the same results from the original Python interpreter and eager-mode PyTorch.

be the output of the program _P ∈ L_ given the input _x ∈ I_, executed on the original Python interpreter and eager-mode PyTorch, and ⟦_P_⟧_C_(_x_) be the output of the compiled version of _P_ produced by the compiler _C_, which is executed on the modified runtime system for compiled code. The correctness of a compiler could be represented as

$$\forall P \in L, x \in I, \llbracket P \rrbracket(x) \text{ is valid} \Rightarrow \llbracket P \rrbracket(x) = \llbracket P \rrbracket_C(x) \tag{1}$$

where ‘⟦_P_⟧(_x_) is valid’ means the program _P_ is executed correctly and produces meaningful results without any syntax or semantic errors, runtime errors, numerical errors, or undefined behaviors including `INFINITY` and `NaN` in tensors. The compiler can pass the test case if 1) It can finish the compilation without errors, 2) the compiled code is runnable, 3) the compiled code can produce consistent outputs as the original program.

A fuzzer can sample valid test cases (_P, x_) containing a program _P ∈ L_ and input data _x ∈ I_, and check whether the compiled code can produce consistent results as the original code. In order to ensure the validity of samples, we start from a valid ‘seed’ test case and perform a series of numerical-equivalence _mutations_, which preserves its validity in each step. We introduce two categories of mutations, namely _equivalent mutations_ and _equivalence module inputs_. Therefore, as long as the seed test case is valid, the validity of derived test cases can also be guaranteed. We also design these mutations to be composable so that the composition of mutations form more sophisticated test cases, which might expose more bugs.

In order to obtain a valid test case, we use NNSmith [34], a fuzzer for DL systems based on computational graphs. It can automatically generate valid test cases, including the computational graph and input data. We then translate the computational graphs into straight-line Python code in static single-assignment form (SSA), which we use as the seed program. A seed program consists of a list of statements in the form of

where _op_ is a DL operator, such as matrix multiplication or convolution, _ini_-s are input tensors, and _out_ is the output tensor. Each variable will appear as the output in at most one statement, that is, be defined once and remain constant.

### 3.2 Equivalent Mutations

Given a target deep learning program, the most direct approach to diversify the program is through equivalent mutations. Equivalent mutations ensure that both the seed program _P_ and the mutated program _P_<sup>_′_</sup> yield the same output results for any random input _x_ within the valid domain _I_ :

$$\forall x \in I, \quad \llbracket P \rrbracket(x) \text{ is valid} \Rightarrow \llbracket P \rrbracket(x) = \llbracket P' \rrbracket(x) \tag{2}$$

The validity of the mutated test case ( _P_<sup>_′_</sup> _, x_ ) comes from the fact that ⟦ _P_ ⟧( _x_ ) is valid. Compiler bugs can be detected if the compiler crashes or the mutated program _P_<sup>_′_</sup> produces results that differ from the original program and the reference (oracle) program. In other words, the compiler passes the test if ⟦ _P_<sup>_′_</sup> ⟧( _x_ ) = ⟦ _P_<sup>_′_</sup> ⟧ _C_ ( _x_ ).

Fig. 6: The three types of equivalent mutations.

Our equivalent mutation method iteratively introduces more dynamic components to the target program. Specifically, we consider three types of mutations (also illustrated in Figure 6):

1. **Operator resolution** . Deep learning operators are primarily vectorized operators. These operators can be fully or partially serialized with basic Python code blocks, such as for loops and list comprehensions. Specifically in this paper, we implemented operator resolution for element-wise operators, such as ReLU and element-wise addition. The computation of each entry of the input tensor is independent, so we can unroll the operator along one axis. For example, suppose the tensor **a** and **b** both have a shape of _d_ 1 _× d_ 2 _× d_ 3 in the assignment statement **b** = _ReLU_ ( **a** ). We first randomly choose a dimension as the axis of the resolution, and unroll the operator in an equivalent form using loops or list comprehensions. Taking the second dimension as an example, the expression can be expanded as:

```
b = torch.empty_like(a)
for i in range(a.shape[1]):
    b[:, i, :] = torch.relu(a[:, i, :])
```

2. **Mutate-then-recover** . The straight-line code converted from computational graphs is in the static single-assignment form where each variable will be assigned only once and remain constant, while real-world code often involves the mutation of values of variables. To introduce tensor value mutation while preserving the numerical equivalence, we adopt the mutate-then-recover strategy, as shown in Figure 6b. We randomly choose a tensor and an entry of it, back up its value in a temporary variable, and modify its value with a random value. Then we scan the following code to find the next statement which depends on the chosen tensor, and we insert a statement to recover its value. Therefore, the final output of the mutated program would not be changed.

3. **Functionalization** . Python supports nested functions and closures. To test this feature, we randomly choose a sequence of operations in the program and wrap them into a function, as shown in 6c. All variables defined or mutated in the function will be returned as reflected in the upper-level scope. Since Python supports hoisting (using a variable defined after the definition of a function), we can move the constructed function anywhere before it is called.

### 3.3 Equivalence Modulo Inputs (EMI)

The second mutation method guarantees conditional program equivalence that depends directly on the specific given program input _x_ 0, which is called _Equivalance Modulo Inputs_ (EMI). We want the mutated program gives the same result as the seed program on the given inputs, that is

Leveraging the fixed inputs enlarge the range of possible mutations. A class of EMI program mutations is _Always True Conditional Block_ (TCB). As shown in Figure 7, we can randomly select a subset of consecutive statements and wrap them up with an `if` statement. As long as the condition expression (highlighted as red in Figure 7) is true, the wrapped statements will be executed as the original program, which is supposed to lead to identical outputs. Synthesizing a true condition expression takes two steps, 1) program profiling, where we collect the runtime information which depends on _x_ 0, and 2) condition synthesis.

Fig. 7: By leveraging program profiling (runtime information that depends on _x_ 0) and condition synthesis, Equivalence Modulo Inputs (EMI) ensures that mutated programs execute in the same order as the original programs.

_Program Profiling_ We execute the original program step by step until the position to insert the `if` statement while maintaining a symbol table to book-keep the value of each tensor variable. Note that it is possible that the program is not in SSA form after other mutations, that is the value of a variable might be changed. In order to support the composition of mutations, we need to stop the profiling exactly before the `if` statement.

_Condition Synthesis_ Following the grammar defined by Figure 8, we synthesize an arithmetic comparison expression based on the execution profile we collect in the previous step. The comparison expression takes two scalars as operands, which are either an element of a tensor, the length of a certain dimension of a tensor, the number of dimensions of a tensor, or the maximum or minimum of a tensor. Since the input _x_ 0 is fixed, all of these values are determined, and so is the order between two operands. Therefore the operator can also be determined.

### 3.4 Mutations Beyond Equivalence

It’s noteworthy that the equivalence-based program mutations mentioned are only one possible approach for generating valid test cases. Their primary purpose is to ensure the meaningfulness of test cases, aligning them with real-world programs developed by machine learning engineers.

However, it is important to clarify that equivalence is not a strict requirement for machine learning compiler fuzzing. Since we assume the interpreter always produces the correct results, the correctness of the compiled program can be verified by comparing it with the ground truth generated by the interpreter, as long as the test case is valid. Valid test cases are not necessarily derived from a seed program using equivalent mutations, and there can be other mutations that are not based on equivalence, which have the potential to enhance testing coverage. Nevertheless, how to design such mutations is beyond the scope of this work and remains a subject for future research.

Fig. 8: BNF Grammar of Synthesized Expressions

## 4 Evaluation

### 4.1 Testing Settings

We implemented TorchProbe in approximately 1000 lines of Python code on the top of NNSmith, including 4 types of program mutations mentioned in Section 3.

We ran TorchProbe on a workstation equipped with an NVIDIA RTX 2070 GPU. The operating system is Ubuntu 20.04. We build PyTorch from source in the latest main branch of PyTorch project on GitHub. Both CPU and GPU backends of the PyTorch compiler are tested.

We use NNSmith [34] as the seed program generator. Note that TorchProbe is orthogonal to the seed program generator. Any fuzzing tools for DL systems based on computational graphs can be used as the seed program generator for TorchProbe, and any improvements (e.g. supporting more operators) could benefit TorchProbe.

We set the number of operators in one computational graph as 20. Computational graphs that are too large will slow down the testing process and tend to trigger commonly seen bugs more frequently, impeding the discovery of new bugs in corner cases. Graphs with too few operators cannot cover a wide range of combinations of operators.

### 4.2 Quantitative Results

All bugs have been minimized and de-duplicated. We only list bugs that have distinct root causes in this section. The related GitHub issues can be found in `https://github.com/pytorch/pytorch/issues/created_by/soodoshll` and `https://github.com/openai/triton/issues/created_by/soodoshll`.

| GitHub Issue ID | Crashed Component | Category             | Fixed |
| --------------- | ----------------- | -------------------- | ----- |
| 96432           | CPU Backend       | Inconsistent Results | Yes   |
| 96446           | CPU Backend       | Compiler Crash       | Yes   |
| 96484           | CPU Backend       | Compiler Crash       | Yes   |
| 96487           | CPU & GPU Backend | Compiler Crash       | No    |
| 96604           | GPU Backend       | Inconsistent Results | Yes   |
| 96609           | GPU Backend       | Compiler Crash       | No    |
| 96625           | CPU & GPU Backend | Compiler Crash       | Yes   |
| 96728           | CPU Backend       | Inconsistent Results | Yes   |
| 97081           | Dynamo            | Compiler Crash       | No    |
| 97082           | Dynamo            | Compiler Crash       | No    |
| 97083           | CPU & GPU Backend | Inconsistent Results | No    |
| 97115           | Dynamo            | Compiler Crash       | No    |
| 97117           | GPU Backend       | Inconsistent Results | Yes   |
| 97124           | CPU Backend       | Compiler Crash       | Yes   |
| 97127           | CPU Backend       | Compiler Crash       | Yes   |
| 97130           | Dynamo            | Inconsistent Results | No    |
| 97807           | GPU Backend       | Compiler Crash       | No    |
| 1328            | Triton            | Compiler Hang        | Yes   |
| 1337            | Triton            | Inconsistent Results | Yes   |
| 1342            | Triton            | Inconsistent Results | Yes   |

Table 1: We find 17 bugs in PyTorch’s main branch and 3 bugs in PyTorch’s underlying GPU backend compiler.

_Bug Counts_ Within one month, we found 17 bugs in PyTorch’s main branch and three PyTorch’s underlying GPU backend compiler Triton. All bugs have been minimized and reported to the community, and we list them in Table 1. These bugs have been confirmed by the community and 12 of them have already been fixed. Five test cases have been integrated as unit tests of the main branch.

_Bug Types_ We discovered different types of bugs in multiple layers of the software stack. According to which part of the software the bugs happen in, they can be classified into:

- TorchDynamo: The graph capturer fails to capture computational graphs. We find 4 such bugs and all of them are discovered by composite program mutations involving dynamic language features.

- CPU backend: The CPU backend of TorchInductor fails to generate the correct code. We found 9 such bugs (3 of which also cause errors in the GPU backend), which are the most among all categories. Type casting and operator fusion are two fragile parts.

- GPU backend: The GPU backend of TorchInductor fails to generate the correct code. We found 7 such bugs.

- Triton: Bugs related to the underlying Triton compiler, which is maintained by another community. We found three bugs in Triton, and a fundamental one of them is that Triton evaluates the expression `True < False` as true.

According to the error type the bugs, they can be categorized into:

- Compiler Crash: The compiler crashes without producing runnable code.

- Compiler Hang: We found one bug in the Triton compiler where the compilation never terminates.

- Inconsistent Results: The results given by the original and compiled programs are different.

### 4.3 Sample bugs

We select some typical bugs to demonstrate the efficacy of different program mutations.

_Example 1: Mutate-then-recover + EMI._ Here `b` is a scalar parameter of the upper-level function. In the first step, as shown in Figure 9b, we insert a mutate-then-recover snippet before the `max` statement (the mutation statement is omitted since it will not affect the bug). In the second step, we insert a TCB statement between the two statements we inserted in the last step. This example causes TorchDynamo to crash, and the root cause is still under investigation by the developers. This example demonstrates how the interaction between two different types of program mutation exposes undiscovered bugs.

| `a.max()`        | `backup = a[0]`<br>`a[0] = backup` | `backup = a[0]`<br>`if b < 1e5:` |
| ---------------- | ---------------------------------- | -------------------------------- |
| (a) seed program | `a.max()`                          | `a[0] = backup`<br>`a.max()`     |
|                  | (b) mutate-then-recover            | (c) EMI                          |

Fig. 9: Mutate-then-recover + EMI. The three snippets show how to derive new test cases step by step via mutations. This test case will cause TorchDynamo to crash due to an error in AOT Autograd (ahead-of-time auto-differentiation). The root cause is still under investigation.

_Example 2: Mutate-then-recover + EMI + functionalize._ Figure 10 shows an example where three different types of mutation collaboratively triggered an error. It first creates three variables sharing the same underlying storage, i.e. they point to the same address. Therefore, any mutation of any one of the three tensors will also manifest in the other two. More specifically, this example

```
a=torch.ones((2,))
b=a.reshape(2)
c=a[0:2]
#Soa,b,csharethesamestorage
defsubfunc():
b[0]=2
ifb.sum()>=-1e5:
pass
subfunc()
```

Fig. 10: Mutate-then-recover + EMI + Functionalize. The variables `a` , `b` , and `c` are pointed to the same underlying memory address, so any mutation to one tensor should manifest on the other two. However, the compiled code does not behave as expected. The root cause of this bug is that TorchInductor does not handle in-place copy ( `copy` ) well.

modifies one element of the tensor `b` from 1 to 2. So the value of tensor `b` and `c` is supposed to change accordingly, which is the behavior of the original code before compilation. The compiled code, however, incorrectly returns the `c` with the unchanged value.

_Example 3: A bug caused by hoisting_ Figure 11 shows an _Pythonic_ example, which one of the core developers of PyTorch compiler refers to as an ‘ _interesting puzzle_ ’ and ‘ _a lot of fun for a PL nerd_ ’. This example is generated by three transformations collaboratively and has been minimized manually. It involves dynamic language features including nested functions, closure and variable hoisting.

## 5 Related Work

### 5.1 Compiler Testing

Testing has been the dominating technique to validate the robustness of compilers. As an alternative to manually write test cases, automatic testing has been introduced to improve the testing coverage more efficiently. CSmith [61] gains great success in automatically finding bugs in C compilers including GCC and LLVM. It synthesizes programs from scratch and is used to generate seed programs by other mutation-based fuzzers. Hermes [51] introduces several novel EMI mutations for live code regions and TCB is one of them. We borrow the idea from Hermes and extend it to Python and tensor operations.

### 5.2 Fuzzing DL Systems

Fuzzing has been applied to deep learning systems to automatically detect bugs and improve their robustness. CRADLE [45] leverages existing DL models to

```
x=torch.zeros([1],device=’cuda’)
defsubfunc():
x[0]=backup
ifx[0]>=-1e5:
pass
backup=1
subfunc()
```

Fig. 11: A bug caused by hoisting. The function `subfunc` uses a variable `backup` in the upper-level scope, which appears after the definition of `subfunc` . PyTorch compiler crashes on this code snippet.

run differential testing on deep learning systems. AUDEE [22] and LEMON [58] extend CRADLE with mutation-based search strategies to improve the testing coverage. GraphFuzzer [38] and Muffin [38] enlarge the search space using the `reshape` operators. NNSmith [34], which TorchProbe is built upon, adopts SMT-solving to generate valid computational graphs and gradient-based search to find valid inputs, which further enlarge the search space. These works all focus on the computational graph level, while our work can generate test cases that cannot be represented by computational graphs. Furthermore, any graph-level fuzzers can be used as the seed program generator of TorchProbe.

Besides graph-level fuzzers, there are also fuzzers like TVMFuzz [43] and Tzer [35] designed for lower-level tensor program compilers such as TVM. These tensor compilers correspond to the backends of PyTorch compilers and therefore the fuzzers targeting on them are not aware of the high-level dynamic language features. Other techniques like Predoo [62], FreeFuzz [59], and DeepREL [16] are helpful for testing DL operators, they are insufficient for identifying bugs in graph-level optimizations.

### 5.3 Verified Compilers

Verified compilers ensure their correctness by formal proofs. Liu _et al._ [33] implemented a verified Coq framework for optimizing tensor programs written in a purely functional language with a set of verified program rewrites. For traditional compilers, CompCert [30] is a verified compiler for the C language. While formal verification can guarantee the correctness of compilers, it requires expertise in theorem proving and heavy manual intervention. What makes it worse is that programming languages and compilers for DL are still rapidly evolving, demanding extra efforts to update the corresponding proofs.

### 5.4 Translation Validation

Translation validation is another method to validate compiler optimizations, which verifies the compiled code is equivalent to the source code. Unlike verified compilers, translation validation checks the equivalence between the target and source code of a specific input program. Bang _et al._ [9] uses SMT solver to verify the behavior of code compiled by the tensor program compiler MLIR is identical to the source code. It leverages to lower the complexity of high dimensional tensor data. There are also studies of applying translation validation on traditional languages like assembly [48], C [49,39], Java [52], and LLVM [37,54,27,50].

## 6 Conclusions

The introduction of PyTorch 2.0 signifies a remarkable milestone in the evolution of deep learning infrastructure by aiming to incorporate compiler techniques in a more dynamic manner. Nevertheless, the dynamic nature of Python poses challenges to the compiler’s completeness and robustness.

While recent research has introduced fuzzing as a method to test deep learning compilers, there is still a lack of investigation concerning the testing of dynamic features. To bridge this gap, our proposed approach suggests multiple code transformations to generate test cases involving dynamic features. These transformations ensure the preservation of the program’s semantics, thereby indicating the presence of a bug if any discrepancies arise between the transformed and original programs. Through this approach, we have identified a total of twenty bugs in the PyTorch compiler and its underlying tensor compiler Triton.

## Acknowledgment

We thank the anonymous reviewers for their insightful comments. This work was supported, in part, by Individual Discovery Grants from the Natural Sciences and Engineering Research Council of Canada and the Canada CIFAR AI Chair Program.

## References

1. AWS Inferentia. `https://aws.amazon.com/machine-learning/inferentia/`

2. AWS Trainium. `https://aws.amazon.com/machine-learning/trainium/`

3. cuBLAS. `https://docs.nvidia.com/cuda/cublas/`

4. NVIDIA Tensor Core. `https://developer.nvidia.com/tensor-cores`

5. ONNX: Open neural network exchange. `https://github.com/onnx/onnx`

6. SambaNova DataScale. `https://sambanova.ai/products/datascale/`

7. Abadi, M., Barham, P., Chen, J., Chen, Z., Davis, A., Dean, J., Devin, M., Ghemawat, S., Irving, G., Isard, M., Kudlur, M., Levenberg, J., Monga, R., Moore, S., Murray, D.G., Steiner, B., Tucker, P.A., Vasudevan, V., Warden, P., Wicke, M., Yu, Y., Zheng, X.: TensorFlow: A system for large-scale machine learning. In: Keeton, K., Roscoe, T. (eds.) 12th USENIX Symposium on Operating Systems Design and Implementation, OSDI 2016, Savannah, GA, USA, November 2-4, 2016. pp. 265–283. USENIX Association (2016), `https://www.usenix.org/conference/osdi16/technical-sessions/presentation/abadi`

8. Agrawal, A., Modi, A., Passos, A., Lavoie, A., Agarwal, A., Shankar, A., Ganichev, I., Levenberg, J., Hong, M., Monga, R., et al.: TensorFlow Eager: A multi-stage, Python-embedded DSL for machine learning. Proceedings of Machine Learning and Systems **1** , 178–189 (2019)

9. Bang, S., Nam, S., Chun, I., Jhoo, H.Y., Lee, J.: SMT-based translation validation for machine learning compiler. In: Computer Aided Verification: 34th International Conference, CAV 2022, Haifa, Israel, August 7–10, 2022, Proceedings, Part II. pp. 386–407. Springer (2022)

10. Bergstra, J., Bastien, F., Breuleux, O., Lamblin, P., Pascanu, R., Delalleau, O., Desjardins, G., Warde-Farley, D., Goodfellow, I., Bergeron, A., et al.: Theano: Deep learning on GPUs with python. In: NIPS 2011, BigLearning Workshop, Granada, Spain. vol. 3. Citeseer (2011)

11. Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J.D., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al.: Language models are few-shot learners. Advances in neural information processing systems **33** , 1877–1901 (2020)

12. Chen, T., Moreau, T., Jiang, Z., Zheng, L., Yan, E.Q., Shen, H., Cowan, M., Wang, L., Hu, Y., Ceze, L., Guestrin, C., Krishnamurthy, A.: TVM: an automated end-to-end optimizing compiler for deep learning. In: Arpaci-Dusseau, A.C., Voelker, G. (eds.) 13th USENIX Symposium on Operating Systems Design and Implementation, OSDI 2018, Carlsbad, CA, USA, October 8-10, 2018. pp. 578–594. USENIX Association (2018), `https://www.usenix.org/conference/osdi18/presentation/chen`

13. Chen, T., Zheng, L., Yan, E., Jiang, Z., Moreau, T., Ceze, L., Guestrin, C., Krishnamurthy, A.: Learning to optimize tensor programs. Advances in Neural Information Processing Systems **31** (2018)

14. Chetlur, S., Woolley, C., Vandermersch, P., Cohen, J., Tran, J., Catanzaro, B., Shelhamer, E.: cuDNN: Efficient primitives for deep learning. arXiv preprint arXiv:1410.0759 (2014)

15. Cordts, M., Omran, M., Ramos, S., Rehfeld, T., Enzweiler, M., Benenson, R., Franke, U., Roth, S., Schiele, B.: The cityscapes dataset for semantic urban scene understanding. In: Proceedings of the IEEE conference on computer vision and pattern recognition. pp. 3213–3223 (2016)

16. Deng, Y., Yang, C., Wei, A., Zhang, L.: Fuzzing deep-learning libraries via automated relational API inference. In: Roychoudhury, A., Cadar, C., Kim, M. (eds.) Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering, ESEC/FSE 2022, Singapore, Singapore, November 14-18, 2022. pp. 44–56. ACM (2022). https://doi.org/10.1145/3540250.3549085, `https://doi.org/10.1145/3540250.3549085`

17. DeVito, Z.: Torchscript: Optimized execution of PyTorch programs. Retrieved January (2022)

18. Devlin, J., Chang, M.W., Lee, K., Toutanova, K.: Bert: Pre-training of deep bidirectional transformers for language understanding. arXiv preprint arXiv:1810.04805 (2018)

19. Ding, Y., Yu, C.H., Zheng, B., Liu, Y., Wang, Y., Pekhimenko, G.: Hidet: Taskmapping programming paradigm for deep learning tensor programs. In: Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2. pp. 370–384 (2023)

20. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., et al.: An image is worth 16x16 words: Transformers for image recognition at scale. arXiv preprint arXiv:2010.11929 (2020)

21. Gu, J., Luo, X., Zhou, Y., Wang, X.: Muffin: Testing deep learning libraries via neural architecture fuzzing. In: Proceedings of the 44th International Conference on Software Engineering. pp. 1418–1430 (2022)

22. Guo, Q., Xie, X., Li, Y., Zhang, X., Liu, Y., Li, X., Shen, C.: Audee: Automated testing for deep learning frameworks. In: Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering. pp. 486–498 (2020)

23. He, K., Zhang, X., Ren, S., Sun, J.: Deep residual learning for image recognition. In: Proceedings of the IEEE conference on computer vision and pattern recognition. pp. 770–778 (2016)

24. Jia, Y., Shelhamer, E., Donahue, J., Karayev, S., Long, J., Girshick, R., Guadarrama, S., Darrell, T.: Caffe: Convolutional architecture for fast feature embedding. In: Proceedings of the 22nd ACM international conference on Multimedia. pp. 675–678 (2014)

25. Jia, Z., Tillman, B., Maggioni, M., Scarpazza, D.P.: Dissecting the graphcore ipu architecture via microbenchmarking. arXiv preprint arXiv:1912.03413 (2019)

26. Jouppi, N., Young, C., Patil, N., Patterson, D.: Motivation for and evaluation of the first tensor processing unit. ieee Micro **38** (3), 10–19 (2018)

27. Kasampalis, T., Park, D., Lin, Z., Adve, V.S., Ro¸su, G.: Language-parametric compiler validation with application to llvm. In: Proceedings of the 26th ACM International Conference on Architectural Support for Programming Languages and Operating Systems. pp. 1004–1019 (2021)

28. Keckler, S.W., Dally, W.J., Khailany, B., Garland, M., Glasco, D.: GPUs and the future of parallel computing. IEEE micro **31** (5), 7–17 (2011)

29. Larsen, R.M., Shpeisman, T.: Tensorflow graph optimizations (2019)

30. Leroy, X.: Formal certification of a compiler back-end or: programming a compiler with a proof assistant. In: Conference record of the 33rd ACM SIGPLAN-SIGACT Symposium on Principles of Programming Languages. pp. 42–54 (2006)

31. Lewington, R.: An ai chip with unprecedented performance to do the unimaginable

32. Li, M., Liu, Y., Liu, X., Sun, Q., You, X., Yang, H., Luan, Z., Gan, L., Yang, G., Qian, D.: The deep learning compiler: A comprehensive survey. IEEE Transactions on Parallel and Distributed Systems **32** (3), 708–727 (2020)

33. Liu, A., Bernstein, G.L., Chlipala, A., Ragan-Kelley, J.: Verified tensor-program optimization via high-level scheduling rewrites. Proceedings of the ACM on Programming Languages **6** (POPL) (2022)

34. Liu, J., Lin, J., Ruffy, F., Tan, C., Li, J., Panda, A., Zhang, L.: Nnsmith: Generating diverse and valid test cases for deep learning compilers. In: Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2. pp. 530–543 (2023)

35. Liu, J., Wei, Y., Yang, S., Deng, Y., Zhang, L.: Coverage-guided tensor compiler fuzzing with joint ir-pass mutation. Proceedings of the ACM on Programming Languages **6** (OOPSLA1), 1–26 (2022)

36. Liu, S., Du, Z., Tao, J., Han, D., Luo, T., Xie, Y., Chen, Y., Chen, T.: Cambricon: An instruction set architecture for neural networks. In: 2016 ACM/IEEE 43rd Annual International Symposium on Computer Architecture (ISCA). pp. 393–405. IEEE (2016)

37. Lopes, N.P., Lee, J., Hur, C.K., Liu, Z., Regehr, J.: Alive2: bounded translation validation for llvm. In: Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation. pp. 65–79 (2021)

38. Luo, W., Chai, D., Ruan, X., Wang, J., Fang, C., Chen, Z.: Graph-based fuzz testing for deep learning inference engines. In: 2021 IEEE/ACM 43rd International Conference on Software Engineering (ICSE). pp. 288–299. IEEE (2021)

39. Necula, G.C.: Translation validation for an optimizing compiler. In: Proceedings of the ACM SIGPLAN 2000 conference on Programming language design and implementation. pp. 83–94 (2000)

40. Niu, W., Guan, J., Wang, Y., Agrawal, G., Ren, B.: Dnnfusion: accelerating deep neural networks execution with advanced operator fusion. In: Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation. pp. 883–898 (2021)

41. Otterness, N., Anderson, J.H.: AMD GPUs as an alternative to nvidia for supporting real-time workloads. In: 32nd Euromicro conference on real-time systems (ECRTS 2020). Schloss Dagstuhl-Leibniz-Zentrum f¨ur Informatik (2020)

42. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., et al.: Training language models to follow instructions with human feedback. Advances in Neural Information Processing Systems **35** , 27730–27744 (2022)

43. Pankratz, D.: Tvmfuzz: Fuzzing tensor-level intermediate representation in tvm (2020)

44. Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., et al.: Pytorch: An imperative style, high-performance deep learning library. Advances in neural information processing systems **32** (2019)

45. Pham, H.V., Lutellier, T., Qi, W., Tan, L.: Cradle: cross-backend validation to detect and localize bugs in deep learning libraries. In: 2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE). pp. 1027–1038. IEEE (2019)

46. Ragan-Kelley, J., Barnes, C., Adams, A., Paris, S., Durand, F., Amarasinghe, S.: Halide: a language and compiler for optimizing parallelism, locality, and recomputation in image processing pipelines. Acm Sigplan Notices **48** (6), 519–530 (2013)

47. Reed, J., DeVito, Z., He, H., Ussery, A., Ansel, J.: torch. fx: Practical program capture and transformation for deep learning in python. Proceedings of Machine Learning and Systems **4** , 638–651 (2022)

48. Samet, H.: Automatically proving the correctness of translations involving optimized code, vol. 259. Citeseer (1975)

49. Siegel, M., Pnueli, A., Singerman, E.: Translation validation. In: TACAS. pp. 151–166 (1998)

50. Stepp, M., Tate, R., Lerner, S.: Equality-based translation validator for llvm. In: Computer Aided Verification: 23rd International Conference, CAV 2011, Snowbird, UT, USA, July 14-20, 2011. Proceedings 23. pp. 737–742. Springer (2011)

51. Sun, C., Le, V., Su, Z.: Finding compiler bugs via live code mutation. In: Proceedings of the 2016 ACM SIGPLAN international conference on object-oriented programming, systems, languages, and applications. pp. 849–863 (2016)

52. Tate, R., Stepp, M., Tatlock, Z., Lerner, S.: Equality saturation: a new approach to optimization. In: Proceedings of the 36th annual ACM SIGPLAN-SIGACT symposium on Principles of programming languages. pp. 264–276 (2009)

53. Tillet, P., Kung, H.T., Cox, D.: Triton: an intermediate language and compiler for tiled neural network computations. In: Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages. pp. 10–19 (2019)

54. Tristan, J.B., Govereau, P., Morrisett, G.: Evaluating value-graph translation validation for llvm. In: Proceedings of the 32nd ACM SIGPLAN conference on programming language design and implementation. pp. 295–305 (2011)

55. Van Der Walt, S., Colbert, S.C., Varoquaux, G.: The numpy array: a structure for efficient numerical computation. Computing in science & engineering **13** (2), 22–30 (2011)

56. Vanholder, H.: Efficient inference with tensorrt. In: GPU Technology Conference. vol. 1, p. 2 (2016)

57. Wang, E., Zhang, Q., Shen, B., Zhang, G., Lu, X., Wu, Q., Wang, Y., Wang, E., Zhang, Q., Shen, B., et al.: Intel math kernel library. High-Performance Computing on the Intel® Xeon Phi™: How to Fully Exploit MIC Architectures pp. 167–188 (2014)

58. Wang, Z., Yan, M., Chen, J., Liu, S., Zhang, D.: Deep learning library testing via effective model generation. In: Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering. pp. 788–799 (2020)

59. Wei, A., Deng, Y., Yang, C., Zhang, L.: Free lunch for testing: Fuzzing deep-learning libraries from open source. In: Proceedings of the 44th International Conference on Software Engineering. pp. 995–1007 (2022)

60. Wu, P.: PyTorch 2.0: The journey to bringing compiler technologies to the core of PyTorch (keynote). In: Proceedings of the 21st ACM/IEEE International Symposium on Code Generation and Optimization. pp. 1–1 (2023)

61. Yang, X., Chen, Y., Eide, E., Regehr, J.: Finding and understanding bugs in c compilers. In: Proceedings of the 32nd ACM SIGPLAN conference on Programming language design and implementation. pp. 283–294 (2011)

62. Zhang, X., Sun, N., Fang, C., Liu, J., Liu, J., Chai, D., Wang, J., Chen, Z.: Predoo: precision testing of deep learning operators. In: Proceedings of the 30th ACM SIGSOFT International Symposium on Software Testing and Analysis. pp. 400–412 (2021)
