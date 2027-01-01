# GPU-Fuzz: Finding Memory Errors in Deep Learning Frameworks

> **Paper metadata**
>
> - **Authors:** Zihao Li, Hongyi Lu, Yanan Guo, Zhenkai Zhang, Shuai Wang, Fengwei Zhang
> - **Published:** 2026-07-26; first posted to arXiv 2026-02-11
> - **Venue:** Proceedings of the 63rd ACM/IEEE Design Automation Conference
> - **Identifier:** `DOI 10.1145/3770743.3804266; arXiv:2602.10478v3`
> - **Source URL:** https://doi.org/10.1145/3770743.3804266
> - **Edition:** doi:10.1145/3770743.3804266+arxiv:2602.10478v3
> - **Ingest source:** `README/Papers/pdfs/2026-li-gpu-fuzz-finding-memory-errors-deep.pdf`
> - **PDF SHA-256:** `b18d3840645dd06644c531af0a12a8a570bdbcd630fffb64fc820e953cf48a69`
> - **HTML SHA-256:** `205d54d485595773b6bc9272a5cab96866060a7a0b888d234144f8b301bc105a`
> - **Evidence Digest:** `217ea15ecfe5b96abd759fd9498a6507a1f2defe79532cddf6e6aef8b88c2c3f`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [The Correctness Illusion in LLM-Generated GPU Kernels](./2026-sarkar-correctness-illusion-llm-generated-gpu-kernels.md) — cites this paper (arXiv:2602.10478)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract.

GPU memory errors are a critical threat to deep learning (DL) frameworks, leading to crashes or even security issues. We introduce GPU-Fuzz, a fuzzer locating these issues efficiently by modeling operator parameters as formal constraints. GPU-Fuzz utilizes a constraint solver to generate test cases that systematically probe error-prone boundary conditions in GPU kernels. Applied to PyTorch, TensorFlow, and PaddlePaddle, we uncovered 13 unknown bugs, demonstrating the effectiveness of GPU-Fuzz in finding memory errors.

## 1. Introduction

GPUs are now an indispensable component of deep learning (DL) frameworks like PyTorch (Paszke et al., 2019) and TensorFlow (Abadi et al., 2016). However, the correctness of GPU computations is often threatened by memory corruptions, an insidious class of bugs stemming from the low-level CUDA kernels (Nickolls et al., 2008). These errors, such as out-of-bounds access or misaligned memory addressing, can lead not only to system crashes but also to silent data corruption (Fiala et al., 2012), posing a significant threat to the reliability and security of AI applications.

However, locating these memory-related bugs remains a profound challenge. Existing fuzzers for DL systems are primarily designed to find arithmetic miscomputations in the DL compilers by generating diverse neural networks with different structures (Liu et al., 2023). This approach, while effective for compiler testing, is ill-suited for uncovering memory errors due to the lack of exploration of the operator parameter space.

Our key insight is that uncovering GPU memory errors requires a shift in focus from the network structure to the operator parameters and memory layout. The precise combination of tensor shapes, data types, strides, and other parameters dictates the memory access patterns within a CUDA kernel. To effectively find memory bugs, a fuzzer must be able to reason about these intricate patterns and generate inputs that systematically explore the parameter space.

To this end, we designed and implemented GPU-Fuzz, a novel fuzzer specifically engineered to locate these memory-related bugs. Unlike existing DL fuzzers such as NNSmith (Liu et al., 2023), GPU-Fuzz focuses on the operator level. It translates the complex semantic and memory-related rules of DL operators into formal constraints, which are then solved to generate diversified inputs that probe memory-related boundary conditions. This constraint-guided approach (Godefroid et al., 2005) enables GPU-Fuzz to effectively stress-test the low-level CUDA kernels for memory safety.

The main contributions of this paper are as follows:

- •

We propose a new fuzzing approach that targets GPU memory errors by systematically exploring the operator parameter space, a dimension orthogonal to existing DL fuzzers (Liu et al., 2023).

- •

We design and implement GPU-Fuzz, a system that leverages constraint solving to automatically generate test cases that probe memory-related boundary conditions in low-level CUDA kernels.

- •

We demonstrate the effectiveness of GPU-Fuzz by uncovering 13 previously unknown bugs in major DL frameworks like PyTorch, TensorFlow, and PaddlePaddle.

## 2. Background and Motivation

### 2.1. GPU Architecture

Modern GPUs are massively parallel devices built on Streaming Multiprocessors (SMs), each executing hundreds of threads concurrently (Nickolls et al., 2008). This parallelism is supported by a complex memory hierarchy (Kirk and Wen-Mei, 2016). However, harnessing this hardware for performance requires developers to manually manage data placement and movement (Guide, 2020). The complexity of this manual task makes GPU kernels highly susceptible to memory errors such as out-of-bounds access and race conditions (Kamath and Basu, 2021).

Fig. 1. GPU memory layout and potential attacks.Common attack vectors targeting GPU memory. (Left) Code tampering modifies kernel instructions in Global Memory. (Right) ROP attacks corrupt the return address (RA) on the thread-private stack in Local Memory.

As illustrated in Fig. 1, these memory errors can be exploited to compromise the kernel’s integrity and control flow. The memory spaces most relevant to these attacks are:

**Global Memory.** The global memory is a large memory space shared by all threads. It is commonly used to store the kernel’s executable instructions and global variables. Since previous works have shown that GPUs do not support W$\oplus$X permission (Guo et al., 2024), an out-of-bounds write vulnerability can allow an attacker to modify the kernel’s instructions residing in this shared space, fundamentally altering the program’s intended logic.

**Local Memory.** Each thread possesses a private local memory space. This thread-local space stores function arguments, local variables, and control-flow data such as the return address. A stack-based buffer overflow, a prevalent type of memory error, can overwrite the saved return address. This vulnerability is the foundation for Return-Oriented Programming (ROP) attacks (Guo et al., 2024), allowing an attacker to hijack the thread’s control flow and divert execution to malicious payloads.

The existence of these vulnerabilities highlights the need for robust mechanisms to detect and mitigate memory corruption in GPU kernels.

### 2.2. Deep Learning Operators

Deep learning (DL) frameworks like PyTorch (Paszke et al., 2019) and TensorFlow (Abadi et al., 2016) are built around a rich library of fundamental computational units called operators. These operators, such as convolution, pooling, matrix multiplication, and activation functions (Chetlur et al., 2014), serve as the elemental building blocks for constructing neural networks. While users interact with them through simple, high-level Python APIs, the underlying reality is far more complex. Each operator is backed by one or more highly-optimized, low-level programs known as kernels (Chetlur et al., 2014), which are executed on the GPU.

The figure illustrates how a PyTorch ConvTranspose2d operation with large dimensions triggers a CUDA kernel. Due to an integer overflow in grid dimension calculation, the CUDA kernel threads calculate indices that exceed the valid output buffer bounds, resulting in invalid global memory writes.

Fig. 2. From Python API to CUDA kernel.The figure illustrates how a PyTorch ConvTranspose2d operation with large dimensions triggers a CUDA kernel. Due to an integer overflow in grid dimension calculation, the CUDA kernel threads calculate indices that exceed the valid output buffer bounds, resulting in invalid global memory writes.

As illustrated in Fig. 2, high-level Python operator calls are translated into low-level CUDA kernel executions, where subtle implementation bugs can lead to various memory errors.

The complexity arises from the vast parameter space of each operator. A single convolution operator (Dumoulin and Visin, 2016), for instance, is governed by a multitude of parameters beyond the input tensor itself: kernel size, stride, padding, dilation, and channel groups. These parameters are not independent; they are bound by a complex set of semantic and mathematical constraints that dictate valid combinations and determine the output tensor’s properties. To achieve state-of-the-art performance, framework developers implement these kernels manually in CUDA C++, employing sophisticated techniques like shared memory tiling and intricate pointer arithmetic to maximize data throughput (Guide, 2020). This manual, performance-driven optimization often bypasses safer, high-level abstractions, making the kernel code a fertile ground for subtle memory errors (Kamath and Basu, 2021) that are triggered only by specific, often obscure, parameter configurations.

### 2.3. Motivation

GPU memory bugs represent a severe and often silent threat to the reliability and security of AI systems (Papadimitriou and Gizopoulos, 2023). These bugs can cause catastrophic failures in mission-critical applications like medical imaging (Ronneberger et al., 2015) and autonomous driving (Lang et al., 2019), or be exploited for security attacks (Pavlidakis et al., 2024; Park et al., 2021).

State-of-the-art DL fuzzers focus on the compiler stack, generating valid neural networks to find bugs (Liu et al., 2023; Ma et al., 2023). This approach is ill-suited for finding low-level memory errors in GPU kernels. Such bugs are not typically triggered by network architecture, but by specific, often boundary-value, combinations of an operator’s parameters (e.g., tensor shapes, strides). This leaves a fundamental blind spot: existing fuzzers like NNSmith (Liu et al., 2023) do not systematically explore the intricate parameter space of individual operators where these memory bugs reside.

This observation reveals the need for a paradigm shift toward operator-level fuzzing. We introduce GPU-Fuzz, a system designed to explore the operator parameter space to uncover memory bugs in low-level CUDA kernels.

## 3. System Design

This section details the architecture of GPU-Fuzz. As illustrated in Fig. 3, the system consists of three main phases: operator modeling, constraint-based test case generation, and cross-framework execution.

A diagram illustrating the architecture of the GPU-Fuzz system.

Fig. 3. The architecture of the GPU-Fuzz system.A diagram illustrating the architecture of the GPU-Fuzz system.

### 3.1. Operator modeling.

GPU-Fuzz models GPU operators through an abstraction layer that captures their parameter spaces and shape relationships. Each operator family (e.g., convolution, pooling) is represented by a unified model that defines the interface for input/output shapes and parameter constraints.

A diagram illustrating the constraint modeling process for convolution operators.

Fig. 4. Constraint modeling for convolution operators.A diagram illustrating the constraint modeling process for convolution operators.

As illustrated in Fig. 4, GPU-Fuzz encodes operator semantics into a set of constraint formulas with symbolic variables. Take the convolution operator in Fig. 4 as an example, its core constraint formula (Dumoulin and Visin, 2016) is $H_{out}=\frac{H_{in}+2P-D(K-1)-1}{S}+1$, where $H_{in}$ and $H_{out}$ denote the input and output sizes, $P$ is padding, $D$ is dilation, $K$ is kernel size, and $S$ is stride. Only after an input satisfies the constraint formulas, can the operator be correctly instantiated and executed. Aside from this core constraint, there are also various additional constraints (e.g., $H_{in}>K$) to ensure the semantic correctness of the operator. This constraint modeling approach allows us to effectively generate valid test cases for DL operators.

To ensure correctness, we manually extract the constraint formulas from the documentation of each operator. It takes approximately a month for two authors to extract the constraint formulas from the documentation of each operator independently and then cross-check their results. These two authors are experts in the field of deep learning and have a deep understanding of the semantics of each operator, which ensures the correctness of GPU-Fuzz to a great extent. In total, we extracted 45 constraints for 13 operators.

### 3.2. Constraint-based Test Case Generation

**Constraint solving.** Once an operator is modeled according to its constraints, GPU-Fuzz employs Z3’s SMT solver (De Moura and Bjørner, 2008) to find a satisfying assignment for all symbolic variables. As illustrated in Fig. 5, to generate a test case for a convolution operator, the solver must find concrete values for $H_{out}$, $H_{in}$, $P$, $D$, $K$, and $S$ that satisfy the set of constraints shown in the figure. In the case of Fig. 5, a possible solution is $H_{out}=126$, $H_{in}=128$, $P=1$, $D=1$, $K=5$, and $S=1$.

A diagram illustrating how constraints are solved using Z3 SMT solver to generate concrete parameter values.

Fig. 5. Constraint solving process.A diagram illustrating how constraints are solved using Z3 SMT solver to generate concrete parameter values.

Although SMT solvers like Z3 (De Moura and Bjørner, 2008) effectively find a solution for the given constraints, they are not designed to systematically explore the entire parameter space. Specifically, solvers like Z3 (De Moura and Bjørner, 2008) tend to return a single boundary solution for the symbolic variables (e.g., $x=0$ for $x\geq 0$), which is insufficient for a comprehensive fuzzing campaign. To address this limitation, previous works like NNSmith (Liu et al., 2023) force Z3 (De Moura and Bjørner, 2008) to return multiple solutions by adding a periodic perturbation to the original constraint (e.g., $x>2^{n}$). GPU-Fuzz, on the other hand, employs a novel constraint-guided search strategy to systematically explore the parameter space.

**Parameter space exploration.** To systematically explore the parameter space, GPU-Fuzz employs an iterative constraint-guided search strategy, as illustrated in Fig. 6. The process begins with an initial solution, $s1$ (e.g., $stride=10,kernel\_size=3$), found by the solver. At each iteration, the system randomly selects a parameter dimension to constrain. For instance, it might first select $stride$, adding constraints to exclude its current value, which guides the solver to a new solution like $s2$. In the next step, the system could randomly select $kernel\_size$, accumulating new constraints (e.g., $kernel\_size\neq 3$ and $h(kernel\_size)\neq h(3)$) upon the existing ones. This compels the solver to navigate towards unexplored regions, yielding another solution like $s3$.

A diagram illustrating the iterative parameter space exploration process.

Fig. 6. An example of the iterative parameter space exploration. At each step, a parameter is randomly selected and a new constraint that excludes its current value is incrementally added to guide the search for the next solution.A diagram illustrating the iterative parameter space exploration process.

Notably, to enhance both solver efficiency and solution diversity, we propose to incorporate not only direct value exclusion (e.g., $stride\neq 10$) but also hash-based constraints (e.g., $h(stride)\neq h(10)$). The hash function transforms input values through a series of bit-mixing operations that introduce dispersion properties. Specifically, the function applies alternating right-shift, XOR, and multiplication operations to ensure that even small changes in input values result in different hash values, effectively avoiding identity mapping and poor distribution. The hash-based constraint complements the direct value exclusion by preventing the solver from exploring similar regions, which significantly improves solution diversity.

This incremental strategy ensures that GPU-Fuzz can continuously and efficiently generate diverse test cases.

### 3.3. Cross-framework Execution

A diagram illustrating how a generic model's parameters are materialized into framework-specific API calls for PyTorch, PaddlePaddle, and TensorFlow.

Fig. 7. Cross-framework materialization example.A diagram illustrating how a generic model's parameters are materialized into framework-specific API calls for PyTorch, PaddlePaddle, and TensorFlow.

Once a valid set of parameters is generated, GPU-Fuzz executes it as a test case across multiple deep learning frameworks, including PyTorch (Paszke et al., 2019), PaddlePaddle (Ma et al., 2019), and TensorFlow (Abadi et al., 2016), to detect GPU memory bugs. As illustrated in Fig. 7, this process translates the abstract, framework-agnostic parameters from the solver into concrete parameters with specific API calls. For instance, the generic `outch` parameter is mapped to `out_channels` in PyTorch and `filters` in TensorFlow. To detect memory errors and kernel failures, each execution is wrapped by NVIDIA’s compute-sanitizer (NVIDIA Corporation, 2023). This approach significantly improves the detection of memory errors.

## 4. Implementation

This section details the implementation of the system design described in Section 3. Our system is developed in Python and comprises 2,628 lines of code.

We implemented a library where each operator is represented as a distinct class to realize the operator modeling and constraint-based test case generation concepts described in Section 3. This modeling approach was applied to 13 operators (Table 1), chosen for their prevalence in deep learning models and their complex, error-prone memory access patterns.

The translation process (Section 3.3) is implemented to translate the generated parameter values into framework-specific API calls. When compute-sanitizer (NVIDIA Corporation, 2023) detects an error during execution, the system automatically archives the execution logs to ensure reproducibility.

Tab. 1. Supported Operators in GPU-Fuzz

| **Operator Family** | **Specific Operators**                                                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Convolution         | Conv (1d, 2d, 3d), ConvTranspose (1d, 2d, 3d)                                                                                                           |
| Pooling             | MaxPool (1d, 2d, 3d), AvgPool (1d, 2d, 3d), FractionalMaxPool (2d, 3d), LPPool (1d, 2d, 3d), AdaptiveAvgPool (1d, 2d, 3d), AdaptiveMaxPool (1d, 2d, 3d) |
| Padding             | ReflectionPad (1d, 2d, 3d), ReplicationPad (1d, 2d, 3d), ZeroPad (1d, 2d, 3d), ConstantPad (1d, 2d, 3d), CircularPad (1d, 2d, 3d)                       |
| Element-Wise Unary  | Activation: ELU, ReLU, GELU, Sigmoid, Tanh, … Arithmetic: abs, sin, cos, sqrt, exp, log, …                                                              |
| Element-Wise Binary | add, sub, mul, div, pow, remainder, logaddexp, atan2, …                                                                                                 |
| Matrix Ops          | MatMul, BMM                                                                                                                                             |
| Concat              | cat, concat                                                                                                                                             |

## 5. Evaluation

In this section, we evaluate the effectiveness and efficiency of GPU-Fuzz. We aim to answer the following research questions (RQs):

- •

**RQ1:** How effective is GPU-Fuzz in uncovering real-world bugs in major deep learning frameworks?

- •

**RQ2:** How does GPU-Fuzz compare with state-of-the-art DL fuzzers in terms of test case generation and bug discovery, particularly for GPU memory errors?

### 5.1. Experimental Setup

All experiments were conducted on a server with the configuration detailed in Table 2. We established isolated Conda environments for each of the three target frameworks (PyTorch, TensorFlow, and PaddlePaddle) to manage their specific dependencies. The core hardware, operating system, and NVIDIA driver were consistent across all tests.

Tab. 2. Experimental Environment Configuration.

| **Component**    | **Specification**                       |
| ---------------- | --------------------------------------- |
| **Hardware**     |                                         |
| CPU              | 2 x Intel Xeon Silver 4510              |
| GPU              | NVIDIA H100 PCIe                        |
| **Software**     |                                         |
| Operating System | Ubuntu 24.04.2 LTS                      |
| NVIDIA Driver    | 580.82.07                               |
| CUDA Runtime     | 12.8.93                                 |
| Python           | 3.11.13                                 |
| **Frameworks**   |                                         |
| PyTorch          | PyTorch 2.3.1+cu121 with cuDNN 8.9.2.26 |
| TensorFlow       | 2.20.0, with cuDNN 9.13.0.50            |
| PaddlePaddle     | 2.6.1                                   |

### 5.2. Bug Discovery Effectiveness

Over the course of our evaluation, GPU-Fuzz uncovered a total of 13 previously unknown bugs across the three frameworks. Table 3 presents a summary of these findings. The bugs span a range of failure modes, from low-level memory corruption to API-level exceptions. We identified 7 distinct memory access violations (e.g., out-of-bounds or misaligned writes). Among these, 5 were silent memory corruptions that do not trigger any API-level crash and are only detectable with specialized tools like compute-sanitizer (NVIDIA Corporation, 2023).

Tab. 3. Summary of Bugs Discovered by GPU-Fuzz.

| **ID**     | **Framework** | **Operator**          | **Bug Type**            | **Root Cause**                                   | **Failure Mode**               | **Status** |
| ---------- | ------------- | --------------------- | ----------------------- | ------------------------------------------------ | ------------------------------ | ---------- |
| **Bug_1**  | PyTorch       | `conv_transpose2d`    | OOB Global Write        | Incorrect grid dimension calculation             | GPU-Level Exception (CUBLAS)   | Confirmed  |
| **Bug_2**  | PyTorch       | `bmm_sparse`          | Misaligned Global Write | Incorrect pointer arithmetic in CUSPARSE         | Silent Memory Corruption       | Reported   |
| **Bug_3**  | PyTorch       | `adaptive_avg_pool2d` | OOB Global Write        | Flawed boundary checks in CUDA kernel            | Silent Memory Corruption       | Confirmed  |
| **Bug_4**  | PyTorch       | `replication_pad2d`   | OOB Global Write        | Incorrect grid dimension calculation             | Silent Memory Corruption       | Confirmed  |
| **Bug_5**  | PyTorch       | `adaptive_max_pool2d` | OOB Global Write        | Flawed boundary checks in CUDA kernel            | Silent Memory Corruption       | Confirmed  |
| **Bug_6**  | PyTorch       | `conv_transpose3d`    | OOB Shared Read         | Incorrect index calculation for shared memory    | Silent Memory Corruption       | Fixed      |
| **Bug_7**  | PyTorch       | `reflection_pad1d`    | Invalid Launch Config   | Integer overflow in `torch.compile` symint logic | GPU-Level Exception (CUDA)     | Confirmed  |
| **Bug_8**  | TensorFlow    | `Conv2D`              | OOB Global Read         | Incorrect index calculation in kernel            | Silent Read / Downstream Crash | Confirmed  |
| **Bug_9**  | TensorFlow    | `Conv2D`              | Integer Overflow        | Overflow in launch config calculation            | CPU-Side Assert                | Confirmed  |
| **Bug_10** | PaddlePaddle  | `conv2d_transpose`    | Precondition Violation  | Integer overflow in tensor dimension calculation | CPU-Side Assert                | Confirmed  |
| **Bug_11** | PaddlePaddle  | `conv3d_transpose`    | Illegal Instruction     | Invalid parameters passed to cuDNN kernel        | GPU-Level Exception (cuDNN)    | Confirmed  |
| **Bug_12** | PaddlePaddle  | `conv2d_transpose`    | Bad API Parameter       | Invalid parameter combination passed to cuDNN    | GPU-Level Exception (cuDNN)    | Confirmed  |
| **Bug_13** | PaddlePaddle  | `conv2d_transpose`    | Invalid Launch Config   | Incorrect grid/block dimension calculation       | GPU-Level Exception (CUDA)     | Confirmed  |

**Bug Patterns.** Our findings reveal important patterns across three distinct failure modes:

- •

**Silent Memory Corruption:** The most critical category, where out-of-bounds or misaligned memory access occurs without causing any API-level error. These are the most insidious bugs as they can lead to silent data corruption and are only detectable with low-level memory debuggers.

- •

**GPU-Level Exceptions:** The second category, where invalid parameters or configurations cause CUDA, cuDNN, or CUBLAS libraries to return an error, which is then typically caught and reported by the framework.

- •

**CPU-Side Asserts:** The final category, where issues like integer overflows occur on the CPU during the calculation of kernel parameters, preventing the GPU launch altogether.

A common root cause across all frameworks was incorrect grid dimension calculations or flawed boundary checks, with transposed convolutions being particularly error-prone.

### 5.3. Comparative Study

To quantitatively validate our approach, we conducted a comparative study against NNSmith (Liu et al., 2023), a state-of-the-art DL fuzzer. We conducted five independent 4-hour fuzzing runs for each tool on the same hardware targeting PyTorch, with both tools running in identical Conda environments.

Table 4 summarizes the results. NNSmith generated on average $19{,}063\pm 360$ test cases and uncovered $296\pm 19$ bugs. Most of its findings are numerical mismatches rather than memory-safety issues. In contrast, GPU-Fuzz generated on average $51{,}860\pm 1{,}559$ test cases and uncovered $106\pm 8$ real bugs excluding out-of-memory errors, including $26\pm 5$ critical memory errors and $80\pm 7$ configuration errors. These memory errors represent severe security vulnerabilities that could result in data corruption, information leakage, or system crashes.

Tab. 4. Comparative Results

| **Metric**                                                                  | **NNSmith**          | **GPU-Fuzz**             |
| --------------------------------------------------------------------------- | -------------------- | ------------------------ |
| **Test Cases Generated**                                                    | $19{,}063\ \pm\ 360$ | $51{,}860\ \pm\ 1{,}559$ |
| **Total Bugs^***                                                            | $296\ \pm\ 19$       | $106\ \pm\ 8$            |
| **Bug Breakdown by Type**                                                   |                      |                          |
| Memory Errors                                                               | 0                    | $26\ \pm\ 5$             |
| Configuration Errors                                                        | 0                    | $80\ \pm\ 7$             |
| Inconsistencies                                                             | $293\ \pm\ 19$       | 0                        |
| Exceptions                                                                  | $3\ \pm\ 1$          | 0                        |
| **Runtime**                                                                 | 4 GPU-hours each     |                          |
| ^*GPU-Fuzz total excludes out-of-memory errors.                             |                      |                          |
| ^**NNSmith and GPU-Fuzz results are mean $\pm$ std over 5 independent runs. |                      |                          |

**Key Findings.** Our analysis reveals two critical insights. First, GPU-Fuzz generated nearly three times more test cases than NNSmith, demonstrating the efficiency of constraint-guided parameter fuzzing in systematically exploring the operator parameter space. Second, GPU-Fuzz uncovered $26\pm 5$ memory errors that pose security risks, while NNSmith’s findings were primarily numerical precision issues that typically do not threaten memory safety. This demonstrates that GPU-Fuzz addresses a blind spot in GPU memory security testing that existing DL fuzzers frequently miss. The two approaches are complementary: NNSmith excels at uncovering compiler-related bugs and numerical inconsistencies, while GPU-Fuzz fills the gap in GPU memory security testing at the operator parameter level.

### 5.4. Case Study

To illustrate the practical utility of GPU-Fuzz, we present a minimal proof-of-concept (PoC) for a memory corruption bug uncovered in PyTorch’s `ConvTranspose2d` operator. The PoC is shown in Fig. 8.

A code snippet showing a minimal proof-of-concept in Python that triggers a memory corruption bug in PyTorch's ConvTranspose2d operator, along with the corresponding CUDA code demonstrating an integer overflow when calculating the total number of elements, leading to invalid memory access.

Fig. 8. A minimal PoC in Python and the corresponding CUDA implementation that triggers a memory bug in PyTorch’s `ConvTranspose2d`.A code snippet showing a minimal proof-of-concept in Python that triggers a memory corruption bug in PyTorch's ConvTranspose2d operator, along with the corresponding CUDA code demonstrating an integer overflow when calculating the total number of elements, leading to invalid memory access.

The key to triggering this bug lies in the parameter combination automatically generated by our fuzzer, particularly the extremely large stride value of $(200,200)$ combined with input dimensions of $(10,40000,2)$. While these values are semantically valid according to PyTorch’s API, they represent a corner case that is unlikely to be covered by manual tests. As illustrated in Fig. 8, the root cause is an integer overflow in the C++ host code: when calculating the total number of elements for the CUDA kernel, a 64-bit integer value is cast to a 32-bit integer, which causes truncation. This overflowed value is then used to calculate the CUDA grid dimensions, resulting in an undersized grid that cannot cover all required memory operations. When the `col2im_kernel` executes, threads calculate 64-bit indices that exceed the actual allocated buffer size, leading to out-of-bounds memory writes.

An error log showing the error message for the proof-of-concept code in the previous figure.

Fig. 9. The error message for the PoC.An error log showing the error message for the proof-of-concept code in the previous figure.

As shown in Fig. 9, compute-sanitizer detects that a CUDA thread attempts to write to an out-of-bounds address, which is before the nearest valid allocation. This type of silent memory corruption is a severe bug that can lead to incorrect results or unpredictable behavior without causing an explicit Python crash, and demonstrates the ability of GPU-Fuzz to systematically uncover severe, hidden bugs in mature deep learning frameworks by exploring non-trivial parameter spaces.

## 6. Discussion

While our results demonstrate the effectiveness of GPU-Fuzz, we acknowledge several limitations and areas for future work.

**Manual Modeling Effort.** The quality of GPU-Fuzz depends on its constraint library. Our current library supports 13 operators, but this is a subset of the hundreds of operators available. Extending coverage requires manual effort to model constraints (100-150 LoC per family). Future work could explore semi-automating constraint extraction from framework documentation to improve scalability.

**Limited Oracle.** Our primary oracle, compute-sanitizer, excels at finding memory errors but cannot detect silent numerical correctness issues or performance regressions. Differential fuzzing against a trusted CPU implementation is a promising direction for a more comprehensive oracle.

## 7. Related Work

Fuzzing for DL systems has received continuous attention over the past years (Shen et al., 2021). To capture bugs from complicated modern DL compiler stacks, one of the effective approaches is generating valid neural network models. Works like NNSmith (Liu et al., 2023), TVMFuzz (Shen et al., 2021), and HirGen (Ma et al., 2023) pioneered this direction, proving effective at identifying compiler-related bugs, such as graph-level optimization issues and IR transformation errors. Following this, other works propose testing different components of the DL stack. LEMON (Wang et al., 2020), for example, tests DL library implementations by generating model variants to detect inconsistencies across different libraries. More recent studies, like Orion (Harzevili et al., 2025), specifically focus on the API layer by generating test inputs guided by historical bug patterns. While effective, these approaches primarily operate at higher abstraction levels. They are not designed to systematically probe the low-level memory access patterns within the GPU kernels that execute the operators. Testing GPU kernels, in general, has its own line of research. GPUVerify (Betts et al., 2012) employs formal methods to verify kernel correctness by detecting data races and barrier divergence. DeepSmith (Cummins et al., 2018) generates random CUDA programs from scratch to stress-test the CUDA compiler (Guide, 2020) itself.

In contrast, GPU-Fuzz differs from this previous work. Instead of generating entire models like NNSmith (Liu et al., 2023) or entire CUDA programs like DeepSmith (Cummins et al., 2018), it focuses on parameter space fuzzing of existing DL operators to uncover bugs at the kernel level.

## 8. Responsible Disclosure

We have disclosed all 13 discovered bugs responsibly to the respective development teams of PyTorch (Paszke et al., 2019), TensorFlow (Abadi et al., 2016), and PaddlePaddle (Ma et al., 2019) by opening detailed issue reports in their official code repositories. At the time of writing, several of these issues have been acknowledged by the developers. We are committed to collaborating with the framework maintainers to help improve the security and robustness of the deep learning ecosystem.

## 9. Conclusion

We introduced GPU-Fuzz, a constraint-guided fuzzer that aims to find memory errors in deep learning operators. By shifting the focus from network models to the operator parameter space, GPU-Fuzz explores boundary conditions that may trigger low-level vulnerabilities. Our approach was able to uncover 13 previously unknown bugs in widely used frameworks such as PyTorch, TensorFlow, and PaddlePaddle, most of which were silent memory errors. This work suggests that securing modern AI systems may benefit from a complementary strategy combining both model and operator parameter space fuzzing. We hope that by making our tool and findings publicly available, we can contribute to improving the reliability and security of these foundational technologies.

###### Acknowledgements.

We would like to thank the COMPASS members for their insightful comments. This work is partly supported by the National Natural Science Foundation of China under Grant No. U2541211, No. 62372218, and No. U24A6009. This work was also supported in part by a grant from the Research Grants Council of the Hong Kong Special Administrative Region, China HKUST C6004-25G and an ITF grant under the contract ITS/161/24FP. Dr. Yanan Guo and Dr. Zhenkai Zhang are supported by separate research gifts from HydroX AI, respectively.

## References

- Abadi et al. (2016) Martín Abadi, Paul Barham, Jianmin Chen, Zhifeng Chen, Andy Davis, Jeffrey Dean, Matthieu Devin, Sanjay Ghemawat, Geoffrey Irving, Michael Isard, et al. $\{$TensorFlow$\}$: a system for $\{$Large-Scale$\}$ machine learning. In _12th USENIX symposium on operating systems design and implementation (OSDI 16)_, pages 265–283, 2016.
- Betts et al. (2012) Adam Betts, Nathan Chong, Alastair Donaldson, Shaz Qadeer, and Paul Thomson. Gpuverify: a verifier for gpu kernels. In _Proceedings of the ACM international conference on Object oriented programming systems languages and applications_, pages 113–132, 2012.
- Chetlur et al. (2014) Sharan Chetlur, Cliff Woolley, Philippe Vandermersch, Jonathan Cohen, John Tran, Bryan Catanzaro, and Evan Shelhamer. cudnn: Efficient primitives for deep learning. _arXiv preprint arXiv:1410.0759_, 2014.
- Cummins et al. (2018) Chris Cummins, Pavlos Petoumenos, Alastair Murray, and Hugh Leather. Compiler fuzzing through deep learning. In _Proceedings of the 27th ACM SIGSOFT international symposium on software testing and analysis_, pages 95–105, 2018.
- De Moura and Bjørner (2008) Leonardo De Moura and Nikolaj Bjørner. Z3: An efficient smt solver. In _International conference on Tools and Algorithms for the Construction and Analysis of Systems_, pages 337–340. Springer, 2008.
- Dumoulin and Visin (2016) Vincent Dumoulin and Francesco Visin. A guide to convolution arithmetic for deep learning. _arXiv preprint arXiv:1603.07285_, 2016.
- Fiala et al. (2012) David Fiala, Frank Mueller, Christian Engelmann, Rolf Riesen, Kurt Ferreira, and Ron Brightwell. Detection and correction of silent data corruption for large-scale high-performance computing. In _SC’12: Proceedings of the International Conference on High Performance Computing, Networking, Storage and Analysis_, pages 1–12. IEEE, 2012.
- Godefroid et al. (2005) Patrice Godefroid, Nils Klarlund, and Koushik Sen. Dart: Directed automated random testing. In _Proceedings of the 2005 ACM SIGPLAN conference on Programming language design and implementation_, pages 213–223, 2005.
- Guide (2020) Design Guide. Cuda c++ programming guide. _NVIDIA, July_, 2020.
- Guo et al. (2024) Yanan Guo, Zhenkai Zhang, and Jun Yang. GPU memory exploitation for fun and profit. In _33rd USENIX Security Symposium (USENIX Security 24)_, pages 4033–4050, Philadelphia, PA, August 2024. USENIX Association. ISBN 978-1-939133-44-1. URL `https://www.usenix.org/conference/usenixsecurity24/presentation/guo-yanan`.
- Harzevili et al. (2025) Nima Shiri Harzevili, Mohammad Mahdi Mohajer, Moshi Wei, Hung Viet Pham, and Song Wang. History-driven fuzzing for deep learning libraries. _ACM Trans. Softw. Eng. Methodol._, 34(1):19–1, 2025.
- Kamath and Basu (2021) Aditya K Kamath and Arkaprava Basu. Iguard: In-gpu advanced race detection. In _Proceedings of the ACM SIGOPS 28th Symposium on Operating Systems Principles_, pages 49–65, 2021.
- Kirk and Wen-Mei (2016) David B Kirk and W Hwu Wen-Mei. _Programming massively parallel processors: a hands-on approach_. Morgan kaufmann, 2016.
- Lang et al. (2019) Alex H Lang, Sourabh Vora, Holger Caesar, Lubing Zhou, Jiong Yang, and Oscar Beijbom. Pointpillars: Fast encoders for object detection from point clouds. In _Proceedings of the IEEE/CVF conference on computer vision and pattern recognition_, pages 12697–12705, 2019.
- Liu et al. (2023) Jiawei Liu, Jinkun Lin, Fabian Ruffy, Cheng Tan, Jinyang Li, Aurojit Panda, and Lingming Zhang. Nnsmith: Generating diverse and valid test cases for deep learning compilers. In _Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2_, pages 530–543, 2023.
- Ma et al. (2023) Haoyang Ma, Qingchao Shen, Yongqiang Tian, Junjie Chen, and Shing-Chi Cheung. Fuzzing deep learning compilers with hirgen. In _Proceedings of the 32nd ACM SIGSOFT International Symposium on Software Testing and Analysis_, pages 248–260, 2023.
- Ma et al. (2019) Yanjun Ma, Dianhai Yu, Tian Wu, and Haifeng Wang. Paddlepaddle: An open-source deep learning platform from industrial practice. _Frontiers of Data and Domputing_, 1(1):105–115, 2019.
- Nickolls et al. (2008) John Nickolls, Ian Buck, Michael Garland, and Kevin Skadron. Scalable parallel programming with cuda: Is cuda the parallel programming model that application developers have been waiting for? _Queue_, 6(2):40–53, 2008.
- NVIDIA Corporation (2023) NVIDIA Corporation. _NVIDIA Compute Sanitizer User Guide_. NVIDIA Corporation, version 2023.3 edition, 2023. `https://docs.nvidia.com/cuda/compute-sanitizer/`.
- Papadimitriou and Gizopoulos (2023) George Papadimitriou and Dimitris Gizopoulos. Silent data corruptions: Microarchitectural perspectives. _IEEE Transactions on Computers_, 72(11):3072–3085, 2023.
- Park et al. (2021) Sang-Ok Park, Ohmin Kwon, Yonggon Kim, Sang Kil Cha, and Hyunsoo Yoon. Mind control attack: Undermining deep learning with gpu memory exploitation. _Computers & Security_, 102:102115, 2021.
- Paszke et al. (2019) Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. Pytorch: An imperative style, high-performance deep learning library. _Advances in neural information processing systems_, 32, 2019.
- Pavlidakis et al. (2024) Manos Pavlidakis, Giorgos Vasiliadis, Stelios Mavridis, Anargyros Argyros, Antony Chazapis, and Angelos Bilas. Guardian: Safe gpu sharing in multi-tenant environments. In _Proceedings of the 25th International Middleware Conference_, pages 313–326, 2024.
- Ronneberger et al. (2015) Olaf Ronneberger, Philipp Fischer, and Thomas Brox. U-net: Convolutional networks for biomedical image segmentation. In _International Conference on Medical image computing and computer-assisted intervention_, pages 234–241. Springer, 2015.
- Shen et al. (2021) Qingchao Shen, Haoyang Ma, Junjie Chen, Yongqiang Tian, Shing-Chi Cheung, and Xiang Chen. A comprehensive study of deep learning compiler bugs. In _Proceedings of the 29th ACM Joint meeting on european software engineering conference and symposium on the foundations of software engineering_, pages 968–980, 2021.
- Wang et al. (2020) Zan Wang, Ming Yan, Junjie Chen, Shuang Liu, and Dongdi Zhang. Deep learning library testing via effective model generation. In _Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_, pages 788–799, 2020.
