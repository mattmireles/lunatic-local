# An SMT Formalization of Mixed-Precision Matrix Multiplication: Modeling Three Generations of Tensor Cores

> **Paper metadata**
>
> - **Authors:** Benjamin Valpey, Xinyi Li, Sreepathi Pai, Ganesh Gopalakrishnan
> - **Published:** 2025-02-21
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2502.15999v1`
> - **Source URL:** https://arxiv.org/abs/2502.15999v1
> - **Edition:** arxiv:2502.15999v1
> - **Ingest source:** `README/Papers/pdfs/2025-valpey-smt-formalization-mixed-precision-matrix-multiplication.pdf`
> - **PDF SHA-256:** `78daf7493c3c06f1b78abf50952e2e1525407e7d2f39fd98710e806bd5e0db3a`
> - **Evidence Digest:** `1fa1ebd5e6e80ee432abf4f111d46fe0b00059b79bf30df50319a0cbbf0c0236`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [Dissecting Tensor Cores via Microbenchmarks: Latency, Throughput and Numeric Behaviors](./2023-sun-dissecting-tensor-cores-microbenchmarks-latency-throughput.md) — cited in references (DOI 10.1109/tpds.2022.3217824)
- **Papers:** [Deterministic LLM Inference Across GPU Kernels: Power-of-Two INT8 Quantization Scales and the Limits of Tolerance-Based Conformance](./2026-chen-deterministic-llm-inference-across-gpu-kernels.md) — cites this paper (arXiv:2502.15999)
- **Papers:** [The Integer Alibi: Localizing Cross-Kernel Divergence in INT8-Quantized LLM Inference](./2026-chen-integer-alibi-localizing-cross-kernel-divergence.md) — cites this paper (arXiv:2502.15999)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# An SMT Formalization of Mixed-Precision Matrix Multiplication Modeling Three Generations of Tensor Cores

Benjamin Valpey<sup>1</sup> , Xinyi Li<sup>2</sup> , Sreepathi Pai<sup>1</sup> , and Ganesh Gopalakrishnan<sup>2</sup>

> 1 University of Rochester, Rochester, NY 14627, USA

{bvalpey,sree}@cs.rochester.edu

> 2 University of Utah, Salt Lake City, UT 84112, USA {xin_yi.li@utah.edu, ganesh@cs.utah.edu}

**Abstract.** Many recent computational accelerators provide non-standard (e.g., reduced precision) arithmetic operations to enhance performance for floating-point matrix multiplication. Unfortunately, the properties of these accelerators are not widely understood and lack sufficient descriptions of their behavior. This makes it difficult for tool builders beyond the original vendor to target or simulate the hardware correctly, or for algorithm designers to be confident in their code. To address these gaps, prior studies have probed the behavior of these units with manually crafted tests. Such tests are cumbersome to design, and adapting them as the accelerators evolve requires repeated manual effort.

We present a formal model for the tensor cores of Nvidia’s Volta, Turing, and Ampere GPUs. We identify specific properties—rounding mode, precision, and accumulation order—that drive these cores’ behavior. We formalize these properties and then use the formalization to automatically generate discriminating inputs that illustrate differences among machines. Our results confirm many of the findings of previous tensor core studies, but also identify subtle disagreements. In particular, Nvidia’s machines do not, as previously reported, use round-to-zero for accumulation, and their 5-term accumulator requires 3 extra carry-out bits for full accuracy. Using our formal model, we analyze two existing algorithms that use half-precision tensor cores to accelerate single-precision multiplication with error correction. Our analysis reveals that the newer algorithm, designed to be more accurate than the first, is actually less accurate for certain inputs.

## 1 Introduction

As applications strive for greater performance in today’s post Moore’s Law era, hardware designers have turned to specialized hardware units and non-standard ISA extensions to satisfy this need. In 2016, Google announced its Tensor Processing Unit, a hardware unit specializing in matrix multiplication [26]. The next year, NVIDIA announced its new Volta architecture would feature Tensor Cores [36] which have since evolved with each new architecture. Today, all major CPU and GPU vendors incorporate ISA extensions for matrix multiplication that operate on reduced-precision floating point formats. Notably, the functionality of these extensions is not standardized yet, and is poorly documented as well. While non-standard designs might be successfully employed within closed-source vendor libraries and for low-precision AI applications, they can prove to be difficult and error-prone for others who seek to build innovative linear algebra methods that are precision-sensitive [19]. Tensor cores have demonstrated numerical inconsistency across architectures that has an impact on the portability of algorithms. For example, a tensor core implementation of Fast-Fourier transform [44] saw its mean relative error drop by as much as 34 footnoteAn accuracy test provided that accompanies the code reports an error of 1.5e<sup>−2</sup> on Volta and 9.92e<sup>−3</sup> on Ampere when moving from Volta’s tensor cores to Ampere’s. This shifting behavior, coupled with the lack of a specification, presents a challenge for safety-critical applications that are sensitive to an implementation’s numerical behavior. Furthermore, without a behavioral specification, efforts such as Goodloe et al. [18] that verify numerical programs cannot be utilized. Thankfully, work done by researchers to understand tensor core functionality [15, 22, 30] has led to novel algorithms that can use these cores to speed up even single-precision computations for HPC [34, 41]. As new cores are released, though, these same efforts must be repeated.

In this paper, we provide a formal description for the tensor cores across three generations of graphics cards. These formal descriptions can not only provide accurate and reliable component-level specifications enabling automated reasoning about their functionality but also facilitate the the creation of novel, hitherto unimagined, uses, while also improving debuggability, correctness checking, and security analyses.

Our models of tensor cores support two key properties: i) they are executable, ii) they can be used in automated reasoning. Our models are also parametric, enabling them to be quickly adapted for new architectures.

Our novel contributions include:

- A formalization of the numerical properties of mixed-precision block FMA, collected from prior literature, that can be used to identify the properties of different matrix multiplication units

- A formal, executable model of the matrix multiplication units across three generations of GPUs - Volta, Turing, and Ampere

- A revision of a mischaracterization in prior work that had concluded the rounding mode of tensor cores is round-to-zero. The actual rounding behavior, truncation, is subtly different.

- An analysis of two error-correcting matrix-multiplication algorithms that shows, due to the properties of the tensor cores, the method which trades speed for accuracy can actually produce less accurate results than its faster counterpart.

The functional and performance aspects of tensor core behavior have received significant scrutiny through testing [48, 15, 52]. Nevertheless, our SMT formalization unearths subtle discrepancies between test-based reverse engineered descriptions and the actual hardware.

In addition to enabling program analyses, formal models enable the construction of hardware simulators. These simulators in turn allow developers to evaluate the numerical behavior of their algorithms on multiple different architectures, all from the same machine and without requiring access to many different and potentially expensive devices.

The rest of this paper is structured as follows. Section 2 provides a list of closely related work. Section 3 provides background on PTX and SASS, two instruction sets pertinent to NVIDIA GPUs and necessary to understand Tensor Cores. It also details the HMMA instruction that carries out the matrix operation D = A × B + C. Then, in section 4, we formalize the numerical properties of tensor cores, compare our findings with previous works, and describe our resulting formal model. In section 6, we study two methods used to perform single-precision multiplications using the half-precision tensor cores discussed in Ootomo and Yokota [41]. We then analyze these algorithms, using SMT to try to prove that the error of Ootomo and Yokota’s method is always better than Markidis et al. [34].

## 2 Related Work

We survey closely related work on floating-point formalization and testing-based specification discovery, followed by some non-floating-point formalization efforts.

An SMT theory for floating point reasoning was proposed by Rümmer and Wahl [45], which also included formalizations for rounding modes. However, SMT-based floating point reasoning has historically been found to have poor scalability [10, 46], but has been successfully used for error analysis [47]. Leeser et al. [29] demonstrated success in using SMT for floating-point reasoning, albeit using the theory of Reals. Brain et al. [8] redefined the floating point theory, substantially improving SMT’s capabilities. Darulova et al. [11] used SMT to statically analyze floating point programs, for instance to compare roundoff errors between fixed-point and floating-point arithmetic. Floating point capabilities have similarly been implemented in other theorem provers, such as Coq [6] which has also been used for error analysis [1]. Each of these formalizations follows the IEEE standard [24] and hence do not contain support for the non-standard accumulator which our work provides. Titolo et al. [49] present an abstract interpretation framework for floating-point program roundoff error analysis.

Using tests to identify the implementation peculiarities of floating point units dates as far back as Karpinski [27]. In the case of GPU tensor cores, there has been considerable interest in understanding their functional as well as performance characteristics. Sun et al. [48] studied the tensor core implementations across various NVIDIA architectures. While they primarily focused on the throughput and latency, they briefly investigated the numerical behavior of tensor cores by studying the relative error for different floating point formats. Blanchard et al. [4] devised a framework to perform an error analysis of block fused multiply-add units. Their method incorporates the supported precision of the uni in its formulation, allowing it to support future units that may offer a different precision. Hickmann and Bradford [22] and Fasi et al. [15] studied tensor cores by using carefully constructed experiments to determine the hardware’s behavior such as its rounding mode, precision, and support for subnormals. Xinyi et al. [30] employed similar techniques while further exploring the block-FMA feature and additional bits for tensor cores and AMD’s matrix cores. Yan et al. [52] also studied the instruction-level details of the tensor cores, providing insights into how the matrix operation is performed on Turing, showing how the threads in a warp cooperate to compute the mma operation.

Formal descriptions of architectural components have been used to detect subtle correctness and security properties unrelated to floating-point arithmetic. The Check tools (TriCheck [50], CoatCheck [32], CCICheck [33], PipeCheck [31]), focus on memory consistency models and highlight the pitfalls resulting from under-specified ISA details. The CheckMate tool [51] uses model checking to automatically create exploits for cache side channels. Manual formalization of specifications is costly and this has led to work that seeks to automate the creation of formal ISA semantics. SAIL [2] and K [12] have been explicitly built for ISA specifications. For x86, Godefroid and Taly [17] leveraged SMT to find input examples, while Heule et al. [21] explored stratified synthesis. Using program synthesis has been explored to automatically formalize hardware specifications for memory consistency models [23, 35].

## 3 PTX and SASS Background

The NVIDIA GPUs we use in this work are commonly programmed in the CUDA programming language, a C++ dialect that supports explicit data parallelism and the ability to specify which functions run on the CPU and which run on the GPU. To use the tensor cores, CUDA provides library functions that are internally implemented using inline assembly in the virtual PTX instruction set architecture (ISA) [40]. PTX is a GPU independent ISA which resembles a compiler intermediate representation with features such as types, infinite registers, scoping, and so on. The physical ISA, commonly referred to as SASS [38], resembles a more traditional machine ISA and, unlike PTX, changes across GPU architectures. PTX is compiled to SASS using an architecture-specific assembler called ptxas. PTX provides forward compatibility with newer GPU architectures. If the GPU driver does not find the SASS for the current architecture in the executable, it will recompile the PTX in the executable at runtime to the architecture-appropriate SASS. While NVIDIA provides a PTX specification, it does not provide any information about SASS, prompting reverse engineering efforts [48, 52, 14, 20].

### 3.1 Tensor Cores and the HMMA Instruction

HMMA is the primary SASS instruction that interacts with the tensor cores [25]. Programmers usually use CUDA’s Warp Matrix or wmma Functions [39, §7.24] to use the tensor cores. However, the cores can also be accessed directly using inline assembly by using the PTX mma.m8n8k4 instruction. Examining with cuobjdump [38] the disassembly of SASS programs that use either of these methods confirms variants of the HMMA SASS instruction are used.

Across different architectures, the behavior of the tensor cores and its corresponding HMMA instruction changes. On Volta and Turing, the tensor cores are invoked via the HMMA.884 instruction, while the Ampere architecture replaced this with HMMA.16816. Both instructions multiply two matrices, A and B, and add a third matrix, C, though the 884 variant operates on 4 × 4 matrices, while the 16816 variant operates on 8 × 8 matrices. In fact, this change highlights another portability concern: the mma.m8n8k4 PTX instruction that previously invoked tensor cores no longer does so on the Ampere architecture. Instead, it produces a sequence of Fused Multiply-Add (FMA) instructions that use the device’s slower floating point cores whose numerical properties are quite different from tensor cores.

For both the 884 and 16816 variants, the HMMA operation consists of three steps: 1) multiplying matrix A and B, 2) accumulating the products of A, B along with matrix C, and 3) rounding the final result. Each element in the resulting N × N matrix D is computed via the following equation:

$$D_{i,j} = A_{i,1} \cdot B_{1,j} + A_{i+1,1} \cdot B_{1,j+1} + \ldots + A_{N,1} \cdot B_{1,N} \tag{1}$$

Unlike most GPU instructions, where each thread’s calculations are independent of other threads, the HMMA instruction requires all threads within the warp to cooperate to compute the result, and only one matrix multiplication is performed per warp per instruction. Prior work by Yan et al. [52], Fang et al. [14] has described how matrix elements are mapped to each participating threads’ registers. The HMMA instruction supports both F16 and F32 types for elements of C and D which can be individually specified. A and B are always F16. Since Volta, tensor cores introduced have support for more formats: INT4 and INT8 in Turing, followed by Ampere’s support for double-precision (FP64) and a custom format, Tensor Float 32 (TF32). This work focuses on the FP16 and FP32 formats that are supported on all tensor cores, though the properties we establish can be adapted to study tensor core behavior for different formats.

## 4 Tensor Core Semantics

Although Equation 1 appears to be a sufficient description of how HMMA behaves, floating point cognoscenti will immediately inquire about the following details which are needed to build a sufficiently detailed formal model:

1. Are the multiplications and additions exact? What rounding mode is then used?

2. Since standard floating point addition is not associative, how does the computation differ when terms are rearranged?

3. Are the intermediate sums normalized, or only the final result?

NVIDIA detailed the architecture of their tensor cores in their whitepaper describing the Volta GPUs [36], though is missing this level of detail:

Tensor Cores operate on FP16 input data with FP32 accumulation. The FP16 multiply results in a full precision product that is then accumulated using FP32 addition with the other intermediate products for a 4 × 4 × 4 matrix multiply.

The PTX documentation is also unhelpful, stating that “The accumulation order, rounding, and handling of subnormal inputs is unspecified.” [37, §9.7.13.4.14]. Previously, Fasi et al. [15] answered some of these questions for the Volta architecture using carefully reasoned empirical tests Our goal, in contrast, is to provide a complete description of tensor core behavior as a formal model to not only answer such questions but also allow reasoning about other properties.

To establish a precise semantics for the HMMA instruction and its variants, we focus on only the first row and column of matrices A and B and the first element of matrix C, making the instruction equivalent to equation 1 when i = j = 1.

The operations in equation 1 may be implemented in myriad ways impacting the final result. Constructing a model requires determining which choices were made in hardware. Doing this unavoidably requires some manual effort to model the hardware design space and inform the possible implementations that need to be evaluated. To construct our model, we scoured the literature for implementations of matrix multiplication and dot products. The specification that accumulation is done in FP32 enables us to eliminate several possibilities, namely techniques like Bohlender and Kulisch [5] for exact accumulation and the fixed-point approaches such as described by Boldo et al. [7]. Ultimately, our tensor core model is primarily built upon the existing work of Fasi et al. [15] and Hickmann and Bradford [22]. We revise their findings and offer models for Turing an Ampere with a framework that can quickly adapt to new architectures.

Like previous work, we use tests to discriminate between the different possibilities. However, unlike previous work, these discriminating tests are automatically generated using an automated theorem prover (e.g., cvc5 [3]). Essentially, we write formulae to capture the possible ways in which the implementation of the tensor core unit may behave and ask the automated theorem prover to find input values that would yield different outputs based on the design choices under investigation. Our framework consists of these formalizations, encoded in SMT, and produces inputs that are then provided to the hardware to probe their behavior. The queries are fully parametric, allowing them to be easily adjusted to probe different implementation possibilities.

Using SMT solvers to generate inputs this way is routine [42, 28], but we are not aware of prior work that utilizes them to elicit the latent numeric behavior of nonstandard floating point operations that are performed by GPU tensor cores. This approach is particularly well suited for the ill-documented tensor cores whose behavior continues to evolve with each new generation. New tests

```
1 from cvc5. pythonic import *
# can also import Z3
2 s = Solver ()
3 a = FreshConst(Float16 ())
4 b = FreshConst(Float16 ())
5 for rm in {RNE(), RTZ(), RTN(), RTP()}:
6   fp16_result = fpToFP (RTZ(), fpMul (rm , a, b), Float32 ())
7   fp32_result = fpMul(rm , fpToFP (RTZ(), a, Float32 ()), fpToFP (RTZ(), b, Float32 ())
8   s.add(Not(fp16_result == fp32_result))
9 if s.check () == sat:
10  m = s. get_model()
11  # record values for a and b
12  print(m.eval(a), m.eval(b))
13 else:
14  print("Unsat /unknown ")
```

**Listing 1.1.** The python script showing how to use cvc5’s (or Z3’s) python api to identify a pair of half-precision values whose product is not exact when the multiplication is performed in half-precision.

can easily be automatically generated as the underlying architecture changes. For instance, the tensor cores in Volta and Turing multiplied 4 × 4 matrices. Ampere shifted to 8 × 8 matrices, requiring new tests to explore its behavior.

Additionally, compared to prior work that has investigated these properties without using SMT, we contribute knowledge about corner-cases involving rounding-modes and the number of carry bits required due to lack of normalization.<sup>3</sup>

### 4.1 Precision

To demonstrate our approach, we begin by testing one of the claims made in the whitepaper: that the multiplication between the elements of A and B are performed in single-precision. We use SMT to identify values that are representable in FP16 but whose product is not. Then, we provide these values to the hardware and determine whether the correct result is reported.

Listing 1.1 demonstrates how we identify discriminating inputs for our tests using cvc5’s Python API [3]. Lines 6 and 7 express the multiplication in half-precision and single-precision respectively, with the for loop iterating over each rounding mode. Line 8 asserts that the two results differ. Each of these lines adds a constraint on the values of a and b that must be met in order for the model to be satisfiable. In line 9, we ask the solver to find values for a and b which satisfy each of these conditions. A sat response indicates the solver has found such values. In line 10, get_model obtains these values from the solver, producing the values shown in Table 1. Once the solver has proved that the assertion holds, we can then extract the model in order to obtain inputs which can test if the tensor cores indeed perform the multiplication in single-precision (line 12).

3 Recent growth in power of SMT-solvers to deal with floating-point queries was essential for this to be practical [9]; see Table 4 and surrounding discussions.

**Table 1.** Values showing the multiplications are performed with full precision

| a               | 1.2587890625 · 2<sup>-15</sup>       |
| --------------- | ------------------------------------ |
| b               | 1.3681640625 · 2<sup>-1</sup>        |
| Exact Result    | 1.4162635803222656 · 2<sup>-17</sup> |
| Result (half)   | 1.1767578125 · 2<sup>-15</sup>       |
| Hardware Result | 1.4162635803222656 · 2<sup>-17</sup> |

Fasi et al. [15] presumably used manual analysis in order to identify inputs that could be used to test the numerical behavior of the tensor cores such as its rounding mode and support for subnormals. Here, we show that an automated theorem prover can be used to avoid this manual effort. In addition, our method found two discrepancies in the work by Fasi et al., which we elaborate on in detail in the following sections.

**Table 2.** A description of the notation and terms used in the properties

| Symbol        | Meaning                                                                                                                      |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| a · b         | Denotes multiplication of a and b in single-precision.                                                                       |
| a ⊕rm b       | Denotes addition of a and b in single-precision. rm, when specified, denotes the rounding mode, defaulting to round-to-zero. |
| ToFP32(a)     | Converts the half-precision input argument to its single-precision representation                                            |
| ToFP16(rm, a) | Converts the single-precision input argument to half-precision, rounded with rm                                              |

Precision of Accumulation Tensor cores allow for the source and destination to hold values in either half precision or single precision. The whitepaper states that the accumulation is performed in single-precision. The PTX documentation states that for half precision inputs and outputs, the accumulation is performed with “at least half precision” [37, §9.7.13.4.14]. Here, we determine the actual precision used during accumulation for half-precision inputs and outputs by finding input values that satisfy the following:

**Property 1** a · b ⊕ c · d̸ = ToFP32(a) · ToFP32(b) ⊕ ToFP32(c) · ToFP32(d) Where a, b, c, d, a · b ⊕ c · d ∈ FP16, a · b, c · d̸ ∈ FP16

This states that certain FP16 inputs can yield products that cannot be represented in FP16, but whose sum can be. Our tests using inputs generated from the SMT solver confirm that the hardware performs accumulation in single-precision for half-precision inputs and outputs.

### 4.2 Rounding

Previously, Fasi et al. [15] determined that the intermediate results of the accumulation were rounded using round-to-zero, while Hickmann and Bradford [22] suggested that the results are truncated. Fasi et al. also determined that no additional bits were used for rounding. However, properly rounding RTZ requires additional guard bits. In a standard floating point addition algorithm, the terms are aligned so that they have the same exponent. This requires shifting the mantissa of the term with the smaller magnitude to the right in what is called the significand alignment step. IEEE-754 [24] round-to-zero requires that the result be equal to the largest magnitude no larger than the exact result.

**Table 3.** Round-to-zero demonstration

| Input a       | Input c          | Properly-rounded RTZ result | Tensor Core Result |
| ------------- | ---------------- | --------------------------- | ------------------ |
| 2<sup>1</sup> | -2<sup>-40</sup> | 2 − 2<sup>-23</sup>         | 2<sup>1</sup> ✗    |

Consider the example in table 3. If a and c are 2<sup>1</sup> and -2<sup>-40</sup> (and b is one), then the result in round-to-zero mode should return the value 2 − 2<sup>-23</sup>. However, because the significance alignment step requires shifting the 2<sup>-40</sup> term 41 bits to the right, all of its bits would be lost and the result would be 2<sup>1</sup>.

To properly handle this, floating point adders often make use of a “sticky bit” that tracks whether any bits were lost during alignment. However, a sticky bit does not work when aligning more than 2 terms, as the lost bits might have had different magnitudes across terms. Instead, accurate RTZ rounding requires preserving the bits that would be lost during the alignment, which Fasi et al. concluded were not present in Volta.

Our tests for the rounding mode on hardware generate inputs that discriminate between each pair of rounding modes.<sup>4</sup> Evaluating the resulting inputs, we find that tensor cores do not adhere to any of the IEEE-754 rounding modes, including RTZ rounding, contrary to the findings in Fasi et al. [15]. Instead, they truncate. On the Volta and Turing tensor cores, adding the aforementioned example, 2<sup>1</sup> and -2<sup>-40</sup>, results in 2<sup>1</sup>, which would be the result in round-to-nearest. While one may conclude that the rounding mode depends on the inputs, there is in fact a simpler explanation: during the significand alignment step, mantissa bits that were discarded during the shift are lost. This means that performing an effective subtraction with numbers having an exponent difference greater than the number of bits in the mantissa (23 in this case) is the same as adding zero. As mentioned before, this behavior violates the guarantees of round-to-zero which mandates the rounded result cannot be greater than the true result. This difference only manifests in effective subtraction, a subtlety that explains the mischaracterization while exposing the fragility of informal tests.

Tensor cores support outputting a FP16 result, requiring the FP32 accumulation to be rounded. We encode property 2 and generate tests that identify the rounding mode used in this case.

**Property 2** ToFP16

$$\text{ToFP16}\left(rm_1, \text{ToFP32}(a) \cdot \text{ToFP32}(b)\right) \neq \text{ToFP16}\left(rm_2, \text{ToFP32}(a) \cdot \text{ToFP32}(b)\right)$$

Where $a, b \in \text{FP16}$, $rm_1 \neq rm_2$

> 4 Available online at https://pyxis-roc.github.io/tensor_core_semantics/

HMMA .884.F16.F16.STEP0 R12 , R32.ROW , R2.COL , R12 ; HMMA .884.F16.F16.STEP1 R14 , R32.ROW , R2.COL , R14 ; ST.E.SYS [R4], R12 ; /* ... */

**Listing 1.2.** The SASS disassembly (Volta) for half-precision mma. Only the first store is shown.

In this experiment, we find a pair of values in FP16 whose product, when rounded to FP16, differs for different rounding modes. We limit ourselves to a single term, setting the rest of the values to 0 so as to avoid behavior that may be attributed to the rounding mode that is used for computing the partial sums. From the experiments, we conclude that the final rounding is performed in round-to-nearest. While the behavior is consistent with the findings in Fasi et al., there it was concluded that this rounding was done in software. Our experiments reveal that this is not the case. This is further evidenced upon examining the disassembly (listing 1.2) which shows no intervening instructions before the result is stored to memory.<sup>5</sup> This indicates that the rounding to fp16 is in fact handled by the tensor cores.

### 4.3 Accumulation Order & Normalization

IEEE-754 addition is not associative due to the rounding and normalization that occurs after each operation. Fasi et al. [15] determined that the accumulation for Volta is performed into the element with the largest magnitude, and that there is no normalization of intermediate sums. We evaluate property 3 and determine that the result does not depend on the order of the terms.

**Property 3** (a1b1 ⊕rtz a2b2) ⊕rtz a3 · b3̸ = a1 · b1 ⊕rtz (a2 · b2 ⊕rtz a3 · b3)

Testing for normalization requires an implementation of a multi-term floating-point accumulator that could accumulate without normalizing intermediate sums. However, the floating-point operations provided by SMTLIB are IEEE-754 compliant, which means that the intermediate sums will always be normalized. To overcome this, we developed our own floating-point accumulator using bitvector operations. Our implementation takes into account each of the previous discoveries regarding tensor cores.

**Property 4** (a1 · b1 ⊕ a2 · b2) ⊕ c̸ = no-normalize-sum(a1 · b1, a2 · b2, c). Where a1, a2, b1, b2, c > 0 and no-normalize-sum(x, y, z) sums x, y, and z without normalizing the intermediate results.

To accumulate without normalization, the terms are first aligned to the maximal exponent before being accumulated. Terms are aligned by right shifting their mantissas according to the difference between their exponent and the maximal exponent. An implementation may choose whether or not to track some or all of the bits that were shifted out. We find that all shifted bits are discarded on Volta and Turing, while one is preserved on Ampere. Evaluating the inputs provided by the theorem prover for property 4 confirms that the tensor cores do not normalize intermediate sums.

Number of Carry-Out Bits Required Due to Lack of Normalization As Fasi et al. [15] noted, for accumulation of N-terms, ⌈log2(N )⌉ extra carry-out bits are needed, meaning 5-terms require 3 bits of carry out. However, they were only able to find examples that required 2 carry-out bits. Finding inputs that show that 3 extra carry-out bits are needed (and are used by the actual tensor cores) in order to perform 5-term accumulation is a perfect task for SMT solvers. As our implementation is fully parametric, we can easily model the use of differing numbers of carry bits and then use SMT to find values where they differ. It takes cvc5 just over a minute to find inputs proving that Volta and Turing require 3 bits for carry-out, which we confirm by finding the hardware computes the correct result.

When we evaluate the values produced by the automated theorem prover, we find that the hardware reports the value that would be the result if 3 bits were indeed used. Additionally, we also use SMT to prove that no more than 3 bits are needed by proving that accumulation with 4 extra bits is equivalent to accumulation with 3 extra bits. We thus improve upon the findings of Fasi et al. [15] and find that the 5-term accumulator uses 3 extra bits for carry out. Ampere’s 9-term accumulator should likewise require 4 extra bits. However, attempts with both cvc5 and Z3 to find inputs to confirm this timed out after 6 hours.

> 5 This disassembly is consistent across multiple different compiler versions — we tested nvcc versions 11.3 through 12.4

## 5 Model and Results

**Table 4.** Timings for the queries sent to the solvers. In the last row, - means that the solvers were unable to find a result given a 6 hour timeout

| **Query**                | **Z3**  | **cvc5** |
| ------------------------ | ------- | -------- |
| Exact Multiplication     | 0.55s   | 0.027s   |
| Exact Addition in FP16   | 27.59s  | 0.12s    |
| Rounding of Final Result | 0.52s   | 0.008s   |
| Rounding of Accumulator  | 0.34s   | 0.017s   |
| Accumulation Order       | 9.87s   | 0.25s    |
| Normalization            | 9.63s   | 0.25s    |
| 3 Carry Bits             | 410.25s | 72.793s  |
| 4 Carry Bits (Ampere)    | -       | -        |

**Algorithm 1** Dot-Product on Volta, Turing, and Ampere. (Parts in parenthesis correspond to Ampere)

**Inputs:** Two four(eight)-term fp16 vectors a and b and one fp16/fp32 scalar c **Output:** One fp16/fp32 scalar

**1** : Pairwise-multiply a and b, computing their exact results in fp32, to get ab

**2** : Collect ab together with the fp32 representation of c and find the largest exponent **2b** : If any number is NaN, or there are infinities of different signs, then return NaN **2c** : (Add one bit of padding to the least significant bit of each term’s mantissa) **3** : Right shift each term’s 24(25)-bit mantissa, discarding all excess bits

**4** : Add three(four) bits of padding to the most significant bit of each term’s mantissa **5** : Take the now 27(29)-bit mantissas and accumulate them in any order

**6** : Normalize the result to fp32, shifting the mantissa and adjusting the exponent

**7** : Discard the upper 3(4) bits (and the lowest one bit)

**8** : Return the result in the requested precision, using round-to-nearest for fp16

**Fig. 1.** Behavior of Tensor Cores

Figure 1 outlines the behavior of the tensor cores’ dot product step from equation 1, which is described in more detail in algorithm 1.<sup>6</sup> The inputs, (shown in green in the figure) are two fp16 vectors containing four (eight on Ampere) scalars, and an fp16 or fp32 scalar. Note that for the fp16 a and b values, the multiplication of their 11-bit mantissas can always be represented in fp32’s 24 bit mantissa, meaning that no rounding is required and the results are always exact. Our findings show that the Volta and Turing tensor cores possess identical numerical behavior. Ampere tensor cores differ in that the multiplication is now performed for 8 × 8 matrices. Additionally, while Volta and Turing discard all shifted bits during significand alignment, on Ampere, one shifted bit is preserved.

Table 4 demonstrates how the recent advancements in SMT’s floating point capabilities have dramatically improved SMT’s floating-point capabilities, resulting in impressive query times that in many cases respond in sub-second time. As expected, the more inputs that are required to prove the property, the longer it takes for the query. Queries for exact multiplication, addition and rounding each require just two inputs<sup>7</sup> , normalization and accumulation order require 3, and 3 carry bits requires 9 inputs. Proving Ampere’s 9-term accumulator requires 4 carry bits requires finding 17 total inputs, a task which the current solvers were ultimately unable to finish. Each of the queries are tested on a machine running an AMD EPYC 7502P 32-core processor with 256GB RAM at 1.5GHz and given a 6 hour timeout. For hardware tests, we used a Titan V GPU for Volta, an RTX 2080Ti for Turing, and an RTX A6000 for Ampere. Kernels were compiled with CUDA version 11.8. The timing results in Table 4 show the query time, in seconds, using Z3 version 4.8.9 [13] and cvc5 version 1.0.2 [3].

> 6 The full implementation is available online at https://github.com/pyxis-roc/tensor_core_semantics

> 7 or four if querying for fp16 values. When possible, we asked the solver to first find fp32 values that demonstrated the property, and then asked for fp16 values whose product results in that value

## 6 Ootomo and Yokota Case Study

While tensor cores provide high-performance, their FP16 inputs mean they have low precision. Ingenious methods have therefore been developed to take advantage of tensor cores’ performance without sacrificing precision. One such method was proposed by Markidis et al. [34], which introduced a residual matrix to record the loss of mantissa (the difference between FP32 and FP16 inputs) which can then be used to recover precision. A similar technique was used by Fasi et al. [16] (which we abbreviate to O-Y). For a matrix product A · B, the residual matrices RA and RB are calculated as the difference between the single-precision and half-precision representations of A and B as RA = Af32 − Af16 and RB = Bf32 − Bf16 respectively. The final recovered result is calculated using

$$A_{f32} \cdot B_{f32} = R_A R_B + A_{f16} R_B + R_A B_{f16} + A_{f16} B_{f16}$$

To further reduce the error, Ootomo and Yokota [41] (which we abbreviate to O-Y) improved Markidis et al. method by incorporating rounding to nearest in the accumulator by performing accumulation outside of the tensor core unit. Additionally, they implemented scaling when computing the residual matrix. The updated procedure is as follows:

$$R_A = (A_{f32} - A_{f16}) \cdot 2^{11}$$

$$R_B = (B_{f32} - B_{f16}) \cdot 2^{11}$$

$$A_{f32} B_{f32} = \frac{R_A R_B}{2^{22}} + \frac{A_{f16} R_B + R_A B_{f16}}{2^{11}} + A_{f16} B_{f16}$$

$$D = RN(A_{f32} B_{f32} + C)$$

where 2<sup>11</sup> is the scaling factor and RN denotes rounding to nearest.

The O-Y method is meant to improve the error correction of Markidis et al.’s at the cost of extra computation. Using our models from Section 4, we implement both error correction methods described by the paper in SMT. We then attempt to prove that the absolute accuracy for one of the final elements of the matrix, when using [41] method, can never be worse than [34]. To do this, we ask an SMT solver to prove the following formula:

**Property 5** ∃ inputs s.t. |Markidis(inputs)−actual(inputs)| < |Ootomo(inputs)− actual(inputs)|

Where Markidis and Ootomo correspond to the result of one element in the final matrix computed using equation (6) and equation (24) from Ootomo and Yokota [41], respectively; actual corresponds to the result obtained by performing the dot product in double precision. We also restrict the exponent ranges for the inputs to 2<sup>-15</sup> and 2<sup>14</sup> as was done for O-Y’s Type 1 experiments.

Table 5 shows the values for which O-Y’s method has a higher error than Markidis et al.’s. For this single query, it takes cvc5 less than 5 minutes to find values for which the error using O-Y’s method can be worse. This is not to say that O-Y’s method is worse overall, but rather proves that it is not more accurate for every input. Nor does this contradict their empirical results showing that their method was more accurate in general. In Ootomo and Yokota [41], it was noted that one of the main contributors to the error was due to the round-to-zero mode of tensor cores. This means that for many cases, performing the accumulation outside of tensor cores can improve the accuracy of the final result. However, as we showed in section 4, tensor cores do not normalize the intermediate sums. This lack of normalization between each addition can improve the final accuracy by keeping parts of the mantissa that would have been lost during the normalization step thus making O-Y’s method worse on some inputs.

**Table 5.** Inputs which show the the error of Ootomo and Yokota [41] **(O-Y)** can be greater than Markidis et al. [34] ( **M)**

|          |                             |                             |                     |                 |
| -------- | --------------------------- | --------------------------- | ------------------- | --------------- |
| **a**    | 1.0009765625·2<sup>-8</sup> | 1.326171875·2<sup>-14</sup> | 2<sup>-12</sup>     | 2<sup>-12</sup> |
| **b**    | 1.998046875·2<sup>-7</sup>  | 1.4443359375·2<sup>-7</sup> | 2<sup>-12</sup>     | 2<sup>-12</sup> |
| **c**    |                             |                             | 2<sup>-24</sup>     |                 |
| **True** |                             |                             | 1 + 2<sup>-23</sup> |                 |
| **M**    |                             |                             | 1 + 2<sup>-23</sup> |                 |
| **O-Y**  |                             |                             | 1.0                 |                 |

The values produced by our experiment in Table 5 follows the same pattern. To illustrate precisely why the error occurs, we walk through the example below.

1. a and b are multiplied; largest exponent of all terms is -1.

2. Each term is shifted to align their exponent to -1

3. a1b1 and a2b2 are accumulated, resulting in exactly 1 − 2<sup>-24</sup> . This term is not normalized.

4. 2<sup>-24</sup> (a3b3) is added to the previous term, resulting in exactly 1.0, represented internally as 2<sup>-1</sup> · 2<sup>1</sup>

5. 2<sup>-24</sup> (a4b4) is added to the previous term resulting in 1.0 + 2<sup>-24</sup> , represented as 2<sup>-1</sup> · 2<sup>1</sup> + 2<sup>-23</sup>

6. At this point, O-Y’s method diverges from Markidis et al.

- (a) 0.0 is added to 1.0 + 2<sup>-24</sup>

- (b) 1.0 + 2<sup>-24</sup> is normalized, yielding 1.0, as the lowest bit is lost in the shift.

- (c) 1.0 is accumulated with 2<sup>-24</sup> outside tensor cores. The result is 1.0.

7. In Markidis et al., c is accumulated inside the tensor cores

- (a) 2<sup>-24</sup> (c) is added to 1.0+2<sup>-24</sup> , resulting in 1.0+2<sup>-23</sup> , represented internally as 2<sup>-1</sup> for the exponent with 2<sup>1</sup> + 2<sup>-22</sup> in the mantissa.

- (b) The term is normalized, yielding 1.0 + 2<sup>-23</sup>

This experiment demonstrates precisely how the lack of normalization inside tensor cores can lead to a result with less error. Fasi et al. [15, §D-2] also demonstrated how normalization contributes to error with an experiment in which the value 1 − 2<sup>-24</sup> is accumulated with four values, each 2<sup>-24</sup> . When partial sums are normalized, the accumulation between 1 − 2<sup>-24</sup> and 2<sup>-24</sup> would result in the value of 1. After being normalized, the exponent difference between the accumulated term and the remaining terms would cause the remaining additions to have no effect in round-to-zero, as their sums would be shifted out. Instead, when the intermediate sum is not normalized, none of the bits from the 2<sup>-24</sup> terms are lost and the final error is only 2<sup>-24</sup> .

## 7 Conclusions and Future Work

Using SMT, we formalized the properties of tensor cores and modeled their behavior across three generations. We showed how the in-progress specification and an automated theorem prover could be used together to resolve contradictory observations obtained using solely test-based methods. While most of our findings align with those of Fasi et al. [15], our model provided evidence that the rounding mode used for accumulation was simply truncation and that there 3 extra bits used for carry out for Volta and Turing’s 5-term accumulator. Once the model was built, we were able to use it and an automated theorem prover to investigate two algorithms that utilize tensor cores and examine claims about their relative accuracies, thus demonstrating the usefulness of our model to algorithm designers.

The framework we established is fully parametric and future work can reuse it to study the properties of tensor cores as they evolve with new generations. Preliminary experiments on Hopper GPUs (for which we lacked sufficient access to thoroughly study), for instance, indicate that even more bits may be preserved during significand alignment. Our model can also be adjusted to study different floating-point formats such as NVIDIA’s 8-bit exponent, 10-bit mantissa TF32 format, or the two FP8 formats supported on Hopper.

Given that future HPC hardware will likely be supported by non-standard hardware developed primarily for AI (including especially Tensor Cores) [43], formalizations such as ours can play a central role in supporting reliable scientific computing in the future. We plan to develop formal support to analyze such algorithms using techniques presented in this paper.

## Acknowledgments

This work is supported in part by NSF Awards 2403379, 2346394, 2217154, and 2124100.

# Bibliography

- [1] Andrew Appel and Ariel Kellison. VCFloat2: Floating-Point Error Analysis in Coq. In Proceedings of the 13th ACM SIGPLAN International Conference on Certified Programs and Proofs, pages 14–29, 2024.

- [2] Alasdair Armstrong, Thomas Bauereiss, Brian Campbell, Alastair Reid, Kathryn E. Gray, Robert M. Norton, Prashanth Mundkur, Mark Wassell, Jon French, Christopher Pulte, Shaked Flur, Ian Stark, Neel Krishnaswami, and Peter Sewell. ISA semantics for ARMv8-a, RISCv, and CHERI-MIPS. Proceedings of the ACM on Programming Languages, 3(POPL):1–31, January 2019. ISSN 2475-1421, 2475-1421. https://doi.org/10.1145/3290384. URL https://dl.acm.org/doi/10.1145/3290384.

- [3] Haniel Barbosa, Clark W. Barrett, Martin Brain, Gereon Kremer, Hanna Lachnitt, Makai Mann, Abdalrhman Mohamed, Mudathir Mohamed, Aina Niemetz, Andres Nötzli, Alex Ozdemir, Mathias Preiner, Andrew Reynolds, Ying Sheng, Cesare Tinelli, and Yoni Zohar. cvc5: A Versatile and Industrial-Strength SMT Solver. In Dana Fisman and Grigore Rosu, editors, Tools and Algorithms for the Construction and Analysis of Systems - 28th International Conference, TACAS 2022, Held as Part of the European Joint Conferences on Theory and Practice of Software, ETAPS 2022, Munich, Germany, April 2-7, 2022, Proceedings, Part I, volume 13243 of Lecture Notes in Computer Science, pages 415–442. Springer, 2022. https://doi.org/10.1007/978-3-030-99524-9_24. URL https://doi.org/10.1007/978-3-030-99524-9_24.

- [4] Pierre Blanchard, Nicholas J. Higham, Florent Lopez, Theo Mary, and Srikara Pranesh. Mixed Precision Block Fused Multiply-Add: Error Analysis and Application to GPU Tensor Cores. SIAM Journal on Scientific Computing, 42(3):C124–C141, 2020. https://doi.org/10.1137/19M1289546. URL https://doi.org/10.1137/19M1289546.

- [5] Gerd Bohlender and Ulrich Kulisch. Comments on Fast and Exact Accumulation of Products. In Kristján Jónasson, editor, Applied Parallel and Scientific Computing, pages 148–156, Berlin, Heidelberg, 2012. Springer Berlin Heidelberg. ISBN 978-3-642-28145-7.

- [6] Sylvie Boldo and Guillaume Melquiond. Flocq: A Unified Library for Proving Floating-Point Algorithms in Coq. In 2011 IEEE 20th Symposium on Computer Arithmetic, pages 243–252, 2011. https://doi.org/10.1109/ARITH.2011.40.

- [7] Sylvie Boldo, Diane Gallois-Wong, and Thibault Hilaire. A Correctly-Rounded Fixed-Point-Arithmetic Dot-Product Algorithm. In ARITH 2020 - IEEE 27th Symposium on Computer Arithmetic, pages 9–16, Portland, United States, June 2020. IEEE. https://doi.org/10.1109/ARITH48897.2020.00011. URL https://inria.hal.science/hal-02982017.

- [8] Martin Brain, Cesare Tinelli, Philipp Ruemmer, and Thomas Wahl. An Automatable Formal Semantics for IEEE-754 Floating-Point Arithmetic. In 2015 IEEE 22nd Symposium on Computer Arithmetic, pages 160–167, 2015. https://doi.org/10.1109/ARITH.2015.26.

- [9] Martin Brain, Florian Schanda, and Youcheng Sun. Building Better Bit-Blasting for Floating-Point Problems. In Tomáš Vojnar and Lijun Zhang, editors, Tools and Algorithms for the Construction and Analysis of Systems, Lecture Notes in Computer Science, pages 79–98, Cham, 2019. Springer International Publishing. ISBN 978-3-030-17462-0. https://doi.org/10.1007/978-3-030-17462-0_5. URL https://doi.org/10.1007/978-3-030-17462-0_5.

- [10] Eva Darulova and Viktor Kuncak. Sound Compilation of Reals. In Proceedings of the 41st ACM SIGPLAN-SIGACT Symposium on Principles of Programming Languages, pages 235–248, 2014.

- [11] Eva Darulova, Anastasiia Izycheva, Fariha Nasir, Fabian Ritter, Heiko Becker, and Robert Bastian. Daisy-Framework for Analysis and Optimization of Numerical Programs (Tool Paper). In Tools and Algorithms for the Construction and Analysis of Systems: 24th International Conference, TACAS 2018, Held as Part of the European Joint Conferences on Theory and Practice of Software, ETAPS 2018, Thessaloniki, Greece, April 14-20, 2018, Proceedings, Part I 24, pages 270–287. Springer, 2018.

- [12] Sandeep Dasgupta, Daejun Park, Theodoros Kasampalis, Vikram S. Adve, and Grigore Roşu. A Complete Formal Semantics of x86-64 User-level Instruction Set Architecture. In Proceedings of the 40th ACM SIGPLAN Conference on Programming Language Design and Implementation, PLDI 2019, pages 1133–1148, New York, NY, USA, 2019. ACM. ISBN 978-1-45036712-7. https://doi.org/10.1145/3314221.3314601. URL http://doi.acm.org/10.1145/3314221.3314601. event-place: Phoenix, AZ, USA.

- [13] Leonardo De Moura and Nikolaj Bjørner. Z3: An Efficient SMT Solver. In Proceedings of the Theory and practice of software, 14th international conference on Tools and algorithms for the construction and analysis of systems, TACAS’08/ETAPS’08, pages 337–340, Berlin, Heidelberg, March 2008. Springer-Verlag. ISBN 978-3-540-78799-0. URL https://dl.acm.org/doi/10.5555/1792734.1792766.

- [14] Bo Fang, Siva Kumar Sastry Hari, Timothy Tsai, Xinyi Li, Ganesh Gopalakrishnan, Ignacio Laguna, Kevin Barker, and Ang Li. Towards Precision-Aware Fault Tolerance Approaches for Mixed-Precision Applications. In 2022 IEEE/ACM 12th Workshop on Fault Tolerance for HPC at eXtreme Scale (FTXS), pages 47–52. IEEE, 2022. https://doi.org/10.1109/FTXS56515.2022.00010. URL https://doi.org/10.1109/FTXS56515.2022.00010.

- [15] Massimiliano Fasi, Nicholas J Higham, Mantas Mikaitis, and Srikara Pranesh. Numerical Behavior of NVIDIA Tensor Cores. PeerJ Computer Science, 7:e330, 2021. https://doi.org/10.7717/peerj-cs.330. URL https://doi.org/10.7717/peerj-cs.330.

- [16] Massimiliano Fasi, Nicholas J. Higham, Florent Lopez, Theo Mary, and Mantas Mikaitis. Matrix Multiplication in Multiword Arithmetic: Error Analysis and Application to GPU Tensor Cores. SIAM Journal on Scientific Computing, 45(1):C1–C19, 2023. https://doi.org/10.1137/21M1465032. URL https://doi.org/10.1137/21M1465032.

- [17] Patrice Godefroid and Ankur Taly. Automated Synthesis of Symbolic Instruction Encodings from I/O Samples. SIGPLAN Not., 47(6):441–452, jun 2012. ISSN 0362-1340. https://doi.org/10.1145/2345156.2254116. URL https://doi.org/10.1145/2345156.2254116.

- [18] Alwyn E. Goodloe, César Muñoz, Florent Kirchner, and Loïc Correnson. Verification of numerical programs: From real numbers to floating point numbers. In Guillaume Brat, Neha Rungta, and Arnaud Venet, editors, NASA Formal Methods, page 441–446, Berlin, Heidelberg, 2013. Springer Berlin Heidelberg. ISBN 978-3-642-38088-4.

- [19] Azzam Haidar, Harun Bayraktar, Stanimire Tomov, Jack Dongarra, and Nicholas J Higham. Mixed-Precision Iterative Refinement using Tensor Cores on GPUs to Accelerate Solution of Linear Systems. Proceedings of the Royal Society A, 476(2243):20200110, 2020.

- [20] Ari B. Hayes, Fei Hua, Jin Huang, Yanhao Chen, and Eddy Z. Zhang. Decoding CUDA Binary. In Proceedings of the 2019 IEEE/ACM International Symposium on Code Generation and Optimization, CGO 2019, page 229–241. IEEE Press, 2019. ISBN 9781728114361. URL https://dl.acm.org/doi/10.5555/3314872.3314900.

- [21] Stefan Heule, Eric Schkufza, Rahul Sharma, and Alex Aiken. Stratified Synthesis: Automatically Learning the x86-64 Instruction Set. In Proceedings of the 37th ACM SIGPLAN Conference on Programming Language Design and Implementation, PLDI ’16, pages 237–250, New York, NY, USA, 2016. ACM. ISBN 978-1-4503-4261-2. https://doi.org/10.1145/2908080.2908121. URL http://doi.acm.org/10.1145/2908080.2908121. event-place: Santa Barbara, CA, USA.

- [22] Brian J. Hickmann and Dennis Bradford. Experimental Analysis of Matrix Multiplication Functional Units. 2019 IEEE 26th Symposium on Computer Arithmetic (ARITH), pages 116–119, 2019. https://doi.org/10.1109/ARITH.2019.00031. URL https://api.semanticscholar.org/CorpusID:204821986.

- [23] Yao Hsiao, Dominic P. Mulligan, Nikos Nikoleris, Gustavo Petri, and Caroline Trippel. Synthesizing Formal Models of Hardware from RTL for Efficient Verification of Memory Model Implementations. In MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture, MICRO ’21, page 679–694, New York, NY, USA, 2021. Association for Computing Machinery. ISBN 9781450385572. https://doi.org/10.1145/3466752.3480087. URL https://doi.org/10.1145/3466752.3480087.

- [24] IEEE. IEEE Standard for Floating-Point Arithmetic. IEEE Std 754-2008, pages 1–70, 2008. https://doi.org/10.1109/IEEESTD.2008.4610935. URL https://doi.org/10.1109/IEEESTD.2008.4610935.

- [25] Zhe Jia, Marco Maggioni, Benjamin Staiger, and Daniele P. Scarpazza. Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking, 2018. URL https://doi.org/10.48550/arXiv.1804.06826.

- [26] Norm Jouppi. Google Supercharges Machine Learning Tasks with TPU Custom Chip, may 2016. URL https://cloud.google.com/blog/products/ai-machine-learning/google-supercharges-machine-learning-tasks-with-custom-chip.

- [27] Richard Karpinski. Paranoia: A Floating-Point Benchmark. Byte Magazine, 10(2):223–235, Feb 1985. URL https://www.netlib.org/paranoia/.

- [28] Baekgyu Kim, Takato Masuda, and Shinichi Shiraishi. Test Specification and Generation for Connected and Autonomous Vehicle in Virtual Environments. ACM Transactions on Cyber-Physical Systems, 4(1):1–26, 2019.

- [29] Miriam Leeser, Saoni Mukherjee, Jaideep Ramachandran, and Thomas Wahl. Make it Real: Effective Floating-Point Reasoning via Exact Arithmetic. In 2014 Design, Automation & Test in Europe Conference & Exhibition (DATE), pages 1–4. IEEE, 2014.

- [30] Xinyi Li, Ang Li, Bo Fang, Katarzyna Swirydowicz, Ignacio Laguna, and Ganesh Gopalakrishnan. FTTN: Feature-Targeted Testing for Numerical Properties of nvidia & AMD Matrix Accelerators. In 2024 IEEE/ACM 24th International Symposium on Cluster, Cloud and Internet Computing (CCGrid). IEEE, 2024.

- [31] Daniel Lustig, Michael Pellauer, and Margaret Martonosi. PipeCheck: Specifying and Verifying Microarchitectural Enforcement of Memory Consistency Models. In 2014 47th Annual IEEE/ACM International Symposium on Microarchitecture, pages 635–646, Cambridge, December 2014. IEEE. ISBN 978-1-4799-6998-2. https://doi.org/10.1109/MICRO.2014.38. URL https://doi.org/10.1109/MICRO.2014.38.

- [32] Daniel Lustig, Geet Sethi, Margaret Martonosi, and Abhishek Bhattacharjee. COATCheck: Verifying Memory Ordering at the Hardware-OS Interface. In Proceedings of the Twenty-First International Conference on Architectural Support for Programming Languages and Operating Systems, pages 233–247, Atlanta Georgia USA, March 2016. ACM. ISBN 978-1-4503-4091-5. https://doi.org/10.1145/2872362.2872399. URL https://dl.acm.org/doi/10.1145/2872362.2872399.

- [33] Yatin A. Manerkar, Daniel Lustig, Michael Pellauer, and Margaret Martonosi. CCICheck: using µhb graphs to verify the coherence-consistency interface. In Proceedings of the 48th International Symposium on Microarchitecture, pages 26–37, Waikiki Hawaii, December 2015. ACM. ISBN 978-1-4503-4034-2. https://doi.org/10.1145/2830772.2830782. URL https://dl.acm.org/doi/10.1145/2830772.2830782.

- [34] Stefano Markidis, Steven Wei Der Chien, Erwin Laure, Ivy Bo Peng, and Jeffrey S Vetter. Nvidia Tensor Core Programmability, Performance & Precision. In 2018 IEEE International Parallel and Distributed Processing Symposium Workshops (IPDPSW), pages 522–531. IEEE, 2018. https://doi.org/10.1109/ipdpsw.2018.00091. URL https://doi.org/10.1109/ipdpsw.2018.00091.

- [35] Chase Norman, Adwait Godbole, and Yatin A. Manerkar. PipeSynth: Automated Synthesis of Microarchitectural Axioms for Memory Consistency. In Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3, ASPLOS 2023, page 513–527, New York, NY, USA, 2023. Association for Computing Machinery. ISBN 9781450399180. https://doi.org/10.1145/3582016.3582056. URL https://doi.org/10.1145/3582016.3582056.

- [36] NVIDIA. NVIDIA Tesla V100 GPU Architecture. whitepaper WP-08608-001_v1.1, NVIDIA Corporation, Aug 2017. URL https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf.

- [37] NVIDIA Corporation. Parallel Thread Execution ISA Version 6.5, Apr 2019. URL https://docs.nvidia.com/cuda/archive/10.2/pdf/ptx_isa_6.5.pdf.

- [38] NVIDIA Corporation. CUDA Binary Utilities, 2023. URL https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html.

- [39] NVIDIA Corporation. Cuda C++ Programming Guide, 2023. URL https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html.

- [40] NVIDIA Corporation. PTX ISA, 2023. URL https://docs.nvidia.com/cuda/parallel-thread-execution/.

- [41] Hiroyuki Ootomo and Rio Yokota. Recovering Single Precision Accuracy from Tensor Cores While Surpassing the FP32 Theoretical Peak Performance. The International Journal of High Performance Computing Applications, 36(4):475–491, 2022. https://doi.org/10.1177/10943420221090256. URL https://doi.org/10.1177/10943420221090256.

- [42] Jan Peleska, Elena Vorobev, and Florian Lapschies. Automated Test Case Generation with SMT-solving and Abstract Interpretation. In NASA Formal Methods: Third International Symposium, NFM 2011, Pasadena, CA, USA, April 18-20, 2011. Proceedings 3, pages 298–312. Springer, 2011.

- [43] Daniel Reed, Dennis Gannon, and Jack Dongarra. HPC Forecast: Cloudy and Uncertain. Communications of the ACM, 66(2):82–90, 2023.

- [44] Rox906. tcfft. https://github.com/rox906/tcFFT, 2024. Accessed: 2024-12-17.

- [45] Philipp Rümmer and Thomas Wahl. An SMT-LIB Theory of Binary Floating-Point Arithmetic. In International Workshop on Satisfiability Modulo Theories (SMT), volume 151, 2010.

- [46] Eric Schkufza, Rahul Sharma, and Alex Aiken. Stochastic Optimization of Floating-Point Programs with Tunable Precision. ACM SIGPLAN Notices, 49(6):53–64, 2014.

- [47] Alexey Solovyev, Marek S Baranowski, Ian Briggs, Charles Jacobsen, Zvonimir Rakamarić, and Ganesh Gopalakrishnan. Rigorous Estimation of Floating-Point Round-off Errors with Symbolic Taylor Expansions. ACM Transactions on Programming Languages and Systems (TOPLAS), 41(1): 1–39, 2018.

- [48] Wei Sun, Ang Li, Tong Geng, Sander Stuijk, and Henk Corporaal. Dissecting Tensor Cores via Microbenchmarks: Latency, Throughput and Numeric Behaviors. IEEE Transactions on Parallel and Distributed Systems, 34 (1):246–261, 2022. https://doi.org/10.1109/TPDS.2022.3217824. URL https://doi.org/10.1109/TPDS.2022.3217824.

- [49] Laura Titolo, Marco A. Feliú, Mariano Moscato, and César A. Muñoz. An abstract interpretation framework for the round-off error analysis of floating-point programs. In Isil Dillig and Jens Palsberg, editors, Verification, Model Checking, and Abstract Interpretation, pages 516–537, Cham, 2018. Springer International Publishing. ISBN 978-3-319-73721-8.

- [50] Caroline Trippel, Yatin A. Manerkar, Daniel Lustig, Michael Pellauer, and Margaret Martonosi. TriCheck: Memory Model Verification at the Trisection of Software, Hardware, and ISA. SIGARCH Comput. Archit. News, 45(1):119–133, apr 2017. ISSN 0163-5964. https://doi.org/10.1145/3093337.3037719. URL https://doi.org/10.1145/3093337.3037719.

- [51] Caroline Trippel, Daniel Lustig, and Margaret Martonosi. CheckMate: Automated Synthesis of Hardware Exploits and Security Litmus Tests. In 2018 51st Annual IEEE/ACM International Symposium on Microarchitecture (MICRO), pages 947–960, Fukuoka, October 2018. IEEE. ISBN 978-1-5386-6240-3. https://doi.org/10.1109/MICRO.2018.00081. URL https://ieeexplore.ieee.org/document/8574598/.

- [52] Da Yan, Wei Wang, and Xiaowen Chu. Demystifying Tensor Cores to Optimize Half-Precision Matrix Multiply. In 2020 IEEE International Parallel and Distributed Processing Symposium (IPDPS), pages 634–643, 2020. https://doi.org/10.1109/IPDPS47924.2020.00071. URL https://doi.org/10.1109/IPDPS47924.2020.00071.
