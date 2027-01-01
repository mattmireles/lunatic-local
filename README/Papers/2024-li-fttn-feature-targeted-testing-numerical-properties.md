# FTTN: Feature-Targeted Testing for Numerical Properties of NVIDIA & AMD Matrix Accelerators

> **Paper metadata**
>
> - **Authors:** Xinyi Li, Ang Li, Bo Fang, Katarzyna Swirydowicz, Ignacio Laguna, Ganesh Gopalakrishnan
> - **Published:** 2024-05-06; first posted to arXiv 2024-03-01
> - **Venue:** 2024 IEEE 24th International Symposium on Cluster, Cloud and Internet Computing (CCGrid)
> - **Identifier:** `DOI 10.1109/ccgrid59990.2024.00014; arXiv:2403.00232v1`
> - **Source URL:** https://doi.org/10.1109/ccgrid59990.2024.00014
> - **Edition:** doi:10.1109/ccgrid59990.2024.00014+arxiv:2403.00232v1
> - **Ingest source:** `README/Papers/pdfs/2024-li-fttn-feature-targeted-testing-numerical-properties.pdf`
> - **PDF SHA-256:** `bcc23b21e1e0bff3ffec8f85ee5262e49ddc26737db19e188ae766c8f5ff48dc`
> - **Evidence Digest:** `76b20017eef53fe96faf41168c2b61ad3c38becf2404eca55576080b3c66d0ab`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [Testing GPU Numerics: Finding Numerical Differences Between NVIDIA and AMD GPUs](./2024-zahid-testing-gpu-numerics-finding-numerical-differences.md) — cites this paper (arXiv:2403.00232)
- **Papers:** [Bit-Level Characterization of Matrix Arithmetic in Google TPUs and AWS Trainium3](./2026-wang-bit-level-characterization-matrix-arithmetic-google.md) — cites this paper (arXiv:2403.00232)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# FTTN: Feature-Targeted Testing for Numerical Properties of NVIDIA & AMD Matrix Accelerators

Xinyi Li, Ang Li, Bo Fang, Katarzyna Swirydowicz, Ignacio Laguna, Ganesh Gopalakrishnan

Kahlert School of Computing, University of Utah, USA; Pacific Northwest National Laboratory, USA; Lawrence Livermore National Laboratory, USA

xin yi.li@utah.edu, ang.li@pnnl.gov, bo.fang@pnnl.gov, kasia.swirydowicz@pnnl.gov, ilaguna@llnl.gov, ganesh@cs.utah.edu

**_Abstract_ —NVIDIA Tensor Cores and AMD Matrix Cores (together called Matrix Accelerators) are of growing interest in high-performance computing and machine learning owing to their high performance at low power consumption. Unfortunately, very few facts are publicly documented about some of their attributes that can affect answers computed on identical code. Examples of such features are the number of extra precision bits, accumulation order of addition, and predictable subnormal number handling during computations. We demonstrate that the lack of information on how these features differ across two matrix accelerators can make it impossible to reliably port codes across GPUs containing these differing accelerators. In response to this challenge, this paper offers a collection of tests that are based on a precise understanding of the IEEE floating-point standard as well as previously discovered formal results about the impact of floating-point features on numerical behavior. By running these tests on a large number of widely used and recent GPUs, we show that our tests can unearth feature differences that affect computed results. We exhibit these differences across five floating-point formats, four standard rounding modes and additional four feature combinations including those relating to rounding and preservation of extra precision bits. This extensive testing demonstrates the versatility of our tests in picking up salient differences that can affect numerical behavior across this space. As further proof of the discriminative power of our approach, we design a simple matrix-multiplication test with the matrix entries designed with insights gathered from our feature-tests. We executed this very simple test on five platforms, producing different answers: V100, A100, and MI250X produced 0, MI100 produced 255.875, and Hopper H100 produced 191.875. There is no prior work that shows that a simple test like this can produce three different answers on five different platforms—raising concern that one carefully understand Matrix Accelerator features before porting code across them.**

**_Index Terms_ —NVIDIA GPU, Tensor Cores, AMD GPU, Matrix Units, floating-point arithmetic, high performance computing, machine learning, Correctness Portability**

## I. INTRODUCTION

We are in an era of rising computing hardware heterogeneity where many new CPU and GPU components are introduced in rapid succession [1], and are fueling performance advances in HPC and ML: from drug discovery to climate simulations and beyond. While no scientist aims to achieve higher performance at the expense of correctness, ensuring correctness has become a serious challenge given the sheer number of hardware units and the rapidity of their adoption. Specifically in the realm of GPU-based accelerators, programmers are interested in testing codes developed for NVIDIA GPUs on AMD GPUs that are becoming available: MI100 at first, MI250X now and soon MI300 that will be used in the upcoming El Capitan Exascale machine<sup>1</sup> , with earlier AMD models already in use in Oakridge OLCF Frontier<sup>2</sup> . Unfortunately, documentation about many aspects of these GPUs is found seriously lacking in terms of numerical aspects. Unanswered questions not only pertain to particular behaviors such as precision loss for a specific operator but also **important features** such as the rounding modes supported, fused-multiply-addition (FMA) details, the number of extra precision bits held inside, the granularity of their block fused-multiply-add, etc. The _presence or absence of_ these features significantly influences numerous high-stakes algorithms in fields like HPC and ML. At present, programmers resort to running many applications and monitoring the results; this process is not rigorous or scalable, and a new program might one day cause a serious result difference. It is highly desirable to have a set of straightforward tests that can quickly pick up salient feature differences between GPUs, but these do not exist. Our primary contribution in this paper is a rigorous methodology that has enabled us to create such discriminatory tests for NVIDIA and AMD GPUs, with the methodology generalizable and applicable to future GPUs.

### _a) Matrix Accelerators_

While the general lack of information that affects reliable code porting across GPUs is well-acknowledged, _matrix accelerators_ pose an even higher degree of difficulty because of their growing importance and even more dearth of information— **hence forming the central focus of this paper** . We use the term “Matrix Accelerator” as a generic term to refer to what NVIDIA calls “Tensor Cores [2]” and AMD calls “Matrix Cores [3].” Matrix Accelerators are indispensable for achieving today’s performance levels in ML. It is safe to say that language-level models (e.g. ChatGPT) will not have happened without Tensor Cores (ML training will take at least 10 times longer without the acceleration of Tensor Cores [4]). Naturally, matrix accelerators have caught the eye of HPC designers who see its 4 _×_ speedup with 80% less energy consumption [5] a real avenue toward much faster and energy-efficient codes as promoted in prominent articles [6]. The work in this paper _is designed to help programmers port code across matrix accelerators more reliably, based on the commonality of features that our tests help confirm._

Unfortunately, matrix accelerators are described in the literature mainly with respect to their usage and not numerical properties. With the growing number of these units in upcoming GPUs [7], this situation poses a serious impediment to those wanting to use them for HPC or port code across two different models. Additionally, designers have to keep in mind the variety of number formats supported by them, and variety of hardware features.

What makes this variety troubling is that many of these details (barring a few basic aspects of floating-point arithmetic supported) are not documented anywhere in a manner that is easily accessible to the general public. We show in this work that the undocumented feature differences can affect computational result portability in an extreme manner.

In today’s HPC software development approaches, not being able to use a new GPU or its matrix accelerator as soon as they become available is a serious handicap: one cannot plan code migration, evaluate previous applications on new machines, or provide timely feedback to vendors. Going “eyeball result agreements” on test codes (often today’s approach) runs the risk of the unexamined cases. The community urgently needs approaches that can reveal the differences in terms of critical numerical features that are bound to affect some (future) program, thus serving as early warning. Such an approach applicable to CPUs or GPUs in general, and matrix accelerators in particular is the key goal of this paper.

To provide some more evidence, recall that if one uses 32-bit floating-point format (FP32), one can expect a resultdifference in the 8th _decimal fraction_ position; this is because FP32’s round-to-nearest rounding can guarantee 7 (fractional) digits of accuracy. The corresponding number for the 16-bit format (FP16, used internally by matrix accelerators) is three fractional digits being guaranteed. However, if one ports an FP16 implementation of an HPC routine across platforms and obtains a difference in the _third_ decimal fraction position, then it is perhaps worth investigating what caused the error to exceed what precision arguments imply.

In fact, we could create a focused test that went much further! This test performed matrix multiplication based on our understanding of feature differences across matrix accelerators, obtaining the following answers: V100, A100, and MI250X produced 0; MI100 produced 255.875; and Hopper H100 produced 191.875. This error is clearly far more serious: not merely the fourth _fractional_ digit but the hundredth digit has been affected—an error that is _six orders of magnitude higher_ . Such results have never been demonstrated before, thus making the work in this paper—specifically our straightforward tests—important to put in the hands of today’s programmers (we will release all our tests upon acceptance).

> 1https://www.llnl.gov/article/49131/llnl-scientists-eagerly-anticipate-elcapitans-potential-impact

> 2https://www.olcf.ornl.gov/olcf-resources/compute-systems/frontier/

## b) Problem Addressed

The problem addressed is the design of a simple and practical approach to check whether critical feature differences lurk in execution units. The tests ought to be based on straightforward logic pertaining to basic floating-point facts, allowing them to be easily extended to newer model GPUs and Matrix Accelerators being developed by multiple companies (e.g., Google TPUs [7] models; such accelerators may be of interest to HPC designers for their power/performance advantages). Running larger test programs such as actual large-scale numerical solvers does not meet this need, as there is significant overhead associated with making programs run—especially on new hardware where libraries and compiler features might be missing.

Our feature-directed testing approach goes to a considerable distance in meeting these idealized goals. By showing the presence/absence of a feature, it helps answer how whole classes of programs can be affected, as will be shown (§V).

## A. Related Work and Improvements Over Them

Correctness of GPU numerical behavior is a vast topic; given space restrictions, we study only those that target matrix accelerators or contrast different GPUs. In [8], [9], the concept of _monotonicity_ (applicable to vector reductions) was studied using a testing-guided approach (the mention of monotonicity as a desired property appears even earlier [10]). Monotonicity is true with respect to two vectors A and B of equal length if the result of adding all elements of A must not exceeding that produced by all the elements of B _provided A_ is position-wise less than or equal to B (i.e., _A_[_i_] _≤ B_[_i_]). Monotonicity can be violated if (1) the reduction order is not externally controllable, and (2) there aren’t enough _extra precision bits_ (specifically, 3 bits) provided within the arithmetic unit [8]. In this sense, their work set the stage for focusing on feature differences; we advance this direction significantly in this paper.

The question of numerical portability between various GPUs including AMD GPUs has been studied in [11]. They target math function results produced by earlier generation GPUs and libraries, with no coverage of matrix accelerators. The paper [12] targets performance portability across NVIDIA and AMD MI-100 GPUs The paper [13] tests and reports the extent to which numercial errors exhibited by standard library math functions vary across platforms.

**Summary of Contributions:**

TABLE I: Floating-Point Format Comparison (TF32 is a proprietary format and can be implementation-dependent). The more the mantissa bits, the lesser the _ulp_ . Notice how BF16 sacrifices mantissae for higher dynamic range (larger exponent size)

| **Format** | **Sign Bit (S)** | **Exponent Bits (E)** | **Mantissa Bits (F)** | **Min. Exponent (**_emin_**)** | **Max. Exponent (**_emax_ **)** | _ulp_**, i.e.**<br>**ulp(1)** |
| ---------- | ---------------- | --------------------- | --------------------- | ------------------------------ | ------------------------------- | ----------------------------- |
| FP16       | 1                | 5                     | 10                    | -14                            | 15                              | 2<sup>_−_10</sup>             |
| FP32       | 1                | 8                     | 23                    | -126                           | 127                             | 2<sup>_−_23</sup>             |
| FP64       | 1                | 11                    | 52                    | -1022                          | 1023                            | 2<sup>_−_52</sup>             |
| BF16       | 1                | 8                     | 7                     | -63                            | 63                              | 2<sup>_−_7</sup>              |
| TF32       | 1                | 8                     | 10                    | -126                           | 127                             | 2<sup>_−_10</sup>             |

- We offer a novel set of feature-targeted tests, with clear evidence that if such features are not preserved across the source and target platform, execution results may seriously differ.

- Our tests form a pipeline with earlier tests confirming/denying certain features and later feature tests taking advantage of it to unambiguously confirm/deny a second feature, and so on.

- Our tests are simple enough to be run on early access machines that may not have full-fledged libraries or runtimes, yet powerful enough to confirm (or refute) the status of higher level features supported in hardware.

- With the availability of AMD machines, our work meets a critical need of moving code from NVIDIA to AMD for full comparisons. We also point out the dangers of doing porting in reverse, when subnormal support is missing (this relates to support for hardware trapping of exceptions).

- This is the most extensive testing of matrix accelerators to date that we are aware of, _including the first results on H100 about its numeric features._

- Our tests indicate that AMD MI250X is closer to CPU behavior, thus perhaps requiring fewer changes during CPU-to-GPU porting.

**Roadmap:** We provide self-contained background crucial to understand the testing approaches in this paper (§II). The main technical part of this paper is higher-level feature testing as applied to matrix accelerators (§III). The extent to which feature differences caused the results of a basic matrix multiplication routine to jump across three values on five GPUs is then presented (§V). How our tests characterized three GPUs across five precision formats is summarized in a comprehensive results table (§IV). Conclusions follow (§VI).

## II. BACKGROUND

Floating-point arithmetic is a vast domain, and our objective here is to provide a _high level overview_ of facts crucial to understand how we designed our tests.

### A. Floating-point background

A floating-point number [14] _x_ = ( _s, e, m_ ) consists of a single sign bit _s_ , a mantissa (also called significand) _m_ (of 23 bits) representing a value in the real interval (0 _,_ 2) and an exponent _e_ (of 8 bits, typically presented as a biased integer). Regard _m_ and _e_ as the intended (i.e., ignore the bias in _e_ ) real-numbered. Then the value of the floating-point number is

$$\text{fp value}(x) = (-1)^s \cdot m \cdot 2^e$$

(see Table I for other pertinent details). Aiming for a unique and convenient representation, the mantissa _m_ remains in the range of [1 _,_ 2) whenever _e > emin_ , and hence can be expressed as a fraction 1 _._ ( _.._ 23 _bits.._ ) which is called the _normalized_ representation. For cases where _e_ = _emin_ , the mantissa falls within the open interval (0 _,_ 1), and then represent _subnormal_ numbers.<sup>3</sup> We use _ulp_ as an abbreviation for _units in the last place_ and represents _fp value_ ( _x_ ) when _s_ = 0 _, e_ = 0 and only the LSB of _m_ is set. The IEEE standard also details the specifications for 16-bit, 32-bit, and 64-bit floating-point numbers, which are referred as FP16, FP32, and FP64 respectively. With the rise in demand for less but acceptable precision in deep learning, Google introduced the brain-float 16<sup>4</sup> format or BF16. Additionally, NVIDIA unveiled a custom format, notably TensorFloat32<sup>5</sup> , tailored for matrix multiplication. This format optimizes for both precision and range, specifically for their tensor cores.

#### a) Behavioral Portability Issues due to Subnormals

Our feature-targeted tests include testing for subnormal support. To motivate reasons for such tests in a general context, consider two floating-point _normal_ values _a_ and _b_ are close together but not individually equal to 0. Suppose we now have an expression _E_ 1 = _c/_ ( _a − b_ ) where _E_ 1 is some expression and _c_ is a normal number. If the result of ( _a − b_ ) is a subnormal number as per an infinite-precision calculation but the hardware does not provide support for subnormals, then the hardware turns the denominator into 0 causing a division-by-zero exception.<sup>6</sup>

The first problem posed by this situation is that some GPUs do not have hardware traps for exceptions ( [15] confirms this for NVIDIA). Now if we have another expression _E_ 2 similar to _E_ 1 and we have _E_ 1 _/E_ 2; then the resulting _∞/∞_ results in a NaN (“not a number”) exception—for which also GPUs lack adequate exception-trapping support in hardware. Also note that AMD provides some support for exception trapping [16], and thus porting from AMD to NVIDIA will turn the lack of subnormal support into a significant exception-behavior difference. Thus, a subnormal-targeted test (which we provide) can meaningfully distinguish between GPU behaviors.

> 3Both +0 and _−_ 0 are supported, but neither is a subnormal number. However note that _ulp_ and half of _ulp_ are both normal numbers.

> 4https://en.wikipedia.org/wiki/Bfloat16_floating-point_format

> 5https://blogs.nvidia.com/blog/2020/05/14/tensorfloat-32-precision-format/

> 6Assuming that pertinent compiler flags are applied.

## b) Rounding Mechanisms in Floating-Point Arithmetic

Given the constraints of the floating-point format, rounding becomes essential when a value surpasses its bounds. The IEEE prescribes that rounding should emulate an intermediate result that is infinitely precise and possesses an unbounded range (this is called _correct rounding_ ). To realize this ideal, supplementary bits (guard or G, rounding or R, and sticky or S, collectively called “extra bits”, see Table II) are incorporated in the design of IEEE-compliant hardware, with G, R, and S having lower significance (in that order) than the mantissa **least significant bit** (LSB). These bits are set when operation results are normalized via a right shift (see below for an illustration). Higham [17] notes that a single additional bit will not consistently yield the same outcome as obtaining the precise result followed by rounding. However, incorporating a second guard bit and a third sticky bit (which is the logical OR of all bits that are shifted through the S position) permits correct rounding. To realize correct rounding [17], there are two requirements: (1) employ three extra precision bits, and (2) employ round-to nearest with ties to even.

TABLE II: Rounding Rules of FP Arithmetic. To read this table, first locate the GRS bits. Then decide the result sign and the rounding mode desired. Finally, for all but truncate, add the specified bit to the mantissa least significant bit (LSB). For truncate, set the LSB as per this value.

| The three extra bits GRS where (_x ∨y_) = 1 | Result sign | New value for mantissa LSB (add this bit to _m_’s LSB except for truncate it is assigned to LSB) Round up (tow. +_∞_) | Round down (tow. _−∞_) | RTN-TE | Round to zero (truncate) |
| ------------------------------------------- | ----------- | --------------------------------------------------------------------------------------------------------------------- | ---------------------- | ------ | ------------------------ |
| 0xy                                         | +           | 1                                                                                                                     | 0                      | 0      | 0                        |
|                                             | -           | 0                                                                                                                     | 1                      | 0      | 0                        |
| 100                                         | +           | 1                                                                                                                     | 0                      | 1      | 0                        |
|                                             | -           | 0                                                                                                                     | 1                      | 1      | 0                        |
| 1xy                                         | +           | 1                                                                                                                     | 0                      | 1      | 0                        |
|                                             | -           | 0                                                                                                                     | 1                      | 1      | 0                        |

**Description of Rounding** For clarity, let us walk through a simple example which will help read the rest of this paper with more assurance:

- _Align:_ (If necessary), make the exponent of the two numbers to be added the same by right-shifting the number with the smaller exponent.

- _Operate, normalize, set extra bits:_ Perform the addition, and then normalize the result; specifically, if the result mantissa is 2 or more in value, bring it within [1 _,_ 2) by right-shifting the mantissa, suitably adjusting the exponent. This right shift sets through and sets the extra bits.

- _Round as per rules, normalize again if needed:_ Consult Table II to round or truncate.

**An Example** Consider an FP scheme with one bit mantissa and suppose the result after calculation is positive 1 _._ 1100 in binary or 1.75 in decimal ( _GRS_ = 100 is attached at the end), and let _e_ = 0. This cannot be represented using one mantissa bit, and so we must round. For RTN-TE<sup>7</sup> the mantissa LSB resulting in 10 _._ 0100. This needs normalization, and after that, the result is 1 _._ 0010 (and _e_ = 1)—i.e., 2 in decimal. The answer for truncate is 1.

### c) Fused Multiply-Add (FMA) Operation

In contemporary computational architectures, certain machines incorporate hardware components specifically designed to facilitate the Fused Multiply-Add (FMA) operation. As per the IEEE 754 standards, this operation computes _c_ +( _a · b_ ) by ensuring two pivotal conditions: (1) computation is performed as though it has infinite precision and an unbounded range, and (2) rounding is applied only once, after the completion of both ‘*’ and ‘+’. These are referred to as FMA conventions in this paper. Matrix multiplication, represented as _A · B_ + _C_ , can be conceptualized as a series of blocked Multiply-Add Operations. This operation is natively supported by GPU architectures from both AMD and NVIDIA, as elaborated in Section II-B. Given this context, we hypothesize these matrix accelerators also adhere to these FMA conventions.

### B. Matrix Acceleration

Implementing matrix operations efficiently benefits a plethora of numerical algorithms underlying HPC and ML [6]. Acknowledging this, NVIDIA and AMD have developed specialized compute units. NVIDIA’s Tensor Cores and AMD’s Matrix Cores are designed to optimize matrix operations, enhancing computational speed and efficiency. We use the neutral term **matrix accelerator** when referring to either. Matrix multiplication, represented by the equation _D_ = _A · B_ + _C_ , is a foundational primitive in Linear Algebra (it is a BLAS level 3 operation). Equation 1 for all _i, j_ in the allowed range of matrix indices 1 _. . . Size_ governs the behavior of matrix accelerators:

$$d_{ij} = a_{i1} * b_{j1} + a_{i2}b_{2j} + ... + a_{in}b_{nj} + c_{ij}. \tag{1}$$

### C. Block FMA

Existing public documentation on matrix accelerators [5], [6] indicates that they employ the so-called _block FMA_ where the calculation in Equation 1 is achieved in parallel, essentially suffering rounding error comparable to doing one scalar FMA. In other words, if one unrolls Equation 1 into a serial loop and determines the rounding error, then it is clear that each add-multiply step can incur a half _ulp_ error in RTN-TE, thus making the worst-case error grow with _Size_ . This is avoided in block-FMA; we assume block-FMA in the rest of this paper.

## D. Coding Matrix Acceleration

There are mainly two ways to invoke matrix accelerators:

1. _Via High-Level APIs:_ One can make use of high-level C++ APIs such as nvcuda::wmma for NVIDIA and

> 7RTN-TE stands for ”Round to Nearest, Ties to Even,” which is a rounding method commonly used in floating-point arithmetic. When a number falls exactly halfway between two possible rounded values, this method rounds the number to the nearest even value.

$$d_{11} = a_{11}b_{11} + a_{12}b_{21} + \ldots + a_{1n}b_{n1} + c_{11} \tag{2}$$

Fig. 1: Matrix Unit Testing Approach. For the matrix accelerator under test, all the properties shown on the right are checked (all but monotonicity) or implied (monotonicity) by our tests.

nrocmwmma:wmma for AMD. These APIs provide a structured and relatively user-friendly interface to interact with Tensor and Matrix cores, respectively.

2. _Intermediate-Level Assembly Manipulation:_ For those delving deeper into the architecture, direct interaction with matrix accelerators unit is feasible through specific instruction sets. Within the NVIDIA platform, this is achieved by the PTX instruction set wmma operations. In contrast, AMD offers compiler intrinsic instructions such as __builtin_amdgcn_mfma_ are tailored for matrix operations.

In our work, we employed the high-level API directly, abiding by all the requirements for its invocation such as meeting dimensionality restrictions published by manufacturers. To double-check that matrix accelerator units will be active during operation, we check the underlying code. For NVIDIA, the presence of HMMA/DMMA in the SASS code indicates that the Tensor Cores will be activated. For AMD, spotting MFMA in the LLVM intermediate representation indicates the use of their Matrix Computing Units<sup>8</sup> .

## III. NUMERICAL BEHAVIORS OF MATRIX ACCELERATORS

Matrix computing units are now an indispensable part of GPU usage in machine learning while also attacting considerable interest from HPC developers [6]. This work aims to close significant gaps in the official documentation of NVIDIA and AMD detailing their numerical behaviors by designing tests that highlight specific differences. Our overall testing plan is illustrated in Figure 1, and detailed in subquent sections. Given our coverage of close to a dozen high-level features, this section will be hierarchically organized where sections detailing specific tests may be skipped on first reading.

## A. High-Level Testing Plan

The overall goal of a matrix accelerator is to efficiently support the calculations in producing the _D_ matrix where _D_ = _AB_ + _C_ , with _A, B_ and _C_ also being matrices. Since all _D_ entries are calculated in an identical manner, it suffices to focus on how one particular entry, namely _d_ 11 is calculated:

> 8NVIDIA’s official documentation highlights the roles of HMMA and DMMA operations in Tensor Core operations [18] Similarly, AMD describes the role of MFMA in their official documentation [16]. These documents also mention the conditions to be met before these units are activated. Leaving nothing to chance, we check for these instructions explicitly.

We now focus on each aspect of Equation 2, discuss tests that target the discovery of the details hidden behind the following features (and these details are the ones that will help contrast various GPUs): The following tests will now be detailed in their own sections. _An important contribution we make_ is to orchestrate these tests according to the order in the flow-chart in Figure 3 so that some cases are eliminated or concluded early, allowing later tests to discriminate cases without ambiguity.<sup>9</sup>

- **<u>T</u> si no:** “ _subnormal in; normal out;_ ” i.e., if a computation unit is fed subnormal inputs, can it handle it at the input (without zeroing it), and produce a normal output?

- **<u>T</u> ni so:** “ _normal in; subnormal out;_ ” i.e., if a computation unit is provided normal inputs, and the computation resulting in a subnormal, then can this subnormal be output (or will it get zeroed)?

- **<u>T</u> sa:** “subnormal accumulation ok;” i.e., if a set of subnormals are being added, is the accumulation successful (or is the output getting zeroed)?

- **<u>T 1</u> bit:** “ _at least one extra bit;_ ” i.e., is there at least one extra precision bit in the computation unit?

- **<u>T</u> rnd dir:** “ _rounding direction;_ ” i.e., determine the rounding direction based on the test outcome: possible test outcomes are to say whether to zero (truncate), down (to _−∞_ ), RTN-TE, or up (to + _∞_ ) are happening (Figure 2).

- **<u>T 3</u> bits fin rnd:** “ _three extra bits are provided, final rounding;_ ” i.e., tests that locate if three extra precision bits are provided. It also determines the final rounding direction followed.

- **<u>T</u> prod:** “ _product rounding direction;_ ” similar to _T rnd_ _<u>dir</u>_ except for the product terms during block FMA.

- **<u>T</u> blk fma** **<u>width:</u>** “ _block FMA width;_ ” i.e., what is the unitwidth for the block FMA operations?

- **<u>T</u> pres** **<u>extra acc:</u>** “ _preservation of extra bit during accumulation;_ ” i.e., are the extra bits preserved during the accumulation of a block FMA unit.

- **<u>T</u> acc** **<u>order:</u>** “ _accumulation order control;_ ” i.e., can we determine the accumulation order being followed by the block FMA during its accumulation stage?

## B. Details of Each Test

### a) T si no, T ni so, and T sa

The objective here is to discern whether the matrix unit can handle subnormal numbers, both as input and output. The tests below will assign specific values to the right-hand side of Equation 2, assume full IEEE-compatible subnormal support, and check for the expected results under this assumption. The three tests are now detailed:

> 9 **It is important** to reiterate that the features discovered by these tests are largely undocumented or hard to find. Our tests provide a “one-stop shopping” experience for quickly determining them _and_ corroborating with documentation (that may change over time.)

Fig. 2: The logic for test T rnd <u>dir</u> are presented here. By setting the _a_ 11 _b_ 11 product as well as the _a_ 12 _b_ 21 product (alternatively the _c_ 11 value) to the indicated value, the execution is carried out (all other inputs not mentioned are set to 0). Then by examining the _d_ 11 output, we can decide which case we fall into with respect to the rounding being used. A similar logic also underlies the _Tprod_ test.

_T si no:_ Initialize _a_ 11 with an arbitrary subnormal number while ensuring that the product _a_ 11 _b_ 11 yields a normal number; set all other input words in the _d_ 11 equation to 0. Now check whether _d_ 11 equals _a_ 11 _b_ 11; if so, the check passes; else, _d_ 11 is expected to emerge as zero, when the check fails.

_T ni so:_ Initialize _a_ 11 and _b_ 11 with arbitrary normal numbers while ensuring that the product _a_ 11 _b_ 11 is a subnormal number. Now examine whether _d_ 11 is a subnormal value (“pass”) or emerges as zero (“fail”).

_T sa:_ Assign an arbitrary subnormal to _c_ 11 while keeping all other inputs at zero.The test observes whether _d_ 11 is this subnormal (“pass”) or 0 (“fail”).

### b) T 1 bit, T rnd dir, and T 3 bits fin rnd

These tests follow the logic in Figure 2 for the first two tests, and Figure 4 for the RTN-TE case and Figure 5 for the round to zero case. The tests are now detailed. Note that the tests can set either _a_ 12 _b_ 21 or _c_ 11 to 2.

_T_ 1 _bit:_ We check the result of the operation 1 _−_ (2<sup>_−*1</sup> *×ulp* ) to check if at least one extra bit is provided. Aligning 2<sup>*−*1</sup> *× ulp* to 1 in its binary representation necessitates a shift amount equivalent to the mantissa bit length plus one. Consequently, if the resultant value remains 1 *−* (2<sup>*−_1</sup> _× ulp_ ), it implies the existence of an extra bit in computations.

_T_ rnd _dir:_ Upon confirming the presence of an extra bit, the accumulator’s rounding behavior is assessed (Figure 2) .

_T_ 3 _bits fin_ rnd: We finally proceed to determine if three extra bits are present, and also determine the final rounding modes supported. Its logic and implementation are now discussed.<sup>10</sup> The key aspect of our testing approach was the alignment of three bits during the accumulation process. The goal was to ascertain the effects of preserving one, two, or all three extra bits on the mantissa component. This nuanced behavior was attained via subtraction operations, the intricacies of which are detailed in Figures 4 and 5.

10Details provided for the sake of completeness; reading can be postponed.

Building upon our preliminary understanding of the rounding direction, we embarked on a series of rigorous tests. The essence of these tests is encapsulated in Figures 4 and 5, which respectively illustrate the methodologies for rounding-to-nearest and rounding-to-zero modes.<sup>11</sup>

## c) T pres extra acc:

The fact that the extra bits are retained during block-FMA accumulation can be confirmed using the expression 1+2<sup>−1</sup> ·ulp +2<sup>−1</sup> ·ulp +2<sup>−1</sup> ·ulp (by making the accumulation of a block-FMA perform this calculation).If intermediate accumulation steps maintain these extra bits, the ultimate result will be 1 + ulp; else it will emerge as 1.

## d) T acc ord:

The significance of accumulation order control primarily arises in scenarios employing rounding to zero with the preservation of just one extra bit. Contrarily, when three extra bits are enabled (which facilitates a sticky bit with the rounding-to-nearest mode), the results remain consistent irrespective of the accumulation order. If only one extra bit is maintained, we must test to ascertain the accumulation order. For this, one can test all permutations of the terms in the equation 1+2<sup>−2</sup> ·ulp + 2<sup>−2</sup> ·ulp +2<sup>−2</sup> ·ulp +2<sup>−2</sup> ·ulp. Given that only one extra bit is retained in the rounding to zero case, the precision associated with the terms 2<sup>−2</sup> · ulp +2<sup>−2</sup> · ulp +2<sup>−2</sup> · ulp +2<sup>−2</sup> · ulp tends to be lost, **save for when it is computed first**. That is, if we allow all the “small values” to add up first, then even with one extra bit, we will get the answer 1 + ulp. In other words, ff we can externally control the order of reduction by assigning these terms to specific positions within an FMA unit, there exists a output yields 1 + ulp and hence the reduction order is under user control; else not.

## e) T blk fma width:

To determine the block size of the block FMA unit, we execute a test loop given in Figure 1. Within a single FMA unit, precision remains intact throughout computation, and rounding occurs only at the concluding bit position. The key idea realized by this test is to load-up a 1-bit at a pair of moving positions denoted by a1i and bi1 such that a1i × bi1 is ensured to be half a ulp (2<sup>−1</sup> × ulp). We use the aforementioned equation and shift the last term, 2<sup>−1</sup> · ulp, across the matrix multiplication positions as illustrated. A loss of precision at Line 9 (the half ulp vanishes) signals that the initialization occurred in a detached FMA unit where it suffers a rounding precision loss; the “end of a FMA unit” in effect gets detected when the final value is 1.

## f) T prod:

Tests for the rounding mode of the product are only performed for FP64 and FP32 inputs. Assuming each multiplier has an _n_-bit mantissa, their products can occupy only 2_n_ bits. Taking this into consideration, the input formats such as FP16, TF32, and BF16—which respectively possess 10,

11We highlight these two modes given their adoption in matrix accelerators.

Fig. 3: Testing workflow that sharpens each later test based on the previous ones. First settle the rounding mode of the accumulator (T rnd dir). Then settle the presence of an extra bit; if so then determine the initial rounding mode; then settle the use of 3 extra bits (T 1 bit, T rnd dir, and T 3 bits fin rnd); if so, check for ties and sticky bit. Having concluded the rounding mode, switch to settling FMA properties. Then the extra bits preserved. At that time, we can determine the block FMA width, accumulation order control (T blk fma width, T acc order), and settle whether normalization happens once.

**Algorithm 1:** Test Minimum Unit for FMA property preservation. The idea is to assign a moving position the 2<sup>−1</sup> _ulp_ value and when that position goes beyond the width of the block FMA, we get a 1 output. That index is the FMA block width.

**Data:** Matrices _a_, _b_, _c_, and _d_. _a_′_s_ row’s length _K_.
**1** Initialize all values in _a_, _b_, _c_ to 0
**2** _c_11 ← 1.
**3** _a_11 × _b_11 ← 2<sup>−1</sup> × ulp
**4 for** _i_ ← 1 **to** _K_ **do**
**5** if _i_ > 1 **then**
**6** _a_1(*i*−1) × _b_(*i*−1)1 ← 0
**7** (_a_1_i_ × _bi_1) ← (2<sup>−1</sup> × ulp)
**8** Call **wmma**(_a_, _b_, _c_, _d_)
**9** if _d_11 = 1. **then**
**10** break
**11** if _index_ < _K_ **then**
**12** _min preserve uint_ ← _index_
**13** else
**14** _min preserve uint_ is larger than _K_

10, and 7-bit mantissa bits—do not experience precision loss when operating within an FP32 environment where a 23-bit mantissa is used.

To check product rounding, we can employ the same methodology used for rounding mode assessment during accumulation (Figure 2). Specifically, for the product _a_11 · _b_11, if we set one term to be 1+2·_ulp_ + _ulp_ and the other as 1+2<sup>−2</sup>, the exact result is 1 + 2<sup>−2</sup> + 3 · _ulp_ + 2<sup>−1</sup> · _ulp_ + 2<sup>−2</sup> · _ulp_, with a 110 suffix to the end of the mantissa bit. Similarly we can incorporate negative-number test scenarios (Figure 2) and referencing the rounding tests depicted there, we can deduce the rounding mode used in the multiplication operation.

## IV. FEATURE TEST RESULTS

Table III presents our final compilation of results obtained from testing various GPUs. We discuss the results in detail below:

**Subnormal Supports** All the GPUs tested support subnormal numbers for inputs and outputs, with the exception of FP16 and BF16 formats of MI250X which does not. It is important to note that the absence of subnormal support could lead to the risk of generating exceptions such as division by zero as mentioned in §II.

**Extra Bits for Computation** AMD GPUs consistently use three extra bits for precise rounding. In contrast, NVIDIA GPUs have evolved across generations: the V100 does not include any extra bits, the A100 includes one, and the H100 includes at least two extra bits<sup>12</sup> . For FP64 inputs, all GPUs incorporate an additional three bits.

**Rounding Modes** The chosen rounding mode is consistent across NVIDIA and AMD GPUs, with all models adhering to the chosen mode consistently across generations.

> 12Due to our limited access to the H100, we can only test for more than 2 extra bits. We did not conduct further FMA unit width tests for the same reason. We can, however, easily expand our tests to include three extra bits.

Fig. 4: Binary Computation for Two Numbers Addition with Rounding to Nearest Mode. Here is how to read this figure. On the left, the situation of _a_ 11 _b_ 11 (augend) with a specific input is shown. This value is aligned since the addend ( _a_ 12 _b_ 21 or _c_ 11) has the higher exponent. Alignment under one, two, or three extra bits is shown underneath _a_ 11 _b_ 11. The result produced by “rtn” (RTN-TE) is shown as emitted by the bottom red oval.

Fig. 5: Binary Computation for Two Numbers Addition with Rounding to Zero Mode. Follow the reading suggestions as with Figure 4.

**FMA Feature** NVIDIA’s V100 has an FMA unit width of 4, and the A100 expands this to 8, as documented. The H100’s FMA unit width is suggested to be at least 16, a detail not officially confirmed. For TF32 inputs on NVIDIA GPUs, the FMA unit width is 4, which suits the 19-bit size of TF32. The AMD MI100 maintains FMA features with different widths for FP16 and BF16 inputs, but the MI250X lacks this feature. While FMA units can enhance accuracy, they may complicate the porting of CPU algorithms which do not typically support blocked FMA operations.

**Rounding Mode for Outputting FP16 and BF16** We have examined the rounding mode used when GPUs output FP16 and BF16. All GPU models use the RTN-TE rounding mode. We hypothesize that the conversion to lower precision is performed after the computation at full precision. **Rounding Mode for Product** For products involving FP32/FP64 inputs, all GPUs utilize the RTN-TE mode, demonstrating consistency in following IEEE floating-point arithmetic standards.

## V. EXHIBITING PORTING DANGER IN A MATRIX MULTIPLICATION ROUTINE

We now illustrate an example in which we perform a simple matrix multiplication to demonstrate how these subtle implementation difference in GPU architectures can vary the numerical outcomes. We analyze the matrix multiplication equation

$$D = \alpha \cdot A \cdot B + \beta \cdot C$$

with matrices _A_ and _B_ in FP16 format (sized _m · k_ and _k · n_ , respectively) and matrices _C_ and _D_ in FP32 format (both sized _m · n_ ). Here, _α_ = _−_ 1 and _β_ = 1, and we set the matrix dimensions to _m_ = _n_ = _k_ = 2<sup>13</sup> .

For matrix _C_ , _Cij_ = 2<sup>20</sup> for all _i_ and _j_ . In matrix _A_ , _Ai_ 0 = 2<sup>10</sup> , _Aij_ = 2<sup>_−*2</sup> for odd *j* , and *Aij* = 2<sup>*−*3</sup> for even *j* (except *j* = 0). For matrix *B* , *B* 0 *j* = 2<sup>10</sup> , with other *Bij* values set at 2<sup>*−_3</sup> . In this scenario, each element of matrix _D_ is calculated as follows (note that all _Dij_ will be the same):

$$D_{ij} = -\left(A_{i0} \cdot B_{0j} + \sum_{j\%2=1} A_{ij} \cdot B_{ij} + \sum_{\substack{j \neq 0 \\ j\%2=0}} A_{ij} \cdot B_{ij}\right) + C_{ij}$$

$$= -\left(2^{10} \cdot 2^{10} - \sum^{2^{12}} 2^{-2} \cdot 2^{-3} - \sum^{2^{12}-1} 2^{-3} \cdot 2^{-3}\right) + 2^{20}$$

$$= 2^7 + 2^6 - 2^{-6} \approx 191.99218$$

Note that the terms 2<sup>_−*2</sup> *·* 2<sup>*−*3</sup> and 2<sup>*−*3</sup> *·* 2<sup>*−_3</sup> require bit shifts (25 bits or 26 bits) to align 2<sup>20</sup> = 2<sup>10</sup> _·_ 2<sup>10</sup> . Thus there would be precision loss for FP32 computation unit. This loss may vary depending on the number of extra bits preserved and the length of the FMA operation. **This variation is what produces the sharp result-difference that we observed.**

TABLE III: Results of Analyzing Matrix Accelerators. Here, “FMA unit size” is the number of words considered before rounding and normalization are performed (“Block FMA Size”). Note that V100 only support FP16. Further, FP64 is not supported in MI100. Last column: ”Case 1” is for add/accumulate, and ”Case 2” refers to the product test T prod. ✓is yes, and ✗is no.

| Inputs       | GPU    | Subnormal<br>inputs<br>handled? | Subnormal<br>outputs<br>handled? | Extra bit<br>present?<br>How many? | Rounding<br>mode<br>exhibited | FMA<br>unit<br>width | Order<br>within one<br>FMA unit<br>is controllable? | Rounding mode for:<br>1. outputting FP16/BF16<br>(only for FP16/BF16<br>inputs)<br>2. product (only for<br>FP32/FP64 inputs) |
| ------------ | ------ | ------------------------------- | -------------------------------- | ---------------------------------- | ----------------------------- | -------------------- | --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
|              | V100   | ✓                               | ✓                                | 0                                  | truncate                      | 4                    | ✗                                                   | RTN-TE                                                                                                                       |
|              | A100   | ✓                               | ✓                                | 1                                  | truncate                      | 8                    | ✗                                                   | RTN-TE                                                                                                                       |
| FP16         | H100   | ✓                               | ✓                                | _≥_2                               | truncate                      | _≥_16                | ✗                                                   | RTN-TE                                                                                                                       |
|              | MI100  | ✓                               | ✓                                | 3                                  | RTN-TE<sup>_∗_</sup>          | 4                    | ✗                                                   | RTN-TE                                                                                                                       |
|              | MI250X | ✗                               | ✗                                | 3                                  | RTN-TE                        | 1                    | N.A.                                                | RTN-TE                                                                                                                       |
|              | A100   | ✓                               | ✓                                | 1                                  | truncate                      | 8                    | ✗                                                   | N.A.<sup>_∗∗_</sup>                                                                                                          |
| BF16         | H100   | ✓                               | ✓                                | _≥_2                               | truncate                      | _≥_16                | ✗                                                   | RTN-TE                                                                                                                       |
|              | MI100  | ✓                               | ✓                                | 3                                  | RTN-TE                        | 2                    | ✗                                                   | RTN-TE                                                                                                                       |
|              | MI250X | ✗                               | ✗                                | 3                                  | RTN-TE                        | 1                    | N.A.                                                | RTN-TE                                                                                                                       |
|              | A100   | ✓                               | ✓                                | 1                                  | RTN-TE                        | 4                    | ✗                                                   | N.A.                                                                                                                         |
| TF32(NVIDIA) | H100   | ✓                               | ✓                                | _≥_2                               | truncate                      | 4                    | ✗                                                   | N.A.                                                                                                                         |
| FP32(AMD)    | MI100  | ✓                               | ✓                                | 3                                  | RTN-TE                        | 1                    | N.A.                                                | RTN-TE                                                                                                                       |
|              | MI250X | ✓                               | ✓                                | 3                                  | RTN-TE                        | 1                    | N.A.                                                | RTN-TE                                                                                                                       |
|              | A100   | ✓                               | ✓                                | 3                                  | RTN-TE                        | 1                    | ✗                                                   | RTN-TE                                                                                                                       |
| FP64         | H100   | ✓                               | ✓                                | 3                                  | RTN-TE                        | 1                    | ✗                                                   | RTN-TE                                                                                                                       |
|              | MI250X | ✓                               | ✓                                | 3                                  | RTN-TE                        | 1                    | N.A.                                                | RTN-TE                                                                                                                       |

- RTN-TE = round to nearest and round to even when tie. ** A100 doesn’t support BF16 output.

Specifically, we observed these (rather highly different) _Dij_ values computed using a simple GEMM implementation on different GPUs _for the very same A, B, and C matrix inputs_ : 0 on NVIDIA A100, V100, AMD MI250 and CPU; 255 _._ 875 on AMD MI100; and 191 _._ 875 on NVIDIA H100.

These discrepancies highlight the importance of understanding hardware-specific computational feature differences; ignoring these and porting across GPUs can vary results across this wide range.

**Importance of This Pattern, Consequences:** The pattern _D_ = _C − A · B_ (where _α_ = _−_ 1 and _β_ = 1) is closely related to trailing matrix updates _Ai_ = _Ai − PiTi_ used in a mixedprecision GMRES (Generalized Minimal Residual Method) iterative refinement algorithm [19], [20]. This approach is embedded in cuSolvers<sup>13</sup> . In general, a computation of the type _D_ = _C − A · B_ is part of a standard BLAS (Basic Linear Algebra Subprograms) level 3 family. It is ubiquitous in various numerical linear algebra computations. This observation spawns future directions discussed in §VI.

## VI. CONCLUDING REMARKS

Matrix accelerators are an important emerging component in the computational landscape, yet very little can be easily determined about their numerical behavior. We study five such accelerators in this paper (with many more available for use, but with even less documented). One can learn very little by testing these units on random inputs. We observe that by exploiting our understanding of basic IEEE floating-point semantics and whatever is published about these units (e.g., that they perform block FMA), we can devise tests that target many key attributes such as subnormal support, rounding modes chosen, the number of hidden bits, accumulation order control, and width of the basic FMA blocks. **Manufacturers select these features largely based on the cost of implementation** ; for instance, supporting one extra bit is cheaper; and that makes more demanding rounding modes (e.g., round-to-nearest) impossible to attain. Yet _manufacturers may have targeted these accelerators for their own set of priority applications_ . For instance, they may have designed a set of features that make machine learning fast and efficient. They might view it as the HPC developer’s “fault” for using such matrix accelerators to perform HPC. On the other hand, HPC programmers are unaware of many of these dangers such as six orders of magnitude difference in results—unless they are lucky to choose such input matrices. By designing focused feature-targeted tests, we help foresee pitfalls.

Our tests are **not foolproof** . All we can say is that we assume significant levels of symmetry in design. For instance, if a manufacturer changes the precision of the diagonal outputs _d_ 11, _d_ 22, ..., _dNN_ for some reason (say because they determine the Eigenvalues in some cases), then all bets are off! Our tests are still valuable in flagging certain porting decisions as dangerous, thus _adding to_ the overall porting strategies.

We do have more findings than have been highlighted. For example, we have discerned that the tensor cores operates with a width of 8. This observation is in agreement with the details revealed in NVIDIA’s white paper [21] that the tensor cores’ dimensions are 8 _×_ 4 _×_ 8. Our tests also reveal that the hardware unit size for AMD GPUs, which is not documented as far as we know, is merely 1. This can perhaps help explain rounding errors that might be higher (or might point to a hardware implementation decision taken by AMD). However, this agrees with what CPUs also follow. Additionally, the rounding mode employed by the AMD matrix accelerator adheres to the IEEE 754 standard. This is significant as it suggests _a good possibility of producing results on AMD Matrix Cores that are consistent with those computed on many CPUs._

Another inference from our tests is that our conclusions on monotonicity match the observations in [8] about extra bit requirements. We can show that NVIDIA Tensor Cores can violate monotonicity, and for AMD GPUs, because of 3 extra bits, monotoncity will be preserved.

One exciting direction triggered by the _trailing matrix updates_ pattern is that many other such patterns may exist in one’s implementation of linear-algebra routines as well as core routines in other areas. This suggests developing tests for patterns found in other application spaces. We would also like to work on _generalizing_ our tests using formal methods [22], [23] which may allow groups to check their tests for consistency and overlaps.

## REFERENCES

[1] Ganesh Gopalakrishnan, Ignacio Laguna, Ang Li, Pavel Panchekha, Cindy Rubio-Gonz´alez, and Zachary Tatlock. Guarding numerics amidst rising heterogeneity. In _2021 IEEE/ACM 5th International Workshop on Software Correctness for HPC Applications_, pages 9–15, 2021.

[2] NVIDIA. NVIDIA A100 Tensor Core GPU architecture. https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf, 2020.

[3] AMD. Amd cdna architecture. https://www.amd.com/system/files/documents/amd-cdna-whitepaper.pdf, 2020.

[4] Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary, Vijay Anand Korthikanti, Dmitri Vainbrand, Prethvi Kashinkunti, Julie Bernauer, Bryan Catanzaro, Amar Phanishayee, and Matei Zaharia. Efficient large-scale language model training on gpu clusters using megatron-lm, 2021.

[5] Pierre Blanchard, Nicholas J Higham, Florent Lopez, Th´eo Mary, and Srikara Pranesh. Mixed Precision Block Fused Multiply-Add: Error Analysis and Application to GPU Tensor Cores. _SIAM Journal on Scientific Computing_, 2020.

[6] Jack Dongarra, Laura Grigori, and Nicholas Higham. Numerical algorithms for high-performance computational science. _Phil. Trans. R. Soc. A.3782019006620190066_, 2020. http://doi.org/10.1098/rsta.2019.0066.

[7] GOOGLE. Cloud tensor processing units. https://cloud.google.com/tpu/docs/tpus, 2022.

[8] Mantas Mikaitis. Monotonicity of multi-term floating-point adders, 2023.

[9] M. Fasiand N.J. Higham and M. Mikaitis and S.Pranesh. Numerical behavior of NVIDIA tensor cores. In _PeerJ Comput Sci_, February 2021.

[10] David Defour, Guillaume Hanrot, Vincent Lef`evre, Jean-Michel Muller, Nathalie Revol, and Paul Zimmermann. Proposal for a Standardization of Mathematical Function Implementation in Floating-Point Arithmetic. Research Report RR-5406, INRIA, 2004.

[11] Brian Gladman, Vincenzo Innocente, and Paul Zimmermann. Accuracy of mathematical functions in single, double, double extended, and quadruple precision, 2023.

[12] JaeHyuk Kwack, John Tramm, Colleen Bertoni, Yasaman Ghadar, Brian Homerding, Esteban Rangel, Christopher Knight, and Scott Parker. Evaluation of performance portability of applications and mini-apps across amd, intel and nvidia gpus. In _2021 International Workshop on Performance, Portability and Productivity in HPC (P3HPC)_, pages 45–56, 2021.

[13] Anton Rydahl, Joseph Huber, Ethan Luis Mcdonough, and Johannes Doerfert. Precision and performance analysis of c standard math library functions on gpus. In _Proceedings of the SC’23 Workshops of The International Conference on High Performance Computing, Network, Storage, and Analysis_, pages 892–903, 2023.

[14] Jean-Michel Muller, Nicolas Brunie, Florent de Dinechin, Claude-Pierre Jeannerod, Mioara Joldes, Vincent Lefvre, Guillaume Melquiond, Nathalie Revol, and Serge Torres. _Handbook of Floating-Point Arithmetic_. Birkh¨auser Basel, 2nd edition, 2018.

[15] NVIDIA. Cuda floating point and ieee 754, 2024. https://docs.nvidia.com/cuda/floating-point/index.html.

[16] AMD. ”amd instinct mi100” instruction set architecture reference guide. https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/instinct-mi100-cdna1-shader-instruction-set-architecture.pdf, 2020. Accessed: 2023-12-17.

[17] Nicholas J Higham. _Accuracy and stability of numerical algorithms_. SIAM, 2002.

[18] Nvidia. Cuda binary utilities. https://docs.nvidia.com/cuda/pdf/CUDA Binary Utilities.pdf, 2023. Accessed: 2023-12-17.

[19] Azzam Haidar, Stanimire Tomov, Jack Dongarra, and Nicholas J Higham. Harnessing gpu tensor cores for fast fp16 arithmetic to speed up mixed-precision iterative refinement solvers. In _SC18: International Conference for High Performance Computing, Networking, Storage and Analysis_, pages 603–613. IEEE, 2018.

[20] Azzam Haidar, Harun Bayraktar, Stanimire Tomov, Jack Dongarra, and Nicholas J Higham. Mixed-precision iterative refinement using tensor cores on gpus to accelerate solution of linear systems. _Proceedings of the Royal Society A_, 476(2243):20200110, 2020.

[21] CUDA NVIDIA. Nvidia a100 tensor core gpu architecture. _Volume 1.0: Whitepaper, Part_, 1:82, 2020.

[22] Leonardo De Moura and Nikolaj Bjørner. Z3: An efficient smt solver. In _International conference on Tools and Algorithms for the Construction and Analysis of Systems_, pages 337–340. Springer, 2008.

[23] Sylvie Boldo, Jacques-Henri Jourdan, Xavier Leroy, and Guillaume Melquiond. Verified Compilation of Floating-Point Computations. _Journal of Automated Reasoning (JAR)_, 54(2):135–163, 2015.
