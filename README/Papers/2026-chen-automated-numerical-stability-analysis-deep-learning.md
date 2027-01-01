# Automated Numerical Stability Analysis of Deep Learning Operators

> **Paper metadata**
>
> - **Authors:** Xinye Chen
> - **Published:** 2026-07-28
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2607.25494v4`
> - **Source URL:** https://arxiv.org/abs/2607.25494v4
> - **Edition:** arxiv:2607.25494v4
> - **Ingest source:** `README/Papers/pdfs/2026-chen-automated-numerical-stability-analysis-deep-learning.pdf`
> - **PDF SHA-256:** `09c687fc7f6c3a97f7f71e5e35b3414bb84291e9d6a1ae0bdd147f89e2060c69`
> - **HTML SHA-256:** `f580a788774cb38b9e3e0f91a0ad92e2505e207342683303acc1b9ebb08b4478`
> - **Evidence Digest:** `2332a345a8e2f1791425f3332c581f4011ff0497485d4e4980a7a8fc7fc4b09a`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

CCS: Mathematics of computing Mathematical softwareCCS: Mathematics of computing Numerical analysisCCS: Software and its engineering Software verification and validationCCS: Computing methodologies Machine learning

## Abstract.

Finite-precision arithmetic unavoidably introduces numerical approximation errors. Numerical computations may use insufficient precision or an improper formulation, which leads to numerical instability. In this paper, we introduce a unified software tool for stochastic numerical validation of deep-learning operators. The tool follows CESTAC on supported exposed operations and uses an operator-level data-perturbation approximation for GEMM-like kernels. Our developed software not only enables numerical validation with a single computation pass but also detects the sources of numerical instability and provides numerical stability monitoring during deep learning training and inference. We verified its effectiveness on the detection of polluted operators with injected numerical instabilities across various tasks. We believe that our developed method and tools provide valuable insights into developing numerically stable computing kernels, which are particularly critical for numerically stable and efficient deep learning training and inference. Our software is publicly available at `https://github.com/chenxinye/noisefloat`.

###### Keywords:

numerical validation, numerical stability, deep learning operators.

## 1. Introduction

Deep learning increasingly uses reduced-precision hardware to accelerate training and inference. Scientists and engineers employ reduced-precision arithmetic formats (partially presented in Table 1) defined by standards such as IEEE 754 (IEEE, 2019) and the emerging IEEE P3109 standard (IEEE P3109 Working Group, 2024). Compared with IEEE float64 format (FP64), these formats can significantly improve computational throughput while reducing energy consumption and memory footprint. However, reduced precision can increase numerical errors and expose numerical instabilities.

To quantify the numerical stability and reliability of numerical computations, one approach is rigorous error analysis. The round-off errors of fixed-point arithmetic can be modeled as white noise, independent of the input signal while the floating-point error depends strongly on the signal magnitude at runtime, which complicates error analysis. Alternatively, tools and techniques such as Discrete Stochastic Arithmetic (Vignes, 2004), Monte Carlo Arithmetic (Parker, 1997), CADNA (Jézéquel and Chesneaux, 2008), MCALIB (Frechtling and Leong, 2015), and Verificarlo (Denis et al., 2016) support numerical validation at runtime. These approaches generally repeat a computation under randomized arithmetic or perturbations and therefore incur additional runtime and memory costs.

Deep learning has achieved remarkable success across a wide range of applications, including computer vision (Krizhevsky et al., 2012; He et al., 2016), natural language processing (Vaswani et al., 2017; Devlin et al., 2019), speech recognition (Hinton et al., 2012; Hannun et al., 2014), and pattern recognition (LeCun et al., 1998; LeCun et al., 2015). Despite continued improvements in model accuracy, the reliability of these models depends not only on their robustness to input perturbations but also on their numerical stability throughout the computational process. With growing hardware support, mixed-precision computing is widely used in deep-learning training and inference (Micikevicius et al., 2018; Ferro et al., 2022; Ioualalen and Martel, 2019). Reduced- and mixed-precision formats reduce memory traffic and often improve throughput, but the resulting execution combines format conversions, operator-specific accumulation precisions, and fused backend kernels. Consequently, an observed loss of accuracy may depend on several interacting precision choices and can be difficult to attribute to a particular operation. Selecting suitable precisions therefore requires precision-tuning tools and studies (Ferro et al., 2023; Ben Khalifa et al., 2020; Graillat et al., 2019; Vanover et al., 2024; Chen et al., 2026) or analyses tailored to the numerical kernels involved (Carson and Higham, 2017; Higham and Mary, 2019; Carson et al., 2026; Arar et al., 2025). A survey of reduced-precision tools is provided in (Cherubin and Agosta, 2020). Rounding-error amplification, catastrophic cancellation, ill-conditioned reductions, unstable normalization, and sensitivity in attention or recurrent computations may arise inside a training or inference pipeline without causing an immediate program failure. Numerical validation is therefore needed to assess the accuracy of computed results and to support justified claims about the reliability of training and inference.

Deep-learning models compose many tensor operators whose input, accumulation, and output precisions may differ. Improper low-precision choices can produce unstable losses or catastrophic loss growth during training (Qiu and Yao, 2026; Wortsman et al., 2023; Lee et al., 2024; Liu et al., 2026). Localizing the responsible operator and selecting an appropriate analysis granularity remain difficult. Developers commonly mitigate such failures by evaluating sensitive intermediate expressions in a higher precision or by reformulating them. Automatic-differentiation frameworks and machine-learning libraries such as PyTorch (Paszke et al., 2019), TensorFlow (Abadi et al., 2016), JAX (Bradbury et al., 2018) and scikit-learn (Pedregosa et al., 2011) use such internal precision conversions in selected computations, with pairwise Euclidean distance as one example (Carson et al., 2026). A comparative study reports that the tested TensorFlow operators exhibit more floating-point errors than their PyTorch counterparts when the implementations omit these conversions (Wen et al., 2025).

Numerical stability of deep-learning operators has been studied through deterministic and probabilistic error analysis (Budzinskiy et al., 2026; Beuzeville et al., 2026; Arar et al., 2025), precision tuning (Ferro et al., 2022; Ioualalen and Martel, 2019; Lauter and Volkova, 2020), stochastic-arithmetic experiments (Faraone and Leong, 2019; Pepe et al., 2026), and fixed-point or quantization methods (Ben Khalifa and Martel, 2024; Lohar et al., 2023; Gernigon et al., 2024). These approaches establish important error bounds or evaluate numerical variability, but automated operator-level localization of the source of accuracy loss remains limited. Because stability can depend on both the algorithm and its data, exhaustive analysis may be costly in practice. Understanding how numerical errors propagate through deep networks and affect training is therefore important to both academia and industry.

Table 1. Comparison of floating-point types. Here $p$ is the precision, including the implicit leading significand bit for normal numbers, and the unit roundoff is $u=2^{-p}$.

| Floating-Point Type | Total Bits | Exponent Bits ($e$) | Significand Bits ($p$) | Unit Roundoff                        | Decimal Significant Digits |
| ------------------- | ---------- | ------------------- | ---------------------- | ------------------------------------ | -------------------------- |
| BF16                | 16         | 8                   | 8                      | $2^{-8}\approx 3.91\times 10^{-3}$   | $\approx 2.41$             |
| FP16                | 16         | 5                   | 11                     | $2^{-11}\approx 4.88\times 10^{-4}$  | $\approx 3.31$             |
| TF32                | 19         | 8                   | 11                     | $2^{-11}\approx 4.88\times 10^{-4}$  | $\approx 3.31$             |
| FP32                | 32         | 8                   | 24                     | $2^{-24}\approx 5.96\times 10^{-8}$  | $\approx 7.22$             |
| FP64                | 64         | 11                  | 53                     | $2^{-53}\approx 1.11\times 10^{-16}$ | $\approx 15.95$            |

Numerical validation plays an important role in scientific computing by assessing the reliability of specific finite-precision computations. CESTAC, introduced by Vignes and La Porte (Vignes and La Porte, 1974) and subsequently developed as stochastic arithmetic (Vignes, 1993), can identify instability sources such as severe cancellation and unstable branching when its stochastic samples are evaluated synchronously. Internally, CESTAC estimates the reliability of floating-point results from synchronous stochastic executions with directed rounding. Existing implementations such as CADNA primarily expose overloaded scalar types for C, C++, and Fortran, but it does not natively instrument Python tensor operators, accelerator-resident tensors, or automatic-differentiation graphs. As an Alternative approach, Monte Carlo Arithmetic instead provides an asynchronous variability analysis across repeated executions (Parker, 1997), but it does not directly attribute instability sources. The resulting diagnostics can guide algorithm reformulation and improve the reliability of the final computation.

In this paper, we present the framework `noisefloat` that integrates stochastic numerical validation with deep learning auto-differentiation frameworks. Internally, the framework examines the numerical stability through overloaded values, wrapped operators, and user-defined instrumentation boundaries. In detail, `noisefloat` implements arithmetic-level instrumentation with CESTAC-style stochastic propagation on supported exposed operations. The framework records significant-digit estimates by operator and iteration during training, validation, or inference on CPUs and GPUs. Users select the execution phase, instrumentation granularity, and whether the straight-through estimator is enabled. To the best of our knowledge, this is among the first frameworks to incorporate CESTAC-inspired stochastic numerical validation into deep-learning training and inference. This integration is nontrivial since directly applying instruction-level CESTAC throughout deep-learning operators would replicate stochastic samples through large tensor graphs–incurring substantial runtime and memory overhead, and introduce randomized quantization steps that are not differentiable in the usual automatic-differentiation sense. Therefore, the framework combines synchronized stochastic representatives with a straight-through estimator for gradient-based training, and treats GEMM operators through a data-perturbation approximation when their stochastic inputs are insufficiently separated, following the trusted-operator rationale of stochastic validation for dense linear algebra.

Our contributions are summarized as follows:

- •

We develop a Python stochastic-validation tool that integrates with modern deep-learning training and inference. It batches multiple stochastic representatives within one instrumented forward evaluation and monitors selected operators over training and inference iterations. To the best of our knowledge, this is the first work on CESTAC Python library and first framework that integrates CESTAC idea in Python deep learning deployments for numerical stochastic validation.

- •

Our developed method and tools enable efficient automated detection and localization of numerical instabilities in deep learning operators, offering insights into the development of numerically stable computing kernels, which are particularly critical for efficient deep learning deployment.

- •

We provide an empirical study of deep learning operators and case studies on controlled pathological operators based on our developed framework. The results indicate how unstable operators affect training, in which situations their significant digits will fluctuate, and how.

Our work contributes to a framework for understanding numerical reliability of numerical computation in scientific computing and deep learning, enabling automated numerical stability detection and offering valuable insights into designing numerically stable and robust numerical algorithms and neural architectures.

The remainder of the paper is organized as follows: Section 2 reviews prior work on numerical validation, stochastic arithmetic, and numerical reliability in deep learning. Section 3 formulates our approach and software framework. Specifically, we describe our methodology and explain how we incorporate stochastic validation into numerical-stability detection for deep-learning operators. Section 4 first validates the framework on stable and unstable numerical computations, then examines representative deep-learning operators, and finally evaluates the method on end-to-end deep-learning tasks. The final section concludes the paper and outlines future work.

## 2. Related Work

We review work on numerical validation and stability analysis in deep learning, including approaches closely related to the stochastic operator analysis proposed here. Although automated numerical validation at the level of deep-learning operators remains limited, numerical validation has a substantial history in scientific computing. We therefore focus on the studies and software most relevant to our formulation.

The probabilistic method for numerical validation relies on repeated computation, either with different rounding modes or data perturbation. The CESTAC assumes that the digits common to the results obtained under all rounding modes are significant. DSA (Vignes, 2004), the subsequent work of CESTAC method, the notion of computational zero, and discrete stochastic relations. This framework enables the monitoring of scientific computations, the detection of numerical instabilities, and the verification of the underlying assumptions, thereby enhancing the robustness and reliability of numerical results. Similarly to CESTAC, Monte Carlo Arithmetic (MCA) (Parker et al., 2000), is capable of tracking the rounding error at runtime via the randomization. MCA collects a few trials of computations so that the numerical computations become a Monte Carlo simulation, where the statistics on the effect of rounding errors are obtained. The CADNA (Jézéquel and Chesneaux, 2008) and Verificarlo (Denis et al., 2015) serve as high-performance tools for the implementation of DSA and MCA.

In the area of deep learning, mixed-precision computing (Micikevicius et al., 2018) is widely adopted and is receiving increasing attention in academia and industry. How to design numerically stable kernels and operators requires both theoretical and engineering insights. (Wen et al., 2025) systematically investigates precision casting in the implementation of deep learning operators. Rather than focusing on model architectures or mixed-precision training strategies, the paper examines how the deep learning frameworks internally change the precision of selected floating-point computations to improve numerical stability. Fuzzy PyTorch (Pepe et al., 2026) enables numerical variability in deep learnin models by integrating stochastic arithmetic into PyTorch through Probabilistic Rounding interfacing with Verificarlo (Denis et al., 2015). However, it is limited to CPU implementation, which restricts its scalability. (Wen et al., 2025) investigates the precision cast inside the deep learning operators in the deep learning framework of both Tensorflow and PyTorch. The correctness of numerical computations often relies on the algorithm’s inherent stability rather than careful error analysis.

The software framework proposed in this paper closes this integration gap by representing numerical values and tensors as stochastic samples and by lifting arithmetic and neural-network operators to act sample-wise on these samples. It works as a runtime transformation of scalars, arrays, and tensor operators rather than by intercepting the hardware rounding mode.

## 3. Automated Numerical Stability Analysis of Deep Learning Operators

This section formulates `noisefloat` as a runtime program transformation for numerical-stability analysis of deep-learning software. The object of analysis is not an isolated floating-point expression only, but a typed tensor program whose nodes include scalar arithmetic, array operations, and neural-network operators such as linear maps, convolutions, normalizations, activations, attention, recurrent layers, reductions, and losses. The goal is to estimate, during training or inference, how many significant digits remain reliable at the outputs of selected operators and to expose these estimates through structured software diagnostics. Randomized directed rounding is applied at the instrumentation boundaries defined below. Consequently, the interpretation of the diagnostics depends on whether arithmetic-level or operator-boundary instrumentation is selected.

We model a numerical program as a typed computational graph $\mathcal{P}=(\mathcal{G},\Theta)$, where $\mathcal{G}=(\mathcal{V},\mathcal{E})$, $\mathcal{V}$ is the set of operation nodes, and $\mathcal{E}$ is the set of data-dependency edges. Each node $v\in\mathcal{V}$ denotes a scalar arithmetic operation, an array operation, or a neural-network operator, and $\Theta$ denotes immutable program state such as learned parameters and buffers. For every node $v$, $\mathcal{X}_{v}$ denotes the typed value space associated with its output. The node is associated with an operator

$$
f_{v}:\mathcal{X}_{u_{1}}\times\cdots\times\mathcal{X}_{u_{m}}\times\Theta_{v}\rightarrow\mathcal{X}_{v}, \tag{1}
$$

where $u_{1},\ldots,u_{m}$ are predecessor nodes in the graph and $\Theta_{v}$ is the state used by node $v$. The deterministic execution computes

$$
x_{v}=f_{v}(x_{u_{1}},\ldots,x_{u_{m}};\Theta_{v}). \tag{2}
$$

The stochastic program transformation implemented by `noisefloat` maps $\mathcal{P}$ to a transformed program

$$
\mathcal{T}_{s,Q}(\mathcal{P}), \tag{3}
$$

where $s$ is the number of stochastic samples and $Q$ is a backend-native software quantizer. Each deterministic value $x_{v}$ is replaced by a stochastic state $X_{v}=(x_{v}^{(1)},\ldots,x_{v}^{(s)})$ and selected operators are lifted sample-wise. The transformed graph preserves the dependency structure of $\mathcal{G}$ but replaces each selected node $v$ by a lifted operator $\widehat{f}_{v}$, in other words, the structure of the original program is preserved while numerical-reliability reports is attached to chosen operators and iterations.

The design is governed by four principles. First, stochastic quantization must be backend-native so that NumPy arrays, PyTorch tensors, JAX arrays, and TensorFlow tensors remain in their original execution ecosystem. Second, the differentiable tensor path must coexist with automatic differentiation through a straight-through estimator. Third, diagnostics must be reported at the level of deep-learning operators, because this is the level at which developers decide whether to reformulate, replace, or precision-cast a component. Fourth, the same instrumentation must be usable during training, validation, and inference, so that numerical reliability can be tracked over iterations. Figure 1 summarizes this formulation.

User numerical or neural-network program scalar, tensor, operator graph

Stochastic representation $X=(x^{(1)},\ldots,x^{(s)})$

Operator-boundary lifting evaluate each sample through backend operator

Full/arithmetic CESTAC mode propagate `NFloatTensor` through exposed primitives

GEMM-like trusted operator use data perturbation if sample separation $<\eta$

Backend-native stochastic quantization $Q_{r}$ after selected operator output

Representative value $\overline{Y}=s^{-1}\sum_{i}y^{(i)}$

Significant-digit field $D_{Y}=C_{\overline{Y}}$

Structured diagnostics `KernelReport, iteration tracker, optional source counters`

`NFloat`/`NFloatTensor`

efficient graph-aligned analysis

finer PyTorch-visible arithmetic propagation

used over training, validation,

and inference iterations

Figure 1. Overview of the `noisefloat` framework. A deterministic scalar or tensor value is represented by a tuple of stochastic samples, and selected deep-learning operators are lifted sample-wise. The full arithmetic mode propagates stochastic tensors through supported PyTorch-visible primitives. A “trusted GEMM-like operator” is a backend matrix multiplication, linear map, or convolution whose internal multiply-add operations are not instrumented. The method instead uses the input-perturbation safeguard defined in Eq. (16). Reports record operator-level significant digits and optional instability-source diagnostics.

Thus, the instrumentation boundary is explicit. Overloaded scalar values apply randomized directed rounding after each supported Python-visible arithmetic operation. Deep-learning wrappers, by contrast, may either round only the output of a selected neural-network operator or use the arithmetic-level path to propagate stochastic values through supported PyTorch-visible primitives. Operations fused inside a vendor kernel remain outside instruction-level instrumentation. Therefore, the framework should be interpreted as CESTAC-inspired rather than as a complete instruction-level implementation of CESTAC: it follows CESTAC-style synchronous stochastic propagation for supported exposed operations, while GEMM-like backend kernels are handled as trusted operators through the operator-level data-perturbation approximation described below.

### 3.1. Stochastic Representation and Operator Lifting

The Control and Stochastic Estimation of Rounding Errors (CESTAC) method (Vignes and La Porte, 1974; Vignes, 1993) estimates the effect of rounding errors by executing a computation over several synchronous stochastic realizations. Let $x$ denote the deterministic value represented by a floating-point scalar, vector, matrix, or tensor. The framework associates with $x$ a stochastic representation

$$
X=\left(x^{(1)},x^{(2)},\ldots,x^{(s)}\right), \tag{4}
$$

where $s$ is the number of stochastic samples. Following the standard CADNA setting, the default value is $s=3$, although the implementation exposes this as a configuration parameter.

Let $z$ be an exact intermediate result, and let $z^{-}$ and $z^{+}$ be the adjacent representable values of the simulated format that bracket it. We write $Q_{r}(z)$ for software quantization with randomized directed rounding: each stochastic realization evaluates an arithmetic operation under a randomly selected upward or downward directed rounding mode. This CESTAC rule is distinct from conventional stochastic rounding, which selects $z^{-}$ and $z^{+}$ with probabilities proportional to their relative distances from $z$. The implementation emulates the directed-rounding outcomes with backend tensor operations rather than repeatedly changing the hardware rounding mode.

For an $m$-ary arithmetic operation or numerical operator $f$, the lifted stochastic operator is defined sample-wise as

$$
\widehat{f}(X_{1},\ldots,X_{m})=\left(Q_{r}\!\left(f\left(x_{1}^{(i)},\ldots,x_{m}^{(i)}\right)\right)\right)_{i=1}^{s}. \tag{5}
$$

The synchronous evaluation first computes the $i$th representative of every operand and the corresponding output and then proceeds to representative $i+1$. This preserves sample correspondence across the graph and lets output dispersion reflect the rounding sensitivity of the executed computation. For scalar arithmetic, the lifting applies to supported Python-visible operations such as addition, subtraction, multiplication, division, power, and selected mathematical functions, with rounding after each exposed arithmetic operation. For tensor computations, two interpretations are distinguished. Arithmetic-level instrumentation applies the rule after each supported PyTorch-visible primitive. Operator-boundary instrumentation evaluates an entire backend operator independently for each stochastic sample and quantizes only its output. It is therefore an operator-level approximation and does not support instruction-level CESTAC claims or counts for arithmetic hidden inside the backend kernel.

For a stochastic output $Y=(y^{(1)},\ldots,y^{(s)})$, the representative value is the sample mean

$$
\overline{Y}=\frac{1}{s}\sum_{i=1}^{s}y^{(i)}. \tag{6}
$$

The sample spread estimates the numerical uncertainty. Let

$$
\sigma_{Y}=\sqrt{\frac{1}{s-1}\sum_{i=1}^{s}\left(y^{(i)}-\overline{Y}\right)^{2}} \tag{7}
$$

be the sample standard deviation. The estimated number of significant decimal digits is given by

$$
C_{\overline{Y}}=\log_{10}\left(\frac{\sqrt{s}\,|\overline{Y}|}{\tau_{\beta}\sigma_{Y}}\right), \tag{8}
$$

where $\tau_{\beta}$ is the Student $t$ critical value with $s-1$ degrees of freedom at the configured confidence level. For tensor outputs, this equation is applied elementwise, yielding a digit field

$$
D_{Y}=C_{\overline{Y}}\in\mathbb{R}^{\operatorname{shape}(Y)}. \tag{9}
$$

⬇

from noisefloat import NFloat, configure

from noisefloat import clear_diagnostics, get_diagnostics_summary

configure(

backend="numpy",

exp_bits=11,

sig_bits=52,

n_samples=3,

random_state=42,

diagnostics_level="summary",

)

clear_diagnostics()

x = NFloat(10864.0)

y = NFloat(18817.0)

p = 9.0 * x**4 - y**4 + 2.0 * y**2

print(p.value) # representative sample mean

print(p.digits) # estimated significant digits

print(get_diagnostics_summary())

Figure 2. Minimal scalar `NFloat` example for stochastic arithmetic and diagnostic source counting.

The implementation follows robust conventions for exceptional cases: identical samples are treated as fully stable up to the implementation cap on reported digits. A zero mean with nonzero spread is treated as numerical noise. Samples containing NaN or infinity are reported with zero significant digits. These conventions support automated diagnostics and avoid interpreting nonfinite or purely noisy quantities as reliable numerical results.

The scalar interface in Figure 2 is the minimal executable form of this transformation. The user configures the simulated format, replaces ordinary floating-point inputs by `NFloat` values, and obtains both a representative value and a CESTAC-style digit estimate. When diagnostics are enabled, the same execution also updates aggregate counters for numerical instabilities.

For arithmetic-level instrumentation, the method also records source-attribution counters patterned after CADNA. Each counter is incremented when an exposed operation satisfies the corresponding instability test: loss of accuracy due to cancellation, unstable branching, unstable division, unstable multiplication, unstable power, intrinsic-function instability, or a mathematical anomaly such as NaN or infinity. These counters attribute events only at operations intercepted by the software and do not describe arithmetic hidden inside backend kernels. NumPy and PyTorch examples and their outputs are shown in Figures 3 and 4.

⬇

def hilbert_determinant() -> np.float32:

n = 11

a = [

[np.float32(1.0) / np.float32(i + j + 1.0)

for j in range(n)]

for i in range(n)

]

det = np.float32(1.0)

for i in range(n - 1):

det = det * a[i][i]

aux = np.float32(1.0) / a[i][i]

for j in range(i + 1, n):

a[i][j] = a[i][j] * aux

for j in range(i + 1, n):

aux = a[j][i]

for k in range(i + 1, n):

a[j][k] = (

a[j][k]

- aux * a[i][k]

)

det = det * a[n - 1][n - 1]

return det

⬇

def hilbert_determinant_nfloat():

n = 11

a = [

[NFloat(1.0 / (i + j + 1.0))

for j in range(n)]

for i in range(n)

]

det = NFloat(1.0)

for i in range(n - 1):

det = det * a[i][i]

aux = 1.0 / a[i][i]

for j in range(i + 1, n):

a[i][j] = a[i][j] * aux

for j in range(i + 1, n):

aux = a[j][i]

for k in range(i + 1, n):

a[j][k] = (

a[j][k]

- aux * a[i][k]

)

det = det * a[n - 1][n - 1]

return det

⬇

Pivot number 1 = 9.999999602636E-01 digits=6.466

Pivot number 2 = 8.333335071802E-02 digits=5.930

Pivot number 3 = 5.555580214908E-03 digits=4.649

Pivot number 4 = 3.571556784057E-04 digits=3.696

Pivot number 5 = 2.266229845797E-05 digits=2.241

Pivot number 6 = 1.380530610125E-06 digits=0.554

Pivot number 7 = @.0

Pivot number 8 = @.0

Pivot number 9 = @.0

Pivot number 10 = @.0

Pivot number 11 = @.0

Determinant = @.0

⬇

Example: Hilbert determinant

Precision: single

Repeats: 3

Deterministic mean: 1.856873e-04 s

NFloat mean : 2.087731e-01 s

Overhead : 1124.326x

Detected sources:

4 unstable divisions

44 unstable multiplications

Figure 3. Hilbert determinant diagnostic under stochastic single precision. The two code fragments show the same Gaussian-elimination recurrence on the Hilbert matrix: the left fragment uses NumPy single-precision scalar arithmetic with deterministic round-to-nearest, whereas the right fragment replaces scalar values by `NFloat` stochastic variables. Global configuration and output-formatting helpers are omitted from the code fragment. The excerpted output is taken from the verification script run with three FP32 stochastic samples. The stochastic execution exposes the progressive loss of significant digits in the pivots and reports the determinant as numerically unreliable. The timing block reports mean runtime over three repeats and compares the single-precision deterministic baseline with the instrumented `NFloat` execution.

⬇

def tdet(value: float | int) -> torch.Tensor:

return torch.tensor(value,

dtype=torch.float32)

def hilbert_determinant_th() -> torch.float32:

n = 11

a = [[tdet(1.0 / (i + j + 1.0)) for j in range(n)] for i in range(n)]

det = tdet(1.0)

for i in range(n - 1):

det = det * a[i][i]

aux = 1.0 / a[i][i]

for j in range(i + 1, n):

a[i][j] = a[i][j] * aux

for j in range(i + 1, n):

aux = a[j][i]

for k in range(i + 1, n):

a[j][k] = a[j][k] - aux * a[i][k]

det = det * a[n - 1][n - 1]

return det

⬇

def nf(value: float | int) -> NFloat:

return NFloat(torch.tensor(value, dtype=torch.float32))

def hilbert_determinant_th_nfloat() -> NFloat:

n = 11

a = [[nf(1.0 / (i + j + 1.0)) for j in range(n)] for i in range(n)]

det = nf(1.0)

for i in range(n - 1):

det = det * a[i][i]

aux = 1.0 / a[i][i]

for j in range(i + 1, n):

a[i][j] = a[i][j] * aux

for j in range(i + 1, n):

aux = a[j][i]

for k in range(i + 1, n):

a[j][k] = a[j][k] - aux * a[i][k]

det = det * a[n - 1][n - 1]

return det

⬇

Pivot number 1 = 1.000000039736E+00 digits=6.466

Pivot number 2 = 8.333325137695E-02 digits=5.611

Pivot number 3 = 5.555567486833E-03 digits=4.708

Pivot number 4 = 3.572066101090E-04 digits=3.656

Pivot number 5 = 2.269889409945E-05 digits=2.008

Pivot number 6 = 1.311535053598E-06 digits=0.732

Pivot number 7 = @.0

Pivot number 8 = @.0

Pivot number 9 = @.0

Pivot number 10 = @.0

Pivot number 11 = @.0

Determinant = @.0

⬇

Example: Hilbert determinant

Precision: single

Repeats: 3

Deterministic mean: 7.840321e-03 s

NFloat mean : 1.000234e+00 s

Overhead : 127.576x

Detected sources:

4 unstable divisions

44 unstable multiplications

Figure 4. Hilbert determinant diagnostic under stochastic single precision. The two code fragments show the same Gaussian-elimination recurrence on the Hilbert matrix: the left fragment uses PyTorch single-precision scalar arithmetic with deterministic round-to-nearest, whereas the right fragment replaces scalar values by `NFloat` stochastic variables backended by PyTorch. Global configuration and output-formatting helpers are omitted from the code fragment. The excerpted output is taken from the verification script run with three FP32 stochastic samples. The stochastic execution exposes the progressive loss of significant digits in the pivots and reports the determinant as numerically unreliable. The timing block reports mean runtime over three repeats and compares the single-precision deterministic baseline with the instrumented `NFloat` execution.

### 3.2. Backend-Native Stochastic Quantization

The quantizer in `noisefloat` is parameterized by the backend, exponent bits, significand bits, number of stochastic samples, random seed, confidence level, diagnostics configuration, and reporting detail. The public configuration object exposes these parameters through `configure` and `get_config`, with relevant fields including `backend`, `exp_bits`, `sig_bits`, `n_samples`, `random_state`, `confidence`, `trace`, `digits_threshold`, `zero_digits_threshold`, `diagnostics_level`, `kernel_report_detail`, and thresholds used for cancellation and data perturbation.

Several of these parameters are also runtime-overhead controls. Setting `diagnostics_level="off"` disables CADNA-style source attribution counters, whereas `"summary"` retains only aggregate source-of-instability counts, and `"detailed"`, or equivalently `trace=True`, stores per-operation diagnostic events and is therefore more expensive. Similarly, `kernel_report_detail="summary"` stores only scalar report fields and tensor shapes, whereas `"full"` stores sample tensors, representative values, and digit arrays inside each report. The verification examples use `diagnostics_level="summary"` because their purpose is to compare source-of-instability summaries with CADNA C. By contrast, deep-learning training experiments primarily analyze operator significant digits over iterations, so they are intended to run with `trace=False`, `diagnostics_level="off"` unless source attribution is explicitly needed, and `kernel_report_detail="summary"`. This reduces logging and memory traffic, although the dominant computational overhead remains the stochastic sample count $s$, the selected instrumentation granularity, and any arithmetic-level propagation inside neural-network operators.

Unlike CADNA implementations that change the floating-point unit rounding mode, `noisefloat` emulates quantization elementwise with backend array operations. For each array element, the software determines the two representable endpoints of the configured format, selects the endpoint associated with the sampled directed-rounding mode, and reconstructs an array of the original backend type. The available abstractions are `NumpyBackend`, `TorchBackend`, `JaxBackend`, and `TensorFlowBackend`, accessed through `BackendOps` and `get_backend`. NumPy arrays, PyTorch tensors, JAX arrays, and TensorFlow tensors therefore remain in their respective ecosystems during quantization. The PyTorch path uses device-specific random generators, allowing randomized rounding on CPU or CUDA tensors without changing the global hardware rounding mode. Public statistics are exposed in NumPy-compatible form where appropriate, while neural-network tensor representatives remain backend tensors.

⬇

from noisefloat import configure, get_config

configure(

backend="torch", # "numpy" | "torch" | "jax" | "tensorflow"

exp_bits=8, # exponent bits of the simulated format

sig_bits=23, # significand bits of the simulated format

n_samples=3, # stochastic samples per logical value

random_state=42, # reproducible stochastic rounding

confidence=0.95, # Student-t confidence level

diagnostics_level="off", # enable "summary"/"detailed" for source attribution

kernel_report_detail="summary",

)

cfg = get_config(); print(cfg.n_samples)

Figure 5. Configuration example for selecting backend-native stochastic quantization parameters.

Mathematical functions such as `sqrt`, `exp`, `log`, `where`, `dot`, `matmul`, `sum`, `mean`, and `norm` dispatch through the backend abstraction. User-defined numerical operators can be lifted through the same sample-wise principle by applying a function independently to each stochastic sample and quantizing the resulting sample batch.

### 3.3. Automatic Differentiation and Straight-Through Estimation

Gradient-based training requires stochastic quantization to coexist with automatic differentiation. The differentiable variant, `NFloatSTE`, uses the same stochastic quantization in the forward pass,

$$
Y=Q_{r}(X), \tag{10}
$$

but approximates the derivative of quantization by the identity map in the backward pass,

$$
\frac{\partial Q_{r}(x)}{\partial x}\approx I. \tag{11}
$$

Equivalently, for a scalar loss $\mathcal{L}$, the backward pass uses

$$
\frac{\partial\mathcal{L}}{\partial x}\approx\frac{\partial\mathcal{L}}{\partial Q_{r}(x)}. \tag{12}
$$

The identity straight-through estimator is a biased surrogate rather than the derivative of quantization, but it is widely used to train networks containing discrete or quantized operations because it preserves a usable gradient path (Bengio et al., 2013). Here it is used only as a compatibility mechanism for an instrumented forward pass, but it does not certify the correctness of the resulting gradient. The implementation provides backend-specific paths where the framework supports them: PyTorch uses `torch.autograd.Function`, JAX uses custom vector-Jacobian products, and TensorFlow uses `tf.custom_gradient`. NumPy supports stochastic arithmetic and diagnostics but has no native automatic-differentiation path.

The reported significant digits describe stochastic forward values at selected operators, whereas gradients are propagated through the host autodiff system’s surrogate. In the experiments reported here, parameter optimization and task-loss computation remain on the original deterministic path, while a synchronized shadow model performs the stochastic diagnostic pass, as specified in Eq. (27). Thus, the loss algorithm that determines the optimizer update is unchanged.

### 3.4. Neural-Network Operator Instrumentation

The deep-learning interface treats layers and functions as graph-level operators. Instrumentation is enabled by replacing a layer with its `NFloat`-prefixed wrapper or decorating a function with `nfloat_operator`. These wrappers are available for linear layers, convolutions, RNN/GRU/LSTM modules, activations, normalizations, pooling, softmax and log-softmax, embeddings, losses, multi-head attention, transformer layers, matrix multiplication, reductions, and user-defined operators. A wrapper does not imply that every machine instruction inside the backend kernel is randomly rounded. Operator-boundary wrappers quantize the operator output, whereas arithmetic-level wrappers intercept only the supported PyTorch-visible primitives described below. We use _operator_ for a mathematical or graph-level computation and _backend kernel_ for its low-level implementation. `KernelReport` and its `kernel_name` field retain “kernel” only for compatibility with the software API.

For an instrumented operator node $v$ and execution phase $p\in\{\text{training},\text{validation},\text{inference}\}$, the transformed execution computes

$$
X_{v}=\widehat{f}_{v}(X_{u_{1}},\ldots,X_{u_{m}};\Theta_{v}),\qquad\overline{x}_{v}=\operatorname{mean}_{s}(X_{v}),\qquad D_{v}=C_{\overline{x}_{v}}. \tag{13}
$$

A structured report can be viewed as a map

$$
\mathcal{R}(v,p,t)=\left(\operatorname{name}(v),p,t,\operatorname{avg}(D_{v}),\operatorname{min}(D_{v}),\operatorname{max}(D_{v}),\operatorname{stable}(D_{v}),\operatorname{meta}(v)\right), \tag{14}
$$

where $t$ denotes the current iteration and $\operatorname{meta}(v)$ records backend and shape metadata. Given a configured digit threshold $d_{\min}$, $\operatorname{stable}(D_{v})$ is true precisely when all reported digit values are finite, no exceptional value is present, and the selected aggregate digit statistic is at least $d_{\min}$. This report abstraction connects the stochastic computation to the engineering task of localizing unstable operators.

The standard PyTorch interface is built around `NFloatTensor`, `NFloatModule`, and layer wrappers such as `NFloatLinear`, `NFloatConv2d`, `NFloatLayerNorm`, `NFloatSoftmax`, `NFloatRNN`, `NFloatGRU`, `NFloatLSTM`, and `NFloatMultiheadAttention`. Each instrumented operator receives stochastic tensor inputs, evaluates each sample through the corresponding backend operator, stacks the outputs, applies stochastic quantization at the operator boundary, and returns an `NFloatTensor`. The representative tensor is the sample mean, exposed as `value`, while elementwise and aggregate significant digits are available through `digits`, `avg_digits`, and `min_digits`.

The arithmetic-level path uses `ArithmeticNFloatModule` and wrappers such as `ArithmeticNFloatLinear`, `ArithmeticNFloatLayerNorm`, `ArithmeticNFloatSoftmax`, `ArithmeticNFloatGRU`, `ArithmeticNFloatLSTM`, and `ArithmeticNFloatMultiheadAttention`. In this mode, `NFloatTensor` values propagate through supported Python-visible PyTorch primitives, so rounding is applied after exposed arithmetic operations, reductions, normalizations, recurrent operations, attention operations, and activations. The guarantee is limited to those intercepted primitives, whereas arithmetic fused within a backend kernel is not overloaded. GEMM-like backend kernels are treated as trusted operators and use the data-perturbation safeguard below when their stochastic operands are insufficiently separated. Thus, operator-boundary analysis provides graph-aligned localization, whereas arithmetic-level analysis provides finer but still Python-visible instrumentation.

More precisely, let $G(A,B)=AB$ denote a GEMM-like operator such as a matrix multiplication, linear layer, or convolution lowered to matrix multiplication. In the arithmetic-level mode, stochastic operands $A=(A^{(1)},\ldots,A^{(s)})$ and $B=(B^{(1)},\ldots,B^{(s)})$ are first tested for sample separation. For each tensor entry $j$, define

$$
\rho_{j}(A)=\frac{\operatorname{std}_{i}\!\left(A^{(i)}_{j}\right)}{\max\!\left(|\overline{A}_{j}|,\frac{1}{s}\sum_{i=1}^{s}|A^{(i)}_{j}|,\epsilon\right)}, \tag{15}
$$

with an analogous definition for $\rho_{j}(B)$. Here $\epsilon$ is a positive safeguard that prevents division by zero when both the sample mean and mean magnitude vanish. Given the configured threshold $\eta$—currently $\eta=2^{-p}$ by default for a simulated significand precision $p$—entries satisfying $\rho_{j}<\eta$ are considered insufficiently separated. For those entries, `noisefloat` applies a controlled perturbation

$$
\widetilde{A}^{(i)}_{j}=Q_{r}\!\left(A^{(i)}_{j}+\xi^{(i)}_{j}\,\eta\,\max\!\left(|\overline{A}_{j}|,\frac{1}{s}\sum_{k=1}^{s}|A^{(k)}_{j}|,\epsilon\right)\right),\qquad\xi^{(i)}_{j}\sim\mathcal{U}[-1,1], \tag{16}
$$

and leaves already separated entries unchanged. The GEMM-like operator is then evaluated sample-wise as

$$
\widehat{G}(A,B)=\left(Q_{r}\!\left(G(\widetilde{A}^{(i)},\widetilde{B}^{(i)})\right)\right)_{i=1}^{s}. \tag{17}
$$

This formulation preserves CESTAC propagation through the surrounding graph while treating the GEMM computation itself as a trusted backend operator under a data-perturbation safeguard. Deterministic parameters, such as ordinary learned weights, are broadcast across samples without perturbation, but users who require stochastic weights can pass them explicitly as `NFloatTensor` values.

##### Approximation induced by GEMM data perturbation. The GEMM safeguard follows data-perturbed numerical validation for dense linear algebra: a highly optimized matrix multiplication is treated as a trusted backward-stable operator, and variability is supplied through perturbed inputs rather than by replacing each internal multiply-add (Jézéquel et al., 2020; Jézéquel and Mary, 2024). This is not instruction-level CESTAC inside GEMM. The validity and perturbation amplitude required for probabilistic inner-product validation are analyzed by Jézéquel and Mary (Jézéquel and Mary, 2024), and we rely on that analysis rather than restating its results as new lemmas. Consequently, GEMM reports must be interpreted as operator-level, data-perturbation estimates whose reliability depends on the hypotheses of the cited analysis.

Following (Higham, 2002, Chp. 4), we have Lemma 1:

###### Lemma 1.

_Let $G(A,B)=AB$ and let $\widetilde{A}=A+\Delta A$ and $\widetilde{B}=B+\Delta B$. For any submultiplicative norm,_

$$
\left\|\widetilde{A}\widetilde{B}-AB\right\|\leq\|A\|\,\|\Delta B\|+\|\Delta A\|\,\|B\|+\|\Delta A\|\,\|\Delta B\|. \tag{18}
$$

_If $\|\Delta A\|\leq\eta\chi\_{A}\|A\|$ and $\|\Delta B\|\leq\eta\chi\_{B}\|B\|$, then, whenever $AB\neq 0$,_

$$
\frac{\left\|\widetilde{A}\widetilde{B}-AB\right\|}{\|AB\|}\leq\mu(A,B)\,\eta\left(\chi_{A}+\chi_{B}+\eta\chi_{A}\chi_{B}\right),\qquad\mu(A,B)=\frac{\|A\|\,\|B\|}{\|AB\|}. \tag{19}
$$

###### Proof.

Expanding the perturbed product gives

$$
\widetilde{A}\widetilde{B}-AB=A\Delta B+\Delta AB+\Delta A\Delta B.
$$

The triangle inequality and submultiplicativity give Eq. (18). Substituting the relative perturbation bounds for $\Delta A$ and $\Delta B$ and dividing by $\|AB\|$ gives Eq. (19). ∎

Lemma 1 gives a local interpretation of `data_perturbation_threshold`. With the default $\eta=2^{-p}$ for simulated significand precision $p$, the additional input perturbation is at the configured significand scale. Its output effect is small when the matrix product is well conditioned in the sense that $\mu(A,B)$ is moderate, and it can be amplified when the product itself is ill conditioned or cancellation dominated. This is the desired behavior for diagnostics: the perturbation should remain negligible for stable GEMM-like operators and become visible when the product is sensitive to small input changes.

The following bound is therefore used only to interpret the sensitivity of the CESTAC significant-digit estimator to the additive perturbation induced by the surrogate. It is not a replacement for the probabilistic validation theory of the underlying GEMM-like operator. The effect on the significant-digit estimator is given in Theorem 2

###### Theorem 2.

_Consider one scalar coordinate of an ideal stochastic GEMM output $Z=(z^{(1)},\ldots,z^{(s)})$ and the corresponding data-perturbed surrogate $\widetilde{Z}=Z+E$, where $E=(e^{(1)},\ldots,e^{(s)})$. Let $\overline{z}$ and $\sigma\_{Z}$ denote the sample mean and sample standard deviation of $Z$, and let $\overline{e}$ and $\sigma\_{E}$ be the corresponding quantities for $E$. If $|\overline{e}|<|\overline{z}|$ and $\sigma\_{E}<\sigma\_{Z}$, then the absolute change in the CESTAC digit estimate satisfies_

$$
\left|C_{\overline{\widetilde{Z}}}-C_{\overline{Z}}\right|\leq\log_{10}\frac{|\overline{z}|+|\overline{e}|}{|\overline{z}|-|\overline{e}|}+\log_{10}\frac{\sigma_{Z}+\sigma_{E}}{\sigma_{Z}-\sigma_{E}}. \tag{20}
$$

###### Proof.

The estimator in Eq. (8) differs between $Z$ and $\widetilde{Z}$ only through the absolute sample mean and the sample standard deviation, because the factors $\sqrt{s}$ and $\tau_{\beta}$ cancel. The mean satisfies $|\overline{z}+\overline{e}|\leq|\overline{z}|+|\overline{e}|$ and $|\overline{z}+\overline{e}|\geq|\overline{z}|-|\overline{e}|$. The sample standard deviation is the Euclidean norm of the centered sample vector divided by $\sqrt{s-1}$, hence it is Lipschitz with respect to sample perturbations: $|\sigma_{\widetilde{Z}}-\sigma_{Z}|\leq\sigma_{E}$. Therefore $\sigma_{Z}-\sigma_{E}\leq\sigma_{\widetilde{Z}}\leq\sigma_{Z}+\sigma_{E}$. Combining these upper and lower multiplicative bounds inside the base-10 logarithm yields Eq. (20). ∎

Theorem 2 clarifies when the GEMM surrogate has a small effect on the digit estimate that would be obtained from a finer stochastic treatment of the same scalar coordinate. If the perturbation contribution $E$ is small relative to both the representative signal $|\overline{z}|$ and the stochastic spread $\sigma_{Z}$, the digit estimate changes by only the two logarithmic terms in Eq. (20). If $\sigma_{Z}$ is nearly zero, the bound correctly becomes uninformative: the original samples have collapsed and the software intentionally injects significand-scale data perturbations to avoid reporting a spuriously deterministic GEMM output.

The preceding theorem is local to one GEMM-like output coordinate. In a neural-network graph, however, several individually backward-stable operators may be composed with nonlinear activations, normalizations, softmax, attention, or recurrent updates. The composition need not be backward stable as a whole: small perturbations introduced at one trusted GEMM-like operator can be amplified by later operators when the downstream map is ill conditioned or close to a nonsmooth regime. The following result makes this approximation gap explicit for the software strategy used in `noisefloat`.

We further investigate composition-level perturbation gap, and have Theorem 3.

###### Theorem 3.

_Consider one scalar output coordinate of an ideal arithmetic-level stochastic execution_

$$
Y=(y^{(1)},\ldots,y^{(s)})
$$

_and the corresponding execution_

$$
\widetilde{Y}=(\widetilde{y}^{(1)},\ldots,\widetilde{y}^{(s)})
$$

_in which a set $\mathcal{P}$ of GEMM-like operators is evaluated through the data-perturbed surrogate in Eq. (17). For sample $i$, let $\Delta\_{p}^{(i)}$ be the perturbation at the output of the trusted operator $p\in\mathcal{P}$ induced by the input perturbations in Eq. (16). Suppose that, along the segment joining the ideal and surrogate trajectories, the downstream subgraph from the output of $p$ to the selected scalar coordinate is locally $L\_{p}$-Lipschitz. Define_

$$
b_{i}=\sum_{p\in\mathcal{P}}L_{p}\,\|\Delta_{p}^{(i)}\|,\qquad\alpha=\frac{1}{s}\sum_{i=1}^{s}b_{i},\qquad\gamma=\left(\frac{1}{s-1}\sum_{i=1}^{s}b_{i}^{2}\right)^{1/2}. \tag{21}
$$

_Then the representative values satisfy_

$$
\left|\overline{\widetilde{Y}}-\overline{Y}\right|\leq\alpha. \tag{22}
$$

_Moreover, if $\alpha<|\overline{Y}|$ and $\gamma<\sigma\_{Y}$, where $\sigma\_{Y}$ is the sample standard deviation of $Y$, then the significant-digit estimates satisfy_

$$
\left|C_{\overline{\widetilde{Y}}}-C_{\overline{Y}}\right|\leq\log_{10}\frac{|\overline{Y}|+\alpha}{|\overline{Y}|-\alpha}+\log_{10}\frac{\sigma_{Y}+\gamma}{\sigma_{Y}-\gamma}. \tag{23}
$$

###### Proof.

Fix a stochastic sample $i$. Replace the trusted GEMM-like operators by their data-perturbed counterparts one at a time, in topological order. When the operator $p$ is replaced, all previous replacements are held fixed and the remaining downstream computation is the same in the two trajectories. By the assumed local Lipschitz property of that downstream map, the change in the selected scalar output coordinate caused by this replacement is at most $L_{p}\|\Delta_{p}^{(i)}\|$. Summing these changes by the triangle inequality gives

$$
|\widetilde{y}^{(i)}-y^{(i)}|\leq\sum_{p\in\mathcal{P}}L_{p}\|\Delta_{p}^{(i)}\|=b_{i}.
$$

Let $e^{(i)}=\widetilde{y}^{(i)}-y^{(i)}$. The representative gap is the mean of these sample perturbations, hence

$$
|\overline{\widetilde{Y}}-\overline{Y}|=|\overline{e}|\leq\frac{1}{s}\sum_{i=1}^{s}|e^{(i)}|\leq\alpha.
$$

The sample standard deviation of $E=(e^{(1)},\ldots,e^{(s)})$ satisfies

$$
\sigma_{E}^{2}=\frac{1}{s-1}\sum_{i=1}^{s}(e^{(i)}-\overline{e})^{2}\leq\frac{1}{s-1}\sum_{i=1}^{s}(e^{(i)})^{2}\leq\frac{1}{s-1}\sum_{i=1}^{s}b_{i}^{2}=\gamma^{2},
$$

because the sample mean minimizes the sum of squared deviations. Applying Theorem 2 with $|\overline{e}|\leq\alpha$ and $\sigma_{E}\leq\gamma$ yields Eq. (23). ∎

Theorem 3 separates two sources of error in the approximation. The factors $\|\Delta_{p}^{(i)}\|$ are controlled by the configured perturbation amplitude and by the local magnitude of the GEMM inputs, whereas the factors $L_{p}$ describe the sensitivity of the downstream composition. Thus, even when each trusted GEMM-like operator is backward stable, the overall graph can still produce a large approximation gap if a later normalization, softmax, attention, or recurrent update amplifies the perturbation. Conversely, when the downstream maps are well conditioned and the perturbations remain small relative to both the representative signal and the stochastic spread, the data-perturbed surrogate has a provably small effect on both the representative value and the significant-digit estimate. This is the regime in which the software reports should be interpreted as efficient operator-level approximations of a finer stochastic propagation. Outside this regime, large or unstable digit reports are themselves a diagnostic signal that the chosen composition is numerically sensitive.

⬇

import torch

from noisefloat import configure

from noisefloat.nn import NFloatLinear, NFloatReLU, NFloatTensor

from noisefloat.nn import get_kernel_reports

configure(backend="torch", n_samples=3, random_state=42)

model = torch.nn.Sequential(

NFloatLinear(10, 32),

NFloatReLU(),

NFloatLinear(32, 2),

)

x = NFloatTensor(torch.randn(8, 10, dtype=torch.float64))

out = model(x)

print(out.value) # representative mean tensor

print(out.digits) # element-wise significant digits

print(get_kernel_reports()[-1])

Figure 6. PyTorch neural-network wrapper example showing representative tensors, digit fields, and operator reports.

The data-perturbation path is therefore used only when stochastic GEMM inputs have insufficient sample separation. Its reports diagnose sensitivity of the trusted operator to the prescribed input perturbations, but they must not be interpreted as measurements of every rounding event inside the GEMM implementation.

### 3.5. Structured Diagnostics and Iteration-Level Tracking

Numerical-stability information is exposed as structured software reports. Each instrumented neural-network operator may emit a `KernelReport` containing the recorded operator name, execution phase, average/minimum/maximum significant digits, number of tensor elements, stability flag, backend metadata, and optional detailed tensors depending on `kernel_report_detail`. The reporting API includes `record_kernel`, `get_kernel_reports`, `clear_kernel_reports`, `print_kernel_report`, and `summary`. These reports make the numerical unit of analysis explicit: they allow a developer to identify which neural-network operators lose significant digits and whether the loss occurs in training, validation, or inference.

Iteration-level capture is provided by `NFloatIterationTracker`. The tracker runs within the `nfloat_analysis` context, which controls automatic conversion from floating tensors to stochastic tensors, optional STE rounding, report-name prefixes, execution mode, and user metadata. For an epoch $e$ and iteration $t$, the tracker records a multiset of reports

$$
\mathcal{H}_{e,t}=\{\mathcal{R}(v,p,t):v\in\mathcal{V}_{\mathrm{inst}}\}, \tag{24}
$$

where $\mathcal{V}_{\mathrm{inst}}$ is the set of instrumented operators reached during that execution. The exported trace is therefore a time series over operators,

$$
\left(\mathcal{H}_{0,0},\mathcal{H}_{0,1},\ldots,\mathcal{H}_{E,T_{E}}\right), \tag{25}
$$

which can be joined with task-level metrics such as loss, accuracy, token-level reliability, BLEU, or reconstruction error. This mechanism is designed for numerical debugging of long-running learning pipelines, where a single final accuracy or loss value is insufficient to localize instability.

⬇

import torch

from noisefloat.nn import NFloatIterationTracker

tracker = NFloatIterationTracker(task_name="classifier")

criterion = torch.nn.CrossEntropyLoss()

for epoch in range(num_epochs):

for step, (inputs, targets) in enumerate(loader):

optimizer.zero_grad()

logits = model(inputs) # ordinary training path

loss = criterion(logits, targets)

loss.backward()

optimizer.step()

with tracker.iteration(

epoch=epoch,

iteration=step,

split="train",

global_iteration=epoch * len(loader) + step,

use_ste=True,

metadata={"backend": "torch"},

):

nfloat_logits = nfloat_model(inputs)

_ = nfloat_logits.value # representative prediction

tracker.export("nfloat_trace")

Figure 7. Training-loop tracing example for collecting operator reports at each epoch and iteration.

Listing  shows the corresponding training-loop pattern. The original optimizer and deterministic loss remain in the user program, while the stochastic analysis context captures the reports emitted by wrapped operators at each iteration. This idiom is deliberately small: it demonstrates how numerical-stability instrumentation is added without restructuring the whole training pipeline.

### 3.6. Design Philosophy and Application Value

The method complements existing stochastic-arithmetic systems rather than replacing them. Its main distinction is software integration: CESTAC-style stochastic arithmetic is available directly inside Python numerical and tensor programs, through backend-native abstractions rather than external hardware rounding-mode control. The same conceptual transformation applies to NumPy, PyTorch, JAX, and TensorFlow. Differentiable backends can use the STE path to preserve compatibility with automatic differentiation. In addition, operator-level reports align the diagnostic output with the structure of modern deep-learning software.

The transformed program estimates the numerical reliability of the selected Python-visible operations and instrumented neural-network operators. It does not claim to reproduce every instruction-level rounding event inside vendor libraries, CUDA kernels, or fused backend implementations. Consequently, the diagnostic granularity is controlled by the chosen instrumentation boundary. This boundary is deliberate: it provides a practical level of localization for deep-learning developers while retaining a mathematically defined stochastic semantics for each selected operator.

This design is compositional. Predefined wrappers cover many common neural-network operators, and custom functions can be lifted with `NFloatOperator` or `nfloat_operator`. The reports can be aggregated over iterations to study how numerical reliability evolves during training or inference. The framework is therefore useful for detecting catastrophic cancellation, rounding-error amplification, loss of significant digits, and operator-level sensitivity under reduced or mixed precision. In practice, these diagnostics can guide decisions about where to use higher precision, where to apply stable reformulations, and where to replace or reconfigure numerically fragile neural-network operators.

## 4. Experimental Simulations

### 4.1. Experimental Setup

Our simulations were performed on a single computing node equipped with one NVIDIA A100 GPU (80 GB memory, configured as a `7g.80gb` MIG instance), eight CPU cores, and 64 GB of RAM. The deep-learning operator experiments use PyTorch 2.12.0 with CUDA 13.0. Unless stated otherwise, deterministic modules and image-valued inputs use FP32. For numerical analysis, a separate shadow model copies the current deterministic parameters and evaluates three synchronous stochastic representatives in FP32 precision at confidence level $0.95$. Random seeds control data ordering, model initialization, and randomized quantization. CUDA is selected when available, except where a separate CPU device is explicitly used to bound the memory footprint of stochastic analysis. In addition, the mathematical formulation in this section is self-contained.

In the numerical experiments, we simulate the `noisefloat` in five sessions. The first one examines examples of classical numerical computations and deep learning operators in a single pass. The second session conducts pathology study on the unstable learning operators in training and compare it with the stable one. The second and third sessions conduct pathology study to examine the practical task of training with controlled operator with injected numerical instabilities. The last two sessions separately examine the relationship between accuracy and independent deep learning operators on activations and normalization, respectively.

The deep-learning experiments separate parameter optimization from numerical instrumentation. Let $F_{\theta_{t}}$ denote the deterministic network at iteration $t$, $\mathcal{L}$ its task loss, and $\mathcal{U}$ the optimizer update. The training path computes

$$
\theta_{t+1}=\mathcal{U}\!\left(\theta_{t},\nabla_{\theta}\mathcal{L}(F_{\theta_{t}}(x_{t}),y_{t})\right). \tag{26}
$$

After this update, `NFloatShadowModel` copies both parameters and persistent buffers from the deterministic model into an arithmetic-level stochastic model $\widehat{F}_{\widetilde{\theta}_{t+1}}$ and evaluates a diagnostic forward pass,

$$
\widetilde{\theta}_{t+1}\leftarrow\theta_{t+1},\qquad Y_{t}=\widehat{F}_{\widetilde{\theta}_{t+1}}(X_{t}),\qquad X_{t}=(x_{t}^{(1)},x_{t}^{(2)},x_{t}^{(3)}). \tag{27}
$$

At every analysis point, the shadow state is therefore an exact copy of the latest deterministic state, and stochastic variability cannot alter the optimization trajectory. In the classification runners, deterministic batch accuracy comes from the pre-update training forward pass in Eq. (26), whereas representative accuracy and operator reports come from the post-update shadow pass in Eq. (27). Because the two accuracies use different parameter states, they are reported only as task monitors and are not interpreted as a rounding-error estimate. All operator digit estimates correspond to the synchronized post-update state. The arithmetic-level entry points set `noisefloat_NFLOAT_MODE=arithmetic`. Supported PyTorch-visible arithmetic, activations, normalizations, recurrent operations, and attention operations therefore follow the semantics in Section 3, while GEMM-like operations use Eq. (17). Detailed event tracing is disabled in these experiments.

### 4.2. Controlled Arithmetic and Operator Instability

This experiment is to verify the numerical stability of the numerical computations and common deep learning layers using our software. Its purpose is to test a falsifiable implication of the method: when two computations implement related tasks but one contains a known numerical hazard, the hazardous construction should exhibit lower CESTAC significant digits or a non-finite stochastic output. We consider two common mechanisms. For a subtraction $a-b$, the cancellation ratio

$$
\rho_{\ominus}(a,b)=\frac{|a-b|}{|a|+|b|} \tag{28}
$$

approaches zero when large, nearly equal operands produce a small residual. More generally, for a differentiable operator $f$, the local relative condition measure

$$
\kappa_{f}(x)=\frac{\|x\|\,\|J_{f}(x)\|}{\|f(x)\|} \tag{29}
$$

becomes large when a small perturbation of the input can induce a large relative perturbation of the output. The controlled cases below deliberately vary $\rho_{\ominus}$, $\kappa_{f}$, or the representability of an intermediate result while keeping the semantic task as close as possible.

##### Classical arithmetic controls.

The first component uses the NumPy backend and scalar operator overloading through `NFloat`, focusing on classical examples from numerical analysis. It evaluates stochastic variables in simulated FP32 and FP64 formats with $s=3$, confidence $0.95$, and seed 2026. Four cases compare a cancellation-prone expression $f^{\mathrm{u}}$ with an algebraically or intrinsically stabilized expression $f^{\mathrm{s}}$:

$$
f_{\exp}^{\mathrm{u}}(x) =\exp(x)-1, f_{\exp}^{\mathrm{s}}(x) =\operatorname{expm1}(x), x =10^{-11}, \tag{30}
$$

$$
f_{\sqrt{\phantom{x}}}^{\mathrm{u}}(x) =\sqrt{x+1}-\sqrt{x}, f_{\sqrt{\phantom{x}}}^{\mathrm{s}}(x) =\frac{1}{\sqrt{x+1}+\sqrt{x}}, x =10^{14}, \tag{31}
$$

$$
f_{\cos}^{\mathrm{u}}(x) =1-\cos(x), f_{\cos}^{\mathrm{s}}(x) =2\sin^{2}(x/2), x =10^{-6}, \tag{32}
$$

$$
f_{\mathrm{quad}}^{\mathrm{u}}(b) =\frac{-b-\sqrt{b^{2}-4}}{2}, f_{\mathrm{quad}}^{\mathrm{s}}(b) =\frac{2}{-b+\sqrt{b^{2}-4}}, b =-10^{6}. \tag{33}
$$

In Eqs. (30)–(33), the unstable form subtracts quantities whose leading digits agree, whereas the stable form avoids that subtraction or delegates it to a compensated intrinsic. The quadratic pair (33) computes the small root of $x^{2}+bx+1=0$, and the stable form follows from the Viète relation $x_{1}x_{2}=1$ (Goldberg, 1991).

The suite then increases structural conditioning. The orthogonal control evaluates a component of

$$
Q(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta\end{bmatrix},\qquad\theta=\frac{\pi}{4},\qquad\kappa_{2}(Q)=1. \tag{34}
$$

For the Hilbert case, $H\in\mathbb{R}^{12\times 12}$ is defined by

$$
H_{ij}=\frac{1}{i+j+1},\qquad b=H\mathbf{1},\qquad H\widehat{x}=b, \tag{35}
$$

with zero-based $i,j$ and Gaussian elimination without pivoting. The monitored component has exact value $x_{6}=1$. For the clustered Vandermonde case,

$$
V_{ij}=t_{i}^{j},\qquad t_{i}=0.99+\frac{0.02i}{7},\qquad b=Vc,\qquad c=(1,\ldots,8)^{\top}, \tag{36}
$$

and the monitored component is $c_{4}=5$. The tightly clustered nodes make the columns of $V$ nearly dependent, so elimination can amplify input and rounding perturbations. Finally, the Rump polynomial

$$
P(x,y)=9x^{4}-y^{4}+2y^{2} \tag{37}
$$

is evaluated at $(10864,18817)$ and $(1/3,2/3)$. The first input combines very large terms into the exact value one and is therefore cancellation dominated, whereas the second has the benign exact value $65/81$. These controls cover stable reformulation, cancellation, ill-conditioned linear algebra, and polynomial error amplification. For each case, the experiment records the representative value, stochastic spread, significant digits, deviation from the case-specific reference expression, and summary counts of diagnosed instability sources. The verification runner uses a six-digit stability criterion.

Table 2. Classical numerical-stability benchmark results under stochastic arithmetic. Each row reports the estimated number of significant digits for the corresponding formulation.

**(a) Single precision $(e,p)=(8,23)$**

| Case           | Variant                   | Type | Sig. digits |
| -------------- | ------------------------- | ---- | ----------- |
| expm1          | $\exp(x)-1$               | U    | 0.000       |
| expm1          | $\operatorname{expm1}(x)$ | S    | 6.905       |
| sqrt diff.     | $\sqrt{x+1}-\sqrt{x}$     | U    | 0.000       |
| sqrt diff.     | rationalized              | S    | 6.352       |
| $1-\cos(x)$    | direct                    | U    | 0.000       |
| $1-\cos(x)$    | $2\sin^{2}(x/2)$          | S    | 5.895       |
| quadratic root | direct formula            | U    | 0.000       |
| quadratic root | Vieta formula             | S    | 6.231       |
| orthogonal map | rotation                  | S    | 6.194       |
| Hilbert solve  | Gaussian, no pivot        | U    | 0.000       |
| Vandermonde    | clustered nodes, no pivot | U    | 0.000       |
| Rump $P_{1}$   | $P_{1}$                   | U    | 0.000       |
| Rump $P_{2}$   | $P_{2}$                   | S    | 6.973       |

**(b) Double precision $(e,p)=(11,52)$**

| Case           | Variant                   | Type | Sig. digits |
| -------------- | ------------------------- | ---- | ----------- |
| expm1          | $\exp(x)-1$               | U    | 4.196       |
| expm1          | $\operatorname{expm1}(x)$ | S    | 15.000      |
| sqrt diff.     | $\sqrt{x+1}-\sqrt{x}$     | U    | 0.781       |
| sqrt diff.     | rationalized              | S    | 14.973      |
| $1-\cos(x)$    | direct                    | U    | 2.773       |
| $1-\cos(x)$    | $2\sin^{2}(x/2)$          | S    | 14.638      |
| quadratic root | direct formula            | U    | 3.656       |
| quadratic root | Vieta formula             | S    | 14.978      |
| orthogonal map | rotation                  | S    | 14.787      |
| Hilbert solve  | Gaussian, no pivot        | U    | 0.142       |
| Vandermonde    | clustered nodes, no pivot | U    | 0.000       |
| Rump $P_{1}$   | $P_{1}$                   | U    | 0.000       |
| Rump $P_{2}$   | $P_{2}$                   | S    | 15.000      |

U denotes a cancellation-prone or ill-conditioned formulation, whereas S denotes its numerically stable or well-conditioned counterpart.

Table 2 shows that the examined numerical validity described by the significant digits behaves as intended. In the FP32 validation, every cancellation-prone or ill-conditioned formulation is reported with zero significant digits, whereas the stabilized counterparts retain approximately six to seven significant digits, approximately the same number of significant digits as FP32. In the FP64 validation, the stabilized formulations reach the estimator ceiling of roughly 15 digits, while the unstable formulations remain far below 6 digits. The Rump polynomial is especially diagnostic–the benign input $P(1/3,2/3)=65/81$ is stable, while the large-integer input loses all reliable digits. These results demonstrate the validity of our implementation while serving as a calibration check that the scalar stochastic-arithmetic path distinguishes algebraically equivalent but numerically different formulations.

##### Controlled neural-network operators.

The second component is examined with arithmetic-level stochastic-validation wrappers and constructs six matched stable/unstable pairs. Let

$$
Y_{g,v,r}=\widehat{f}_{g,v}\!\left(X_{g,v,r}\right),\qquad v\in\{\mathrm{s},\mathrm{u}\}, \tag{38}
$$

denote the stochastic output for operator group $g$, variant $v$, and trial $r$. The pairs are defined as follows.

_Linear transformation._ The stable map uses an orthogonal matrix obtained by QR factorization,

$$
y^{\mathrm{s}}=Qx,\qquad Q^{\top}Q=I,\qquad\kappa_{2}(Q)=1. \tag{39}
$$

The unstable map uses $w=(1,-1)$ and inputs $x=(M+\delta,M)^{\top}$, where $M=10^{8}$ and $\delta\in\{1,2,4\}$:

$$
y^{\mathrm{u}}=w^{\top}x=(M+\delta)-M=\delta,\qquad\rho_{\ominus}(M+\delta,M)\approx\frac{\delta}{2M}. \tag{40}
$$

The semantic operation remains a linear layer, but the second construction exposes a small signal through cancellation of two large activations.

_One-dimensional convolution._ For a moderate-amplitude sinusoidal signal with small additive noise and a local window $x_{j:j+2}$, the stable filter is the convex smoothing stencil

$$
h^{\mathrm{s}}=\left(\frac{1}{4},\frac{1}{2},\frac{1}{4}\right),\qquad y_{j}^{\mathrm{s}}=\frac{1}{4}x_{j}+\frac{1}{2}x_{j+1}+\frac{1}{4}x_{j+2}. \tag{41}
$$

The unstable filter is a first difference,

$$
h^{\mathrm{u}}=(1,-1),\qquad x_{j}=M+r_{j},\qquad y_{j}^{\mathrm{u}}=r_{j}-r_{j+1}, \tag{42}
$$

with $M=10^{8}$. The common offset is irrelevant in exact arithmetic but dominates the represented operands, so the convolution becomes a sequence of cancellation-prone subtractions.

_Layer normalization._ For feature dimension $d=32$, both variants compute

$$
\mu(x)=\frac{1}{d}\sum_{j=1}^{d}x_{j},\qquad\sigma^{2}(x)=\frac{1}{d}\sum_{j=1}^{d}(x_{j}-\mu)^{2},\qquad\operatorname{LN}_{\varepsilon}(x)_{j}=\frac{x_{j}-\mu}{\sqrt{\sigma^{2}+\varepsilon}}. \tag{43}
$$

The stable input has $x_{j}\sim\mathcal{N}(0,1)$ and $\varepsilon=10^{-5}$. The unstable input has

$$
x_{j}=1+2^{-22}\xi_{j},\qquad\xi_{j}\sim\mathcal{N}(0,1),\qquad\varepsilon=10^{-12}. \tag{44}
$$

Here, both $x_{j}-\mu$ and $\sigma^{2}$ are formed from nearly equal quantities, and perturbations are amplified approximately by $(\sigma^{2}+\varepsilon)^{-1/2}$.

_Softmax._ For logits $z\in\mathbb{R}^{d}$, the stable implementation uses translation invariance,

$$
p_{j}^{\mathrm{s}}=\frac{\exp(z_{j}-m)}{\sum_{k}\exp(z_{k}-m)},\qquad m=\max_{k}z_{k}, \tag{45}
$$

and the stable implementation of Log-Softmax uses translation invariance:

$$
\log p_{j}^{\mathrm{s}}=(z_{j}-m)-\log\left(\sum_{k}\exp(z_{k}-m)\right), \tag{46}
$$

whereas the naive implementation computes

$$
p_{j}^{\mathrm{u}}=\frac{\exp(z_{j})}{\sum_{k}\exp(z_{k})}. \tag{47}
$$

The logits lie near $10^{3}$. Equation (45) constrains the largest exponential to one, while Eq. (47) deliberately creates non-finite intermediate exponentials. This pair tests whether the instrumentation distinguishes algebraically equivalent formulations with different intermediate ranges.

_Scaled dot-product attention._ With one query $q$, two keys $k_{1},k_{2}$, opposing value vectors $v_{1},v_{2}$, and $d=4$, the operator is

$$
s_{j}=\frac{q^{\top}k_{j}}{\sqrt{d}},\qquad(p_{1},p_{2})=\operatorname{softmax}(s_{1},s_{2}),\qquad o=p_{1}v_{1}+p_{2}v_{2}. \tag{48}
$$

The stable input gives $(s_{1},s_{2})=(2,-2)$ and margin $m_{s}=4$. In the near-tie construction,

$$
q=(1,1,1,1),\quad k_{1}=q,\quad k_{2}=(1-2^{-28},1,1,1),\quad m_{u}=s_{1}-s_{2}=2^{-29}. \tag{49}
$$

The small score margin makes the probability allocation sensitive to rounding. Because $v_{1}$ and $v_{2}$ have opposing signs, a perturbation of the attention weights is not masked by similar values at the output.

_Reduction._ The stable reduction sums 256 positive values $a_{j}\in[1,2]$:

$$
S^{\mathrm{s}}=\sum_{j=1}^{256}a_{j}. \tag{50}
$$

The unstable reduction sums 256 alternating pairs,

$$
S^{\mathrm{u}}=\sum_{j=1}^{256}\left(M+(-M+1)\right)=256,\qquad M=10^{8}. \tag{51}
$$

Although the exact result is moderate, every pair recovers one by subtracting values of magnitude $10^{8}$, so summation order and rounding determine how much of that residual is retained.

We formulate detection objective as follows. Let $D_{g,v,r}^{\min}$ denote the minimum significant digits reported for the output of variant $v$. The matched-pair hypothesis is

$$
\Delta_{g,r}=D_{g,\mathrm{s},r}^{\min}-D_{g,\mathrm{u},r}^{\min}>0, \tag{52}
$$

with a non-finite unstable output interpreted as zero reliable digits. Independently of the paired gap, each case is classified by

$$
\widehat{u}_{g,v,r}=\mathbf{1}\!\left[D_{g,v,r}^{\min}<\gamma_{p}\;\lor\;\operatorname{nonfinite}(Y_{g,v,r})\right],\qquad\gamma_{23}=3,\quad\gamma_{52}=10, \tag{53}
$$

where $\widehat{u}_{g,v,r}=1$ denotes a detected unstable case. The default execution uses simulated FP32 and three trials with distinct random seeds. Alternatively, FP64 can be selected using the same runner. Detection accuracy, precision, and recall compare Eq. (53) with the construction labels. Equation (52) tests relative separation within an operator family, whereas Eq. (53) tests absolute detection under a precision-dependent digit threshold. The source label attached by this synthetic runner is auxiliary: it is inferred from the controlled construction and observed non-finiteness, while the significant-digit estimate remains the primary experimental endpoint.

Table 3. Arithmetic-level stochastic-validation results for deep-learning operators. Each row reports the average and minimum number of significant digits estimated for the corresponding operator.

**Single precision-like format ((e,p)=(8,23))**

| Category      | Operator                          | Type | Avg.  | Min.  |
| ------------- | --------------------------------- | ---- | ----- | ----- |
| softmax       | naive_softmax_overflow            | U    | 0.000 | 0.000 |
| softmax       | shifted_softmax_large_logits      | S    | 3.527 | 3.487 |
| softmax       | translation_invariant_log_softmax | S    | 3.666 | 3.620 |
| normalization | layernorm_regular_variance        | S    | 4.124 | 3.672 |
| normalization | layernorm_near_constant           | U    | 0.000 | 0.000 |
| attention     | attention_separated_logits        | S    | 6.466 | 6.257 |
| attention     | attention_near_tie_logits         | U    | 0.000 | 0.000 |
| convolution   | smooth_conv1d                     | S    | 6.363 | 6.225 |
| convolution   | difference_conv1d_large_signal    | U    | 0.000 | 0.000 |
| linear        | orthogonal_linear_map             | S    | 4.723 | 4.347 |
| linear        | cancelling_linear_map             | U    | 0.000 | 0.000 |
| reduction     | positive_reduction_sum            | S    | 6.405 | 5.989 |
| reduction     | alternating_cancellation_sum      | U    | 0.662 | 0.424 |

**Double precision-like format ((e,p)=(11,52))**

| Category      | Operator                          | Type | Avg.   | Min.   |
| ------------- | --------------------------------- | ---- | ------ | ------ |
| softmax       | naive_softmax_overflow            | U    | 0.000  | 0.000  |
| softmax       | shifted_softmax_large_logits      | S    | 12.257 | 12.217 |
| softmax       | translation_invariant_log_softmax | S    | 12.394 | 12.347 |
| normalization | layernorm_regular_variance        | S    | 12.846 | 12.264 |
| normalization | layernorm_near_constant           | U    | 5.387  | 5.317  |
| attention     | attention_separated_logits        | S    | 14.925 | 14.840 |
| attention     | attention_near_tie_logits         | U    | 5.783  | 5.624  |
| convolution   | smooth_conv1d                     | S    | 14.941 | 14.842 |
| convolution   | difference_conv1d_large_signal    | U    | 4.733  | 3.880  |
| linear        | orthogonal_linear_map             | S    | 13.258 | 12.881 |
| linear        | cancelling_linear_map             | U    | 7.272  | 7.113  |
| reduction     | positive_reduction_sum            | S    | 14.721 | 14.424 |
| reduction     | alternating_cancellation_sum      | U    | 8.457  | 8.310  |

S denotes an operator expected to be numerically stable, while U denotes an operator expected to exhibit numerical instability. The benchmark achieved perfect classification, with accuracy, precision, and recall all equal to (1.000).

Table 3 shows the results of the numerical stability test for the neural operator under arithmetic-level stochastic instrumentation. Stability is measured by the lowest number of significant digits found in the output tensor. In the FP32 setting, the unstable formulations keep very few reliable digits on average (between 0 and 1.015), while the stable versions keep more than three. In the FP64 setting the qualitative ordering stays the same, but the unstable versions gain a few more digits because the format has a larger significand. The two softmax formulations highlight that it is the way the computation is written, not the meaning of the operation, that decides stability. The shifted version avoids overflow by keeping the exponentials in a safe range and is therefore stable. The naive version overflows and is flagged as unstable immediately. The attention and normalization examples show that instability does not always require overflow. It can also happen when there are nearly identical values or when the variance is close to zero.

(a) Significant digits estimated for the three softmax implementations.

(b) Representative negative log-likelihood loss during training.

Figure 8. Fashion-MNIST softmax stability experiment under arithmetic-level CESTAC instrumentation. The shifted softmax and the translation-invariant log-softmax remain finite and numerically usable throughout training, while the naive softmax becomes non-finite under the large-logit stress setting and its loss is clipped for visualization. The result illustrates that CESTAC significant digits diagnose local numerical reliability of the softmax operator, whereas the training loss measures the end-to-end optimization objective.

### 4.3. Controlled Operator-Level Numerical Pathology Study

The preceding controlled neural-operator benchmark in Table 3 evaluates isolated operator families and shows that the CESTAC-style arithmetic-level reports separate stable formulations from deliberately unstable ones. The present experiment turns that isolated benchmark into an end-to-end diagnostic test. We select three representative hazards from the same families–cancelling linear transformations, near-constant normalization, and near-tie attention–and insert one of them into an otherwise ordinary classifier. The question is therefore more operational than in Table 3: when a known numerical pathology is embedded in a trainable network, can the stochastic reports localize the injected operator and indicate whether its loss of significant digits reaches the final decision? To answer this question, we simulate the classification tasks with Fashion-MNIST (Xiao et al., 2017) and CIFAR-10 (Krizhevsky, 2009), respectively. Both runs use the same training budget and stochastic-analysis configuration: Adam with learning rate $10^{-3}$, batch size $64$, hidden dimension $128$, a training subset with 2,048 examples, and at most 32 optimizer steps per epoch. In this and the following experiments, our objective is not to achieve state-of-the-art task performance, but to evaluate whether the proposed stochastic numerical diagnostics can localize and quantify numerical instability. Therefore, a short three-epoch training schedule is sufficient for the validation purpose.

The architectures differ only in the image front end needed by the dataset. For Fashion-MNIST, the deterministic classifier is the shallow MLP

$$
z=W_{2}\,\Pi\!\left(\operatorname{ReLU}(W_{1}\operatorname{vec}(x)+b_{1})\right)+b_{2}, \tag{54}
$$

whereas for CIFAR-10 the deterministic classifier uses a fixed compact convolutional front end before the same controlled hidden operator,

$$
u_{1} =\operatorname{ReLU}(\operatorname{Conv}_{3\times 3,s=2,p=1}^{3\rightarrow 32}(x)),,
$$

$$
u_{2} =\operatorname{ReLU}(\operatorname{Conv}_{3\times 3,s=2,p=1}^{32\rightarrow 64}(u_{1})),
$$

$$
z =W_{2}\,\Pi\!\left(\operatorname{ReLU}(W_{1}\operatorname{vec}(u_{2})+b_{1})\right)+b_{2}, \tag{55}
$$

where $\Pi$ is the controlled operator under test and the CIFAR-10 images are normalized with the channel-wise mean and standard deviation used by the runner. The deterministic model is trained in FP32. After each optimizer step, a synchronized CESTAC-style arithmetic-level shadow model replays the same batch with three stochastic samples in FP32 precision. The shadow pass is used only for numerical diagnosis and does not modify the optimizer state or the deterministic training trajectory.

The experiment instantiates six versions of $\Pi$, organized as stable and unstable counterparts of the same operator classes used in the controlled operator table. Three are stable controls:

$$
\Pi_{\mathrm{id}}(h) =h, \tag{56}
$$

$$
\Pi_{\mathrm{ln}}^{\mathrm{s}}(h) =\operatorname{LayerNorm}_{10^{-5}}(h), \tag{57}
$$

$$
\Pi_{\mathrm{att}}^{\mathrm{s}}(h) =\operatorname{sigmoid}(8)h+\left(1-\operatorname{sigmoid}(8)\right)(-h), \tag{58}
$$

where the attention-like gate in Eq. (58) has a large logit separation. In the normalization formulas below, $\mu(h)$ denotes the feature-wise mean of the hidden vector. Three variants inject controlled numerical hazards:

$$
\Pi_{\mathrm{can}}^{\mathrm{u}}(h)=(h+10^{8})-10^{8}, \tag{59}
$$

$$
\Pi_{\mathrm{ln}}^{\mathrm{u}}(h)=\operatorname{LayerNorm}_{10^{-12}}\!\left((\mu(h)+\alpha_{\mathcal{D}}(h-\mu(h))+\delta_{\mathcal{D}})-\delta_{\mathcal{D}}\right), \tag{60}
$$

$$
\Pi_{\mathrm{att}}^{\mathrm{u}}(h)=\operatorname{sigmoid}(-2^{-22})(h+10^{8})+\left(1-\operatorname{sigmoid}(-2^{-22})\right)(-h-10^{8}+1). \tag{61}
$$

Equation (59) is the network-level analogue of the cancelling linear map in Table 3: it removes a large offset and should lose the small residual in FP32-like arithmetic. Equation (60) corresponds to the near-constant LayerNorm case: it drives the variance toward zero, so centering and variance normalization amplify perturbations. The dataset-specific stress parameters are $(\alpha_{\mathcal{D}},\delta_{\mathcal{D}})=(2^{-22},0)$ for Fashion-MNIST and $(2^{-30},10^{8})$ for CIFAR-10, with the latter adding the same large-offset cancellation used elsewhere in this controlled study before normalization. Equation (61) mirrors the near-tie attention case: nearly tied logits are combined with opposing large values, so small perturbations in the gate can change the cancellation pattern at the output. For each dataset, these constructions preserve the surrounding classifier architecture, so differences in the reports can be attributed to the inserted operator rather than to a different model class.

For each batch $t$, the pathology-operator output $Y_{\Pi,t}$ emits average and minimum significant-digit summaries, denoted $D_{\Pi,t}^{\mathrm{avg}}$ and $D_{\Pi,t}^{\min}$. The minimum is the stricter indicator because it captures the least reliable tail of the output tensor. To measure whether stochastic operator uncertainty affects decisions, let $\widetilde{z}_{b}^{(i)}$ be the shadow-model class-logit vector for example $b$ and stochastic sample $i\in\{1,2,3\}$, and define

$$
\widehat{y}_{b}^{(i)}=\arg\max_{c}\widetilde{z}_{b,c}^{(i)}. \tag{62}
$$

The sample top-1 agreement rate is

$$
A_{t}=\frac{1}{B}\sum_{b=1}^{B}\mathbf{1}\!\left[\widehat{y}_{b}^{(1)}=\widehat{y}_{b}^{(2)}=\widehat{y}_{b}^{(3)}\right], \tag{63}
$$

and the disagreement rate is $1-A_{t}$. We also record the fifth percentile of the representative top-1/top-2 logit margin and the fifth percentile of the decision signal-to-noise ratio, but the primary output-level diagnostic in this subsection is Eq. (63): it directly asks whether the three stochastic realizations induce the same class decision.

(a) Epoch-wise pathology-operator significant digits.

(b) Mean digit ranking by inserted operator.

(c) Task accuracy and stochastic decision agreement.

(d) Operator digits versus decision agreement.

Figure 9. Controlled neural-pathology study on Fashion-MNIST. Each model differs only in the inserted operator $\Pi$ in Eq. (54). Stable controls are shown alongside cancellation, near-constant normalization, and near-tie attention pathologies. The figure compares operator-level significant digits with output-level robustness measured by the agreement of the three stochastic class predictions.

(a) Epoch-wise pathology-operator significant digits.

(b) Mean digit ranking by inserted operator.

(c) Task accuracy and stochastic decision agreement.

(d) Operator digits versus decision agreement.

Figure 10. Controlled neural-pathology study on CIFAR-10. Each model differs only in the inserted operator $\Pi$ after the fixed convolutional front end in Eq. (55). Stable controls are shown alongside cancellation, near-constant normalization, and near-tie attention pathologies. The figure compares operator-level significant digits with output-level robustness measured by the agreement of the three stochastic class predictions.

Figures 9 and 10 show that the injected numerical hazards are localized by the operator reports. Across the MLP Fashion-MNIST run and the CNN CIFAR-10 run, the identity and separated-attention controls retain the highest pathology-operator digit levels and high stochastic top-1 agreement. Regular LayerNorm typically reports lower digits than these two controls because normalization involves centering and rescaling, but it remains a stable control in the sense that the stochastic class predictions are still largely consistent. This distinction is important: moderate digit loss inside an operator is not automatically a decision-level failure when the downstream logit margins remain sufficiently separated.

The three unstable constructions produce a different pattern. The cancellation and near-tie attention operators are designed to remove significant residual information through large-offset cancellation, while the near-constant LayerNorm operator collapses the hidden variance before normalization. In both image tasks, these operators are ranked among the lowest-digit reports, and their batches show weaker sample-level decision robustness than the stable controls. The near-constant LayerNorm case can be partially masked at the output: the operator itself may be numerically unreliable, but only batches with sufficiently small downstream margins change class across stochastic samples. The near-tie attention construction is the most direct decision-level stress test because the nearly tied gate and the cancelling values in Eq. (61) allow local arithmetic uncertainty to propagate into the classifier decision.

Panel (d) provides the most direct link between the method’s local estimator and the task-level effect. Points in the upper-right region correspond to operators whose minimum significant digits are sufficient for the three stochastic samples to select the same class. Points in the lower-left region correspond to batches where the injected operator loses nearly all reliable digits and the stochastic samples disagree. Points with low digits but high agreement, mainly from the near-constant LayerNorm case, indicate that local instability can be absorbed by later layers when the representative prediction has enough margin. This behavior is consistent with the stability analysis in Section 3: CESTAC significant digits measure local numerical reliability, whereas the final decision also depends on conditioning and margin in the subsequent computation. The experiment therefore supports the intended use of the framework as a localization tool: low significant digits identify where numerical reliability is lost, and the joined decision metrics indicate whether that loss is merely local or reaches the model output.

### 4.4. Controlled Sequence-Operator Pathology Study

The above pathology experiment evaluates injected numerical hazards in a vector-valued hidden representation. To test the same diagnostic principle on a different data modality and a different group of polluted operators, we also construct a controlled sequence-classification experiment on AG News (Zhang et al., 2015). The task is four-class topic classification from tokenized news headlines and short descriptions. The model is intentionally compact: each token $w_{\ell}$ is mapped to an embedding $e_{\ell}$, projected to a hidden representation, transformed by a controlled sequence operator $\Omega$, mean pooled over the sequence, and classified:

$$
e_{\ell} =E[w_{\ell}],\qquad h_{\ell}=\rho(W_{e}e_{\ell}+b_{e}),\quad\ell=1,\ldots,L, \tag{64}
$$

$$
R =\Omega(H),\qquad r=\frac{1}{L}\sum_{\ell=1}^{L}R_{\ell},\qquad z=W_{o}r+b_{o}, \tag{65}
$$

where $H=(h_{1},\ldots,h_{L})$ and $\rho$ is ReLU. As in the preceding pathology experiment, the deterministic model is optimized in FP32 and a synchronized shadow model replays each mini-batch using the CESTAC-style arithmetic-level mode in FP32 precision. The shadow pass records operator significant digits and stochastic decision metrics, but it does not update the deterministic optimizer state.

The controlled operator $\Omega$ is chosen from six sequence-level formulations. Three act as stable controls:

$$
\Omega_{\mathrm{id}}(H) =H, \tag{66}
$$

$$
\Omega_{\mathrm{gate}}^{\mathrm{s}}(H) =H\odot\sigma(H), \tag{67}
$$

$$
\Omega_{\mathrm{att}}^{\mathrm{s}}(H)_{\ell} =L\,a_{\ell}h_{\ell},\qquad a_{\ell}=\frac{\exp(s_{\ell}-m)}{\sum_{j=1}^{L}\exp(s_{j}-m)}, \tag{68}
$$

where $s_{\ell}=\operatorname{mean}(h_{\ell})$ and $m=\max_{j}s_{j}$. Equation (68) uses the translation-invariant softmax form, so the exponentials remain in a bounded range. The three polluted operators inject different numerical hazards:

$$
\Omega_{\mathrm{can}}^{\mathrm{u}}(H) =(H+10^{8})-10^{8}, \tag{69}
$$

$$
\Omega_{\mathrm{exp}}^{\mathrm{u}}(H)_{\ell} =L\,\frac{\exp(160s_{\ell}+96)}{\sum_{j=1}^{L}\exp(160s_{j}+96)}h_{\ell}, \tag{70}
$$

$$
\Omega_{\mathrm{rec}}^{\mathrm{u}}(H) =\epsilon\,\frac{H}{(\bar{H}+\epsilon)-\bar{H}},\qquad\epsilon=2^{-24}. \tag{71}
$$

The cancellation operator in Eq. (69) tests whether the framework detects loss of the small token-level residual after a large offset is introduced and removed. The naive attention operator in Eq. (70) deliberately removes the translation-invariance safeguard and scales the logits so that overflow or nearly singular normalization can occur. The reciprocal gate in Eq. (71) is algebraically close to the identity in exact arithmetic, but it evaluates a division by an almost-zero quantity before rescaling, thereby probing unstable division inside a sequence operator. These polluted operators are distinct from the preceding experiment: they target token-wise cancellation, exp-normalization over sequence positions, and reciprocal gating rather than hidden-vector LayerNorm or near-tie attention on image features.

For each mini-batch $t$, the instrumented operator emits $D_{\Omega,t}^{\mathrm{avg}}$ and $D_{\Omega,t}^{\min}$, the average and minimum significant digits over the stochastic output tensor. The same decision-level metric $A_{t}$ in Eq. (63) is used to measure whether the three stochastic realizations predict the same AG News class. Thus the experiment tests a falsifiable localization property: a polluted operator should appear among the lowest-digit reports, while stable controls should retain higher digit estimates and stronger sample-level agreement.

(a) Epoch-wise sequence-operator significant digits.

(b) Mean digit ranking by sequence operator.

(c) Task accuracy and stochastic decision agreement.

(d) Operator digits versus decision agreement.

Figure 11. Controlled sequence-operator pathology study on AG News. The model architecture in Eq. (65) is fixed while the sequence operator $\Omega$ is replaced by stable controls or polluted operators. The panels mirror the Fashion-MNIST pathology study, but the numerical hazards are injected into token-level sequence operators: large offset cancellation, unshifted exponential attention, and reciprocal gating through a nearly zero statistic.

This experiment serves a different role from ordinary task benchmarking. If two sequence classifiers have comparable deterministic accuracy, that alone does not show whether their internal operators are numerically reliable. The expected outcome is instead structural: the shifted attention and smooth gate behave like stable controls, while the naive exponential attention and reciprocal gate concentrate low significant digits at the injected operator. When low $D_{\Omega,t}^{\min}$ is also accompanied by a decrease in $A_{t}$, the local loss of numerical reliability reaches the final class decision. Conversely, batches with low digits but high agreement indicate that the instability is locally detectable but masked by downstream margins. This interpretation is consistent with the preceding pathology study and with the operator-level benchmark in Table 3: CESTAC digits identify where rounding uncertainty is amplified, whereas decision-level metrics indicate whether that uncertainty changes the task output.

### 4.5. Activation Functions on Fashion-MNIST

Activation functions play a critical role in facilitating information flow and introducing nonlinearity into neural networks. The simulation on activation functions isolates the numerical effect of the hidden activation in a shallow Fashion-MNIST classifier (Xiao et al., 2017). For every activation $\phi$, the model is

$$
z=W_{2}\,\phi\!\left(W_{1}\operatorname{vec}(x)+b_{1}\right)+b_{2},\qquad W_{1}\in\mathbb{R}^{256\times 784},\quad W_{2}\in\mathbb{R}^{10\times 256}. \tag{72}
$$

We instantiate nine otherwise identical models with ReLU, Leaky ReLU, PReLU, ELU, GELU, SiLU, Swish, $\tanh$, and sigmoid. Reinitializing with the same seed and reconstructing the same shuffled loader for each activation implements a controlled-variable comparison—only $\phi$ changes between runs.

Each model is trained on the Fashion-MNIST training split for three epochs using Adam, learning rate $10^{-3}$, batch size 128, hidden width 256, cross-entropy loss, and fixed random state. Following every deterministic optimizer step, the synchronized CESTAC-style arithmetic-level shadow model evaluates the same batch. We measure deterministic and representative batch accuracy and record the significant-digit report emitted by the hidden activation. The purpose is to determine whether activation choice changes the numerical reliability of otherwise matched hidden representations, and whether such changes evolve systematically over training iterations.

(a) Hidden-activation significant digits.

(b) Hidden-activation minimum significant digits.

(c) Classification accuracy.

Figure 12. Hidden-activation reliability and batch accuracy on Fashion-MNIST. The first two panels report the average and minimum significant digits of the instrumented activation output, separated by epoch, while the final panel reports the corresponding deterministic batch accuracy. For visual clarity, each curve shows a 10% evenly spaced rendering subset selected by the plotting script, while the full iteration range is preserved on the horizontal axis.

Figure 12 shows that task accuracy alone does not explain the numerical reliability, and it does not exhibit a significant relationship with the numerical stability of each activation function. All neural networks with distinct activation functions achieve comparable classification accuracy after training with three epochs. ReLU yields the highest-activation-level digit estimates, averaging about 10 significant digits across the run and increasing from roughly 9.2 to 10.5 digits across the three epochs. This phenomenon matches the theoretical analysis that ReLU is inherently stable with respect to perturbations: as indicated in (Reyna Cruz et al., 2025), the output error never exceeds the input error, and ReLU is a preferred robust choice for architectures that is sensitive to noise or quantization effect. Sigmoid and PReLU achieve comparable final significant digits between approximately 7.6 and 7.8 digits. The experiment separates two effects that are often conflated: several activations are equally useful for the classifier, yet they expose different stochastic sensitivity at the hidden representation.

### 4.6. Pre- and Post-Normalization Reliability

The normalization experiment uses the same Fashion-MNIST data path and optimization protocol but replaces the hidden block by

$$
h=W_{1}\operatorname{vec}(x)+b_{1},\qquad\widetilde{h}=\mathcal{N}(h),\qquad z=W_{2}\operatorname{ReLU}(\widetilde{h})+b_{2}, \tag{73}
$$

where $\mathcal{N}$ is BatchNorm, LayerNorm, or RMSNorm. Similarly to the simulation on activation function. All three models have width 256 and are trained for three epochs with Adam, learning rate $10^{-3}$, batch size 128, cross-entropy loss, and fixed random state. BatchNorm uses its learned affine parameters and batch statistics. LayerNorm normalizes the hidden feature dimension, and RMSNorm applies

$$
\operatorname{RMSNorm}(h)=g\odot\frac{h}{\sqrt{256^{-1}\sum_{j=1}^{256}h_{j}^{2}+10^{-6}}}. \tag{74}
$$

For each batch, the experiment captures one report at the output of the first linear transformation and another at the output of $\mathcal{N}$. If $C(\cdot)$ denotes the CESTAC digit estimator applied elementwise, the paired quantities are therefore

$$
D_{\mathrm{pre}}=\operatorname{agg}C(h),\qquad D_{\mathrm{post}}=\operatorname{agg}C(\mathcal{N}(h)), \tag{75}
$$

with `avg_digits`, `min_digits`, or `max_digits` as the selected aggregation. This within-batch pairing is intended to isolate how each normalization transforms numerical reliability, rather than comparing normalization only through final classification accuracy.

(a) Pre-normalization significant digits.

(b) Pre-normalization minimum significant digits.

(c) Post-normalization significant digits.

(d) Post-normalization minimum significant digits.

(e) Classification accuracy.

Figure 13. Pre- and post-normalization reliability on Fashion-MNIST. The paired digit plots compare the hidden linear output before normalization with the normalized activation presented to the classifier. For visual clarity, each curve shows a 10% evenly spaced rendering subset selected by the plotting script, while the full iteration range is preserved on the horizontal axis.

The paired normalization traces in Fig. 13 indicate that normalization changes the numerical state of the hidden representation even when the final classification behavior remains similar. Averaged over the run, the pre-normalization hidden linear output’s average digits lie around 6.45$\sim$7.05 significant digits, while the post-normalization output’s average digits lie around 5.84$\sim$6.30 digits. Thus, normalization does not merely rescale the representation from a learning perspective, but also introduces a distinct numerical transformation whose stochastic output exhibits lower estimated significant digits.

BatchNorm has the largest average reduction in this setting, from about 7.05 to 6.00 digits, whereas LayerNorm and RMSNorm show slightly smaller but still systematic reductions. This is consistent with the fact that BatchNorm estimates batch-dependent centering and variance statistics, so its output depends on reductions over a small mini-batch and on the subtraction of the batch mean. RMSNorm exhibits the highest number of significant digits across iterations and epochs, which is attributed to its elimination of explicit mean shift that might trigger a cancellation disaster. Since the accuracies of the three normalized classifiers are close, the observed digit loss is best interpreted as an operator-level reliability effect rather than as a failure of the classifier.

From the minimum number of significant digits across iterations and epochs, three normalizations exhibit comparable low-tail behavior—similar trends and magnitudes. This further supports the claim that the observed loss of significant digits should therefore be interpreted as an operator-level numerical reliability effect rather than as direct evidence of degraded predictive performance. To summarize, normalization changes where and how numerical uncertainty is injected into the hidden representation, but this uncertainty is not necessarily amplified enough to alter the final Fashion-MNIST accuracy in this shallow classifier.

## 5. Limitations

However, due to the intrinsic nature of the CESTAC principle, the computations are required to repeat, which triggers extra overhead of performance at runtime. Although the triplication of each arithmetic operation implies a minimum slowdown of approximately threefold, the practical overhead can be substantially higher because of stochastic-operation handling and numerical-instability detection. In particular, CADNA, the high-performance DSA library, has been reported to incur a 10$\times$ $\sim$100$\times$ slowdown relative to standard floating-point arithmetic on both compute-bound and memory-bound benchmarks when DSA self-validation is enabled (Jézéquel et al., 2013; Jézéquel et al., 2020). Since the exact overhead depends on the application, the computer architecture, and the level of instability-detection (Jézéquel and Chesneaux, 2008; Eberhart et al., 2015), for large-scale datasets, we recommend applying our software to a representative calibration subset rather than to the entire data set.

## 6. Conclusion

In this paper, we introduce a software framework called `noisefloat` for detection and localization of numerical instabilities in numerical simulations and deep learning computations. Our software not only enables numerical validation of a single-pass computation but also provides numerical stability checks during training and inference of neural networks, catering to most practical deep learning deployment applications. Our experiments demonstrate that `noisefloat` is able to effectively detect numerically unstable operators. In the future, the study of focus will include reducing budget use while maintaining the effectiveness of current operators’ functionalities.

## 7. Acknowledgements

The author would like to thank his advisor for the insightful comments and helpful suggestions.

## References

- Abadi et al. (2016) M. Abadi, P. Barham, J. Chen, Z. Chen, A. Davis, J. Dean, M. Devin, S. Ghemawat, G. Irving, M. Isard, M. Kudlur, J. Levenberg, R. Monga, S. Moore, D. G. Murray, B. Steiner, P. Tucker, V. Vasudevan, P. Warden, M. Wicke, Y. Yu, and X. Zheng TensorFlow: a system for large-scale machine learning. In 12th USENIX Symposium on Operating Systems Design and Implementation (OSDI 16), Savannah, GA, pp. 265–283.
- Arar et al. (2025) E. E. Arar, S. Filip, T. Mary, and E. Riccietti Mixed precision accumulation for neural network inference guided by componentwise forward error analysis. External Links:
- Ben Khalifa et al. (2020) D. Ben Khalifa, M. Martel, and A. Adjé POP: a tuning assistant for mixed-precision floating-point computations. In Formal Techniques for Safety-Critical Systems, O. Hasan and F. Mallet (Eds.), Cham, pp. 77–94.
- Ben Khalifa and Martel (2024) D. Ben Khalifa and M. Martel Efficient implementation of neural networks usual layers on fixed-point architectures. In Proceedings of the 25th International Workshop on Software and Compilers for Embedded Systems, External Links:
- Bengio et al. (2013) Y. Bengio, N. Léonard, and A. Courville Estimating or propagating gradients through stochastic neurons for conditional computation. In Advances in Neural Information Processing Systems, Vol. 26.
- Beuzeville et al. (2026) T. Beuzeville, A. Buttari, S. Gratton, and T. Mary Deterministic and probabilistic rounding error analysis of neural networks in floating-point arithmetic. IMA Journal of Numerical Analysis, pp. draf130. External Links:
- Bradbury et al. (2018) J. Bradbury, R. Frostig, P. Hawkins, M. J. Johnson, Y. Katariya, C. Leary, D. Maclaurin, G. Necula, A. Paszke, J. VanderPlas, S. Wanderman-Milne, and Q. Zhang JAX: composable transformations of Python+NumPy programs. Note: Software External Links:
- Budzinskiy et al. (2026) S. Budzinskiy, W. Fang, L. Zeng, and P. Petersen Numerical stability analysis of large language models. External Links:
- Carson et al. (2026) E. Carson, X. Chen, and X. Liu Computing k-means in mixed precision. External Links:
- Carson and Higham (2017) E. Carson and N. J. Higham A new analysis of iterative refinement and its application to accurate solution of ill-conditioned sparse linear systems. SIAM Journal on Scientific Computing 39 (6), pp. A2834–A2856. External Links:
- Chen et al. (2026) X. Chen, T. Hilaire, and F. Jézéquel Floating-point autotuning with customized precisions. External Links:
- Cherubin and Agosta (2020) S. Cherubin and G. Agosta Tools for reduced precision computation: a survey. ACM Computing Surveys 53 (2). External Links:
- Denis et al. (2015) C. Denis, P. de Oliveira Castro, and E. Petit Verificarlo: checking floating point accuracy through Monte Carlo arithmetic. External Links:
- Denis et al. (2016) C. Denis, P. de Oliveira Castro, and E. Petit Verificarlo: checking floating point accuracy through Monte Carlo arithmetic. In IEEE 23rd Symposium on Computer Arithmetic (ARITH), pp. 55–62. External Links:
- Devlin et al. (2019) J. Devlin, M. Chang, K. Lee, and K. Toutanova BERT: pre-training of deep bidirectional transformers for language understanding. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Vol. 1, Minneapolis, Minnesota, pp. 4171–4186. External Links:
- Eberhart et al. (2015) P. Eberhart, J. Brajard, P. Fortin, and F. Jézéquel High performance numerical validation using stochastic arithmetic. Reliable Computing 21, pp. 35–52. External Links:
- Faraone and Leong (2019) J. Faraone and P. Leong Monte Carlo deep neural network arithmetic. In International Conference on Learning Representations, External Links:
- Ferro et al. (2022) Q. Ferro, S. Graillat, T. Hilaire, F. Jézéquel, and B. Lewandowski Neural network precision tuning using stochastic arithmetic. In Computer Arithmetic, Lecture Notes in Computer Science, Vol. 13253, pp. 36–53. External Links:
- Ferro et al. (2023) Q. Ferro, S. Graillat, T. Hilaire, and F. Jézéquel Performance of precision auto-tuned neural networks. In 2023 IEEE 16th International Symposium on Embedded Multicore/Many-core Systems-on-Chip (MCSoC), pp. 592–599. External Links:
- Frechtling and Leong (2015) M. Frechtling and P. H. W. Leong MCALIB: measuring sensitivity to rounding error with Monte Carlo programming. ACM Transactions on Programming Languages and Systems 37 (2), pp. 5:1–5:25. External Links:
- Gernigon et al. (2024) C. Gernigon, C. Coggiola, S. Filip, O. Sentieys, and M. Bruno AdaQAT: adaptive bit-width quantization-aware training. External Links:
- Goldberg (1991) D. Goldberg What every computer scientist should know about floating-point arithmetic. ACM Computing Surveys 23 (1), pp. 5–48. External Links:
- Graillat et al. (2019) S. Graillat, F. Jézéquel, R. Picot, F. Févotte, and B. Lathuilière Auto-tuning for floating-point precision with discrete stochastic arithmetic. Journal of Computational Science 36, pp. 101017. External Links:
- Hannun et al. (2014) A. Hannun, C. Case, J. Casper, B. Catanzaro, G. Diamos, E. Elsen, R. Prenger, S. Satheesh, S. Sengupta, A. Coates, and A. Y. Ng Deep Speech: scaling up end-to-end speech recognition. arXiv preprint arXiv:1412.5567. External Links:
- He et al. (2016) K. He, X. Zhang, S. Ren, and J. Sun Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pp. 770–778. External Links:
- Higham and Mary (2019) N. J. Higham and T. Mary A new approach to probabilistic rounding error analysis. SIAM Journal on Scientific Computing 41 (5), pp. A2815–A2835. External Links:
- Higham (2002) N. J. Higham Accuracy and stability of numerical algorithms. 2nd edition, SIAM, Philadelphia, PA. External Links:
- Hinton et al. (2012) G. Hinton, L. Deng, D. Yu, G. E. Dahl, A. Mohamed, N. Jaitly, A. Senior, V. Vanhoucke, P. Nguyen, T. N. Sainath, and B. Kingsbury Deep neural networks for acoustic modeling in speech recognition: the shared views of four research groups. IEEE Signal Processing Magazine 29 (6), pp. 82–97. External Links:
- IEEE P3109 Working Group (2024) IEEE P3109 Working Group Interim report on binary floating-point formats for machine learning. Technical report IEEE. Note: Version 0.9.1
- IEEE (2019) IEEE IEEE standard for floating-point arithmetic. Note: IEEE Std 754-2019 External Links:
- Ioualalen and Martel (2019) A. Ioualalen and M. Martel Neural network precision tuning. In Quantitative Evaluation of Systems, Lecture Notes in Computer Science, Vol. 11785, pp. 129–143.
- Jézéquel and Chesneaux (2008) F. Jézéquel and J.-M. Chesneaux CADNA: a library for estimating round-off error propagation. Computer Physics Communications 178 (12), pp. 933–955. External Links:
- Jézéquel et al. (2013) F. Jézéquel, J.-L. Lamotte, and O. Chubach Parallelization of discrete stochastic arithmetic on multicore architectures. In 2013 10th International Conference on Information Technology: New Generations, pp. 160–166. External Links:
- Jézéquel et al. (2020) F. Jézéquel, S. Graillat, D. Mukunoki, T. Imamura, and R. Iakymchuk Can we avoid rounding-error estimation in HPC codes and still get trustworthy results?. In Software Verification, Lecture Notes in Computer Science, Vol. 12549, pp. 163–177. External Links:
- Jézéquel and Mary (2024) F. Jézéquel and T. Mary Probabilistic estimation of the accuracy of inner products and application to stochastic validation. External Links:
- Krizhevsky et al. (2012) A. Krizhevsky, I. Sutskever, and G. E. Hinton ImageNet classification with deep convolutional neural networks. In Advances in Neural Information Processing Systems, Vol. 25, pp. 1097–1105.
- Krizhevsky (2009) A. Krizhevsky Learning multiple layers of features from tiny images. Technical report University of Toronto.
- Lauter and Volkova (2020) C. Lauter and A. Volkova A framework for semi-automatic precision and accuracy analysis for fast and rigorous deep learning. External Links:
- LeCun et al. (2015) Y. LeCun, Y. Bengio, and G. Hinton Deep learning. Nature 521 (7553), pp. 436–444. External Links:
- LeCun et al. (1998) Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner Gradient-based learning applied to document recognition. Proceedings of the IEEE 86 (11), pp. 2278–2324. External Links:
- Lee et al. (2024) J. Lee, J. Bae, B. Kim, S. J. Kwon, and D. Lee To FP8 and back again: quantifying reduced precision effects on LLM training stability. arXiv preprint arXiv:2405.18710. External Links:
- Liu et al. (2026) H. Liu, J. Cao, Y. Li, and Z. Zhou Grokking or glitching? how low-precision drives slingshot loss spikes. In ICML 2026 Workshop on High-Dimensional Learning Dynamics, Note: Spotlight External Links:
- Lohar et al. (2023) D. Lohar, C. Jeangoudoux, A. Volkova, and E. Darulova Sound mixed fixed-point quantization of neural networks. ACM Transactions on Embedded Computing Systems 22 (5s). External Links:
- Micikevicius et al. (2018) P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, O. Kuchaiev, G. Venkatesh, and H. Wu Mixed precision training. In International Conference on Learning Representations, External Links:
- Parker et al. (2000) D.S. Parker, B. Pierce, and P.R. Eggert Monte Carlo arithmetic: how to gamble with floating point and win. Computing in Science & Engineering 2 (4), pp. 58–68. External Links:
- Parker (1997) D. S. Parker Monte Carlo arithmetic: exploiting randomness in floating-point arithmetic. Technical report Technical Report CSD-970002, UCLA Computer Science Department.
- Paszke et al. (2019) A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, A. Desmaison, A. Kopf, E. Yang, Z. DeVito, M. Raison, A. Tejani, S. Chilamkurthy, B. Steiner, L. Fang, J. Bai, and S. Chintala PyTorch: an imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems, Vol. 32, pp. 8024–8035.
- Pedregosa et al. (2011) F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg, J. Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and E. Duchesnay Scikit-learn: machine learning in Python. Journal of Machine Learning Research 12, pp. 2825–2830.
- Pepe et al. (2026) I. G. Pepe, H. Akhaddar, T. Glatard, and Y. Chatelain Fuzzy PyTorch: rapid numerical variability evaluation for deep learning models. Transactions on Machine Learning Research. External Links:
- Qiu and Yao (2026) H. Qiu and Q. Yao Why low-precision transformer training fails: an analysis on Flash Attention. In The Fourteenth International Conference on Learning Representations (ICLR 2026), External Links:
- Reyna Cruz et al. (2025) M. L. Reyna Cruz, K. Ruiz-Rohena, Y. I. Guel, H. Salgado, L. Taldir, E. Pena Ramos, N. Cervantes, T. Rivero, M. Ceberio, C. Lauter, and A. Volkova Contribution to error analysis of deep neural networks: case of the activation functions. Note: working paper or preprint External Links:
- Vanover et al. (2024) J. Vanover, A. Altuntas, and C. Rubio-González Toward automated precision tuning of weather and climate models: a case study. In SC24-W: Workshops of the International Conference for High Performance Computing, Networking, Storage and Analysis, pp. 148–159. External Links:
- Vaswani et al. (2017) A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin Attention is all you need. In Advances in Neural Information Processing Systems, Vol. 30.
- Vignes and La Porte (1974) J. Vignes and M. La Porte Error analysis in computing. In Information Processing: Proceedings of the 6th IFIP Congress, pp. 610–614.
- Vignes (1993) J. Vignes A stochastic arithmetic for reliable scientific computation. Mathematics and Computers in Simulation 35 (3), pp. 233–261. External Links:
- Vignes (2004) J. Vignes Discrete stochastic arithmetic for validating results of numerical software. Numerical Algorithms 37 (1), pp. 377–390. External Links:
- Wen et al. (2025) Z. Wen, H. Liu, T. Zhu, M. Pan, S. Wang, Y. Lin, K. Liu, T. Zhang, and X. Li A study of floating-point precision tuning in deep learning operators implementations. ACM Transactions on Software Engineering and Methodology. External Links:
- Wortsman et al. (2023) M. Wortsman, T. Dettmers, L. Zettlemoyer, A. S. Morcos, A. Farhadi, and L. Schmidt Stable and low-precision training for large-scale vision-language models. In Advances in Neural Information Processing Systems, Vol. 36, pp. 10271–10298. External Links:
- Xiao et al. (2017) H. Xiao, K. Rasul, and R. Vollgraf Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. External Links:
- Zhang et al. (2015) X. Zhang, J. Zhao, and Y. LeCun Character-level convolutional networks for text classification. In Advances in Neural Information Processing Systems, Vol. 28.
