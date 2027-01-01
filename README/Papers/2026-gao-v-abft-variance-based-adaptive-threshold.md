# V-ABFT: Variance-Based Adaptive Threshold for Fault-Tolerant Matrix Multiplication in Mixed-Precision Deep Learning

> **Paper metadata**
>
> - **Authors:** Yiheng Gao, Qin Hua, Zizhong Chen
> - **Published:** 2026-02-08
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2602.08043v1`
> - **Source URL:** https://arxiv.org/abs/2602.08043v1
> - **Edition:** arxiv:2602.08043v1
> - **Ingest source:** `README/Papers/pdfs/2026-gao-v-abft-variance-based-adaptive-threshold.pdf`
> - **PDF SHA-256:** `0a75a9cbe32c1351aaa67045b7c14065849b3d61f2ae2661fdae7c9b679352f7`
> - **Evidence Digest:** `2610060d20eaba4d88abbcc260751d4c1f04054e8c2e77a853af3515ee069eda`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [Same Answer, Different Path: Tolerance-Free, Single-Device Oracles for Silent Data Corruption on AI Accelerators](./2026-patel-same-answer-different-path-tolerance-free.md) — cites this paper (arXiv:2602.08043)
- **Papers:** [Operator-Aware Mixed-Precision Tolerance Calibration for Tensor Kernels](./2026-sarkar-operator-aware-mixed-precision-tolerance-calibration.md) — cites this paper (arXiv:2602.08043)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# V-ABFT: Variance-Based Adaptive Threshold for Fault-Tolerant Matrix Multiplication in Mixed-Precision Deep Learning

Yiheng Gao Qin Hua Zizhong Chen<sup>∗</sup> Peking University The Chinese University of Hong The Chinese University of Hong Beijing, China Kong, Shenzhen Kong, Shenzhen Shenzhen, China Shenzhen, China

## Abstract

Algorithm-Based Fault Tolerance (ABFT) is widely adopted to detect silent data corruptions (SDCs) in matrix multiplication, a cornerstone operation in deep learning systems. However, existing threshold determination methods face critical challenges: analytical bounds are overly conservative, while probabilistic approaches like A-ABFT yield thresholds 160–4200× larger than actual rounding errors. We present V-ABFT, a variance-based adaptive threshold algorithm that achieves tighter error bounds by directly modeling the verification difference. By leveraging statistical variance estimation, V-ABFT reduces the threshold-to-actual-error ratio to approximately 7–20× for FP32/FP64 and 48–158× for BF16, representing a **6–48** × **improvement** over A-ABFT while maintaining zero false positive rate across BF16, FP16, FP32, and FP64 precisions. Furthermore, we demonstrate that for fused-kernel ABFT implementations that verify before output quantization, low-precision GEMM can use FP32-level thresholds ( _𝑒_ max ≈ 10<sup>−6</sup> ), enabling ∼ **1000** × **finer detection granularity** compared to offline verification with low-precision output ( _𝑒_ max ≈ 10<sup>−3</sup> ). We reproduce A-ABFT’s experimental setup and validate our implementation against the original paper’s results. Our method requires only _𝑂_ ( _𝑛_ ) complexity using max/min/mean statistics, compared to A-ABFT’s _𝑂_ ( _𝑝𝑛_ ) for finding _𝑝_ largest values. Extensive experiments on synthetic data and real model weights (LLaMA-7B, GPT-2, ViT) demonstrate V-ABFT’s effectiveness across diverse distributions. V-ABFT is platform-agnostic and has been integrated into fault-tolerant GEMM implementations on both NPUs and GPUs.

## Keywords

Fault Tolerance, ABFT, Matrix Multiplication, Deep Learning, Soft Error Detection, Mixed Precision

### ACM Reference Format:

Yiheng Gao, Qin Hua, and Zizhong Chen. 2026. V-ABFT: Variance-Based Adaptive Threshold for Fault-Tolerant Matrix Multiplication in Mixed-Precision Deep Learning. In _._ ACM, New York, NY, USA, 8 pages. https://doi.org/10.1145/nnnnnnn.nnnnnnn

∗Corresponding author. Email: chenzizhong@cuhk.edu.cn.

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org. _Conference’17, Washington, DC, USA_

© 2026 Copyright held by the owner/author(s). Publication rights licensed to ACM. ACM ISBN 978-x-xxxx-xxxx-x/YYYY/MM

https://doi.org/10.1145/nnnnnnn.nnnnnnn

## 1 Introduction

The explosive growth of large language models (LLMs) has placed unprecedented demands on computational infrastructure reliability. Training models like GPT-4 involves approximately 2.15 × 10<sup>25</sup> floating-point operations [1], with the vast majority being matrix multiplications in attention mechanisms and feed-forward layers. When deployed across thousands of accelerators running continuously for weeks, even rare transient hardware faults become statistically inevitable [2].

Soft errors, caused by cosmic rays or alpha particle strikes, manifest as bit-flips in computational logic that corrupt results without triggering hardware exceptions [3]. Unlike fail-stop errors that crash the system, these Silent Data Corruptions (SDCs) propagate through subsequent layers, potentially causing loss spikes, gradient explosions, or subtle accuracy degradation that wastes millions of dollars in compute resources [4].

Algorithm-Based Fault Tolerance (ABFT) [5] provides an elegant solution by encoding redundant checksums into matrix operands. For _𝐶_ = _𝐴_ × _𝐵_, ABFT verifies that row/column sums of _𝐶_ match the products of encoded checksums, enabling error detection with minimal computational overhead. However, the key challenge lies in **threshold determination**: distinguishing legitimate floating-point rounding errors from actual soft errors.

Existing threshold methods fall into several categories, each with significant limitations:

- **Experimental calibration** [6]: Requires extensive offline testing and fails to generalize across data distributions.
- **Analytical bounds** [7]: Provides worst-case guarantees but yields thresholds 10<sup>4</sup>–10<sup>5</sup>× larger than actual errors, missing most detectable faults.
- **Simplified Error Analysis (SEA)** [8]: Reduces computational overhead but still produces bounds 10<sup>3</sup>–10<sup>4</sup>× actual errors.
- **A-ABFT** [9]: Uses probabilistic modeling based on Benford’s law for inner product error bounds, but yields loose thresholds when extended to matrix verification.

The emergence of mixed-precision training (BF16, FP16, FP8) exacerbates these challenges. Lower precision formats have larger unit roundoff errors (_𝑢_ = 2<sup>−8</sup> for BF16 vs. _𝑢_ = 2<sup>−24</sup> for FP32), making threshold determination significantly more difficult.

We propose **V-ABFT**, a variance-based adaptive threshold algorithm that addresses these limitations through three key contributions:

- (1) **Tighter bounds via direct error modeling**: Instead of separately bounding checksum and row-sum errors, V-ABFT directly models the verification difference, reducing error accumulation and achieving bounds within 20× of actual errors.
- (2) **Distribution-agnostic design**: V-ABFT requires only bounded variance, not specific distributional forms, enabling robust operation across normal, uniform, truncated, and real model weight distributions.
- (3) **Efficient variance estimation**: Using the relationship between extrema and variance, V-ABFT computes thresholds in _𝑂_(_𝑛_) time using only max, min, and mean statistics.

Extensive experiments demonstrate that V-ABFT achieves zero false positive rates across all tested distributions and precisions, while detecting 100% of bit-flips in the top 5 exponent bits for BF16 matrices. The algorithm has been integrated into production fault-tolerant GEMM implementations on Ascend NPUs, incurring only 11.98% average performance overhead.

## 2 Background and Motivation

## 2.1 Soft Errors in Deep Learning Systems

Soft errors arise when high-energy particles (cosmic rays, alpha particles) strike semiconductor circuits, generating electron-hole pairs that flip stored bits [10]. The critical charge threshold $Q_{crit}$ required to cause a flip has decreased dramatically with process scaling—from 28nm to 5nm, transistors become increasingly susceptible to lower-energy particles [11].

In deep learning contexts, soft errors have heterogeneous impacts depending on the affected bit position within floating-point representations. Exponent bit-flips have catastrophic impact—a single flip in BF16's 8-bit exponent can change a value by factors of $2^{2k}$, potentially causing overflow to INF/NaN that propagates through the entire model. Sign bit-flips have moderate impact, reversing gradient direction and disrupting training convergence. Mantissa bit-flips have minor impact, typically absorbed by model robustness as small noise perturbations.

Given this hierarchy, fault tolerance mechanisms should prioritize detecting exponent-level errors while tolerating small mantissa perturbations—a design principle central to V-ABFT's threshold formulation.

## 2.2 ABFT for Matrix Multiplication

For matrices $A \in \mathbb{R}^{M \times K}$ and $B \in \mathbb{R}^{K \times N}$ computing $C = A \times B$, ABFT encodes redundant checksums into the operands to enable error detection and correction. The encoding uses two types of checksum vectors:

_Checksum encoding._ The row checksum encoding for matrix $B$ uses:

$$r_1 = [1, 1, \ldots, 1]^T, \quad r_2 = [1, 2, 3, \ldots, N]^T \tag{1}$$

where r1 is the **all-ones vector** for error detection, and r2 is the **position-weighted vector** for error localization. Similarly, column checksums use c1 = [1, 1, . . . , 1] and c2 = [1, 2, . . . , M].

The encoded matrices are:

$$B_r = \begin{bmatrix} B \\ B r_1 \\ B r_2 \end{bmatrix}, \quad A_c = \begin{bmatrix} A \\ c_1 A \\ c_2 A \end{bmatrix} \tag{2}$$

Computing $C_f = A_c \cdot B_r$ yields:

$$C_f = \begin{bmatrix} C & C_{r1} & C_{r2} \\ C_{c1} & \cdot & \cdot \\ C_{c2} & \cdot & \cdot \end{bmatrix} \tag{3}$$

where $C_{r1} = A B r_1$, $C_{r2} = A B r_2$ are row checksums, and $C_{c1} = c_1 A B$, $C_{c2} = c_2 A B$ are column checksums.

_Error detection._ To verify correctness, the actual row sums of $C$ are computed:

$$C_{r1}' = C \cdot r_1 = \sum_{j=0}^{N-1} C_{:,j}, \quad C_{r2}' = C \cdot r_2 = \sum_{j=0}^{N-1} (j+1) \cdot C_{:,j} \tag{4}$$

An error is detected in row $i$ if:

$$|C_{r1}[i] - C_{r1}'[i]| > Threshold_i \tag{5}$$

_Error localization and correction._ We derive the localization and correction formulas under the single-event upset (SEU) model, where at most one error occurs per row within each detection cycle.

Let $C_{ref}$ denote the correct (fault-free) result. Define the elementwise error:

$$\delta_k := C[i][k] - C_{ref}[i][k], \quad 0 \le k \le N-1 \tag{6}$$

Under the SEU model, ideally $\delta_j \ne 0$ for exactly one position $j$, with $\delta_k = 0$ for all $k \ne j$. In practice, floating-point rounding introduces small nonzero $\delta_k$ at all positions, but soft errors produce $|\delta_j|$ significantly larger than rounding noise.

**Checksum differences.** The pre-computed checksum $C_{r1}[i] = \sum_k C_{ref}[i][k]$ and post-computation checksum $C_{r1}'[i] = \sum_k C[i][k]$ differ by the total error:

$$D_1 := C_{r1}'[i] - C_{r1}[i] = \sum_k \delta_k \approx \delta_j \tag{7}$$

Similarly, for the position-weighted checksum with encoding $w(k)$:

$$D_2 := C_{r2}'[i] - C_{r2}[i] = \sum_k w(k) \cdot \delta_k \approx w(j) \cdot \delta_j \tag{8}$$

**Localization.** The error position is recovered by taking the ratio:

$$\frac{D_2}{D_1} = \frac{\sum_k w(k) \cdot \delta_k}{\sum_k \delta_k} \approx w(j) \Rightarrow j = w^{-1}\left(\frac{D_2}{D_1}\right) \tag{9}$$

For linear encoding $w(k) = k + 1$, this simplifies to $j = D_2/D_1 - 1$. **Correction.** The error magnitude $\Delta := D_1 \approx \delta_j$ directly gives the correction:

$$C[i][j] \leftarrow C[i][j] - \Delta \approx C_{ref}[i][j] \tag{10}$$

This enables **online error correction** without recomputation. The approximations become exact when rounding errors are negligible compared to the soft error magnitude.

_Verification difference and threshold._ Due to floating-point arithmetic's non-associativity, the two computation paths ($C_{r1}$ vs. $C_{r1}'$) yield different rounding errors even without faults. The **verification difference** is:

$$E_i = C_{r1}[i] - C_{r1}'[i] \tag{11}$$

The threshold must be large enough to avoid false positives from rounding errors, yet small enough to detect actual soft errors. This fundamental tension motivates the need for tight, data-adaptive thresholds.

## 3 V-ABFT Algorithm Design

### 3.1 Floating-Point Error Model

We adopt a “black-box” model for floating-point accumulation that accounts for hardware-specific computation patterns. For a single operation:

$$fl(x \circ y) = (x \circ y)(1 + \delta u), \quad |\delta| \le 1 \tag{12}$$

where $u$ is the unit roundoff and $\circ \in \{+, \times\}$.

For an accumulation sequence of effective depth $s$, the cumulative error factor is $(1 + \delta u)^s$. In practice, $s$ depends on hardware microarchitecture (e.g., tile-based accumulation, tree reduction) and may differ between the two computation paths in Eq. (5).

### 3.2 Direct Verification Difference Modeling

Unlike A-ABFT’s approach of separately bounding errors, V-ABFT directly models the verification difference $E$:

$$E = \left| fl\left(\sum_n fl\left(\sum_k A_{mk} B_{kn}\right)\right) - fl\left(\sum_k A_{mk} fl\left(\sum_n B_{kn}\right)\right) \right| \tag{13}$$

Expanding using the floating-point model with effective error factors $e_{kn}$:

$$E = \left| \sum_n \sum_k e_{kn} A_{mk} B_{kn} \right| \tag{14}$$

where $e_{kn} = (1 + \delta u)^{s_1} - (1 + \delta u)^{s_2}$ captures the path difference.

### 3.3 Statistical Expansion

Rather than using worst-case triangle inequality bounds (which yield overly conservative thresholds), we employ statistical modeling. We decompose matrix elements using row-wise statistics:

$$A_{mk} = \mu_{Am} + \sigma_{Am} \cdot a_{mk}, \quad a_{mk} \sim F_a \tag{15}$$

$$B_{kn} = \mu_{Bk} + \sigma_{Bk} \cdot b_{kn}, \quad b_{kn} \sim F_b \tag{16}$$

where $\mu_{Am}, \sigma_{Am}$ are the mean and standard deviation of the $m$-th row of $A$, $\mu_{Bk}, \sigma_{Bk}$ are those of the $k$-th row of $B$, and $F_a, F_b$ are unit-variance distributions.

Substituting into the verification error expression:

$$E = \left| \sum_n \sum_k e_{kn} (\mu_{Am} + \sigma_{Am} a_{mk})(\mu_{Bk} + \sigma_{Bk} b_{kn}) \right| \tag{17}$$

We first sum over the $N$ columns of $B$. Since $\mu_{Bk}$ and $\sigma_{Bk}$ are constants for fixed $k$, and applying the Central Limit Theorem to the sum $\sum_n e_{kn} b_{kn}$, we define:

$$\alpha_k = \frac{\sum_n e_{kn}}{N}, \quad \beta_k = \sqrt{\frac{\sum_n e_{kn}^2}{N}} \tag{18}$$

The column sum of $B$’s random component satisfies:

$$\sum_n e_{kn} \mu_{Bk} = N \alpha_k \mu_{Bk} \tag{19}$$

$$\sum_n e_{kn} \sigma_{Bk} b_{kn} = \sqrt{N} \sigma_{Bk} \beta_k b'_k \tag{20}$$

where $b'_k \sim F'_b$ is a unit-variance random variable representing the aggregated fluctuation of $B$’s $k$-th row.

Substituting back and expanding the product of $(A + a)(B + b)$ terms:

$$E = \left| \underbrace{N \mu_{Am} \sum_k \alpha_k \mu_{Bk}}_{\text{Term 1: Bias}} + \underbrace{\sqrt{N} \mu_{Am} \sum_k \sigma_{Bk} \beta_k b'_k}_{\text{Term 2: Random B}} + \underbrace{N \sigma_{Am} \sum_k \alpha_k \mu_{Bk} a_{mk}}_{\text{Term 3: Random A}} + \underbrace{\sqrt{N} \sigma_{Am} \sum_k \sigma_{Bk} \beta_k a_{mk} b'_k}_{\text{Term 4: Interaction}} \right| \tag{21}$$

_Physical interpretation._ The four terms have distinct origins: Term 1 (Bias) is the deterministic component from mean values, proportional to $N$; Term 2 (Random B) captures fluctuations from $B$’s row variance, growing as $\sqrt{N}$; Term 3 (Random A) captures fluctuations from $A$’s row variance, growing as $\sqrt{K}$ after summing over $k$; and Term 4 (Interaction) represents second-order fluctuations when both $A$ and $B$ deviate from their means, which dominates when matrices are zero-mean.

## 3.4 Threshold Formula Derivation

To derive an engineering threshold, we apply the triangle inequality to separate deterministic and random components:

$$E \le \left| \sum_k \alpha_k N \mu_{A_m} \mu_{B_k} \right| + \left| \sum_k \beta_k \sqrt{N} \mu_{A_m} \sigma_{B_k} b'_k + \sum_k \alpha_k N \sigma_{A_m} a_{mk} \mu_{B_k} \right| + \left| \sum_k \beta_k \sqrt{N} \sigma_{A_m} a_{mk} \sigma_{B_k} b'_k \right| \tag{22}$$

For the random terms, we use the variance addition property for independent random variables: $\mathrm{Var}(\sum X_i) = \sum \mathrm{Var}(X_i)$. Terms 2 and 3 are independent (one depends on $b'_k$, the other on $a_{mk}$), so their variances add. We apply a confidence multiplier $c_\sigma$ (corresponding to the desired coverage probability).

Introducing a uniform bound $e_{\max} \ge \max\{|\alpha_k|, |\beta_k|\}$ to factor out the error coefficients:

$$T_{\text{bound}} = e_{\max} \cdot \left( \underbrace{N |\mu_{A_m}| \sum_k |\mu_{B_k}|}_{\text{Deterministic}} + c_\sigma \sqrt{\underbrace{N \mu_{A_m}^2 \sum_k \sigma_{B_k}^2 + N^2 \sigma_{A_m}^2 \sum_k \mu_{B_k}^2}_{\text{Variance of Terms 2 and 3}}} + c_\sigma \underbrace{\sqrt{N} \sigma_{A_m} \sqrt{\sum_k \sigma_{B_k}^2}}_{\text{Std of Term 4}} \right) \tag{23}$$

where $c_\sigma$ is a confidence coefficient (we use $c_\sigma = 2.5$ for approximately 99% coverage under Gaussian assumptions; this can be adjusted based on desired false positive rate tolerance).

## 3.5 Efficient Variance Estimation

Computing full variance requires $O(n)$ squared differences per row. To reduce overhead, we use the **extrema-variance bound**.

Theorem 1 (Extrema-Variance Bound). _For any sequence $x_1, x_2, \ldots, x_n$ with mean $\mu$, maximum $m = \max_i x_i$, and minimum $l = \min_i x_i$:_

$$\sigma^2 \le (m - \mu)(\mu - l) \tag{24}$$

_Proof._ Define $f(x) = (x - \mu)^2$. Since $f$ is convex, for any $x \in [l, m]$:

$$f(x) \le \frac{m - x}{m - l} f(l) + \frac{x - l}{m - l} f(m)$$

Substituting and simplifying yields $(x - \mu)^2 \le (m - \mu)(\mu - l)$ for all $x$. Since variance is the average of $(x_i - \mu)^2$, the bound follows. □

_Properties._ This bound is tight when all values cluster at the extremes (e.g., half at $l$, half at $m$), while for well-spread distributions (e.g., Gaussian), it overestimates variance by a constant factor—a conservative property that is safe for threshold computation. Most importantly, it requires only max, min, and mean statistics, all computable in a single pass with $O(n)$ complexity.

## 3.6 Determination of $e_{\max}$

The effective error coefficient $e_{\max}$ captures the maximum relative rounding error from the two computation paths. We define $e_{\max}$ empirically as:

$$e_{\max} = \max \frac{|E|}{|\text{checksum}|} \tag{25}$$

## 3.6 Determination of $e_{\max}$

The effective error coefficient $e_{\max}$ captures the maximum relative rounding error from the two computation paths. We define $e_{\max}$ empirically as:

$$e_{\max} = \max \frac{|E|}{|\text{checksum}|} \tag{25}$$

where $E$ is the actual verification difference and $\text{checksum} = A \cdot B_r$.

_Why not use the theoretical bound as denominator?_ An alternative definition would be $e_{\max} = |E|/T_{\text{bound}}$, using our theoretical bound (Eq. 5) as the denominator. However, we chose $|\text{checksum}|$ for robustness: the theoretical bound $T_{\text{bound}}$ relies on variance estimates using the extrema-variance inequality, which is loose for well-behaved matrices (yielding $e_{\max} \approx 0.1\text{–}0.2u$) but tight for adversarial distributions where data clusters at extremes. Using $|\text{checksum}|$ as denominator produces larger $e_{\max}$ values ($\approx 2u$), providing a safety margin that accommodates distribution variations. Additionally, the ratio $|E|/|\text{checksum}|$ directly measures the relative verification error, independent of our modeling assumptions.

_Theoretical analysis._ Modern accelerators (NPUs, GPUs with Tensor Cores) typically employ a “mixed-precision accumulation” strategy for low-precision GEMM: inputs are in low precision (BF16/FP16/FP8), but internal multiply-accumulate operations use higher precision (FP32), with rounding only at the final output. For BF16/FP16, the entire accumulation occurs in FP32, so each computation path incurs only one rounding error at output, yielding $e_{\max} \approx 2u$ independent of matrix dimension $K$. For FP8 (E4M3/E5M2), despite the extremely low input precision, the computation follows the same pattern (FP8 inputs → FP32 accumulation → FP16 output), so $e_{\max}$ is determined by the output precision (FP16), not the input precision—our measurements confirm $e_{\max} \approx 2u_{\text{FP16}} \approx 10^{-3}$ for both formats. For FP32, accumulation occurs in FP32 throughout, incurring rounding at each addition, so the cumulative error grows with accumulation depth, yielding $e_{\max} \propto O(\sqrt{K})$ or $O(\log K)$ depending on the reduction tree structure.

_Unified view for mixed-precision verification._ This analysis reveals a key insight: for V-ABFT threshold computation, what matters is the accumulation and output precision, not the input precision. Consequently, FP8 training (increasingly popular for LLMs) can reuse the same $e_{\max}$ as FP16 since both use FP32 accumulation with FP16 output; when verifying mixed-precision GEMM (e.g., FP8×FP8→FP16), the threshold should be computed based on the output precision; and a single $e_{\max}$ value covers multiple input precisions sharing the same accumulation strategy, reducing calibration burden.

_Verification output precision: Offline vs. Online ABFT._ A critical design choice is when to perform verification relative to the output quantization step, which dramatically affects detection sensitivity. In Offline ABFT, verification is performed after the GEMM result is written back to memory in low precision (FP16/BF16), so the checksum $C_e$ inherits the low-precision rounding error with $e_{\max} \approx 2u_{\text{output}} \approx 10^{-3}$ for FP16. In contrast, Online (Fused Kernel) ABFT performs verification before quantization while the result is still in the FP32 accumulator, achieving $e_{\max} \approx 10^{-6}$—a 1000× finer detection granularity.

_Practical recommendations._ For offline ABFT (post-hoc verification), use $e_{\max} \approx 2u_{\text{output}}$, which is suitable for debugging or spot-checking. For fused-kernel ABFT (inline verification), use $e_{\max} \approx 10^{-6}$ (FP32 level), which requires kernel modification to access FP32 accumulators before quantization but achieves ∼1000× finer detection granularity.

_Empirical validation._ We validated $e_{\max}$ scaling behavior across multiple platforms with extensive measurements.

NPU (Ascend 910B). Table 1 summarizes measured $e_{\max}$ on NPU across matrix sizes $N \in \{128, 256, \ldots, 8192\}$ with 2000 trials per configuration:

Table 1: Measured $e_{\max}$ scaling behavior on Ascend 910B NPU

| Precision | $u$       | $e_{\max}$ (recommended)        | $e_{\max}/u$           | Scales with $N$?         |
| --------- | --------- | ------------------------------- | ---------------------- | ------------------------ |
| BF16      | $2^{-8}$  | $8 \times 10^{-3}$              | $\sim 2.0$             | No                       |
| FP16      | $2^{-11}$ | $1 \times 10^{-3}$              | $\sim 2.0$             | No                       |
| FP32      | $2^{-24}$ | $2 \times 10^{-6}\sqrt{N/1024}$ | $\sim 34\sqrt{N/1024}$ | Yes ($\propto \sqrt{N}$) |

CPU and GPU (H100). We measured $e_{\max}$ for $N \times N$ square matrices on CPU (Intel Xeon) and GPU (NVIDIA H100) with 500–2000 trials per size. Table 2 summarizes the results:

Key observations reveal platform-specific behavior. On CPU, $e_{\max}$ is approximately constant (CV $<$ 12%) around 4–6$u$, with recommended values $e_{\max}^{\text{FP64}} = 6 \times 10^{-16}$ and $e_{\max}^{\text{FP32}} = 4 \times 10^{-7}$. On GPU for high precision (FP32/FP64), $e_{\max}$ grows with $\sqrt{N}$ (CV $\approx$ 34%, $R^2 > 0.88$), with fitted formulas $e_{\max}^{\text{FP64}} = 8.3 \times 10^{-18}\sqrt{N} + 2.1 \times 10^{-16}$ and $e_{\max}^{\text{FP32}} = 4.1 \times 10^{-9}\sqrt{N} + 9.4 \times 10^{-8}$. For GPU low precision (BF16/FP16/FP8), $e_{\max} \approx 2u_{\text{output}}$ (constant) due to FP32 internal accumulation, with FP8’s effective $e_{\max} \approx 1 \times 10^{-3}$ equaling the FP16 value.

**Table 2: Measured** _𝑒_ max **scaling behavior on CPU and GPU (H100)**

| Platform | Precision      | _𝑒_max/_𝑢_range  | CV    | _𝑅_<sup>2 </sup>(√*𝑁*) | Scaling   |
| -------- | -------------- | ---------------- | ----- | ---------------------- | --------- |
| CPU      | FP64           | 3.6–4.8          | 11.7% | 0.84                   | ≈constant |
| CPU      | FP32           | 5.0–6.1          | 8.4%  | 0.70                   | ≈constant |
| GPU      | FP64           | 2.7–7.1          | 34.0% | 0.88                   | ∝√*𝑁*     |
| GPU      | FP32           | 2.6–6.0          | 34.0% | 0.94                   | ∝√*𝑁*     |
| GPU      | BF16           | ∼2.0             | 5.1%  | –                      | constant  |
| GPU      | FP16           | ∼2.0             | 4.8%  | –                      | constant  |
| GPU      | FP8(E4M3/E5M2) | ∼2.0<sup>∗</sup> | 6.5%  | –                      | constant  |

**Table 3: Comparison of V-ABFT and A-ABFT for Verification**

| **Aspect**              | **A-ABFT**                      | **V-ABFT**                |
| ----------------------- | ------------------------------- | ------------------------- |
| Error modeling          | Per-operation bounds            | Direct verification diff. |
| Distribution assumption | Benford’s law(mantissa)         | Bounded variance only     |
| Bound tightness(FP64)   | 160–375×actual                  | 18–31×actual              |
| Bound tightness(FP32)   | 323–751×actual                  | 9–15×actual               |
| Complexity              | _𝑂_(_𝑝𝑛_) for _𝑝_largest values | _𝑂_(_𝑛_) for max/min/mean |
| Precision support       | PrimarilyFP64                   | BF16/FP16/FP32/FP64       |

> ∗Relative to _𝑢_ FP16, not _𝑢_ FP8; see text.

The different scaling behaviors reflect underlying hardware differences: CPUs with FMA instructions achieve near-optimal rounding, while GPU tensor cores use different accumulation strategies. Notably, all low-precision formats (BF16/FP16/FP8) share the same _𝑒_ max behavior when they use FP32 accumulation with FP16 output.

_Practical calibration protocol._ For deployment on new hardware, we recommend a one-time calibration:

- (1) Generate positive matrices with |N (1 _,_ 1)| elements (positive to avoid cancellation in denominators)

- (2) Compute relative verification error across 100k trials at representative sizes

- (3) Set _𝑒_ max to the observed maximum with 20% safety margin Reference values: GPU (H100) BF16/FP16/FP8: 1 × 10<sup>−3</sup> ; Ascend

- 910B BF16: 8 × 10<sup>−3</sup> , FP16: 1 × 10<sup>−3</sup> , FP32: 2 × 10<sup>−6</sup>√*𝐾* /1024.

## **4 Theoretical Comparison with A-ABFT**

## **4.1 A-ABFT Methodology Review**

A-ABFT [9] provides probabilistic error bounds for **inner product** operations. For computing _𝑠_ =<sup></sup><sup>_𝑛_</sup> _𝑘_ =1<sup>_𝑎𝑘_·</sup><sup>_𝑏𝑘_,theroundingerror</sup> standard deviation is bounded by:

$$\sigma(\Delta s_n) \leq \sqrt{\frac{n(n+1)(n+0.5)+2n}{24}} \cdot 2^{-t} \cdot y \tag{26}$$

where _𝑛_ is the inner product length, _𝑡_ is the mantissa bits (53 for FP64, 23 for FP32), and _𝑦_ = max | _𝑎𝑘_ · _𝑏𝑘_ | is the maximum product magnitude.

The threshold for detecting errors is set to 3 _𝜎_ (approximately 99.7% confidence under normal assumptions).

_A-ABFT for matrix verification._ A-ABFT uses partitioned encoding [ **?** ], dividing matrices into sub-blocks and computing checksums per block. The parameter _𝑦_ is determined by finding the _𝑝_ largest absolute values in each row/column. For _𝑛_ × _𝑛_ matrices with elements in [−1 _,_ 1], the effective _𝑦_ ≈ 21 based on empirical calibration from the original paper’s experiments on NVIDIA K20C GPU.

## 4.2 Limitations of A-ABFT

While A-ABFT represents a significant advance in autonomous threshold determination, it has several limitations when applied to matrix verification:

_1. Designed for inner products, not matrix verification._ A-ABFT provides error bounds for single inner product operations. Extending it to ABFT checksum verification requires bounding checksum errors and row-sum errors independently, then combining them conservatively. This ignores potential error cancellation between computation paths, inflating the final threshold unnecessarily.

_2. Conservative error accumulation._ A-ABFT’s threshold grows with $\sqrt{n(n+1)(n+0.5)+2n} \sim O(n^{1.5})$, leading to increasingly loose bounds for larger matrices.

_3. Worst-case element bounds._ The parameter $y = \max |a_k \cdot b_k|$ uses worst-case element magnitudes as the scaling factor, which becomes increasingly loose for large matrices with varied element magnitudes.

_4. Distribution-dependent $y$ estimation._ Computing $y$ requires finding the $p$ largest absolute values, adding $O(pn)$ complexity, and the optimal $p$ depends on data distribution characteristics.

## 4.3 Bound Tightness Comparison

_Verification difference level._ Table 3 summarizes the key differences between A-ABFT and V-ABFT.

Table 3: Comparison of V-ABFT and A-ABFT for Verification

| Aspect                  | A-ABFT                         | V-ABFT                    |
| ----------------------- | ------------------------------ | ------------------------- |
| Error modeling          | Per-operation bounds           | Direct verification diff. |
| Distribution assumption | Benford’s law (mantissa)       | Bounded variance only     |
| Bound tightness (FP64)  | 160–375× actual                | 18–31× actual             |
| Bound tightness (FP32)  | 323–751× actual                | 9–15× actual              |
| Complexity              | $O(pn)$ for $p$ largest values | $O(n)$ for max/min/mean   |
| Precision support       | Primarily FP64                 | BF16/FP16/FP32/FP64       |

V-ABFT achieves 11–23× tighter bounds for FP64, 16–48× for FP32, and 6–27× for BF16 compared to A-ABFT, while maintaining zero false positive rate.

## 4.4 Complexity Analysis

For a matrix with $K$ elements per row, A-ABFT requires finding the $p$ largest absolute values, costing $O(pK)$ or $O(K \log p)$ with heap-based selection, while V-ABFT requires only one pass for max, min, and sum, costing $O(K)$.

## 5 Implementation

## 5.1 Algorithm Pseudocode

## 5.2 Integration with Block-wise ABFT

For large matrices, block-wise ABFT partitions computation into tiles, reducing per-block rounding errors. V-ABFT integrates naturally with this approach:

- (1) Compute row statistics (max, min, mean) for each block of $A$ and $B$
- (2) Apply V-ABFT threshold formula per block
- (3) Aggregate block checksums for final verification

On Ascend 910B with typical tile sizes $(M, K, N) = (128, 1024, 256)$, this achieves reliable detection while keeping overhead within the GEMM pipeline’s slack.

**Algorithm 1** V-ABFT Threshold Computation

**Require:** Row $m$ of matrix $A$, matrix $B$, precision parameters $e_{\max}$, $c_\sigma$

**Ensure:** Threshold $T_m$ for row $m$

1: $\mu_A \leftarrow \text{mean}(A[m, :])$
2: $\sigma_A^2 \leftarrow (\max(A[m, :]) - \mu_A)(\mu_A - \min(A[m, :]))$
3: **for** $k = 0$ to $K - 1$ **do**
4: $\quad \mu_{Bk} \leftarrow \text{mean}(B[k, :])$
5: $\quad \sigma_{Bk}^2 \leftarrow (\max(B[k, :]) - \mu_{Bk})(\mu_{Bk} - \min(B[k, :]))$
6: **end for**
7: $T_{\text{det}} \leftarrow N \cdot |\mu_A| \cdot \sum_k |\mu_{Bk}|$
8: $T_{\text{var23}} \leftarrow c_\sigma \sqrt{N \sum_k \mu_A^2 \sigma_{Bk}^2 + N^2 \sigma_A^2 \sum_k \mu_{Bk}^2}$
9: $T_{\text{var4}} \leftarrow c_\sigma \sqrt{N} \cdot \sigma_A \cdot \sqrt{\sum_k \sigma_{Bk}^2}$
10: **return** $e_{\max} \cdot (T_{\text{det}} + T_{\text{var23}} + T_{\text{var4}})$

**Table 4: Threshold Tightness (FP64, U(−1, 1), mpmath baseline, 20 trials)**

| **Size**  | **Actual Diff** | **A-ABFT** | **V-ABFT** | **A-Tight** | **V-Tight** |
| --------- | --------------- | ---------- | ---------- | ----------- | ----------- |
| 128×128   | 1.27e-14        | 2.08e-12   | 1.87e-13   | 164×        | 15×         |
| 256×256   | 3.64e-14        | 5.87e-12   | 4.34e-13   | 161×        | 12×         |
| 512×512   | 1.04e-13        | 1.66e-11   | 1.01e-12   | 160×        | 10×         |
| 1024×1024 | 2.95e-13        | 4.68e-11   | 2.41e-12   | 159×        | 8×          |
| 2048×2048 | 8.22e-13        | 1.32e-10   | 5.96e-12   | 161×        | 7×          |

**Table 5: Threshold Tightness (FP32, U(−1, 1), FP64 baseline, 100 trials)**

| **Size**  | **Actual Diff** | **A-ABFT** | **V-ABFT** | **A-Tight** | **V-Tight** |
| --------- | --------------- | ---------- | ---------- | ----------- | ----------- |
| 128×128   | 6.96e-6         | 2.23e-3    | 9.19e-5    | 321×        | 13×         |
| 256×256   | 1.02e-5         | 6.30e-3    | 2.09e-4    | 616×        | 20×         |
| 512×512   | 2.81e-5         | 1.78e-2    | 4.93e-4    | 633×        | 18×         |
| 1024×1024 | 1.57e-4         | 5.03e-2    | 1.19e-3    | 321×        | 8×          |
| 2048×2048 | 4.41e-4         | 1.42e-1    | 2.94e-3    | 322×        | 7×          |

## 6 Evaluation

## 6.1 Experimental Setup

_Hardware._ We evaluate V-ABFT on three platforms:

- **NPU**: Ascend 910B with CANN 8.2

- **GPU**: NVIDIA H100 with CUDA 12.0

- **CPU**: Intel Xeon (H100 server) with PyTorch 2.1

_Distributions tested._

- N (10<sup>−6</sup>, 1): Near-zero mean, common in normalized activations

- N (1, 1): Non-zero mean, stress test for A-ABFT

- U(−1, 1): Uniform distribution

- Truncated N (0, 1) in [−1, 1]: Bounded distributions

_Error injection._ Single bit-flips in exponent positions (bits 7–15 for BF16), both 0 → 1 and 1 → 0 directions.

_Metrics._ False Positive Rate (FPR): incorrect fault alarms on clean data. Detection Rate (DR): correct identification of injected errors. Tightness: threshold divided by actual verification error (lower is better).

**Table 6: Threshold Tightness (BF16, U(0, 1), GPU H100, 100 trials)**

| **Size**  | **Actual Diff** | **A-ABFT** | **V-ABFT** | **A-Tight** | **V-Tight** |
| --------- | --------------- | ---------- | ---------- | ----------- | ----------- |
| 128×128   | 8.41e-1         | 2.53e+2    | 4.05e+1    | 300×        | 48×         |
| 256×256   | 2.27e+0         | 1.38e+3    | 1.53e+2    | 611×        | 67×         |
| 512×512   | 6.24e+0         | 7.66e+3    | 5.85e+2    | 1229×       | 94×         |
| 1024×1024 | 1.83e+1         | 4.25e+4    | 2.27e+3    | 2324×       | 124×        |
| 2048×2048 | 5.59e+1         | 2.37e+5    | 8.86e+3    | 4233×       | 158×        |

**Table 7: Recommended** _𝑒_ max **across platforms**

| **Platform** | **Precision** | _𝑒_max                                            | _𝑒_max/_𝑢_           | **N-dependence** |
| ------------ | ------------- | ------------------------------------------------- | -------------------- | ---------------- |
| CPU (Xeon)   | FP64          | 6×10<sup>−16</sup>                                | ∼5                   | Constant         |
| CPU (Xeon)   | FP32          | 4×10<sup>−7</sup>                                 | ∼6                   | Constant         |
| GPU (H100)   | FP64          | 1.0×10<sup>−17</sup>√<br>_𝑁_+2.5×10<sup>−16</sup> | 3–6                  | ∝<br>√<br>_𝑁_    |
| GPU (H100)   | FP32          | 5.0×10<sup>−9</sup>√<br>_𝑁_+1.2×10<sup>−7</sup>   | 3–6                  | ∝<br>√<br>_𝑁_    |
| GPU (H100)   | BF16          | 8×10<sup>−3</sup>                                 | ∼2                   | Constant         |
| GPU (H100)   | FP16          | 1×10<sup>−3</sup>                                 | ∼2                   | Constant         |
| NPU (910B)   | BF16          | 8×10<sup>−3</sup>                                 | ∼2                   | Constant         |
| NPU (910B)   | FP16          | 1×10<sup>−3</sup>                                 | ∼2                   | Constant         |
| NPU (910B)   | FP32          | 2×10<sup>−6</sup>√<br>_𝑁_/1024                    | ∼34<br>√<br>_𝑁_/1024 | ∝<br>√<br>_𝑁_    |

## **6.2 Threshold Tightness on CPU and GPU**

Table 5 shows FP32 results with FP64 baseline.

We compare V-ABFT and A-ABFT threshold tightness on CPU platforms using PyTorch, following the experimental setup of A-ABFT [9]: matrices are drawn from U(−1, 1) uniform distribution. For FP64 testing, we use the mpmath library (100 decimal places precision) as baseline to accurately measure the true verification difference; for FP32, we use FP64 as the baseline precision.

Table 6 shows BF16 results on GPU with computed _𝑦_ = max | _𝐴_ |× max |<sup></sup> _𝑗_<sup>_𝐵_</sup> _𝑘𝑗_<sup>|.</sup>

Key observations demonstrate V-ABFT’s consistent advantage: for FP64, V-ABFT achieves 7–15× tightness compared to A-ABFT’s 159–164×, representing a 11–23× improvement; for FP32, V-ABFT achieves 7–20× tightness compared to A-ABFT’s 321–633×, representing a 16–48× improvement; for BF16, V-ABFT achieves 48– <u>158× tightness compared to A-ABFT’s 300–4233×, representing a</u> 24·· 6–27× improvement. Notably, A-ABFT’s tightness degrades with matrix size due to its _𝑂_ ( _𝑛_<sup>1.5</sup> ) variance coefficient, while V-ABFT remains stable. Both methods achieve 0% false positive rate across all configurations when A-ABFT uses computed _𝑦_ values.

_Reproduction of A-ABFT.._ We faithfully reproduce the A-ABFT algorithm using the formula from [9]: _𝜎_ (Δ _𝑠𝑛_ ) ≤ √ ( _𝑛_ ( _𝑛_ + 1)( _𝑛_ + 0.5) + 2 _𝑛_ )/24·· 2<sup>−</sup><sup>_𝑡_</sup> · _𝑦_ , with _𝑦_ = 21 (the empirical value from the original paper corresponding to block size ≈150 partitioned encoding) and threshold = 3 _𝜎_ . Our reproduction closely matches the original A-ABFT paper’s Table II results: at 512 × 512 FP64, our A-ABFT threshold is 0.99× the paper’s value (1.66 × 10<sup>−11</sup> vs. 1.68 × 10<sup>−11</sup> ), and similar ratios (0.91–0.99×) hold across all tested sizes (512–2048). This validates the correctness of our comparison methodology.

## **6.3** _𝑒_max Calibration Results

Table 7 shows measured _𝑒_max values across platforms, validating our theoretical analysis of hardware-dependent error accumulation.

## 6.3 _𝑒_ max Calibration Results

Table 7 shows measured _𝑒_ max values across platforms, validating our theoretical analysis of hardware-dependent error accumulation.

Table 4 shows FP64 results with mpmath high-precision baseline.

**Table 8: V-ABFT Detection Rate (%) for BF16, Matrix Size (128, 1024, 256)**

| Bit         | N(10<sup>−6</sup>, 1) | N(1, 1) | U(−1, 1) | Truncated N |
| ----------- | --------------------- | ------- | -------- | ----------- |
| 7 (exp LSB) | 0.01                  | 0.00    | 19.66    | 10.90       |
| 8           | 36.70                 | 69.55   | 46.85    | 36.49       |
| 9           | 73.48                 | 100.00  | 75.03    | 99.38       |
| 10          | 99.99                 | –       | 99.86    | 99.96       |
| 11          | 100.00                | 100.00  | 100.00   | 100.00      |
| 12          | 100.00                | 100.00  | 100.00   | 100.00      |
| 13          | 100.00                | 100.00  | 100.00   | 100.00      |
| 14          | 100.00                | –       | 100.00   | 100.00      |

**Table 9: V-ABFT Detection Rate (%) at Different Scales (BF16)**

| Bit | (128, 4096, 256) N(10<sup>−6</sup>, 1) | (128, 4096, 256) Trunc. N | (4096, 4096, 4096) N(10<sup>−6</sup>, 1) | (4096, 4096, 4096) Trunc. N |
| --- | -------------------------------------- | ------------------------- | ---------------------------------------- | --------------------------- |
| 9   | 39.86                                  | 97.46                     | 0.00                                     | 67.54                       |
| 10  | 99.98                                  | 99.99                     | 96.41                                    | 100.00                      |
| 11  | 100.00                                 | 100.00                    | 100.00                                   | 100.00                      |

Platform-specific observations explain these variations: on CPU, _𝑒_ max is constant (∼ 5–6 _𝑢_) due to FMA instructions providing optimal rounding; on GPU for FP32/FP64, _𝑒_ max grows with √ _𝑁_ (R<sup>2</sup> _>_ 0 _._ 88) likely due to tensor core accumulation strategies; for GPU BF16/FP16, _𝑒_ max ≈ 2 _𝑢_ is constant because GPU uses FP32 internal accumulation for low-precision operations; similarly, NPU BF16/FP16 shows constant _𝑒_ max ≈ 2 _𝑢_ because internal accumulation uses FP32 with only output rounding; while NPU FP32 exhibits _𝑒_ max ∝ √ _𝑁_ due to per-step rounding in accumulation.

## 6.4 False Positive Rate

V-ABFT achieves zero false positive rate across all tested distributions (N (10<sup>−6</sup>, 1), N (1, 1), U(−1, 1), truncated N) and all three precisions (BF16, FP16, FP32) over 100k trials per configuration. Both V-ABFT and A-ABFT maintain 0% FPR when properly implemented, as the thresholds are designed to bound the maximum expected rounding error.

## 6.5 Detection Rate

Table 8 shows V-ABFT achieves 100% detection for bit positions 11–14 (the most impactful exponent bits) and >99% for bit 10. Lower bits (7–9) have reduced detection rates as expected—these cause smaller magnitude changes that may fall within the rounding error margin.

## 6.6 Scalability with Matrix Size

As matrix size increases, accumulated rounding errors grow, reducing detection sensitivity for lower bits. However, V-ABFT maintains 100% detection for the most critical higher exponent bits even at 4096<sup>3</sup> scale.

## 6.7 Real Model Data

We validated V-ABFT on actual model weights. For LLaMA-7B, we tested 111 weight matrices with 0% FPR using V-ABFT thresholds. For GPT-2, we performed 5,379 GEMM verifications with 0% FPR.

For ViT-B/32, we conducted 50 epochs of fine-tuning with 5,937 sampled verifications, all achieving 0% FPR.

## 6.8 Performance Overhead

When integrated into the FTAN-GEMM framework on Ascend 910B, V-ABFT threshold computation adds <2% additional overhead, with total fault-tolerant GEMM overhead averaging 11.98%. For comparison, DMR (Double Modular Redundancy) incurs >200% overhead.

## 7 Related Work

_ABFT origins._ Huang and Abraham [5] introduced ABFT for matrix operations, enabling error detection through checksum encoding. Subsequent work extended this to parallel systems [12] and fail-stop failures [13].

_Threshold determination._ Early approaches used experimental calibration [6] or conservative analytical bounds [7]. SEA-ABFT [8] simplified error analysis but remained loose. A-ABFT [9] introduced probabilistic bounds but with restrictive assumptions.

_ABFT for deep learning._ Recent work has adapted ABFT for GPU-accelerated training [14], Transformer attention [15], and CNN convolutions [16]. However, these focus on system integration rather than threshold methodology.

_Mixed-precision challenges._ The shift to BF16/FP16 training [17] has exposed limitations of FP64-era threshold methods, motivating our work.

## 8 Conclusion

We presented V-ABFT, a variance-based adaptive threshold algorithm for fault-tolerant matrix multiplication. By directly modeling verification differences through statistical variance estimation, V-ABFT achieves bounds within 7–20× of actual rounding errors for FP32/FP64 and 48–158× for BF16—a 6–48× improvement over A-ABFT—while eliminating false positives across diverse distributions.

A key insight is that verification error depends on _output precision_, not input precision. For fused-kernel ABFT that verifies before output quantization, low-precision GEMM can achieve FP32-level thresholds (_𝑒_<sub>max</sub> ≈ 10<sup>−6</sup>), representing ∼1000× finer detection granularity compared to offline verification with low-precision output (_𝑒_<sub>max</sub> ≈ 10<sup>−3</sup>). This finding enables detecting significantly smaller errors in mixed-precision training.

The algorithm’s _𝑂_(_𝑛_) complexity and platform-agnostic design make it practical for production deployment in mixed-precision deep learning systems.

Future work includes developing theoretical guarantees for the extrema-variance bound under specific distribution families, and integrating with emerging accelerator architectures.

## References

- [1] D. Patel and G. Wong, “GPT-4 Architecture, Infrastructure, Training Dataset, Costs, Vision, MoE,” SemiAnalysis, Jul. 2023.
- [2] H. D. Dixit et al., “Silent Data Corruptions at Scale,” in Proc. SYSTOR, 2021.
- [3] R. C. Baumann, “Soft errors in advanced computer systems,” IEEE Design & Test of Computers, vol. 22, no. 3, pp. 258–266, 2005.
- [4] G. Li et al., “Understanding Error Propagation in Deep Learning Neural Network (DNN) Accelerators and Applications,” in Proc. SC, 2017.
- [5] K.-H. Huang and J. A. Abraham, “Algorithm-Based Fault Tolerance for Matrix Operations,” IEEE Trans. Computers, 1984.
- [6] P. Banerjee et al., “Algorithm-Based Fault Tolerance on a Hypercube Multiprocessor,” IEEE Trans. Computers, vol. 39, no. 9, pp. 1132–1124, 1990.
- [7] N. J. Higham, Accuracy and Stability of Numerical Algorithms. SIAM, 1996.
- [8] A. Roy-Chowdhury and P. Banerjee, “Tolerance Determination for Algorithm-Based Checks using Simplified Error Analysis Techniques,” in Proc. FTCS, 1993.
- [9] C. Braun, S. Halder, and H. J. Wunderlich, “A-ABFT: Autonomous Algorithm-Based Fault Tolerance for Matrix Multiplications on Graphics Processing Units,” in Proc. DSN, 2014.
- [10] J. F. Ziegler et al., “IBM experiments in soft fails in computer electronics (1978–1994),” IBM J. Research and Development, vol. 40, no. 1, pp. 3–18, 1996.
- [11] E. Ibe et al., “Impact of Scaling on Neutron-Induced Soft Error in SRAMs From a 250 nm to a 22 nm Design Rule,” IEEE Trans. Electron Devices, vol. 57, no. 7, pp. 1527–1538, 2010.
- [12] Z. Chen and J. Dongarra, “Algorithm-based fault tolerance for fail-stop failures,” IEEE Trans. Parallel and Distributed Systems, vol. 19, no. 12, pp. 1628–1638, 2008.
- [13] G. Bosilca et al., “Algorithm-based fault tolerance applied to high performance computing,” J. Parallel and Distributed Computing, vol. 69, no. 4, pp. 410–416, 2009.
- [14] L. Wu et al., “FT-GEMM: Algorithm-Based Fault Tolerance for General Matrix Multiplication on GPUs,” in Proc. SC, 2020.
- [15] Y. Liang et al., “ATTNChecker: Highly-Optimized Fault Tolerant Attention for Large Language Model Training,” in Proc. PPoPP, 2025.
- [16] K. Zhao et al., “FT-CNN: Algorithm-Based Fault Tolerance for Convolutional Neural Networks,” IEEE Trans. Parallel and Distributed Systems, 2021.
- [17] P. Micikevicius et al., “Mixed Precision Training,” in Proc. ICLR, 2018.
