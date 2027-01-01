# CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layouts

> **Paper metadata**
>
> - **Authors:** Steve Rhyner, Yubo Gao, Stefan de Lasa, Sankeerth Durvasula, Nandita Vijaykumar
> - **Published:** 2026-11-16
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2611.21584v1`
> - **Source URL:** https://arxiv.org/abs/2611.21584v1
> - **Edition:** arxiv:2611.21584v1
> - **Ingest source:** `README/Papers/pdfs/2026-rhyner-certisum-bitwise-identical-mxfp4-training-across.pdf`
> - **PDF SHA-256:** `be5f9a3bcd5325a1c7352fcea87f081af3beaba3c25c0393b1ebb2b887a6b108`
> - **HTML SHA-256:** `bbf25013ea9c336af6d7e74f17b272acbe021ed12d97a4a340f4b64568578ef0`
> - **Evidence Digest:** `da7bd10a7b74435305267286b22719ed8416ed96c9f442f7c2a7573b13b59acc`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [NumericBridge: Mitigating Numerical Discrepancies in Existing GPU and NPU Stacks at Scale](./2026-xie-numericbridge-mitigating-numerical-discrepancies-existing-gpu.md) — cites this paper (arXiv:2611.21584)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

marginparsep has been altered. topmargin has been altered. marginparwidth has been altered. marginparpush has been altered.

**The page layout violates the ICML style.**

Please do not change the page layout, or include packages like geometry, savetrees, or fullpage, which change it for you.

We’re not able to reliably undo arbitrary changes to the style. Please remove the offending package(s), or layout-changing commands and try again.

CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layouts

**Steve Rhyner** ^1^2 **Yubo Gao** ^1^2^3 **Stefan de Lasa** ^1^2 **Sankeerth Durvasula** ^1^2 **Nandita Vijaykumar** ^1^2

(Footnote †: footnotetext: ^1University of Toronto ^2Vector Institute ^3NVIDIA. Correspondence to: Steve Rhyner <rhyners@cs.utoronto.ca>.)

## Abstract

Training with MXFP4, a 4-bit microscaling format, is non-deterministic: identical inputs can produce different results across parallelism layouts and GPU vendors. These differences complicate debugging and training audits and can cause training and inference engines to disagree. We present CertiSum to make MXFP4 training bitwise invariant across runs, parallelism layouts, and GPU vendors. Its key insight is that native FP32 accumulation of MXFP4 products is often already exact for every summation order. CertiSum collects statistics during quantization to certify native matrix multiplication results, recomputes uncertified outputs exactly, and uses exact kernels directly where certification rarely succeeds. CertiSum keeps quantization blocks unchanged across layouts and merges partial sums without rounding, including in attention and weight-gradient computation. In 200-step Qwen3-8B-Base experiments, CertiSum preserves training states bit for bit across AMD MI350X and NVIDIA GB200 and across changes in data, tensor, and context parallelism on MI350X. Across three 8B–14B models on FineWeb-Edu using MI350X, it adds 11.8–60.5% to training-step latency relative to its non-exact MXFP4 counterpart at the larger evaluated input shapes, with speedups of up to $1.24\times$ over BF16 and $1.70\times$ over deterministic BF16.

## 1 Introduction & Motivation

The growing scale of large language models (LLMs) has made compute, memory, and energy major costs of training, motivating narrower numerical formats Brown et al. (2020); Gholami et al. (2024); NVIDIA et al. (2026). Recent developments in low-precision formats have allowed 4-bit floating-point (FP4) and its corresponding microscaling (MX) format, MXFP4, to serve production models such as OpenAI’s gpt-oss OpenAI et al. (2025). Compared to FP8, FP4 halves memory use and at least doubles matrix throughput on modern accelerators NVIDIA et al. (2026). With the correct training recipe, MXFP4 has been shown to achieve model quality close to BF16 at a significantly lower estimated cost of the backward pass Tseng et al. (2025).

Figure 1: Qwen3-8B-Base Yang et al. (2025) on FineWeb-Edu Penedo et al. (2024), trained on 4 GPUs instead of 2, all else identical. (a) Differing greedy next-token predictions before training. (b) Relative training-loss difference (centered 10-step mean). Repeating the run of each format on two GPUs reproduces the result bit for bit; CertiSum (§3) differs in neither predictions nor loss.

Like all floating-point (FP) training, low-precision training is affected by non-determinism. Reductions in machine learning (ML) frameworks can return bitwise-different outputs for the same inputs, for two reasons. First, floating-point addition is non-associative, so the result depends on the summation order, which is set by how each reduction is split across GPUs by data, tensor, and context parallelism (DP, TP, CP) Li et al. (2020); Shoeybi et al. (2019); Liu et al. (2024) and across streaming multiprocessors (SMs) within each kernel. We call this partitioning the _parallelism layout_ (§2.3). Atomic additions, common in the attention backward pass Qiang et al. (2026); Shah et al. (2024), further make the order depend on thread scheduling. Second, the kernel that performs a given operation is itself not fixed. Autotuners and framework heuristics select among implementations based on shape, hardware, and timing measurements, and different implementations reduce in different orders.

Non-determinism undermines several common ML workflows. In reinforcement learning (RL), an inference engine samples tokens and a training engine independently computes their log-probabilities. The two engines often use different kernels and parallelism layouts Sheng et al. (2025); MiniMax et al. (2025), so nominally on-policy training becomes off-policy Yao et al. (2025). Debugging a training run requires reproducing a step with its exact parallelism layout and kernel selection. Without determinism, discrepancies caused by non-deterministic execution are hard to distinguish from implementation errors Aithal et al. (2026), such as a numerically unstable algorithm (e.g., a naïve exponential in softmax). Non-determinism also weakens kernel testing. A kernel and its reference implementation sum in different orders, so tests must compare them within a tolerance, and such tolerances could accept many incorrect kernels Sarkar (2026); Shah and Shrestha (2026). Training audits, which re-execute a published training run, possibly on different accelerators, to verify that the released weights follow from the claimed data and code, rely on reproducibility as well. Without it, a backdoor in the model may go undetected Donaghy et al. (2026).

MXFP4 training is more sensitive to the parallelism layout than BF16 training. Figure 1 measures how an LLM’s output tokens and training loss change when training partitions the model across 4 GPUs instead of 2 (using tensor parallelism). Under MXFP4, $18\times$ more output tokens change than under BF16. The workflows above are therefore most affected in the low-precision formats that make training cheaper.

To address this, we propose CertiSum, a method that provides _invariance_, the property that the values an LLM workload produces depend only on the model and its inputs, not on how or where the computation executes. These values are the model outputs during inference and the losses, gradients, parameters, and optimizer states during training. We target three forms of invariance. Values must be identical across repeated runs with the same configuration (_run-to-run invariance_), across parallelism layouts and micro-batch counts (_parallelization invariance_), and across accelerators from different vendors (_hardware invariance_). Kernels may use any reduction strategy that yields invariant results. We aim to provide these invariances at low latency overhead relative to non-deterministic execution. At production scale, even small overheads are costly Grattafiori et al. (2024); Meta (2024).

Prior work provides only a subset of these invariances, or provides all of them at high cost (Table 1). Order-fixing systems Aithal et al. (2026); He and Thinking Machines Lab (2025); Zhang et al. (2026); Jiang and SkyRL Team (2026); Li et al. (2023) provide run-to-run invariance but no hardware invariance across vendors. Most provide parallelization invariance only for specific layout changes (batch size, TP, or DP degree), and some only in the forward pass. Cross-hardware replay Donaghy et al. (2026) provides hardware invariance at 5.2–6.8$\times$ the runtime of BF16 training. Order-free summation methods Ahrens et al. (2020); Collange et al. (2015); Iakymchuk et al. (2016) provide all three invariances but with high overhead (up to 16$\times$ slower than a non-reproducible general matrix multiplication (GEMM) Iakymchuk et al. (2016)), since they pay for exactness on every reduction. FoldAttention Achanta (2026) avoids this overhead but covers only attention. Exact and emulated GEMMs either guarantee exactness only up to a reduction length fixed before runtime Hayashi et al. (2026) or target FP64 accuracy rather than invariance Schwarz et al. (2026). No existing system provides all three invariances for MXFP4 training across DP, TP, and CP with low overhead.

Table 1: Comparison with prior work. A ✓ means guaranteed or supported, $\LEFTcircle$ partial or argued only, ✗ not provided or out of scope, – not addressed, and n/r not reported. Overhead is latency relative to non-deterministic execution. ^a NVIDIA GPUs only. ^b 236% across GPU types (CNNs). ^c Claimed for any device count; no replay on a different device count is reported. ^d CPU only. ^e Latency overhead of 1.2-1.6$\times$ argued from previous work. ^f GEMM latency overhead Iakymchuk et al. (2016). ^g Attention only. ^h Targets accuracy, not reproducibility.

|                     |                                                        | Run-to-       | Parallelization |                 |               |               | Hard-           | Order-        | Back-         | Overhead           | Precision    |
| ------------------- | ------------------------------------------------------ | ------------- | --------------- | --------------- | ------------- | ------------- | --------------- | ------------- | ------------- | ------------------ | ------------ |
|                     |                                                        | run           | Batch           | DP              | TP            | CP            | ware            | free          | ward          | (reported)         | (evaluated)  |
| _Order-_ _fixing_   | Megatron Core Aithal et al. (2026)                     | ✓             | ✗               | ✗               | ✗             | ✗             | ✗               | ✗             | ✓             | 2%                 | FP8, FP4     |
| _Order-_ _fixing_   | Batch-inv. kernels He and Thinking Machines Lab (2025) | ✓             | ✓               | –               | –             | –             | –               | ✗             | ✗             | 1.6–2.1$\times$    | BF16         |
| _Order-_ _fixing_   | TBIK Zhang et al. (2026)                               | ✓             | ✓               | $\LEFTcircle$   | ✓             | –             | –               | ✗             | –             | 22–63%             | BF16         |
| _Order-_ _fixing_   | IsoExec Jiang and SkyRL Team (2026)                    | $\LEFTcircle$ | ✓               | $\LEFTcircle$   | ✓             | ✗             | –               | ✗             | –             | 25%                | n/r          |
| _Order-_ _fixing_   | EasyScale Li et al. (2023)                             | ✓             | ✗               | ✓               | –             | –             | $\LEFTcircle$^a | ✗             | ✓             | $<$1%^b            | n/r          |
| _Cross-_ _hardware_ | OPEN-1B Donaghy et al. (2026)                          | ✓             | –               | $\LEFTcircle$^c | –             | –             | ✓               | ✗             | ✓             | 5.2–6.8$\times$    | INT8 + BF16  |
| _Cross-_ _hardware_ | RepDL Xie et al. (2025b)                               | $\LEFTcircle$ | $\LEFTcircle$   | –               | –             | –             | $\LEFTcircle$   | ✗             | $\LEFTcircle$ | n/r                | FP32         |
| _Order-_ _free_     | ReproBLAS Ahrens et al. (2020)                         | ✓             | $\LEFTcircle$   | $\LEFTcircle$   | $\LEFTcircle$ | $\LEFTcircle$ | $\LEFTcircle$^d | ✓             | –             | n/r^e              | FP32, FP64   |
| _Order-_ _free_     | ExBLAS Collange et al. (2015)                          | ✓             | $\LEFTcircle$   | $\LEFTcircle$   | $\LEFTcircle$ | $\LEFTcircle$ | ✓               | ✓             | –             | $\leq$16$\times$^f | FP64         |
| _Order-_ _free_     | FoldAttention^g Achanta (2026)                         | ✓             | ✓               | –               | –             | –             | –               | $\LEFTcircle$ | ✓             | $\approx$0%        | BF16         |
| _Exact_ _GEMM_      | AWE Hayashi et al. (2026)                              | $\LEFTcircle$ | –               | –               | –             | –             | $\LEFTcircle$   | ✓             | –             | n/r                | INT8 on FP4  |
| _Exact_ _GEMM_      | ADP Schwarz et al. (2026)                              | –             | –               | –               | –             | –             | –               | $\LEFTcircle$ | –             | $<$10%^h           | FP64 on INT8 |
|                     | **Ours (CertiSum)**                                    | ✓             | ✓               | ✓               | ✓             | ✓             | ✓               | ✓             | ✓             | 11.8–60.5%         | MXFP4        |

Figure 2: Upper bound on the significand bits needed for exact MXFP4 accumulation in any order, for GEMM outputs over 200 steps of training Qwen3-8B-Base on FineWeb-Edu. The bound uses the sum of absolute products; the shaded panel magnifies the tail (log scale).

Achieving these invariances at low overhead is difficult. Fixing the summation order does not suffice for hardware invariance, because vendors round low-precision GEMM intermediates differently Xie et al. (2025a), and the same order then yields different bits. Exact summation is invariant to both order and vendor, but it costs more than native FP32 accumulation, and whether that cost is necessary depends on run-time values. MXFP4 GEMMs typically accumulate in FP32 NVIDIA (2026b); Salykov et al. (2025) and are exact only if every partial sum fits within the accumulator’s 24-bit significand and exponent range Hayashi et al. (2026). This depends on the operands’ block scales, the reduction length, and the hardware’s summation order. Exact methods that ignore run-time values must provision for the widest possible value spread Collange et al. (2015), paying this cost on every reduction even when native FP32 accumulation would have been exact. Methods that inspect values avoid this cost, but read both input matrices in an extra pass before every GEMM Schwarz et al. (2026).

Neither approach exploits the common case in which FP32’s significand is wide enough for exact accumulation (Figure 2). Our **key idea** is to certify this cheaply at run time, so that CertiSum keeps the output of the fast native MXFP4 GEMM and pays for exact computation only where certification fails or is not attempted. CertiSum evaluates increasingly expensive certificates, each a sufficient condition for exactness. The cheapest uses row statistics gathered in the same pass as quantization, so checking an output takes constant work independent of the reduction length. This works because MXFP4 elements have few significand bits under a shared per-block scale. On FineWeb-Edu, exact accumulation in any order needs at most 24 bits for 99.2% of GEMM outputs. CertiSum skips the native GEMM for attention and nearly all weight-gradient GEMMs and runs them directly on exact kernels, which account for 46–68% of training-step GEMM FLOPs (Appendix F).

We make the following key contributions.

- •

We identify hardware invariance as a requirement for reproducible MXFP4 training, which existing methods either do not provide or provide at several times the runtime of native execution.

- •

We present CertiSum, a method that provides all three invariances for MXFP4 training with low overhead by certifying native MXFP4 GEMM results as exact at run time and computing the remaining outputs exactly.

- •

We show that CertiSum produces bitwise-identical Qwen3-8B-Base training across DP, TP, and CP layouts and across AMD MI350X and NVIDIA GB200. For Qwen3-8B-Base, Qwen3-14B-Base, and Llama-3.1-8B on FineWeb-Edu using AMD MI350X, it adds 11.8–60.5% latency over its non-exact MXFP4 counterpart at the larger evaluated input shapes, where it remains faster than our BF16 and torchtitan baselines, and 15.4–77.3% at the smaller ones.

## 2 Background

### 2.1 Microscaling Formats

MXFP4, the 4-bit member of the Microscaling (MX) format family, stores each value in 4.25 bits on average, $3.8\times$ fewer bits than BF16. This reduces arithmetic cost as well as the memory and bandwidth costs that limit LLM serving Gholami et al. (2024), while additional techniques mitigate model accuracy degradation Tseng et al. (2025); Darvish Rouhani et al. (2023b); Gao et al. (2026). NVIDIA Blackwell and AMD MI350X GPUs support MXFP4 GEMMs natively Alvarez et al. (2025); Advanced Micro Devices (2026c).

The OCP MX specification Darvish Rouhani et al. (2023a) defines block-scaled formats in which $k$ low-bit elements $P_{1},\dots,P_{k}$ share one scale $X$. Each element decodes to $v_{i}=X\cdot P_{i}$. MXFP4 uses $k=32$, E2M1 elements, which take the values $0,\pm 0.5,\pm 1,\pm 1.5,\pm 2,\pm 3,\pm 4,\pm 6$, and an E8M0 scale, which is a power of two. A block of wider-format values $V_{1},\dots,V_{k}$ is quantized by choosing $X$ as a power of two from the block’s largest magnitude and rounding each $V_{i}/X$ to the nearest E2M1 value.

Computing $AB^{\top}$, with MXFP4 matrices $A\in\mathbb{R}^{M\times K}$ and $B\in\mathbb{R}^{N\times K}$, requires $MN$ dot products of length $K$, each between a row of $A$ and a row of $B$. To prevent excessive loss of accuracy Wang et al. (2018), the terms of these dot products are accumulated in a wider format, and the specification recommends an FP32 result Darvish Rouhani et al. (2023a). The output is therefore not itself in MXFP4. Converting it to MXFP4 is a separate quantization step, needed only when the output is used in another MXFP4 operation Darvish Rouhani et al. (2023b).

The specification fixes the encodings and the mathematical value of a block dot product, but leaves the accumulation precision, rounding behavior, and order of operations to the implementation Darvish Rouhani et al. (2023a); Darvish Rouhani et al. (2023b). Two MX-compliant GEMM implementations can therefore return different bits for identical inputs.

### 2.2 Reduction Order and Exactness

FP addition is non-associative, with $(a+b)+c\neq a+(b+c)$ in general. This is because floating-point addition rounds each result, $\operatorname{fl}(a+b)=(a+b)(1+\delta)$ with $|\delta|\leq u$, where $u$ is the unit roundoff Higham (2002). The rounding error $\delta$ is set by how far the exact sum $a+b$ lies from the nearest representable value, so different operands ($a$ and $b$) incur different rounding errors. Any change in the order of additions, which we call the _reduction order_, may therefore change the operation’s output bits.

The _accumulation error_ of a reduction $s=\sum_{i=1}^{n}x_{i}$ is given by $|\hat{s}-\operatorname{fl}(s)|$, where $\hat{s}$ is the computed sum and $\operatorname{fl}(s)$ is the exact sum $s$ rounded once to the output format. Measuring against $\operatorname{fl}(s)$ rather than $s$ excludes the unavoidable final rounding, so this error comes only from intermediate rounding.

The three invariances defined in §1 impose different requirements on a reduction. Run-to-run invariance requires only a repeatable order, which floating-point atomic additions break. Fixing one reduction order regardless of the parallelism layout (§2.3) achieves parallelization invariance; prior systems do so for changes in batch size or TP degree He and Thinking Machines Lab (2025); Zhang et al. (2026); Jiang and SkyRL Team (2026). The accumulation error is then fixed but can be nonzero, so implementations that fix different orders can disagree. Hardware invariance requires every implementation to produce the same bits. _Exact accumulation_, which sums without intermediate rounding in a sufficiently wide accumulator Hayashi et al. (2026), achieves this for any order, because the correctly rounded sum is unique given identical terms and final rounding mode.

### 2.3 Parallelism Layouts

Distributed ML training partitions the model and inputs across GPUs, and most of these partitions split reductions and change their order. We define a _parallelism layout_ as the set of factors, across GPUs and within each GPU, that determine the reduction order.

Across GPUs, each form of parallelism splits a reduction into per-device partial sums. Tensor parallelism (TP) splits GEMMs along their reduction dimension Shoeybi et al. (2019). Data parallelism (DP) splits the batch-dimension gradient sum across model replicas Cai et al. (2026), and micro-batching splits each replica’s share further. Context parallelism (CP) splits attention’s key/value reduction across sequence chunks, in both the forward and backward passes Liu et al. (2024) (§2.4). Changing the degree of any of these moves the split points and therefore changes the reduction order. A _collective algorithm_ then sets the order in which GPUs combine their partial sums. Libraries such as NCCL choose it from message size, GPU count, and network topology Hu et al. (2025), and rebuilding gradient buckets after a change in GPU count can change the gradient aggregation order Li et al. (2023).

Within a GPU, kernels split reductions across streaming multiprocessors (SMs) for throughput, as in split-K GEMMs He and Thinking Machines Lab (2025); Osama et al. (2023) and blockwise attention Dao et al. (2023) (§2.4). Kernels choose this split based on the GEMM and micro-batch sizes.

### 2.4 Blockwise Attention

Besides GEMMs, attention is the other dominant reduction in an LLM. Efficient implementations such as FlashAttention compute $\mathrm{softmax}(QK^{\top})V$ (omitting scaling by $1/\sqrt{d}$) blockwise, processing keys in blocks without materializing the full score matrix Dao et al. (2022); Liu et al. (2024). For each query row, attention tracks the running maximum $m$ of the scores seen so far. It forms $\tilde{P}=\exp(S-m)$, where $S=QK^{\top}$, and accumulates the unnormalized output $\tilde{O}=\tilde{P}V$ and the row sum $\ell=\sum_{j}\tilde{P}_{j}$, dividing by $\ell$ once at the end Dao (2024). Whenever a new key block raises this running maximum, the partial $\tilde{O}$ and $\ell$ are rescaled by $\exp(m_{\text{old}}-m_{\text{new}})$ Dao (2024).

Softmax normalizes each query row over all keys, and the output sums the corresponding values, so every accumulated quantity is a reduction over the key/value dimension. Attention’s bitwise output therefore depends on where the key/value dimension is split, whether at kernel block boundaries, at CP-chunk boundaries, or at split-KV boundaries if used Dao et al. (2023); He and Thinking Machines Lab (2025). The order in which the kernel visits blocks also affects the bitwise output.

In the backward pass, $dQ$ sums over key blocks and $dK$, $dV$ sum over query blocks Dao (2024). Its reduction order therefore depends on both the query and key/value partitioning. Under CP, it also depends on the chunk layout and ring order Liu et al. (2024). Kernels that accumulate $dQ$ with atomic additions also make its order run-dependent Dao (2024); He and Thinking Machines Lab (2025).

## 3 CertiSum

We introduce CertiSum, a method for exact accumulation of MXFP4 values and their products without prescribing a reduction order. We first explain certification and exact computation, then establish the conditions under which exact merging preserves results across execution layouts, using GEMM and attention as applications. Figure 3 gives an overview of how CertiSum executes a GEMM.

Figure 3: CertiSum GEMM execution; steps ❶–❻ described in §4.

**Design Challenge ①: cheap certification.** Exactness depends on the current operand values and block scales. Checking individual product magnitudes would require another reduction for every output. We need reusable input statistics that can certify many outputs without recomputing their dot products.

**Design Challenge ②: soundness and layout invariance.** A certificate must cover every reduction order and remain sound when its own evaluation uses rounded arithmetic. Across devices, exact local sums are insufficient if repartitioning changes MX blocks or if partial sums are rounded before merging. The mechanism must preserve both the reduction terms and their exact partial sums.

### 3.1 A Sufficient Condition for Native Exactness

We write GEMM as $AB^{\top}$, where $A\in\mathbb{R}^{M\times K}$ and $B\in\mathbb{R}^{N\times K}$ contain the decoded MXFP4 inputs. For output position $(i,j)$, let $x=A_{i,:}$ and $y=B_{j,:}$ be the corresponding input rows, so that $x_{k}=A_{ik}$ and $y_{k}=B_{jk}$. Their exact dot product is $s=\sum_{k=1}^{K}x_{k}y_{k}$. However an output is computed, CertiSum returns $c_{32}=\operatorname{RN}_{32}(s)$, or $c_{\mathrm{bf16}}=\operatorname{RN}_{\mathrm{bf16}}(c_{32})$ for BF16 output, where $\operatorname{RN}_{f}$ denotes round-to-nearest-even in format $f$ as defined by IEEE 754 IEEE (2019). These targets refer to the quantized operands; exact zero is returned as $+0$. We call a native MXFP4 kernel with FP32 accumulation _natively exact_ at $(i,j)$ if its output equals this target for every order and grouping of products and additions it may use.

To bound the precision required by every reduction order, express each row in a common power-of-two unit. For a nonzero row $x$, let $\lambda_{x}$ be half the smallest MX scale among blocks containing nonzero values, and define $\lambda_{y}$ analogously. Then $x_{k}=\lambda_{x}a_{k}$ and $y_{k}=\lambda_{y}b_{k}$ for integers $a_{k},b_{k}$. Zero rows return zero directly. With $\lambda=\lambda_{x}\lambda_{y}$, the dot product is $s=\lambda\sum_{k}a_{k}b_{k}$. We seek a conservative upper bound $\overline{T}$ satisfying

$$
T\equiv\sum_{k}|a_{k}b_{k}|\;\leq\;\overline{T}\;<\;2^{24}. \tag{1}
$$

This condition bounds every partial sum, including those formed before cancellation. For any subset $I$, $|\sum_{k\in I}a_{k}b_{k}|\leq T$. Each partial sum therefore needs at most 24 significant bits in the common unit. Range checks on the unit $\lambda$, which we call _exponent guards_, keep nonzero products and partial sums normal and finite in FP32. We assume native kernels that initialize each dot-product accumulator to zero, return exactly representable FP32 products and sums unchanged, and implement the prescribed final conversion without intermediate BF16 rounding. Under these conditions, every product and addition is exact regardless of the reduction tree; this is the error-free condition of Ozaki-type schemes Ozaki et al. (2012); Hayashi et al. (2026), here checked at run time. Appendix B.1 gives the exponent guards and proves native exactness under these conditions.

### 3.2 Evaluating Certificates from Reusable Statistics

To check Equation (1) at a cost independent of the reduction length $K$, instead of computing the $K$ products $a_{k}b_{k}$ of every output, CertiSum collects row statistics during quantization. For either integer row $v\in\{a,b\}$, these are $L_{v}=\sum_{k}|v_{k}|$, $M_{v}=\max_{k}|v_{k}|$, and $Q_{v}=\sum_{k}v_{k}^{2}$. These statistics summarize each entire input row and give the following _row bound_ (Figure 4, ❶) for the selected output:

$$
B_{\mathrm{row}}=\min\!\left\{L_{a}M_{b},\;M_{a}L_{b},\;\sqrt{Q_{a}Q_{b}}\right\}\geq T. \tag{2}
$$

The first term bounds every $|b_{k}|$ by $M_{b}$; the second exchanges the rows; the third follows from Cauchy–Schwarz. Componentwise maxima of the statistics over groups of rows can certify several outputs together.

When the row bound fails to certify an output, CertiSum tries two tighter but more costly bounds (Figure 4, ❷ and ❸). _Block bounds_ restrict each of the three expressions in Equation (2) to 32-element blocks along $K$. CertiSum sums each expression over blocks, then takes the minimum of the three sums (Appendix A). Across all outputs, each sum is a matrix multiplication with reduction length $K/32$. The _tight bound_ evaluates $\lambda T=\sum_{k}|x_{k}y_{k}|$ using a native MXFP4 GEMM on sign-cleared operands with unchanged scales. If all three bounds fail, CertiSum repairs the output (§3.3). For shapes that rarely certify, CertiSum skips the native GEMM and computes all outputs exactly (§4).

The row, block, and tight bounds are themselves computed with rounded arithmetic, so CertiSum evaluates each one conservatively, accounting for rounding of the statistics, products, accumulation, and output conversion. In particular, the native MXFP4 GEMM that evaluates the tight bound may itself round, so its verified error allowance must still produce an upper bound $\overline{T}\geq T$. Appendix B.2 proves the bound hierarchy and derives sufficient rounding allowances under explicit kernel assumptions.

### 3.3 Repair and Exact Merging

When an output fails certification, where its exactness is unsure, CertiSum recomputes it exactly from the same quantized operands. It has three ways to do so. The first splits the reduction into chunks short enough to pass the native certificate, sums each chunk with the native kernel, and merges the chunk sums exactly, as described below. The second accumulates the products in FP64, as in emulated GEMMs Ozaki et al. (2012); Schwarz et al. (2026), provided a _capacity check_ shows that no partial sum can round. The third, the _integer path_, accumulates in multi-word integers, a superaccumulator Kulisch (2013); Iakymchuk et al. (2016), and is the fallback when the other two fail their checks (Appendix B.3). Direct exact execution uses the same three methods.

Exact merging combines partial sums from different chunks or devices without rounding, so the result does not depend on how the reduction was split. Formally, let disjoint index sets $J_{r}$ partition a dot product, and let $\lambda Z_{r}$ be the exact partial sum of partition $r$. After aligning units by exact power-of-two shifts, CertiSum computes

$$
Z_{r}=\sum_{k\in J_{r}}a_{k}b_{k},\qquad c_{32}=\operatorname{RN}_{32}\!\left(\lambda\sum_{r}Z_{r}\right). \tag{3}
$$

A capacity check verifies that $\sum_{r}|Z_{r}|$ stays below $2^{31}$ for a signed int32 accumulator or $2^{53}$ for an FP64 accumulator. Every partial sum of the $Z_{r}$ then fits in the accumulator, so these additions do not round. Integer addition is associative and commutative, so the result is the same for every partition size, merge order, and reduction tree, the argument behind long-accumulator and reproducible summation Kulisch (2013); Collange et al. (2015); Ahrens et al. (2020). Partitions therefore keep their exact partial values until the merge is complete. Rounding a partial sum to the output format first could lose bits that the final result needs. Appendix B.3 gives sufficient conditions for exact repair and proves partition invariance.

Figure 4: Certificates from row (❶), block (❷), and absolute-product (❸) statistics, in increasing cost and tightness.

### 3.4 Preserving Reductions Across Layouts

Exact merging requires every layout to sum the same products $a_{k}b_{k}$. These products would otherwise depend on the parallelism layout: the MX block an element belongs to sets its scale, and blocks formed within a device’s shard change with the shard. CertiSum therefore assigns elements to MX blocks using their positions in the full tensor, not their positions within each device’s shard, including the MX blocks along the token dimension used to quantize weight-gradient operands in MX training recipes Darvish Rouhani et al. (2023b). Tensor-parallel shards and data-parallel or microbatch contributions to a weight gradient are then partial sums over disjoint parts of one reduction. CertiSum keeps each exact and adds them without rounding (§3.3), scaling every contribution by the same global loss normalization.

Attention (§2.4) also merges partial sums across partitions, and it ends with a division by a sum, so exact merging must cover both the numerator and the denominator. Query–key scores use the certified or exact dot products above. Unnormalized attention weights and values are quantized in MX blocks fixed by global key and token positions, so splitting keys across devices or kernel blocks yields the same quantized weights (Appendix A). To bound the range of retained attention weights, CertiSum prunes key blocks whose scale falls too far below a fixed per-row reference. The reference does not depend on the key partition, so neither does pruning; FoldAttention Achanta (2026) fixes a softmax reference for the same reason.

For query $i$ and key $j$, let $w_{ij}\geq 0$ and $\mathbf{v}_{ij}$ denote the resulting quantized unnormalized attention weight and value vector. Masked or pruned keys have $w_{ij}=0$. CertiSum computes the attention-weight sum $\ell_{i}$ and the $w$-weighted sum of value vectors $\mathbf{n}_{i}$ exactly. It obtains the attention output vector $\mathbf{o}_{i}$ by rounding $\mathbf{n}_{i}/\ell_{i}$ componentwise to FP32:

$$
\begin{aligned}
\mathbf{n}_{i} =\sum_{j}w_{ij}\mathbf{v}_{ij},\qquad\ell_{i}=\sum_{j}w_{ij}>0, \\
\mathbf{o}_{i} =\operatorname{RN}_{32}\!\left(\mathbf{n}_{i}/\ell_{i}\right).
\end{aligned} \tag{4}
$$

Key partitions merge their numerator and denominator sums exactly, then round the exact quotient componentwise, the split-key decomposition of blockwise attention Dao et al. (2023); Liu et al. (2024) with exact instead of rounded merging. Backward contributions use the same exact merge rule.

Exact GEMMs and attention alone do not make a whole training step invariant. Every layout must also see the same batch, start from the same parameters and optimizer state, and use the same random choices, masks, loss normalization, and rounding points. Deterministic training frameworks already fix the batch order, the state, and the random choices Aithal et al. (2026); Li et al. (2023). Operators outside these reductions must implement identical numerical maps across supported hardware. CertiSum commits an update only after every required output satisfies its numerical contract and every failed range or capacity check on any GPU has been resolved by repair or recomputation. Under the conditions above, any two accepted executions of the same logical step produce identical parameter and optimizer-state bits. Appendix B.4 proves the attention and training-step guarantees.

## 4 Implementation Details

For each GEMM, CertiSum chooses between native execution with certification and direct exact computation. Both routes return the same target (§3.1); only the cost differs. This section walks through the numbered steps of Figure 3.

**Operand preparation ❶.** To reuse the operand reads needed for quantization, activation quantization produces the 4-bit MXFP4 elements, block scales, and reusable certificate statistics together. Weights change only at optimizer updates, so CertiSum caches their statistics between updates. The decoded quantized operands are $A$ and $B$; $A_{\mathrm{in}}$ and $B_{\mathrm{in}}$ denote their inputs before quantization.

**Route selection ❷.** Requiring a full native GEMM before every exact computation would add work even when direct exact execution is preferable. Tensor shapes and previous certificate outcomes guide the choice between native execution with certification (❸) and direct entry into the exact paths (❹ or ❺). This choice determines which work is attempted; acceptance still requires checks on the current operands.

**Native execution and certification ❸.** Outputs left uncertified by the selected checks of §3.2 enter the exact paths (❹ or ❺) for repair; failure to certify does not establish that a value is incorrect. To avoid a CPU routing decision before repair, CertiSum supports in-stream repair, whose kernels read flags stored on the GPU and return immediately when no repair is needed.

**Exact computation ❹ – ❺.** These paths implement the repair methods of §3.3, with chunked native accumulation and FP64 accumulation in ❹ and the integer path in ❺, which routing can also select directly. The certified or exact result supplies the GEMM output (❻).

## 5 Evaluation

### 5.1 Experimental Setup

**Hardware platforms.** We evaluate CertiSum on the two hardware platforms listed in Table 2. Both support MXFP4 GEMMs natively in their matrix units.

Table 2: Hardware platforms.

| Platform                                           | GPUs    | HBM3E/GPU | Used in |
| -------------------------------------------------- | ------- | --------- | ------- |
| AMD Instinct MI350X Advanced Micro Devices (2026c) | 1, 2, 4 | 288 GB    | all     |
| NVIDIA GB200 NVIDIA (2025)                         | 1, 2, 4 | 186 GB    | §5.2    |

**Datasets.** We train on FineWeb-Edu Penedo et al. (2024), a corpus of educational web text, and The Stack v3 Lozhkov et al. (2026); Lozhkov et al. (2024), a source-code corpus. FineWeb-Edu inputs come from the `sample-10BT` subset.

**Models.** We train the base models Qwen3-8B-Base, Qwen3-14B-Base Yang et al. (2025), and Llama-3.1-8B Grattafiori et al. (2024). The inference experiments in §5.4 use post-trained Qwen3-8B Yang et al. (2025).

**Parallelism layouts.** A suffix gives the number of GPUs. For example, TP2 denotes two-way tensor parallelism.

**Input shapes.** We denote input shapes as $B\times S$, where $B$ is the number of sequences and $S$ is the tokens per sequence. Thus, $4\times 4096$ denotes four sequences of 4,096 tokens each. Shapes are global unless explicitly marked per GPU, as in the DP4 rows of Table 5.

**Implementations.** Table 3 lists the compared implementations and the labels that §5.5 uses for them.

Table 3: Compared implementations.

| Label  | Implementation                                                                                                                                                                                                                                                               |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| $E$    | CertiSum; its native MXFP4 GEMM path uses AITER Advanced Micro Devices (2026a) on MI350X. At the smaller input shapes, the faster measured result of ordinary (eager) execution and a static-route variant that replays recorded GPU operations.                             |
| $T$    | MXFP4 twin: CertiSum’s structure with non-exact MXFP4 GEMMs and non-exact versions of our attention kernels.                                                                                                                                                                 |
| $F$    | BF16: the faster measured result of our BF16 implementation and torchtitan Liang et al. (2025).                                                                                                                                                                              |
| $D$    | $F$ in PyTorch deterministic mode PyTorch Contributors (2026); deterministic torchtitan uses SDPA attention.                                                                                                                                                                 |
| Vendor | Native MXFP4 GEMMs through hipBLASLt Advanced Micro Devices (2026b) with our pinned Tensile library on MI350X and cuBLASLt NVIDIA (2026a) on GB200, with BF16 FlashAttention on dequantized MXFP4 inputs (AITER on MI350X, FlashAttention-4 Zadouri et al. (2026) on GB200). |

Appendix C gives further experimental details.

### 5.2 Cross-Platform Invariance

To test whether CertiSum preserves a training trajectory across GPU vendors and GPU counts, we train Qwen3-8B-Base on FineWeb-Edu and The Stack v3 for 200 AdamW steps Loshchilov and Hutter (2019). Each step uses $1\times 4096$. We run on AMD MI350X and NVIDIA GB200 using one GPU and TP4 on each platform. In this experiment, TP4 divides each GEMM’s output rows and the attention heads among four GPUs and splits no reduction across GPUs.

We compare CertiSum with the vendor baseline of Table 3. All runs start from identical model and optimizer states and consume identical token batches in the same order.

Figure 5 shows training losses above and cross-vendor relative loss differences below. For each method, the latter is $100|L_{\mathrm{GB200}}-L_{\mathrm{MI350X}}|/L_{\mathrm{MI350X}}$, where $L$ is the loss at the corresponding training step. All curves are unsmoothed.

Figure 5: **Cross-Platform Invariance (MI350X vs. GB200).** (a.1), (a.2): FineWeb-Edu training loss on one GPU for the vendor baseline (Table 3) and CertiSum. (a)–(d): relative cross-vendor loss difference on a log scale; exact zeros below the axis break; triangles mark differences below $0.001\%$.

Figure 6: **Elastic Training.** Relative loss difference from the uninterrupted one-GPU reference on (a) FineWeb-Edu and (b) The Stack v3. Dots are steps; lines are a centered nine-step geometric mean of positive values; zeros are below the axis break.

As shown in Figure 5, CertiSum produces bitwise-identical losses on AMD and NVIDIA at all 200 steps, with one GPU and TP4, on both datasets. Per-step tensor fingerprints and final parameter and optimizer-state hashes match as well, so the whole training state is invariant, not just the loss.

The baseline’s AMD and NVIDIA losses, in contrast, differ from step 0 onward. Median differences are 0.75% and 1.19% on FineWeb-Edu and The Stack v3, respectively, reaching 13.34% and 20.10%.

Under shared numerical definitions, CertiSum therefore trains bitwise identically on both vendors and both GPU counts, satisfying the hardware invariance defined in §1.

Figure 7: Training-step latency on FineWeb-Edu using AMD MI350X, normalized to the MXFP4 twin (dashed line); lower is better. BF16 bars use the faster measured implementation per mode (Table 3). Shapes are sequences $\times$ tokens, global except DP4 (per GPU). Superscript $s$: static-route CertiSum; OOM: all implementations ran out of memory.

### 5.3 Elastic Training

To test whether CertiSum preserves the training trajectory across changes in parallelism layout, we change the GPU count and layout during a run. We reuse the training setup of §5.2 on AMD MI350X GPUs, with a global batch of $4\times 4096$. Each elastic run resumes from checkpoints between 40-step segments, following $1\,\mathrm{GPU}\rightarrow\mathrm{DP4}\rightarrow\mathrm{CP2}\rightarrow\mathrm{TP4}\rightarrow\mathrm{DP2}$. Controls checkpoint and resume at the same boundaries while remaining on one GPU.

Figure 6 compares CertiSum and its non-exact MXFP4 twin with their respective uninterrupted one-GPU references. It plots relative loss difference against training step. CertiSum matches its reference’s loss bits at all 200 steps on both datasets. Its checkpointed parameters and optimizer states match the one-GPU control bit for bit. The non-exact MXFP4 twin’s losses, in contrast, diverge at step 41, after the first layout change, and remain different thereafter, reaching 4.2% on FineWeb-Edu and 3.0% on The Stack v3. Both methods’ one-GPU controls reproduce the uninterrupted loss bits, so checkpointing alone is not the cause.

Resizing across one GPU, DP, CP, and TP leaves CertiSum’s trajectory untouched, so parallelization invariance holds.

Figure 8: Traced step time on four AMD MI350X GPUs (DP4, $4\times 4096$ per GPU) on (a) FineWeb-Edu and (b) The Stack v3; bars are the MXFP4 twin, CertiSum, and BF16. Each bar is the slowest GPU, averaged over steps 3–28 of one run. Compute segments are scaled from GPU-averaged kernel sums; crosshatching marks certification, repair, and exact GEMMs; communication excludes overlap; unfilled segments are host/launch gaps and logging.

### 5.4 Inference Invariance Across Batching and Layouts

To test whether batching and GPU layout change the tokens generated during inference, we use 32 general-knowledge questions. These questions were generated with Claude Code and are listed verbatim in Appendix D. We greedily generate 64 tokens per question using post-trained Qwen3-8B on AMD MI350X GPUs. We run each question alone on one GPU, in a batch of four on one GPU, and in the same batch with TP4. Table 4 reports how many generated sequences match each method’s own single-question, one-GPU reference.

Table 4: Generated sequences (out of 32) identical to each method’s batch-1, one-GPU reference.

| Method             | Batch 4, 1 GPU | Batch 4, TP4 |
| ------------------ | -------------- | ------------ |
| CertiSum           | **32**/32      | **32**/32    |
| MXFP4 twin         | 31/32          | 0/32         |
| Deterministic BF16 | 29/32          | 25/32        |

In both batched configurations, CertiSum generates the same 32 sequences as its one-GPU reference, and all 2,048 FP32 log-probability vectors match bit for bit. All three methods reproduce their batch-1 tokens and log-probabilities on repetition, yet deterministic BF16 changes 3 and 7 sequences and the twin 1 and 32, respectively.

Batch composition and TP degree do not change CertiSum’s generated tokens or log-probabilities, so parallelization invariance extends to inference.

### 5.5 Overhead

To measure the latency overhead of CertiSum, we time training steps of the three models using one to four AMD MI350X GPUs on FineWeb-Edu, comparing implementations $E$, $T$, $F$, and $D$ of Table 3. We report the median over runs of the mean latency of steps 3–29, taking the slowest GPU at each step; Appendix E gives the run counts and exclusion rule.

Figure 7 plots the results; Table 5 in Appendix E reports $E$ and $D$ in ms and the ratios $E/T$, $E/F$, and $E/D$ for 37 timed model, layout, and input-shape configurations. The main shapes are the larger ones ($4\times 4096$ and $1\times 16384$). CertiSum adds 11.8–60.5% latency over its MXFP4 twin at the main shapes and 15.4–77.3% at the smaller shapes.

At the main shapes, CertiSum has lower measured median latency than both ordinary BF16 references. Its latency is 0.81–1.00$\times$ that of the faster reference, corresponding to a speedup of up to $1.24\times$. Qwen3-14B-Base TP4 nearly matches this reference (992.3 versus 994.6 ms). Against the faster deterministic BF16 reference, its latency is 0.59–0.89$\times$, corresponding to a speedup of up to $1.70\times$.

For smaller inputs, we observe that the advantage over BF16 can reverse. This is likely because certification and routing add kernel launches and host work with a fixed cost per GEMM. As the GEMMs shrink, this cost becomes a larger share of the step. All six smaller TP configurations take 1.05–1.36$\times$ the faster ordinary BF16 reference’s latency. In deterministic mode, the range is 1.03–1.34$\times$. All six smaller CP configurations retain lower latency, at 0.74–0.92$\times$ and 0.70–0.88$\times$ the respective references. Qwen3-8B-Base on one GPU and with DP4 also takes longer than the faster ordinary BF16 reference at the smaller shapes, at 1.01$\times$ and 1.13$\times$, but remains faster than deterministic BF16.

On FineWeb-Edu using AMD MI350X, CertiSum is therefore faster than the measured BF16 references at the main input shapes that fit in memory but not at the smaller TP shapes.

### 5.6 Runtime Breakdown

To identify how the training workload affects CertiSum’s runtime, we profile Qwen3-8B-Base, Llama-3.1-8B, and Qwen3-14B-Base on FineWeb-Edu and The Stack v3. For each model, we hold the GPU layout, batch size, and sequence length fixed across datasets. We compare CertiSum with its non-exact MXFP4 twin and our BF16 baseline.

Figure 8 shows traced time per step in seconds by runtime component for each model. These durations include profiling overhead; §5.5 reports untraced performance.

Moving from FineWeb-Edu to The Stack v3 increases CertiSum’s traced step time by 16–22%, while the twin and BF16 change by less than 0.5%. Within CertiSum, certification, repair, and exact GEMM computation show the largest component increase for every model. In the underlying traces, this group accounts for 83–88% of the increase in summed compute-kernel duration. This percentage describes kernel work before accounting for overlap.

## 6 Discussion

**Other low-precision formats.** We rely on properties of block-scaled formats rather than of MXFP4 specifically: quantized elements are integers in a common power-of-two unit, a bound on their products certifies native accumulation, and exact paths merge partial sums without rounding. MXFP6 Darvish Rouhani et al. (2023a) keeps the power-of-two block scales of MXFP4 and therefore this integer representation. NVFP4 Alvarez et al. (2025) preserves it as well: an E4M3 block scale is a small integer times a power of two, and the FP32 tensor scale, if computed from the whole tensor, is a common factor that can be applied once to the exact sum. Both would need format-specific bounds and kernels. MXFP8 fits the same design, but its wider elements make native certification succeed less often and shift more work to the exact paths.

**Integration into existing frameworks.** CertiSum replaces a framework’s GEMM, attention, and gradient-collective operators, their autograd definitions, and the end-of-step update commit (§3.4); frameworks with custom operators and autograd functions, such as PyTorch, support these replacements, and their remaining operators must meet the conditions stated there. RL systems that train and sample in different frameworks must install it in both, and audits must record that it was enabled.

## 7 Related Work

Table 1 compares CertiSum with prior systems; this section extends the discussion of §1. **Order-fixing systems** Cai et al. (2026); Bai and Shen (2026); Gond et al. (2026) produce identical results only if the order of reductions is fixed, so none makes training invariant to a change of the TP, DP, or CP degree. Verde Arun et al. (2025) fixes reduction orders across hardware but assumes consistent rounding, which low-precision FP lacks Xie et al. (2025a), and does not cover inter-GPU reductions. **Order-free summation** avoids fixed ordering by using wide accumulation, in software Collange et al. (2015); Iakymchuk et al. (2016) or with hardware support Lutz and Hinds (2017). **Cross-hardware reproduction** systems reproduce a given GPU workload deterministically on other hardware, such as CPUs Badash et al. (2026); Donaghy et al. (2026); Xie et al. (2025b), but do not provide parallelization invariance on their own. **Exact GEMMs** have precedent in GEMM emulation Ozaki et al. (2012); Schwarz et al. (2026); Hayashi et al. (2026), which splits operands into low-precision components whose products fast matrix routines compute without rounding. AWE Hayashi et al. (2026) fixes its encoding offline and must therefore provision for worst-case input magnitudes, whereas CertiSum certifies exactness from the run-time operands (§3). ADP Schwarz et al. (2026) also inspects run-time inputs, but chooses its slice count, scaling, and FP64 fallback per call from that call’s operands, so partitioning a reduction differently can change the output bits.

## 8 Conclusion

In this work, we present CertiSum for bitwise-invariant MXFP4 training across runs, parallelism layouts, and GPU vendors. It certifies when native FP32 accumulation of MXFP4 products is exact for every summation order and uses exact kernels where needed. Fixed quantization blocks and exact merging preserve reduction results across layouts. CertiSum preserves training states bit for bit across AMD and NVIDIA GPUs and through DP, TP, and CP changes, while often remaining faster than BF16 training. CertiSum thus lets low-precision training move across GPU counts, parallelism layouts, and vendors without changing its results, enabling exact reproduction for debugging, matching training and inference engines in RL, and training audits on different accelerators.

## References

- Achanta (2026) S. Achanta FoldAttention: Declared-Reference Softmax for Fast Decode and Deterministic Backward. External Links:
- Advanced Micro Devices (2026a) Advanced Micro Devices AITER: AI Tensor Engine for ROCm. Note: `https://github.com/ROCm/aiter`Accessed: 2026-10-30
- Advanced Micro Devices (2026b) Advanced Micro Devices hipBLASLt Documentation. Note: `https://rocm.docs.amd.com/projects/hipBLASLt/`Accessed: 2026-10-29
- Advanced Micro Devices (2026c) Advanced Micro Devices Introducing AMD CDNA 4 Architecture. White Paper Advanced Micro Devices, Inc.. External Links:
- Ahrens et al. (2020) W. Ahrens, J. Demmel, and H. D. Nguyen Algorithms for Efficient Reproducible Floating Point Summation. ACM Trans. Math. Softw. 46 (3). External Links:
- Aithal et al. (2026) A. Aithal, E. Harper, S. Bhavani, Y. Xu, and Z. Li Scale Bitwise-Deterministic Pretraining with NVIDIA Megatron Core. Note: NVIDIA Technical Blog. `https://developer.nvidia.com/blog/scale-bitwise-deterministic-pretraining-with-nvidia-megatron-core/`Accessed: 2026-10-25
- Alvarez et al. (2025) E. Alvarez, O. Almog, E. Chung, S. Layton, D. Stosic, R. Krashinsky, and K. Aubrey Introducing NVFP4 for Efficient and Accurate Low-Precision Inference. Note: NVIDIA Technical BlogAccessed: 2026-10-29 External Links:
- Arun et al. (2025) A. Arun, A. St. Arnaud, A. Titov, B. Wilcox, V. Kolobaric, M. Brinkmann, O. Ersoy, B. Fielding, and J. Bonneau Verde: Verification via Refereed Delegation for Machine Learning Programs. External Links:
- Badash et al. (2026) E. Badash, D. Boneh, I. Komargodski, and M. Srivastava Hawkeye: Reproducing GPU-Level Non-Determinism. In Proceedings of Machine Learning and Systems, A. Chowdhery and Z. Jia (Eds.), Vol. 8, pp. 1830–1842.
- Bai and Shen (2026) Y. Bai and A. Shen Finish RL Training Faster: Bitwise-Consistent, High-Performance, Agent-Driven. Note: vLLM Blog. `https://vllm.ai/blog/2026-10-14-train-inference-consistency`Accessed: 2026-10-29
- Brown et al. (2020) T. Brown, B. Mann, N. Ryder, M. Subbiah, J. D. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, S. Agarwal, A. Herbert-Voss, G. Krueger, T. Henighan, R. Child, A. Ramesh, D. Ziegler, J. Wu, C. Winter, C. Hesse, M. Chen, E. Sigler, M. Litwin, S. Gray, B. Chess, J. Clark, C. Berner, S. McCandlish, A. Radford, I. Sutskever, and D. Amodei Language Models are Few-Shot Learners. In Advances in Neural Information Processing Systems, Vol. 33, pp. 1877–1901.
- Cai et al. (2026) W. Cai, D. Gu, B. Zhong, J. Wang, Z. Zheng, G. Liu, K. Jiang, S. Wang, W. Xiao, and J. Huang FlexTrain: Scalable Hybrid-Parallel Training with Elastic Resource Utilization and Consistent Accuracy. In Proceedings of Machine Learning and Systems, A. Chowdhery and Z. Jia (Eds.), Vol. 8, pp. 2082–2095.
- Collange et al. (2015) C. Collange, D. Defour, S. Graillat, and R. Iakymchuk Numerical Reproducibility for the Parallel Reduction on Multi- and Many-Core Architectures. Parallel Computing 49, pp. 83–97. External Links:
- Dao et al. (2022) T. Dao, D. Fu, S. Ermon, A. Rudra, and C. Ré FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. In Advances in Neural Information Processing Systems, S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh (Eds.), Vol. 35, pp. 16344–16359. External Links:
- Dao et al. (2023) T. Dao, D. Haziza, F. Massa, and G. Sizov Flash-Decoding for Long-Context Inference. Note: PyTorch BlogAccessed: 2026-10-30 External Links:
- Dao (2024) T. Dao FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. In International Conference on Learning Representations, B. Kim, Y. Yue, S. Chaudhuri, K. Fragkiadaki, M. Khan, and Y. Sun (Eds.), pp. 35549–35562.
- Darvish Rouhani et al. (2023a) B. Darvish Rouhani, N. Garegrat, T. Savell, A. More, K. Han, R. Zhao, M. Hall, J. Klar, E. Chung, Y. Yu, M. Schulte, R. Wittig, I. Bratt, N. Stephens, J. Milanovic, J. Brothers, P. Dubey, M. Cornea, A. Heinecke, A. Rodriguez, M. Langhammer, S. Deng, M. Naumov, P. Micikevicius, M. Siu, and C. Verrilli OCP Microscaling Formats (MX) Specification. Specification Technical Report Version 1.0, Open Compute Project. External Links:
- Darvish Rouhani et al. (2023b) B. Darvish Rouhani, R. Zhao, A. More, M. Hall, A. Khodamoradi, S. Deng, D. Choudhary, M. Cornea, E. Dellinger, K. Denolf, D. Stosic, V. Elango, M. Golub, A. Heinecke, P. James-Roxby, D. Jani, G. Kolhe, M. Langhammer, A. Li, L. Melnick, M. Mesmakhosroshahi, A. Rodriguez, M. Schulte, R. Shafipour, L. Shao, M. Siu, P. Dubey, P. Micikevicius, M. Naumov, C. Verrilli, R. Wittig, D. Burger, and E. Chung Microscaling Data Formats for Deep Learning. External Links:
- Donaghy et al. (2026) J. Donaghy, B. Wilcox, O. Ersoy, S. Rastogi, A. St Arnaud, A. Titov, J. Greenberg, B. Fielding, and H. Grieve OPEN-1B: A Fully Auditable Training Run. arXiv preprint arXiv:2609.17380.
- Gao et al. (2026) Y. Gao, R. Tu, G. Pekhimenko, and N. Vijaykumar DPQuant: Efficient and Differentially-Private Model Training via Dynamic Quantization Scheduling. In International Conference on Learning Representations, C. Vondrick, B. Hariharan, C. Raffel, L. Pinto, D. Yang, and A. Faust (Eds.),
- Gholami et al. (2024) A. Gholami, Z. Yao, S. Kim, C. Hooper, M. W. Mahoney, and K. Keutzer AI and Memory Wall. IEEE Micro 44 (3), pp. 33–39. External Links:
- Gond et al. (2026) R. Gond, A. K. Kamath, R. Ramjee, and A. Panwar LLM-42: Enabling Determinism in LLM Inference with Verified Speculation. In Proceedings of the ACM SIGOPS 32nd Symposium on Operating Systems Principles, SOSP ’26, New York, NY, USA, pp. 916–931. External Links:
- Grattafiori et al. (2024) A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, A. Letman, A. Mathur, A. Schelten, A. Vaughan, et al. The Llama 3 Herd of Models. External Links:
- Hayashi et al. (2026) S. Hayashi, D. Mukunoki, T. Hoshino, and T. Katagiri AWE: Adaptive Weight Encoding for Exact Integer Matrix Products with Fewer GEMMs on FP4 Tensor Cores. External Links:
- He and Thinking Machines Lab (2025) H. He and Thinking Machines Lab Defeating Nondeterminism in LLM Inference. Thinking Machines Lab: Connectionism. External Links:
- Higham (2002) N. J. Higham Accuracy and Stability of Numerical Algorithms. 2nd edition, Society for Industrial and Applied Mathematics, . External Links:
- Hu et al. (2025) Z. Hu, S. Shen, T. Bonato, S. Jeaugey, C. Alexander, E. Spada, J. Dinan, J. Hammond, and T. Hoefler Demystifying NCCL: An In-Depth Analysis of GPU Communication Protocols and Algorithms. In 2025 IEEE Symposium on High-Performance Interconnects (HOTI), Vol. , pp. 48–59. External Links:
- Iakymchuk et al. (2016) R. Iakymchuk, D. Defour, C. Collange, and S. Graillat Reproducible and Accurate Matrix Multiplication. In Scientific Computing, Computer Arithmetic, and Validated Numerics, pp. 126–137.
- IEEE (2019) IEEE IEEE Standard for Floating-Point Arithmetic. Note: IEEE Std 754-2019 (Revision of IEEE 754-2008) External Links:
- Jiang and SkyRL Team (2026) A. Jiang and SkyRL Team IsoExec: Unified Execution to Eliminate Trainer-Inference Mismatch in SkyRL. Note: vLLM Blog. `https://vllm.ai/blog/2026-08-21-isoexec`Accessed: 2026-10-25
- Kulisch (2013) U. Kulisch Computer Arithmetic and Validity: Theory, Implementation, and Applications. 2nd edition, De Gruyter.
- Li et al. (2023) M. Li, W. Xiao, H. Yang, B. Sun, H. Zhao, S. Ren, Z. Luan, X. Jia, Y. Liu, Y. Li, W. Lin, and D. Qian EasyScale: Elastic Training with Consistent Accuracy and Improved Utilization on GPUs. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis, SC ’23, New York, NY, USA. External Links:
- Li et al. (2020) S. Li, Y. Zhao, R. Varma, O. Salpekar, P. Noordhuis, T. Li, A. Paszke, J. Smith, B. Vaughan, P. Damania, and S. Chintala PyTorch Distributed: Experiences on Accelerating Data Parallel Training. Proc. VLDB Endow. 13 (12), pp. 3005–3018. External Links:
- Liang et al. (2025) W. Liang, T. Liu, L. Wright, W. Constable, A. Gu, C. Huang, I. Zhang, W. Feng, H. Huang, J. Wang, S. J. Purandare, G. Nadathur, and S. Idreos TorchTitan: One-stop PyTorch Native Solution for Production Ready LLM Pretraining. In International Conference on Learning Representations, Y. Yue, A. Garg, N. Peng, F. Sha, and R. Yu (Eds.), pp. 92161–92181.
- Liu et al. (2024) H. Liu, M. Zaharia, and P. Abbeel RingAttention with Blockwise Transformers for Near-Infinite Context. In International Conference on Learning Representations, B. Kim, Y. Yue, S. Chaudhuri, K. Fragkiadaki, M. Khan, and Y. Sun (Eds.), pp. 3992–4008.
- Loshchilov and Hutter (2019) I. Loshchilov and F. Hutter Decoupled Weight Decay Regularization. In International Conference on Learning Representations, External Links:
- Lozhkov et al. (2026) A. Lozhkov, H. Larcher, M. Morlon, L. Ben Allal, and L. von Werra The Stack v3: The Largest Open Code Dataset. Note: Hugging Face External Links:
- Lozhkov et al. (2024) A. Lozhkov, R. Li, L. Ben Allal, F. Cassano, J. Lamy-Poirier, N. Tazi, A. Tang, D. Pykhtar, J. Liu, Y. Wei, T. Liu, M. Tian, D. Kocetkov, A. Zucker, Y. Belkada, Z. Wang, Q. Liu, D. Abulkhanov, I. Paul, Z. Li, W. Li, M. Risdal, J. Li, J. Zhu, T. Y. Zhuo, E. Zheltonozhskii, N. O. O. Dade, W. Yu, L. Krauß, N. Jain, Y. Su, X. He, M. Dey, E. Abati, Y. Chai, N. Muennighoff, X. Tang, M. Oblokulov, C. Akiki, M. Marone, C. Mou, M. Mishra, A. Gu, B. Hui, T. Dao, A. Zebaze, O. Dehaene, N. Patry, C. Xu, J. McAuley, H. Hu, T. Scholak, S. Paquet, J. Robinson, C. J. Anderson, N. Chapados, M. Patwary, N. Tajbakhsh, Y. Jernite, C. Muñoz Ferrandis, L. Zhang, S. Hughes, T. Wolf, A. Guha, L. von Werra, and H. de Vries StarCoder 2 and The Stack v2: The Next Generation. External Links:
- Lutz and Hinds (2017) D. R. Lutz and C. N. Hinds High-Precision Anchored Accumulators for Reproducible Floating-Point Summation. In 2017 IEEE 24th Symposium on Computer Arithmetic (ARITH), Vol. , pp. 98–105. External Links:
- Meta (2024) Meta Llama 3.1 Model Card. Note: `https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md`Accessed: 2026-10-25
- MiniMax et al. (2025) MiniMax, A. Chen, A. Li, B. Gong, B. Jiang, B. Fei, B. Yang, B. Shan, C. Yu, C. Wang, C. Zhu, C. Xiao, C. Du, C. Zhang, C. Qiao, C. Zhang, C. Du, C. Guo, D. Chen, D. Ding, D. Sun, D. Li, E. Jiao, H. Zhou, H. Zhang, H. Ding, H. Sun, H. Feng, H. Cai, H. Zhu, J. Sun, J. Zhuang, J. Cai, J. Song, J. Zhu, J. Li, J. Tian, J. Liu, J. Xu, J. Yan, J. Liu, J. He, K. Feng, K. Yang, K. Xiao, L. Han, L. Wang, L. Yu, L. Feng, L. Li, L. Zheng, L. Du, L. Yang, L. Zeng, M. Yu, M. Tao, M. Chi, M. Zhang, M. Lin, N. Hu, N. Di, P. Gao, P. Li, P. Zhao, Q. Ren, Q. Xu, Q. Li, Q. Wang, R. Tian, R. Leng, S. Chen, S. Chen, S. Shi, S. Weng, S. Guan, S. Yu, S. Li, S. Zhu, T. Li, T. Cai, T. Liang, W. Cheng, W. Kong, W. Li, X. Chen, X. Song, X. Luo, X. Su, X. Li, X. Han, X. Hou, X. Lu, X. Zou, X. Shen, Y. Gong, Y. Ma, Y. Wang, Y. Shi, Y. Zhong, Y. Duan, Y. Fu, Y. Hu, Y. Gao, Y. Fan, Y. Yang, Y. Li, Y. Hu, Y. Huang, Y. Li, Y. Xu, Y. Mao, Y. Shi, Y. Wenren, Z. Li, Z. Li, Z. Tian, Z. Zhu, Z. Fan, Z. Wu, Z. Xu, Z. Yu, Z. Lyu, Z. Jiang, Z. Gao, Z. Wu, Z. Song, and Z. Sun MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention. External Links:
- Muller et al. (2018) J. Muller, N. Brunie, F. de Dinechin, C. Jeannerod, M. Joldes, V. Lefèvre, G. Melquiond, N. Revol, and S. Torres Handbook of Floating-Point Arithmetic. 2nd edition, Birkhäuser.
- NVIDIA et al. (2026) NVIDIA, F. Abecassis, A. Agrusa, D. Ahn, J. Alben, S. Alborghetti, M. Andersch, S. Arayandi, A. Bjorlin, A. Blakeman, E. Briones, I. Buck, B. Catanzaro, M. Chang, J. Choi, M. Chrzanowski, E. Chung, V. Cui, S. Dai, B. Darvish Rouhani, C. del Mundo, D. Donia, B. Eryilmaz, H. Estela, A. Goel, O. Goncharov, Y. Guvvala, R. Hesse, R. Hewett, H. Hum, U. Kapasi, B. Khailany, M. Khona, N. Knight, A. Kondratenko, R. Krashinsky, B. Lanir, S. Layton, M. Lightstone, D. Lo, P. Micikevicius, A. Mishra, T. Moon, D. Narayanan, C. Ni, A. Paithankar, S. Pasumarthi, A. Patel, M. Patwary, A. Poojary, G. Prasad, S. Priyadarshi, Y. Qin, X. Ren, O. Rybakov, C. Sakr, S. Satheesh, S. Sergienko, P. Shamis, K. Shankar, N. Sharma, M. Shoeybi, M. Siu, M. Smelyanskiy, D. Stosic, D. Stosic, B. Su, F. Sun, N. Tajbakhsh, S. Thomas, P. Tredak, E. Tsykunov, G. Vaithilingam, A. Vavre, R. Venkatesan, R. Waleffe, Q. Wan, H. Wang, M. Wang, L. Wei, H. Wu, E. Wu, K. Wyss, N. Xu, J. Xue, C. Yang, Y. Zhai, R. Zhang, J. Zhu, and Z. Zhu Pretraining Large Language Models with NVFP4. External Links:
- NVIDIA (2025) NVIDIA NVIDIA Blackwell Architecture Technical Brief. Technical Brief NVIDIA Corporation. Note: Version 2.1. Accessed: 2026-10-29 External Links:
- NVIDIA (2026a) NVIDIA cuBLAS Library: Using the cuBLASLt API. Note: `https://docs.nvidia.com/cuda/cublas/`Accessed: 2026-10-29
- NVIDIA (2026b) NVIDIA cuda.tile.mma_scaled: Block-Scaled Matrix Multiply-Accumulate. Note: cuTile Python documentation. `https://docs.nvidia.com/cuda/cutile-python/generated/cuda.tile.mma_scaled.html`Accessed: 2026-10-25
- OpenAI et al. (2025) OpenAI, S. Agarwal, L. Ahmad, J. Ai, S. Altman, A. Applebaum, E. Arbus, R. K. Arora, Y. Bai, B. Baker, H. Bao, B. Barak, A. Bennett, T. Bertao, N. Brett, E. Brevdo, G. Brockman, S. Bubeck, C. Chang, K. Chen, M. Chen, E. Cheung, A. Clark, D. Cook, M. Dukhan, C. Dvorak, K. Fives, V. Fomenko, T. Garipov, K. Georgiev, M. Glaese, T. Gogineni, A. Goucher, L. Gross, K. G. Guzman, J. Hallman, J. Hehir, J. Heidecke, A. Helyar, H. Hu, R. Huet, J. Huh, S. Jain, Z. Johnson, C. Koch, I. Kofman, D. Kundel, J. Kwon, V. Kyrylov, E. Y. Le, G. Leclerc, J. P. Lennon, S. Lessans, M. Lezcano-Casado, Y. Li, Z. Li, J. Lin, J. Liss, L. Liu, J. Liu, K. Lu, C. Lu, Z. Martinovic, L. McCallum, J. McGrath, S. McKinney, A. McLaughlin, S. Mei, S. Mostovoy, T. Mu, G. Myles, A. Neitz, A. Nichol, J. Pachocki, A. Paino, D. Palmie, A. Pantuliano, G. Parascandolo, J. Park, L. Pathak, C. Paz, L. Peran, D. Pimenov, M. Pokrass, E. Proehl, H. Qiu, G. Raila, F. Raso, H. Ren, K. Richardson, D. Robinson, B. Rotsted, H. Salman, S. Sanjeev, M. Schwarzer, D. Sculley, H. Sikchi, K. Simon, K. Singhal, Y. Song, D. Stuckey, Z. Sun, P. Tillet, S. Toizer, F. Tsimpourlas, N. Vyas, E. Wallace, X. Wang, M. Wang, O. Watkins, K. Weil, A. Wendling, K. Whinnery, C. Whitney, H. Wong, L. Yang, Y. Yang, M. Yasunaga, K. Ying, W. Zaremba, W. Zhan, C. Zhang, B. Zhang, E. Zhang, and S. Zhao gpt-oss-120b & gpt-oss-20b Model Card. External Links:
- Osama et al. (2023) M. Osama, D. Merrill, C. Cecka, M. Garland, and J. D. Owens Stream-K: Work-Centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU. In Proceedings of the 28th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming, PPoPP ’23, New York, NY, USA, pp. 429–431. External Links:
- Ozaki et al. (2012) K. Ozaki, T. Ogita, S. Oishi, and S. M. Rump Error-free Transformations of Matrix Multiplication by using Fast Routines of Matrix Multiplication and its Applications. Numerical Algorithms 59 (1), pp. 95–118.
- Penedo et al. (2024) G. Penedo, H. Kydlíček, L. Ben Allal, A. Lozhkov, M. Mitchell, C. Raffel, L. von Werra, and T. Wolf The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. In Advances in Neural Information Processing Systems, A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang (Eds.), Vol. 37, pp. 30811–30849. External Links:
- PyTorch Contributors (2026) PyTorch Contributors torch.use_deterministic_algorithms. Note: `https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html`Accessed: 2026-10-29
- Qiang et al. (2026) X. Qiang, H. Chen, S. Sun, J. Leng, X. Liu, and M. Guo DASH: Deterministic Attention Scheduling for High-throughput Reproducible LLM Training. In International Conference on Learning Representations,
- Salykov et al. (2025) A. Salykov, A. Luo, C. Huang, and P. Sun Matrix Core Programming on AMD CDNA3 and CDNA4 Architecture. Note: ROCm Blogs. `https://rocm.blogs.amd.com/software-tools-optimization/matrix-cores-cdna/README.html`Accessed: 2026-10-25
- Sarkar (2026) D. Sarkar The Correctness Illusion in LLM-Generated GPU Kernels. External Links:
- Schwarz et al. (2026) A. Schwarz, A. Anders, C. Brower, H. Bayraktar, J. Gunnels, K. Clark, R. G. Xu, S. Rodriguez, S. Cayrols, P. Tabaszewski, and V. Podlozhnyuk Guaranteed DGEMM Accuracy While Using Reduced Precision Tensor Cores Through Extensions of the Ozaki Scheme. In Proceedings of the Supercomputing Asia and International Conference on High Performance Computing in Asia Pacific Region, SCA/HPCAsia ’26, New York, NY, USA, pp. 91–101. External Links:
- Shah et al. (2024) J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, and T. Dao FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. In Advances in Neural Information Processing Systems, A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang (Eds.), Vol. 37, pp. 68658–68685. External Links:
- Shah and Shrestha (2026) R. Shah and R. Shrestha A Contract-Grade Verifier for LLM-Generated GPU Kernels, and a Native Blackwell Backward for the Gated-Linear-Recurrence Family. External Links:
- Sheng et al. (2025) G. Sheng, C. Zhang, Z. Ye, X. Wu, W. Zhang, R. Zhang, Y. Peng, H. Lin, and C. Wu HybridFlow: A Flexible and Efficient RLHF Framework. In Proceedings of the Twentieth European Conference on Computer Systems, pp. 1279–1297.
- Shoeybi et al. (2019) M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, and B. Catanzaro Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. External Links:
- Tseng et al. (2025) A. Tseng, T. Yu, and Y. Park Training LLMs with MXFP4. In Proceedings of The 28th International Conference on Artificial Intelligence and Statistics, Y. Li, S. Mandt, S. Agrawal, and E. Khan (Eds.), Proceedings of Machine Learning Research, Vol. 258, pp. 1630–1638.
- Wang et al. (2018) N. Wang, J. Choi, D. Brand, C. Chen, and K. Gopalakrishnan Training Deep Neural Networks with 8-bit Floating Point Numbers. In Advances in Neural Information Processing Systems, S. Bengio, H. Wallach, H. Larochelle, K. Grauman, N. Cesa-Bianchi, and R. Garnett (Eds.), Vol. 31.
- Xie et al. (2025a) P. Xie, S. Xu, Y. Wang, F. Yang, and M. Yang Bit-Accurate Modeling of GPU Matrix Multiply-Accumulate Units: Demystifying Numerical Discrepancy and Accuracy. arXiv preprint arXiv:2511.10909.
- Xie et al. (2025b) P. Xie, X. Zhang, and S. Chen RepDL: Bit-level Reproducible Deep Learning Training and Inference. External Links:
- Yang et al. (2025) A. Yang, A. Li, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Gao, C. Huang, C. Lv, C. Zheng, D. Liu, F. Zhou, F. Huang, F. Hu, H. Ge, H. Wei, H. Lin, J. Tang, J. Yang, J. Tu, J. Zhang, J. Yang, J. Yang, J. Zhou, J. Zhou, J. Lin, K. Dang, K. Bao, K. Yang, L. Yu, L. Deng, M. Li, M. Xue, M. Li, P. Zhang, P. Wang, Q. Zhu, R. Men, R. Gao, S. Liu, S. Luo, T. Li, T. Tang, W. Yin, X. Ren, X. Wang, X. Zhang, X. Ren, Y. Fan, Y. Su, Y. Zhang, Y. Zhang, Y. Wan, Y. Liu, Z. Wang, Z. Cui, Z. Zhang, Z. Zhou, and Z. Qiu Qwen3 Technical Report. External Links:
- Yao et al. (2025) F. Yao, L. Liu, D. Zhang, C. Dong, J. Shang, and J. Gao Your Efficient RL Framework Secretly Brings You Off-Policy RL Training. Note: Feng Yao’s Notion External Links:
- Zadouri et al. (2026) T. Zadouri, M. Hoehnerbach, J. Shah, V. Thakkar, and T. Dao FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling. In Proceedings of Machine Learning and Systems, A. Chowdhery and Z. Jia (Eds.), Vol. 8, pp. 912–926.
- Zhang et al. (2026) Z. Zhang, X. Ding, J. Yuan, R. Liu, H. Mao, J. Xing, and Z. Liu Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch. In Proceedings of the 43rd International Conference on Machine Learning, T. Zhang, M. Dudik, M. Jaggi, A. Agarwal, S. Li, D. Schuurmans, J. Zhu, F. Berkenkamp, H. Dong, and A. Bietti (Eds.), Proceedings of Machine Learning Research, Vol. 306, pp. 155026–155042.

## AI Usage Disclosure

The authors used ChatGPT and Claude through their web interfaces, and Claude Code through both Claude Desktop and the command-line interface. Claude Code assisted with implementation and kernel optimization, and the authors reviewed the generated code. AI tools assisted with the implementation of plotting scripts for figures in the introduction and evaluation. The authors checked these scripts for correctness. The authors conducted the literature search, then used Claude and ChatGPT to check for omissions. The authors wrote the text in the paper and used AI tools to edit it. The authors developed research ideas and experimental design without AI assistance. The authors used Claude Code to generate the 32 general-knowledge questions used for the inference experiments. AI use for data generation was limited to these questions, which are listed verbatim in the appendix.

## Appendix A Mechanism Details

This section details two mechanisms that §3 summarizes.

**Block bounds.** Block bounds restrict the row statistics of §3.2 to each 32-element block $t$ along $K$, giving $L_{v,t}$, $M_{v,t}$, and $Q_{v,t}$ for $v\in\{a,b\}$. Each term of Equation (2), summed over blocks, bounds $T$; for example, $T\leq\sum_{t}L_{a,t}M_{b,t}$.

**Attention quantization.** Unnormalized attention weights are quantized in fixed global 32-key blocks, each scaled from its valid scores. To bound how small retained weights can be, CertiSum prunes blocks relative to a fixed row reference, which is the larger scale exponent of the first and query-containing global blocks. This reference fixes rescaling and pruning across key partitions. Value quantization follows global token positions. Backward quantization uses fixed $32\times 32$ query–key tiles and shares the quantized score gradient between query and key gradients.

## Appendix B Exactness and Invariance Guarantees

We prove the guarantees used in §3, with its notation $x_{k}=\lambda_{x}a_{k}$, $y_{k}=\lambda_{y}b_{k}$, $\lambda=\lambda_{x}\lambda_{y}$, $s=\lambda\sum_{k}a_{k}b_{k}$, and $T=\sum_{k}|a_{k}b_{k}|$. Inputs have non-NaN MX scales and finite FP32-representable decoded values; zero rows return $+0$. All statements concern the quantized operands. Acceptance requires the stated kernel, range, and capacity checks.

### B.1 Native Exactness

E2M1 elements are integer multiples of $\tfrac{1}{2}$ with magnitude at most six in the OCP MX specification Darvish Rouhani et al. (2023a). Since MX scales are powers of two, choosing half the smallest nonzero-block scale as each row’s unit makes $a_{k},b_{k}$ integers. Thus every product and partial sum belongs to $\lambda\mathbb{Z}$. The sufficient condition below is the error-free argument underlying the Ozaki scheme Ozaki et al. (2012), which fixes slice widths in advance so that every slice product is exact; CertiSum instead checks a data-dependent bound for each output at run time.

**Proposition 1 (Native exactness).** Suppose the native kernel starts at zero, returns the exact result of every product and of every addition it performs, whether a binary addition or a fused addition of several aligned terms, whenever that result is representable in FP32, and performs no intermediate BF16 conversion. Sufficient conditions for exact accumulation under every reduction tree are

$$
T\leq\overline{T}<2^{24},\qquad 2^{-126}\leq\lambda\leq 2^{103}. \tag{5}
$$

The kernel must implement the prescribed final conversion and return $+0$ for exact zero.

_Proof._ Each tree node sums a subset $I$ of the products and has exact value $\lambda z_{I}$, where $z_{I}=\sum_{k\in I}a_{k}b_{k}\in\mathbb{Z}$ and $|z_{I}|\leq T<2^{24}$. It therefore has at most 24 significant binary digits. If nonzero, its magnitude is at least $2^{-126}$ and at most $(2^{24}-1)\lambda<2^{127}$, so it is normal and finite in FP32 under IEEE 754 IEEE (2019). Every leaf product is representable, and induction over the kernel’s additions, binary or fused, proves that every node is computed exactly. The prescribed conversion then gives $c_{32}$ or $c_{\mathrm{bf16}}$. $\square$

These are sufficient conditions, not necessary ones. Bounding only the final sum would be unsound, because cancellation can make it small after an earlier partial sum has already rounded. The kernel contract is a separate requirement from MX format compliance. It is stated for fused additions because tensor cores typically align several products and the accumulator to a common exponent and add them in one step inside an adder of limited width. Such an adder satisfies the contract only if it keeps at least 24 significant bits below the largest aligned exponent; otherwise an exactly representable sum can still lose low-order bits. We rely on this property and treat it as a per-kernel assumption to validate on each target platform.

### B.2 Sound Certificate Evaluation

To justify refinement, let $I_{t}$ be the $t$th 32-element block, and use the block statistics of Appendix A. The block and tight bounds are

$$
\begin{aligned}
B_{\mathrm{block}} =\min\{\Lambda_{1},\Lambda_{2},\Lambda_{3}\},\qquad B_{\mathrm{tight}}=T, \\
\Lambda_{1} =\textstyle\sum_{t}L_{a,t}M_{b,t},\qquad\Lambda_{2}=\textstyle\sum_{t}M_{a,t}L_{b,t}, \\
\Lambda_{3} =\textstyle\sum_{t}\sqrt{Q_{a,t}Q_{b,t}}.
\end{aligned} \tag{6}
$$

Then $T=B_{\mathrm{tight}}\leq B_{\mathrm{block}}\leq B_{\mathrm{row}}$. To prove the first inequality, apply $\sum_{k\in I_{t}}|a_{k}b_{k}|\leq L_{a,t}M_{b,t}$, its symmetric counterpart, and Cauchy–Schwarz on each block, then sum. For the second, whole-row maxima dominate block maxima, and Cauchy–Schwarz across blocks gives $\sum_{t}\sqrt{Q_{a,t}Q_{b,t}}\leq\sqrt{Q_{a}Q_{b}}$. Each blockwise sum is bounded by its corresponding row expression; taking minima proves the result. Replacing the statistics of one operand by componentwise maxima over a row group gives an upper bound for every member. The exponent guards must hold for every member too.

**Rounding allowance.** Mathematical bounds become certificates only when their computed values remain upper bounds. Consider a dot product $S$ of nonnegative inputs, supplied exactly or enclosed upward, evaluated as $\widehat{S}$. Assume every rounding satisfies $\operatorname{fl}(q)\geq(1-\eta)q$ for its exact nonnegative input $q$, where $0\leq\eta<1$, with no underflow or overflow, as in the standard model of floating-point arithmetic Higham (2002). If each summand encounters at most $d$ roundings, including product formation and internal merges, expanding the reduction gives

$$
\widehat{S}\geq(1-\eta)^{d}S,\qquad\overline{S}=\operatorname{RU}\bigl(\widehat{S}\,(1-\eta)^{-d}\bigr)\geq S. \tag{7}
$$

Here $\operatorname{RU}$ denotes an upper enclosure of the entire expression. For normal results with $p$ significant bits, nearest rounding permits $\eta=2^{-p}$; truncation toward zero permits $\eta=2^{1-p}$.

Row statistics, square roots, and subsequent products must likewise be enclosed upward, using directed rounding or a justified error allowance, as in verified floating-point computation Muller et al. (2018). The row test can avoid the square root by testing an upper bound on $Q_{a}Q_{b}$ against $2^{48}$. Block tests apply Equation (7) to their nonnegative reductions. The minimum of independently sound upper bounds remains sound, although rounding allowances need not preserve the bounds’ refinement order.

For the tight test, the exact physical sum is $\lambda T$, and every term $|x_{k}y_{k}|$ is nonnegative. This test needs one rounding allowance, a factor $1+2^{-7}$ for the BF16 conversion of the result. Suppose the kernel satisfies the contract of Proposition 1 and rounds inexact results monotonically, as round-to-nearest and truncation both do, and let $v$ be its computed result after BF16 conversion, if the kernel converts. If $T<2^{24}$, Proposition 1 applies to the sign-cleared operands under the guards of Equation (5), so the FP32 sum is $\lambda T$ exactly. Then $\lambda T\leq(1+2^{-7})v$, since BF16 keeps eight significant bits. If $T\geq 2^{24}$, some partial sum reaches or exceeds $2^{24}\lambda$, which is a power of two and therefore representable in FP32 and in BF16; adding further nonnegative terms and rounding monotonically can never bring the computed value below it, so $v\geq 2^{24}\lambda$. The test $(1+2^{-7})v<2^{24}\lambda$ therefore passes only if $T<2^{24}$, and when it passes, $T\leq\overline{T}=(1+2^{-7})v/\lambda<2^{24}$. The threshold $2^{24}\lambda$ is finite under the exponent guards and is formed by checked exponent arithmetic. Non-finite evaluations cannot certify an output.

### B.3 Exact Repair and Merging

Repair must preserve information that native accumulation might lose, as in exact summation with a long accumulator Kulisch (2013); Collange et al. (2015). Partition a dot product into chunks with exact sums $s_{r}$, certified using their local units and guards. Express each chunk sum in the original row-product unit as $s_{r}=\lambda Z_{r}$, $Z_{r}\in\mathbb{Z}$. Nonzero chunks rebase by exact integer left shifts; zero chunks contribute zero. Sufficient capacity checks for arbitrary merge orders are

$$
\sum_{r}|Z_{r}|<\begin{cases}2^{31}&\text{for signed int32},\\
2^{53}&\text{for FP64}.\end{cases} \tag{8}
$$

Every subset sum then fits exactly in the selected representation. With exact rebasing and checked scaling, induction over merges preserves $\lambda\sum_{r}Z_{r}=s$. Guarded FP64 accumulation of individual products follows the same argument with one product per chunk. A wider format alone is not a proof of exactness.

**Integer fallback.** Write each E2M1 element as $h_{k}/2$, where $h_{k}\in\mathbb{Z}$ and $|h_{k}|\leq 12$. For a jointly nonzero block, let $d_{t}=\sum_{k\in I_{t}}h^{x}_{k}h^{y}_{k}$, and let $2^{\Delta_{t}}$ be the ratio of its block-product unit to the row-product unit $\lambda$. We have $|d_{t}|\leq 4608$, and the E8M0 exponent range of the OCP MX specification Darvish Rouhani et al. (2023a) gives $0\leq\Delta_{t}\leq 508$. Hence

$$
\begin{aligned}
Z =\sum_{t}d_{t}\,2^{\Delta_{t}},\qquad s=\lambda Z, \\
\sum_{t}|d_{t}|\,2^{\Delta_{t}} \leq 4608\cdot\tfrac{K}{32}\cdot 2^{508}<2^{541}\quad\text{for }K/32<2^{20}.
\end{aligned} \tag{9}
$$

The sums range over jointly nonzero blocks. Under the checked condition $K/32<2^{20}$, 18 radix-$2^{32}$ limbs provide sufficient capacity, as in the superaccumulator of ExBLAS Iakymchuk et al. (2016); Collange et al. (2015). Splitting each shifted term into signed digits of magnitude below $2^{32}$ keeps every unpropagated limb below $2^{52}$ in magnitude; checked carry propagation fits int64. Finalization rounds $\lambda Z$ directly to FP32 using its retained bits, then to BF16 if requested. An intermediate conversion that discards low bits is not permitted. Invalid inputs, exceeded capacity, or unsupported output range require escalation or refusal.

**Proposition 2 (Partition invariance).** If disjoint sets $J_{r}$ cover a reduction of the same quantized operands, expressed in a common unit, exactly once, exact rebasing and merging of $Z_{r}=\sum_{k\in J_{r}}a_{k}b_{k}$ produce the same prescribed output for every partition and merge tree within checked capacity.

_Proof._ Integer addition is associative and commutative, so every merge yields $\sum_{r}Z_{r}=\sum_{k}a_{k}b_{k}$. Exact rebasing preserves its value, and the same final conversion acts on the same $s$. $\square$

This is the reproducibility argument of order-free summation methods Collange et al. (2015); Ahrens et al. (2020), restated for CertiSum’s merges. Rounding local outputs before merging does not meet this premise. For example, FP32 rounding of $s_{1}=2^{24}+1$ and $s_{2}=-2^{24}$ before addition yields zero, whereas their exact sum is one. An ordinary FP32 collective is sufficient when a global certificate covers its intermediate sums.

### B.4 Attention and Training Invariance

To preserve the reduction terms across layouts, executions must retain the same logical inputs, parameters, optimizer state, masks, and random choices. They must preserve quantizer orientation, global 32-element blocks, backward $32\times 32$ tiles, pruning decisions, global loss normalization, and rounding boundaries. Partition boundaries along every quantized dimension must fall on multiples of 32, so that no MX block straddles two partitions: the reduction dimension for tensor-parallel shards, the token dimension for micro-batches and data-parallel ranks, and the sequence dimension for context-parallel chunks. A block that straddled two sequentially computed micro-batches would need a scale that depends on data not yet available. Backward $32\times 32$ tiles impose the same alignment on both of their dimensions. Numerical maps outside exact reductions, including exponentiation and quantization of attention weights, must agree across supported hardware. For attention this means that the exponentiation producing $w_{ij}$ returns identical quantized codes on every supported platform; Appendix C.1 describes how MI350X and GB200 meet this requirement. FoldAttention Achanta (2026) similarly fixes a softmax reference before the scan, which makes partial sums over separate key ranges additive.

The weight $w_{ij}$ is a function of the score $S_{ij}$, of the scale of its global key block, and of the per-row reference of Appendix A, which is fixed by the global block positions of the first and the query-containing key blocks and does not depend on how keys are partitioned. The running maximum of blockwise softmax would not serve, since it depends on the visit order. Pruning is a function of the block scale and the same reference, so it is partition independent as well. Hence $w_{ij}$ and $\mathbf{v}_{ij}$ are fixed across layouts. The condition $\ell_{i}>0$ requires at least one unmasked, unpruned key per query row. Under a causal mask, the block that sets the reference contains an unmasked key, is never pruned, and has a nonzero largest quantized weight, so the condition holds; masks that can leave a row with no admissible key are outside the scope of this guarantee. For a row with $\ell_{i}>0$ and fixed $w_{ij}$ and $\mathbf{v}_{ij}$, a key partition $J_{r}$ contributes the exact pair

$$
(\mathbf{n}_{i,r},\ell_{i,r})=\Bigl(\sum_{j\in J_{r}}w_{ij}\mathbf{v}_{ij},\;\sum_{j\in J_{r}}w_{ij}\Bigr).
$$

These dyadic sums admit exact integer representations. Proposition 2 applies componentwise, so merging the pairs recovers the same $\mathbf{n}_{i}$ and $\ell_{i}>0$. Finalization must round their exact quotient as in Equation (4). Let $m$ be the midpoint of adjacent FP32 candidates bracketing the exact quotient. The exact sign of $n_{i,d}-m\ell_{i}$ selects the side containing component $d$; ties use the even candidate, a standard technique for correctly rounded division Muller et al. (2018). Separately rounding either sum, or relying on an unchecked FP64 division, does not establish this contract.

**Corollary (Accepted training steps).** Under these conditions, suppose every partition-dependent reduction uses certified or repaired exact partial sums, exact merging, and the prescribed final conversion. This covers reductions over quantized GEMM and attention operands. A training step also contains reductions outside this class, such as the vocabulary-parallel log-sum-exp of cross-entropy, global gradient-norm clipping, and loss normalization. Each of them must either be merged exactly under Proposition 2 or be computed identically on every layout, for example from the same exactly merged inputs in a fixed order. Loss normalization in particular must be applied either as a power-of-two factor to the partial sums or once to the merged sum; applying a general factor to each partial sum before merging rounds before merging and violates the premise of Proposition 2. If other operators implement identical deterministic maps, every accepted step produces identical parameter and optimizer-state bits across layouts and supported hardware.

_Proof._ Induct through the fixed logical computation graph. Equal predecessors produce identical quantized operands and local-map outputs. Proposition 2 gives equal reduction results; attention follows from the merged pair and common quotient rounding. Equal gradients, old parameters, and optimizer state give equal updates. Repeating this argument proves equality across accepted steps. Acceptance requires all reductions to be complete and all failures resolved across ranks; tentative values affected by a failed reduction must be recomputed before an update is committed. $\square$

## Appendix C Experimental Details

This section collects setup details and caveats for the experiments in §5.

### C.1 Cross-Platform Invariance

**TP4 configuration.** The TP4 configuration partitions computation while replicating parameters and optimizer state.

**Shared numerical definitions.** CertiSum and the vendor baseline use the same numerical definitions outside GEMMs and attention. RoPE and SiLU use shared lookup tables; loss and optimizer operations are explicitly rounded. Cross-entropy uses a shared correctly rounded exponential with a host fallback and host-evaluated logarithms. CertiSum attention fixes the MXFP4 rounding of $2^{x}$. GB200 uses threshold comparisons, while MI350X uses native `exp2` certified to produce the same quantized codes on reachable inputs.

**Layout invariance versus vendor agreement.** Each vendor’s one-GPU and TP4 baseline losses match, so invariance across these layouts does not ensure cross-vendor agreement.

### C.2 Inference Invariance

**Decoding setup.** Each decoding step recomputes the full prefix, right-padded to 4,096 positions with padded keys and values zeroed.

**Repeatability versus invariance.** Repeatability alone does not ensure invariance. The twin’s batch-dependent answer arises because its persistent GEMM changes summation order with the output row’s position in the batch.

### C.3 Overhead

**Comparing implementations.** These are comparisons between implementations, since TP communication and operating clocks differ between CertiSum and its twin, and for the smaller CP cases the twin was not timed with graph replay. The latency gaps in §5.5 include these implementation differences.

**Out-of-memory configurations.** Two further configurations, Qwen3-14B-Base on one GPU at $4\times 4096$ and $1\times 16384$, ran out of memory in every compared implementation.

**NVIDIA GB200.** Our GB200 experiments focus on platform invariance (§5.2).

## Appendix D General-Knowledge Questions

The inference experiments in §5.4 use the following 32 general-knowledge questions. They were generated with Claude Code and are reproduced verbatim in their original order.

⬇

What causes the seasons on Earth?

How does a refrigerator keep food cold?

Why do we have leap years?

How does a vaccine work?

Why does ice float on water?

What is a prime number and why do prime numbers matter?

How does GPS determine a position?

Why do leaves change color in the autumn?

How do airplanes stay in the air?

What causes the tides in the ocean?

How does the human heart pump blood through the body?

Why does bread rise when it is baked?

How does a rainbow form?

What is photosynthesis and why is it important?

How do noise-cancelling headphones work?

Why do we dream?

How does a compass work?

What causes earthquakes?

How does the internet send data from one computer to another?

Why is the ocean salty?

How do bees make honey?

What is inflation in economics?

How does a microwave oven heat food?

Why do cats purr?

How does the immune system fight infections?

What causes thunder and lightning?

How do solar panels produce electricity?

Why do onions make people cry?

How does a credit score work?

What is the greenhouse effect?

How do volcanoes form?

## Appendix E Training-Step Latency

**AMD MI350X.** Table 5 lists the training-step latencies summarized in Figure 7 (§5.5). Each run performs 30 training steps; the first three are warm-up. We exclude a run if any timed step exceeds that step’s median across runs of the same configuration by more than both 250 ms and 25%. Main shapes use 7–8 retained CertiSum runs, eight twin runs, and three runs per BF16 reference; smaller shapes use three runs per variant. Our implementations use pretrained weights and FineWeb-Edu; torchtitan uses random initialization, with FineWeb-Edu for Llama and a small C4 test corpus for Qwen. The static-route variant fixes routes during calibration and retains acceptance checks.

| _Main shapes_    |                    | Qwen3-8B-Base |       |       |          |       | Qwen3-14B-Base |       |       |          |       | Llama-3.1-8B |       |       |          |       |
| ---------------- | ------------------ | ------------- | ----- | ----- | -------- | ----- | -------------- | ----- | ----- | -------- | ----- | ------------ | ----- | ----- | -------- | ----- |
| Layout           | $B\!\times\!S$     | $E$ (ms)      | $E/T$ | $E/F$ | $D$ (ms) | $E/D$ | $E$ (ms)       | $E/T$ | $E/F$ | $D$ (ms) | $E/D$ | $E$ (ms)     | $E/T$ | $E/F$ | $D$ (ms) | $E/D$ |
| 1 GPU            | $4\!\times\!4096$  | 823.1         | 1.57  | 0.88  | 1112.5   | 0.74  | OOM            |       |       |          |       | 763.7        | 1.49  | 0.83  | 1079.0   | 0.71  |
| 1 GPU            | $1\!\times\!16384$ | 1042.7        | 1.46  | 0.88  | 1715.7   | 0.61  | OOM            |       |       |          |       | 931.9        | 1.41  | 0.81  | 1587.4   | 0.59  |
| TP2              | $4\!\times\!4096$  | 816.4         | 1.20  | 0.90  | 976.9    | 0.84  | 1345.4         | 1.40  | 0.95  | 1512.5   | 0.89  | 749.2        | 1.23  | 0.90  | 895.9    | 0.84  |
| TP4              | $1\!\times\!16384$ | 562.3         | 1.12  | 0.88  | 825.1    | 0.68  | 992.3          | 1.38  | 1.00  | 1204.5   | 0.82  | 495.7        | 1.12  | 0.86  | 744.4    | 0.67  |
| CP2              | $1\!\times\!16384$ | 911.1         | 1.27  | 0.94  | 1137.5   | 0.80  | 1625.9         | 1.54  | 0.86  | 2058.1   | 0.79  | 823.9        | 1.24  | 0.90  | 1105.4   | 0.75  |
| CP4              | $1\!\times\!16384$ | 540.4         | 1.39  | 0.91  | 681.0    | 0.79  | 928.5          | 1.60  | 0.91  | 1123.6   | 0.83  | 475.6        | 1.33  | 0.83  | 648.2    | 0.73  |
| DP4              | $4\!\times\!4096$  | 1024.3        | 1.16  | 0.97  | 1298.3   | 0.79  | 1726.8         | 1.31  | 0.89  | 2261.7   | 0.76  | 928.8        | 1.12  | 0.89  | 1250.5   | 0.74  |
| _Smaller shapes_ |                    |               |       |       |          |       |                |       |       |          |       |              |       |       |          |       |
| 1 GPU            | $1\!\times\!4096$  | 312.5         | 1.48  | 1.01  | 359.1    | 0.87  | 549.4          | 1.55  | 0.98  | 638.1    | 0.86  | 281.6        | 1.40  | 0.89  | 346.2    | 0.81  |
| TP2              | $1\!\times\!4096$  | 321.2^s       | 1.43  | 1.13  | 310.8    | 1.03  | 597.9          | 1.77  | 1.35  | 467.3    | 1.28  | 301.7^s      | 1.45  | 1.13  | 285.1    | 1.06  |
| TP4              | $1\!\times\!4096$  | 221.1^s       | 1.28  | 1.05  | 214.7    | 1.03  | 412.3^s        | 1.72  | 1.36  | 308.4    | 1.34  | 207.1^s      | 1.38  | 1.12  | 190.5    | 1.09  |
| CP2              | $1\!\times\!8192$  | 516.5         | 1.20  | 0.80  | 690.4    | 0.75  | 961.8          | 1.52  | 0.74  | 1371.1   | 0.70  | 484.9        | 1.20  | 0.80  | 661.9    | 0.73  |
| CP4              | $1\!\times\!8192$  | 365.0^s       | 1.15  | 0.84  | 451.3    | 0.81  | 589.8          | 1.44  | 0.82  | 753.0    | 0.78  | 376.1^s      | 1.36  | 0.92  | 428.0    | 0.88  |
| DP4              | $1\!\times\!4096$  | 450.4         | 1.33  | 1.13  | 470.7    | 0.96  | 699.5          | 1.49  | 1.00  | 807.6    | 0.87  | 384.6        | 1.24  | 0.99  | 447.1    | 0.86  |

Table 5: **Training-step latency on AMD MI350X with FineWeb-Edu inputs.** Implementations $E$, $T$, $F$, and $D$ as in Table 3. Ratios below one favor CertiSum. $B\!\times\!S$: sequences $\times$ tokens, global except DP4 (per GPU). ^sStatic-route $E$; unmarked $E$ and all $T$ are eager. OOM: all compared implementations ran out of memory before completing the first step.

## Appendix F Routing and Repair

To evaluate CertiSum’s use of native and exact computation, we measure route allocation and recorded repairs. We instrument the four model/layout configurations in Table 6 on FineWeb-Edu and The Stack v3 using AMD MI350X GPUs. Each configuration and dataset pair uses one 30-step counting run. We sum counters over all GPUs for the 27 steps after warm-up (indices 3–29).

Table 6 separates work assigned to native GEMMs, direct exact kernels, and the recorded integer engine, as percentages of the step’s nominal GEMM FLOPs. The forward-output columns cover transformer linear layers, excluding attention and the output head. (Footnote 1: Nominal FLOPs count dense GEMMs as $2MNK$ and causal attention over valid pairs. Native candidates include outputs subsequently repaired; the repair fraction counts targets recorded by the instrumented repair paths. Recorded repair work sums $2K$ per counted repair dot product across forward and input-gradient paths.)

|                                           | Assigned work (%) |       |        | Forward (%) |        | Repair   |
| ----------------------------------------- | ----------------- | ----- | ------ | ----------- | ------ | -------- |
| Dataset                                   | Native            | Exact | Int.   | Native      | Repair | Work (%) |
| _Qwen3-8B-Base, 1 GPU, $4\!\times\!4096$_ |                   |       |        |             |        |          |
| FineWeb-Edu                               | 36.92             | 63.08 | 0.0000 | 88.60       | 0.0229 | 0.0069   |
| The Stack v3                              | 36.98             | 62.97 | 0.0451 | 88.89       | 0.0186 | 0.0072   |
| _Qwen3-8B-Base, TP2, $4\!\times\!4096$_   |                   |       |        |             |        |          |
| FineWeb-Edu                               | 37.19             | 62.81 | 0.0000 | 89.77       | 0.0558 | 0.0123   |
| The Stack v3                              | 37.22             | 62.74 | 0.0376 | 89.91       | 0.0521 | 0.0111   |
| _Qwen3-14B-Base, TP4, $4\!\times\!4096$_  |                   |       |        |             |        |          |
| FineWeb-Edu                               | 54.23             | 45.76 | 0.0110 | 89.58       | 0.9710 | 0.2318   |
| The Stack v3                              | 54.12             | 45.84 | 0.0349 | 89.15       | 0.8497 | 0.1945   |
| _Llama-3.1-8B, CP4, $1\!\times\!16384$_   |                   |       |        |             |        |          |
| FineWeb-Edu                               | 32.17             | 67.83 | 0.0005 | 98.81       | 0.1019 | 0.0189   |
| The Stack v3                              | 32.16             | 67.84 | 0.0000 | 98.78       | 0.0829 | 0.0154   |

Table 6: **Routing and recorded repairs on AMD MI350X.** Shapes are global $B\!\times\!S$. Assigned work splits nominal step GEMM FLOPs among native, direct exact, and integer-engine (Int.) routes, the last including padding. Forward columns give native candidates as a share of transformer linear-layer outputs and recorded repairs as a share of those. Repair work is a share of nominal GEMM FLOPs. Values are rounded independently.

The native route handles 88.60–98.81% of transformer linear-layer forward outputs. Instrumented paths record repairs for 0.0186–0.9710% of native forward candidates.

Recorded repair work is 0.0069–0.2318% of the step’s nominal GEMM FLOPs. Qwen3-14B-Base TP4 has the largest recorded repair work, at 0.1945–0.2318%; the two 8B models remain below 0.019%. These counts quantify repair dot products, not all repair arithmetic or runtime overhead.

Exact MXFP4 kernels handle much of the full training step. Native GEMMs account for 32.16–54.23% of assigned work, and direct exact kernels account for 45.76–67.84%. Attention and nearly all weight-gradient work contribute to the exact-kernel share. Recorded integer-engine work is at most 0.0451%, including padding.

We conclude that CertiSum uses the native route for most linear-layer forward outputs. Recorded repairs cover fewer than 1% of native candidates. Direct exact kernels handle much of the full training step.
