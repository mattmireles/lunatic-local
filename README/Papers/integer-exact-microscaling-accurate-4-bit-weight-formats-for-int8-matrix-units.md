# Integer-Exact Microscaling: Accurate 4-Bit Weight Formats for INT8 Matrix Units

> **Paper metadata**
>
> - **Authors:** Shinyoung Kang, Junhyung Ahn, Yujun Kim, Jungho Park, Andrew Jamieson
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-10-31; revision 2026-12-01
> - **Identifier:** arXiv:2611.00486v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.00486v2)
> - **Ingest source:** `README/Papers/pdfs/integer-exact-microscaling-accurate-4-bit-weight-formats-for-int8-matrix-units.pdf` ([PDF](https://arxiv.org/pdf/2611.00486v2))
> - **Source SHA-256:** `1607e2814801ec2b4bb691083978aa33cdffda4e902343b2ab40d4f79ba05b77`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2611.00486v2) — E2M1 grid, codebook and multiplier sets, scale bound and block exponents in the proofs of Propositions 1–2; HTML SHA-256 `958a40d3080cf1f38fc878e8c926ba624299636c22828ee0c7eb629710a133af`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [LUT Tensor Core: A Software-Hardware Co-Design for LUT-Based Low-Bit LLM Inference](./lut-tensor-core-a-software-hardware-co-design-for-lut-based-low-bit-llm.md) — Separate measured kernels from hardware proposals and simulation.
- [W4A16 Mixed-Precision Matrix Multiplication on Decoupled Architecture: Kernel Design and Memory Bottleneck Analysis for Ascend NPUs](./w4a16-mixed-precision-matrix-multiplication-on-decoupled-architecture-kernel-design.md) — Separate measured kernels from hardware proposals and simulation.
- **Papers:** [Profiling Large Language Model Inference on Apple Silicon: A Quantization Perspective](./profiling-large-language-model-inference-on-apple-silicon-a-quantization-perspective.md) — cited in references (arXiv:2508.08531)
- **Papers:** [MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models](./marlin-mixed-precision-auto-regressive-parallel-inference-on-large-language-models.md) — cited in references (arXiv:2408.11743)
- **Papers:** [BaseRT: Best-in-Class LLM Inference on Apple Silicon via Native Metal](./basert-best-in-class-llm-inference-on-apple-silicon-via-native-metal.md) — cited in references (arXiv:2607.00501)
- **Papers:** [BaseRT: Advancing Best-in-Class LLM Inference with Apple M5 Neural Accelerators](./basert-advancing-best-in-class-llm-inference-with-apple-m5-neural-accelerators.md) — cited in references (arXiv:2607.19438)

---

# INTEGER-EXACT MICROSCALING: ACCURATE 4-BIT WEIGHT FORMATS FOR INT8 MATRIX UNITS

Shinyoung Kang$^1$, Junhyung Ahn$^2$, Yujun Kim$^3$, Jungho Park$^4$, Andrew Jamieson$^5$

$^1$UT Southwestern Medical Center

$^2$Department of Data and Decision Sciences, Emory University

$^3$Fuqua School of Business, Duke University

$^4$Heinz College of Information Systems and Public Policy, Carnegie Mellon University

$^5$Department of Bioinformatics, UT Southwestern Medical Center

shinyoung.kang@utsouthwestern.edu

## ABSTRACT

4-bit weights make large language models fit on personal hardware, and the most accurate formats use fine-grained float block scales. Many matrix units, however, are fastest on INT8×INT8, requiring per-block partial-sum scaling or FP16 conversion. We ask how much accuracy it costs to avoid this. Any format whose weights are one row scale times an integer block multiplier times an integer code runs as one exact INT8 GEMM with one rescale per output when the largest product is at most 127. A bound explains why integer multipliers track a block’s ideal scale where powers of two cannot; in a 134-format sweep, doubled E2M1 codes with multipliers 1..10, the INT8 limit, lie near the optimum. With INT8 activations and calibration-free rounding, 8-wide blocks (4.51 bits) beat NVFP4 (4.5 bits) with scale search on all eight models tested (four families, up to a 125B MoE), with paired intervals excluding zero on every one; paired with zero-overhead folded SmoothQuant, calibrated 8-wide beats calibrated NVFP4 and W4A16 NVFP4 on all three dense models tested. 16-wide blocks (4.26 bits) match standard NVFP4 on seven of eight models and solve 94.8% of GSM8K on the 125B model (8-wide: 95.3%, vs. 91.0% for MLX’s MXFP4). In MoE models, dense projections (< 4% of weights) carry over half of the loss and decode bytes. Standard MXFP4 joins the family when a row’s block exponents span at most three (97.9–99.97% of rows across eight models). Exact W4A8 prefill runs 1.43–1.72× faster than MLX on an M5 dense model and 1.12–1.60× on three MoEs up to 125B (decode 0.98–1.03× SC-MXFP4, 0.90–0.98× 8-wide), and on an NVIDIA L4 prefills Qwen3-4B and Mistral-7B 1.18–1.37× faster than FP16 (1.22–1.68× vs. Marlin W4A16) at 2.4–3.0× lower peak VRAM.

## 1 INTRODUCTION

Running large language models (LLMs) on personal hardware depends on 4-bit weight quantization: memory is limited and token generation is bound by memory bandwidth, so bytes per weight dominate. Work on 4-bit formats has therefore asked which scales and codebooks lose the least accuracy (Lin et al., 2024; Dettmers et al., 2023; Egiazarian et al., 2026; Cook et al., 2025), and fine-grained float block scales usually win: NVFP4 (NVIDIA, 2025) is usually more accurate than MXFP4 (Open Compute Project, 2023). Hardware pulls the other way. Processing the prompt (prefill) is compute-bound, and many matrix units are faster on INT8 but have no FP4: the INT8 tensor cores of NVIDIA GPUs before Blackwell (NVIDIA Corporation, 2020; 2022), AMD’s (Advanced Micro Devices, Inc., 2023) and Intel’s (Intel Corporation, 2024) integer matrix units, Arm’s SME (Remke & Breuer, 2024), and the Neural Accelerators of Apple’s M5 GPUs (Waschkowski et al., 2026), our case study, where INT8×INT8 runs at about twice the FP16 rate but only when both operands are integers. Deployed formats are instead dequantized to 16-bit floats inside the multiplication (W4A16) (Hannun et al., 2023; Gerganov et al., 2023; Frantar et al., 2025), so prefill runs at the 16-bit rate.

Figure 1: (a) Unified integer-exact W4A8 vs. W4A16: weights $w = \beta_n m_{n,b} c_{n,k}$ with $|q| = |m_{n,b} c_{n,k}| \le 127$ unpack to exact INT8 vectors paired with per-token INT8 activations on unmodified INT8 GEMMs across M5, Arm SME, and NVIDIA A100/L4 with one rescale per output. (b) Integer block multipliers $m \in \{1..10\}$ track ideal block scales closely across a row (Proposition 1); standard MXFP4 is the $m \in \{1, 2, 4, 8\}$ ($s_n \le 3$) special case, clamping low blocks to $m = 1$ at error $\le 1/16$ (Proposition 3).

**How much accuracy does it cost to make 4-bit weights exact INT8 operands, with no per-block work in the reduction?** At NVFP4’s bit rate with INT8 activations and calibration-free rounding, none: an integer-exact format beats NVFP4 with scale search on all eight models (with block-Gram search (Zhao et al., 2026; Ben David et al., 2026) alone, the two split 1–1; with zero-overhead folded SmoothQuant (Xiao et al., 2023), calibrated 8-wide beats calibrated NVFP4 and W4A16 NVFP4 on all three dense models tested). Against unfolded W4A16 NVFP4, plain INT8 costs up to 0.19 perplexity on four of eight models. One integer budget, max $C \cdot$ max $M \le 127$, leaves enough room for a good codebook and block multipliers fine enough to track each block’s ideal scale.

Integer scales are not new: QServe (Lin et al., 2025) and DGQ (Zhang et al., 2023) pair INT4 codes with integer group scales, while llama.cpp, vLLM, and concurrent M5 kernels (ggml-org, 2025; Georganas et al., 2025; vLLM contributors, 2026; Mininglamp-AI, 2026; oMLX contributors, 2026a; scratchy contributors, 2026; oMLX contributors, 2026b) apply per-group partial-sum scaling. Folding scales into INT8 operands matches rather than beats per-group M5 kernels in speed (§7); it adds portability, exactness, and format accuracy. Running unmodified INT8 GEMMs transfers across Apple M5, Arm SME, and NVIDIA A100/L4, while E2M1 cuts Qwen3-1.7B perplexity from 12.10 (affine INT4) to 10.27 (2.4× lower output error, 5.99 vs. 14.27 × 10$^{-3}$), cuts 16-wide error vs. INT4 (7.36 vs. 12.38 × 10$^{-3}$; Table 5), cuts 125B FP8 loss 3× vs. OCP MXFP4 (+3.9% vs. +11.8%, +4.3 GSM8K pts), and preserves MXFP4 files for SC-MXFP4 (Figure 1).

### Contributions.

- **An integer-exact FP4 format family and its design space** (§3.1, §3.2): the INT8-closed instance of two-level integer scaling (Dai et al., 2021; Kawrakow, 2024; Zhang et al., 2023; Lin et al., 2025) with the FP4 codebook, a bound that explains why integer multipliers beat powers of two, and a sweep of 134 formats. 8-wide blocks beat NVFP4 with scale search at its bit rate; 16-wide blocks match standard NVFP4 at 0.24 fewer bits on seven of eight models.
- **Standard MXFP4 as a member** (§3.3): a row of MXFP4 weights equals a symmetric INT8 vector times 2$^{E-1}$, with $E$ its smallest block exponent, if and only if its block exponents span at most three (when the top block reaches 4 or 6, as under the OCP rule), with a constraint-enforcing quantizer, cost bound, and row-spread null model extending Luo et al. (2026a) to an exactness condition.
- **Evidence across eight models up to 125B** (§4, §7): perplexity and zero-shot accuracy, 97.9–99.97% compliance, SmoothQuant beating calibrated/W4A16 NVFP4 (Table 19), MoE loss/decode breakdowns, INT8 acts ≤0.3% at 125B, and a rotation bound (App. J).
- **Complete, exact W4A8 systems** (§5, §6): faster M5 prefill on a dense model and three MoEs up to 125B (0.98–1.03× MLX decode for SC-MXFP4, 0.90–0.98× for 8-wide; Table 26), bit-identical decode logits, Arm SME GEMMs, and NVIDIA L4 prefill beating FP16/Marlin (Frantar et al., 2025) (plus A100 layers; Tables 7–8).

## 2 BACKGROUND AND MOTIVATION

**MXFP4.** An MXFP4 tensor stores each weight as $w = 2^{e_b} v$ with

$$v\in\mathrm{E2M1}=\{0,\pm\tfrac{1}{2},\pm 1,\pm\tfrac{3}{2},\pm 2,\pm 3,\pm 4,\pm 6\}$$

and one 8-bit exponent (E8M0) $e_b$ per block $b$ of 32 consecutive values along the reduction dimension, 4.25 bits per weight (Open Compute Project, 2023; Rouhani et al., 2023b). NVFP4 uses 16-value blocks with FP8 (E4M3) scales (NVIDIA, 2025) and is usually more accurate, but its scales are not powers of two.

**The M5 Neural Accelerators.** The M5 GPU’s matrix units are programmed through Metal 4 tensors and the matmul2d operation (Apple, 2025). The shipped headers (macOS 26.6) accept half, bfloat, float, int8 and uint8 operands and a packed 4-bit integer type, but no FP8 or FP4 type; macOS 27.2 adds FP8, FP4, and block-scaled MXFP4 operands, but none exceeds the FP16 rate (FP8 runs at 0.97–1.00× FP16, FP4 at 0.78–0.85×, and block-scaled MXFP4 at 0.27–0.46×, while INT8×INT8 stays at 1.91–1.97×; Appendix D), and Apple does not publish per-type throughput. We measured it with minimal matmul2d kernels whose inputs are small integers, so that every operand type computes the same product (verified bit-exactly), timing all types interleaved after a clock warm-up (Appendix D): INT8×INT8 reaches 109–127 TOPS (Figure 3), 1.79–1.98× the FP16 rate, while FP16×INT8 and FP16×INT4 run at 0.68–0.96× FP16, because the hardware converts the integer operand. The native INT8×INT4 path reaches 1.70–1.82× FP16, but its 4-bit operand holds −8 . . . 7 and cannot represent MXFP4 values. The integer rate therefore requires integer activations and integer weights. Similar ratios have since been reported on other M5 and M6 parts (MLX issue 4627, 2026; oMLX contributors, 2026a; scratchy contributors, 2026).

## 3 INTEGER-EXACT FORMATS

### 3.1 THE FORMAT FAMILY

A linear layer runs as one INT8 GEMM with no per-block work if each weight row is one scale times an INT8 vector. That holds for any format of the form

$$w_{n,k} = \beta_n m_{n,b(k)} c_{n,k}, \quad c \in \pm \mathcal{C},\; m \in \mathcal{M} \subset \{1, 2, \ldots\}, \qquad (1)$$

with an integer magnitude codebook $C$, a set $M$ of small integer block multipliers and one float scale $\beta_n$ per row, provided max $C \cdot$ max $M \le 127$. The operands $q = m c$ are then symmetric INT8, and with per-token INT8 activations $a_{m,k}$ and scales $\sigma_m$,

$$y_{m,n} = \sigma_m \beta_n \sum_k a_{m,k} q_{n,k}, \qquad (2)$$

with one rescale per output; INT32 accumulation cannot overflow for $K \le (2^{31} - 1)/127^2 \approx 133k$. The two features that make NVFP4 more accurate than MXFP4, 16-wide blocks and block scales finer than powers of two, are both available inside this constraint: with doubled E2M1 elements, $M = \{1, \ldots, 10\}$ gives ten block-scale levels per row. We quantize by trying, per row, eight values per octave below the largest $\beta_n$ that represents the row maximum, $\beta_{\max} 2^{-j/8}$ with

$$\beta_{\max}=\max_{k}|w_{n,k}|/(\max\mathcal{C}\,\max\mathcal{M})$$

and $j = 0, \ldots, 7$, taking per block the multiplier with the least squared error and per row the $\beta_n$ with the least total error. Storage is $4 + \lceil\log_2 |M|\rceil/B + 32/K$ bits per weight for block size $B$. These formats are not MXFP4 files: they trade compatibility for accuracy.

### 3.2 WHY THESE MULTIPLIERS: THE DESIGN SPACE

Since max $C \cdot$ max $M \le 127$, every format spends one integer budget on the codebook’s shape and on the range of block scales. Doubled E2M1 needs integers up to 12, its smallest integer form, so $m \le \lfloor 127/12 \rfloor = 10$ is the limit for that shape, not a tuned value. The budget buys scale accuracy where it matters:

**Proposition 1** (Multiplier ladder). *Let a block have peak $a > 0$ in a row with peak $A$, let $M = \{1, \ldots, M\}$, $C = \max C$ and $\beta = A/(CM)$. Then $m = \lceil a/(\beta C) \rceil \in M$ does not clip the block and its scale $s = \beta m$ satisfies $a/C \le s < (a/C)(1 + A/(Ma))$. With largest codebook gap $g$, every element then errs by at most $gs/2 < \frac{g}{2C}(a + A/M)$. With $M = \{1, 2, 4, 8\}$ the smallest non-clipping scale can be almost $2a/C$ for any $a$.*

The excess over the free scale $a/C$ is therefore additive for integer multipliers, $\beta$ regardless of $a$, and smallest in relative terms for the largest blocks, which dominate the error, while powers of two can double the scale of any block. The proof is in Appendix A. On Qwen3-1.7B’s real block peaks, the energy-weighted squared scale excess, $\sum s^2 / \sum (a/C)^2$, is 1.18 for $m \le 10$ and 2.15 for powers of two. The measured error confirms it (Figure 2; 134 formats, three models, every third layer; Appendix B): relative to a free float scale per block, weight error falls from 1.8× at $M = 1$ to 1.00× at $M = 10$ on all three models, and layer-output error to 1.00–1.08× on two of them and 1.36× on Qwen3-1.7B, where 94.3% of the excess comes from mlp.down_proj activation spikes (chiefly layer 27) and collapses to 0.11× under block-Gram weighting (Appendix J). Other codebook shapes do not consistently win: at 16-wide blocks the best alternatives have 2–3% less output error on average but change from model to model, and one of them is much worse in perplexity (§4). Block width trades bits for accuracy: $B = 8$ costs 0.25 bits per weight over $B = 16$ and removes 21% of its output error (geometric mean).

Figure 2: Layer-output error vs. bits per weight, geometric mean over Qwen3-1.7B, Qwen3-4B and SmolLM3, relative to the 16-wide format with $m \le 10$. The line is the best integer-exact format at each bit rate; points above 2.25 are not shown.

### 3.3 STANDARD MXFP4 AS A MEMBER

Doubling an E2M1 value gives an integer, $2v \in \{0, \pm 1, \pm 2, \pm 3, \pm 4, \pm 6, \pm 8, \pm 12\}$, a fact existing MXFP4 kernels use to form INT8 operands (ggml-org, 2025; Georganas et al., 2025). For a weight row $n$ with block exponents $e_{n,b}$, let $E_n = \min_b e_{n,b}$, the spread $s_n = \max_b e_{n,b} - E_n$, and

$$q_{n,k} = 2v_{n,k} \cdot 2^{e_{n,b(k)} - E_n}, \quad w_{n,k} = 2^{E_n - 1} q_{n,k}. \qquad (3)$$

**Proposition 2** (Exact embedding). *$q_{n,k}$ is an integer for every $k$ and $2^{E_n - 1} q_{n,\cdot}$ reproduces the MXFP4 row exactly. If $s_n \le 3$, then $|q_{n,k}| \le 96$, so the row is a symmetric INT8 vector ($|q| \le 127$) times one scale. Conversely, if $s_n \ge 4$ and a block at the largest exponent contains $\pm 4$ or $\pm 6$ (as every block whose exponent follows the OCP rule does), some $|q_{n,k}| \ge 128$.*

The proof is in Appendix A. Such a row is the instance $C = \{0, 1, 2, 3, 4, 6, 8, 12\}$, $M = \{1, 2, 4, 8\}$, 32-wide blocks and $\beta_n = 2^{E_n - 1}$ of Eq. 1, and INT32 accumulation cannot overflow for $K \le (2^{31} - 1)/(127 \cdot 96) \approx 176k$.

**Spread-constrained quantization.** We quantize to MXFP4 by choosing each block exponent by squared-error search over the OCP rule $\lfloor\log_2 \max_k |w_k|\rfloor - 2$ and its two neighbors, then raising any exponent below $\max_b e_{n,b} - 3$ to that value. We call the result *spread-constrained MXFP4* (SC-MXFP4). It is a valid MXFP4 tensor that any MXFP4 decoder reads unchanged, and by Proposition 2 it runs exactly on INT8 units. Raising an exponent only coarsens blocks whose values are small relative to the row:

**Proposition 3** (Cost of the constraint). *Let $E_* = \max_b e_{n,b}$. Every element of a block whose exponent is raised to $E_* - 3$ has absolute rounding error at most $2^{E_* - 4}$, which is 1/16 of $2^{E_*}$, the largest error of round-to-nearest between the grid points of a block at exponent $E_*$.*

If exponent search gives the top block the exponent above its OCP value, that block’s own values stay below $4 \cdot 2^{E_*}$ and err by at most $2^{E_* - 1}$, so the coarsened blocks then err by at most 1/8 of the top block’s actual worst case.

**Why real weights satisfy the condition.** Under the OCP rule, $s_n \le 3$ whenever the largest block maximum of a row is less than 8× its smallest (and only if it is less than 16×), so the condition is about the dynamic range of block maxima within a row. For rows of i.i.d. Gaussian weights, maxima of 32 values concentrate tightly: over 50k simulated rows per width ($K = 1024$–6144; unit scale, exponents chosen by the same search as for real weights), the median of $\log_2(\max_b / \min_b)$ is 1.1–1.5, its 99.99th percentile 2.0–2.3, and no row violates the condition. Rows of heavy-tailed i.i.d. weights (Student-$t$, 4 degrees of freedom) violate it in 2.7–37% of cases. Real weight rows therefore behave like light-tailed rows *within each row*, even though weight distributions pooled across rows are heavy-tailed; the few violations are dead channels and outlier blocks (Appendix M), and the blocks that the constraint coarsens are the small ones, which contribute little to the output (§4).

**Composing with GPTQ.** Because the exponents are fixed before rounding, GPTQ (Frantar et al., 2023) can choose each element’s E2M1 value with them held fixed; the result is still a standard MXFP4 file and still exact on INT8 units.

## 4 ACCURACY

The kernels are exact, so accuracy depends only on the quantization scheme: the format’s weights and symmetric per-token INT8 activations in every transformer-block linear layer, with embeddings, norms, attention, routers and the output head in BF16. We evaluate it with fake quantization, which matches the deployed kernels to within 0.005 perplexity on the full test set (Qwen3-1.7B and Qwen3.5-35B-A3B, three formats each, §6; within 0.011 on Qwen3-4B and Mistral-7B; within 0.4% on 8 windows of the 125B model, §7), on Qwen3-0.6B/1.7B/4B (Qwen Team, 2025), SmolLM3-3B (Hugging Face, 2025), Mistral-7B-v0.3 (Jiang et al., 2023), the MoE OLMoE-1B-7B (Muennighoff et al., 2025) and the MoE Qwen3.5-35B-A3B (WikiText-2 (Merity et al., 2016) test perplexity, 2048-token windows, full test set).

**Integer-exact formats reach and pass NVFP4.** In perplexity with INT8 activations (Table 1), the 8-wide format (4.51 bits) beats NVFP4 with scale search on all eight models (four families): by 0.44, 0.07, 0.07 and 0.05 on the four small models, by 0.013 on Mistral-7B-v0.3 (5.480 vs. 5.492), by 0.070 on OLMoE-1B-7B (7.769 vs. 7.839), by 0.020 on Qwen3.5-35B-A3B (5.887 vs. 5.907), and by 0.075 on Qwen3.8-Flash-Next (4.842 vs. 4.917, [−0.095, −0.056], §7), with 95% paired bootstrap intervals excluding zero on every model (Appendix C; Mistral: [−0.019, −0.006]; 35B: [−0.029, −0.012]). The 16-wide format (4.26 bits) beats standard NVFP4 on Qwen3-0.6B, 1.7B, 4B and OLMoE (tied on SmolLM3 and Mistral-7B), at 0.24 fewer bits; against NVFP4 with scale search it is ahead on Qwen3-0.6B, tied on Qwen3-4B and Qwen3.5-35B-A3B, and behind elsewhere. Non-E2M1 codebooks are not a safe replacement: at 16-wide blocks $\{0, 1, 2, 3, 4, 6, 8, 10\}$ is 0.04–0.38 worse on two models and better on one, 0.01 on the last; at 8-wide blocks with $m \le 12$ it is ahead of E2M1 on three of the four small models (by 0.02–0.18) and tied on Qwen3-4B (Table 6). With uniform INT4 elements, the structure of QServe-style schemes, layer-output error at 16-wide blocks is 1.73× higher on Qwen3-1.7B but within 4% on Qwen3-4B and SmolLM3 (Table 5 in Appendix B), so E2M1’s non-uniform grid matters on some models, not all. Wider calibration-free NVFP4 searches (Four-Over-Six (Cook et al., 2025), ±6 E4M3) still trail 8-wide on Qwen3-1.7B and 4B (Table 18, Appendix J); block-Gram search (Zhao et al., 2026; Ben David et al., 2026) (where multi-octave $\beta_n$ saturates at 1 octave) splits 1–1 (1.7B: −0.093; 4B: +0.027). Zero-overhead folded SmoothQuant (Xiao et al., 2023) cuts W16A8 error, flips calibrated 8-wide ahead of calibrated NVFP4 on all three dense models (−0.011 to −0.049) and W4A16 NVFP4 (−0.095 to −0.470), and puts Mistral-7B RTN 8-wide at 5.430 vs. 5.439 (SmoothQuant NVFP4 search) and 5.451 (W4A16 NVFP4; Table 19).

Table 1: WikiText-2 perplexity. W4A16: 4-bit weights, 16-bit activations; W4A8: per-token INT8 activations. SC-MXFP4 W4A8 is what our kernels compute; SC-MXFP4 packs at 4.07 bits via 2-bit shifts (§5) or stores losslessly as a 4.25-bit MXFP4 file. All methods quantize the same matrices.‡ MoE: every expert is quantized, the router stays BF16. Bits at $K = 4096$ (the FP32 row scales of our formats add 32/$K$). – = not run.

| Method | Bits | INT8 | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B | SmolLM3-3B | Mistral-7B | OLMoE-1B-7B‡ | Qwen3.5-35B-A3B‡ |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 16 | | 12.67 | 9.40 | 7.90 | 7.91 | 5.32 | 7.49 | 5.72 |
| INT4 affine g64 (MLX) W4A16 | 4.50 | no | 15.83 | 12.10 | 8.56 | 8.44 | 5.47 | 7.86 | 5.92 |
| NVFP4 W4A16 | 4.50 | no | 14.44 | 10.23 | 8.26 | 8.29 | 5.45 | 7.82 | 5.87 |
| NVFP4 W4A16, scale search | 4.50 | no | – | 10.08 | – | – | – | – | – |
| NVFP4 W4A8 | 4.50 | no | 14.91 | 10.51 | 8.47 | 8.36 | 5.51 | 7.92 | 5.93 |
| NVFP4 W4A8, scale search | 4.50 | no | 14.63 | 10.34 | 8.44 | 8.30 | 5.49 | 7.84 | 5.91 |
| **SC-MXFP4 W4A8** (MXFP4-compat.) | 4.07 | yes | 15.55 | 10.99 | 8.75 | 8.62 | 5.59 | 8.11 | 6.05 |
| + GPTQ | 4.07 | yes | – | 10.52 | – | – | – | – | – |
| **E2M1, 32-blocks, $m \le 8$ W4A8** | 4.10 | yes | 14.94 | 10.86 | 8.57 | 8.41 | 5.53 | – | – |
| **E2M1, 16-blocks, $m \le 10$ W4A8** | 4.26 | yes | 14.59 | 10.39 | 8.42 | 8.35 | 5.52 | 7.85 | 5.91 |
| **E2M1, 8-blocks, $m \le 10$ W4A8** | 4.51 | yes | **14.19** | **10.27** | **8.37** | **8.25** | **5.48** | **7.77** | **5.89** |

**Downstream tasks on the deployed system.** Table 2 reports zero-shot accuracy (lm-evaluation-harness), every W4A8 pass running through our kernels, next to MLX’s MXFP4 W4A16 on the same matrices (MLX’s default conversions also quantize embeddings and head and score 0.3–1.2 points lower). SC-MXFP4 W4A8 matches it: 61.9 vs. 61.8 on Qwen3-1.7B and 75.5 vs. 75.7 on Qwen3.5-35B-A3B (MLX’s default affine 4-bit conversion: 75.8). On Qwen3-1.7B the 8-wide format scores 63.5 (16-wide: 62.7), 1.0 below BF16 and 1.6 [1.0, 2.3] above SC-MXFP4 (paired bootstrap 95% interval). On Qwen3.5-35B-A3B it is the lowest 4-bit system (74.8–75.7), 0.7 [−1.4, −0.1] below SC-MXFP4, mostly on ARC, although its log-likelihoods and KL divergence are the closest to BF16 (Appendix L): there its advantage is fidelity, not task accuracy.

Table 2: Zero-shot accuracy (%) of the deployed systems (Qwen3.5: first 1000 examples per task). MXFP4 and W4A8 quantize the same matrices; “default” is MLX’s conversion, which also quantizes embeddings and head. Normalized accuracy for ARC-c, HellaSwag and PIQA.

| Model | Method | ARC-e | ARC-c | HS | PIQA | WG | LAMB. | Mean |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | BF16 | 73.4 | 45.0 | 66.4 | 75.5 | 63.6 | 63.2 | 64.5 |
| | MXFP4 W4A16 (default) | 70.5 | 43.5 | 62.9 | 74.6 | 63.3 | 49.0 | 60.6 |
| | MXFP4 W4A16 | 72.5 | 44.7 | 63.9 | 74.3 | 62.8 | 52.3 | 61.8 |
| | W4A8, SC-MXFP4 (ours) | 73.2 | 43.6 | 63.5 | 73.6 | 62.3 | 55.2 | 61.9 |
| | W4A8, 16-wide (ours) | 72.9 | 43.8 | 64.9 | 74.0 | 62.9 | 57.6 | 62.7 |
| | **W4A8, 8-wide (ours)** | 73.0 | 44.8 | 65.2 | 74.6 | 63.4 | 60.2 | **63.5** |
| Qwen3.5-35B-A3B | BF16 | 85.0 | 62.4 | 75.7 | 84.0 | 76.3 | 75.6 | 76.5 |
| | MXFP4 W4A16 (default) | 83.2 | 62.8 | 75.1 | 83.3 | 75.6 | 72.3 | 75.4 |
| | MXFP4 W4A16 | 84.6 | 63.2 | 75.4 | 83.6 | 74.6 | 73.0 | 75.7 |
| | W4A8, SC-MXFP4 (ours) | 84.3 | 63.8 | 75.1 | 83.4 | 73.8 | 72.7 | 75.5 |
| | W4A8, 16-wide (ours) | 83.9 | 61.9 | 75.5 | 84.1 | 73.4 | 72.2 | 75.2 |
| | W4A8, 8-wide (ours) | 83.4 | 61.0 | 75.3 | 83.5 | 73.2 | 72.4 | 74.8 |

**GPTQ and rotations.** In simulation on three models (Appendix J), GPTQ (Frantar et al., 2023), calibrated on WikiText-2 *train*, lowers W4A8 perplexity of every format, and the 8-wide format stays ahead of NVFP4 with scale search. Adding Hadamard input rotations brings it within 0.13–0.22 of BF16, partly by shrinking the INT8 step (Proposition 4). Rotation precedes the INT8 step, so the GEMM stays exact; in our Qwen3.5-35B-A3B kernels (round-to-nearest weights) it lowers perplexity from 5.889 to 5.849 at a cost of 1–4% in prefill speed (separate processes). On the kernels GPTQ lowers SC-MXFP4’s zero-shot mean from 61.9 to 60.6, so round-to-nearest stays our main configuration.

**The spread constraint is free.** SC-MXFP4 and unconstrained MXFP4 (both with exponent search, W4A16) differ by at most 0.007 perplexity on four models, and the relative weight error by at most 0.01 × 10$^{-3}$ on all eight (Appendices J, M).

**INT8 activations are cheap.** Per-token INT8 activations add +0.07–0.36 perplexity over W4A16 (+0.8% on Qwen3.5-35B-A3B), matching the BF16→W16A8 gap (+0.09–0.32), so the errors barely compound. Most arises at the down-projection input; keeping each token’s 4 largest inputs in float removes 82–85% of the loss without changing weights, lowering 8-wide perplexity from 10.27 to 10.07 on Qwen3-1.7B and from 8.37 to 8.20 on 4B without calibration (Table 21).

**Where an MoE’s loss sits.** On Qwen3.5-35B-A3B the losses of the two classes of matrices add (Table 13): over BF16 weights with INT8 activations, 8-wide experts cost +0.048 and 8-wide dense projections (DeltaNet, attention) +0.060, although the dense projections hold 3.8% of the quantized weights; they are, however, half of the bytes a decode step reads. SC-MXFP4 experts with 8-bit dense projections match the 8-wide format everywhere at 4.24 bits but 1.37× the decode bytes (simulated; 125B in §7).

**SC-MXFP4 against other 4-bit formats.** NVFP4 and, on four of seven models, MLX’s affine INT4 (group 64) are 0.1–0.6 perplexity more accurate than SC-MXFP4, and llama.cpp’s Q4_K_M (about 5 bits) more accurate than all our formats (Appendix N); none of them runs exactly on INT8 units.

## 5 A W4A8 SYSTEM ON APPLE M5

**Weight layout.** We store a lossless re-layout of SC-MXFP4: a 4-bit code per weight (sign and E2M1 index), the block shift $e_{n,b} - E_n \in \{0, \ldots, 3\}$ in 2 bits per 32 weights, and one FP32 scale per row: $4 + 2/32 + 32/K$ bits per weight for reduction dimension $K$ (4.07 at $K = 4096$, 4.11 for the $K = 640$ expert down projections of §7; MXFP4: 4.25). Decoding is $q = \pm \mathrm{LUT}[\mathrm{idx}] \ll \mathrm{shift}$ with $\mathrm{LUT} = (0, 1, 2, 3, 4, 6, 8, 12)$, packed as the nibbles of one 32-bit constant. Only the E8M0 scales are re-encoded, offline, and each byte is recovered exactly, so SC-MXFP4 can also be stored, and is read by MLX’s kernels, as a standard 4.25-bit MXFP4 tensor.

**Dense prefill.** Every token multiplies the same weights, so each layer’s weights are unpacked once per call into an INT8 buffer (a temporary of $N \cdot K$ bytes that MLX’s allocator recycles across layers) and multiplied by a plain INT8 matmul2d reading device memory. Unpacking inside the GEMM’s K-loop instead, as W4A8 kernels on NVIDIA GPUs do (Lin et al., 2025), re-unpacks the same tile for every row tile and runs at 0.39–0.48× FP16 on M5 (Appendix E). Activations are quantized per token, fused with the preceding RMSNorm; q/k/v and gate/up each run as one GEMM on stacked weights, with gate and up rows interleaved in pairs so that SwiGLU’s two inputs share a register tile; the scales, residual additions and SwiGLU are applied in the GEMM’s registers. Every non-GEMM step reproduces MLX’s rounding, so the model’s logits are bit-identical to running each layer separately.

**MoE prefill.** One counting-sort kernel orders the token–expert assignments by expert, the INT8 activation rows are gathered in that order, and all experts run in one grouped INT8 GEMM over their contiguous rows; a combine kernel reads each token’s expert outputs back by position and weights them by the routing scores. Short prompts unpack each weight tile into threadgroup memory inside the kernel; once the average expert, the shared one included, has 256 rows ($L(k+1)/(E+1) \ge 256$), the two-pass scheme above takes over.

**Decode.** A GEMV reads the packed weights directly and computes the same integer accumulations; decode logits are bit-identical to running the prefill kernels one token at a time (checked on Qwen3-1.7B, in the three formats, on OLMoE-1B-7B and on Qwen3.5-35B-A3B).

## 6 SPEED

All timings are on an M5 Max (128 GB, AC power, High Power mode; macOS 26.6, and 27.2 where marked), on an otherwise idle GPU, with methods interleaved in one process (125B: one system per process) and medians reported; for Qwen3-1.7B and Qwen3.5-35B-A3B, MLX MXFP4’s times are checked against reference values (Appendix G). Baselines are MLX 0.32 with its MXFP4 and affine 4-bit checkpoints and llama.cpp (commit f74e2fa, built from source, Q4_0 and MXFP4_MOE; Q4_K_M and IQ4_XS in Appendix N). Both baselines already use the M5 matrix units, with FP16 operands. In decode, our system uses MLX’s MXFP4 output projection, as MLX’s own checkpoint does, so decode timings compare the transformer blocks; the accuracy results use a BF16 output head.

Table 3: Time to first token (ms) and decode (tokens/s), M5 Max. Speedups (unrounded medians): W4A8 vs. MLX MXFP4 in the same session, and vs. llama.cpp (Q4_0, its fastest 4-bit type; separate session; Qwen3.5 on macOS 26.6.2). Prefill: sustained regime. Qwen3-1.7B and OLMoE (macOS 27.2): mean of two sessions (1.7B decode: one session). Qwen3.5 (macOS 27.2, three methods interleaved, anchor-checked): decode from one session with both formats; prefill at 2048/8192 is the mean of two such sessions (1.08 and 1.21× at 2048), and 512 is a dedicated burst session (multi-length session details in Appendix G).† From a session whose MLX time failed the anchor check.

| Model | Tokens | llama.cpp | MLX MXFP4 | **W4A8, SC-MXFP4** | vs. MLX | vs. llama.cpp |
|---|---|---|---|---|---|---|
| Qwen3-1.7B (dense) | 512 | 40.6 | 34.0 | **23.8** | 1.43× | 1.70× |
| | 2048 | 171.8 | 127.4 | **74.6** | 1.71× | 2.30× |
| | 8192 | 992.4 | 682.3 | **406.0** | 1.68× | 2.44× |
| OLMoE-1B-7B (MoE) | 512 | 41.6 | 39.6 | **31.8** | 1.25× | 1.31× |
| | 2048 | 157.8 | 115.9 | **84.3** | 1.37× | 1.87× |
| | 4096 | 336.8 | 234.9 | **162.7** | 1.44× | 2.07× |
| Qwen3.5-35B-A3B (MoE) | 512 | 140.3 | 113.0 | **97.7** | 1.16× | 1.44× |
| | 2048 | 511.3 | 380.0 | **332.6** | 1.14× | 1.54× |
| | 8192 | 2388.2 | 1530.0 | **1127.9** | 1.36× | 2.12× |
| *Decode, 512-token context (tokens/s)* | | | | | | |
| Qwen3-1.7B | | 290 | 366 | **361** | 0.98× | 1.24× |
| OLMoE-1B-7B | | 401 | 458 | **448** | 0.98× | 1.12× |
| Qwen3.5-35B-A3B | | 137† | 151 | **153** | 1.01× | 1.12×† |

**Linear layers.** On LLM-sized layers (512–4096 tokens, $N, K$ up to 14336) W4A8, including activation quantization, unpack and scaling, is 1.37–1.90× faster than MLX’s MXFP4 quantized_matmul and 1.48–1.64× faster than the identical two-pass design with FP16 operands, which isolates the operand type (Appendix F). On NVIDIA A100 and L4 Tensor Cores (same six shapes; Appendix D), our layers stay bit-exact and beat Marlin W4A16 (Frantar et al., 2025) on L4 (1.00–1.48×; 1.11–1.22× vs. FP16) and at $M \ge 1024$ on A100 (1.05–1.44×). End to end on L4 (Table 8), W4A8 matches simulated perplexity within 0.011 at 2.4–3.0× less VRAM than FP16, beating FP16 and Marlin on Mistral-7B (1.18–1.35× and 1.22–1.68×; 5.1 vs. 14.0 GiB) and Qwen3-4B at $L \ge 1024$ (1.18–1.37× and 1.29–1.46×; 0.90×/0.86× at $L = 512$).

**End to end.** Table 3 reports time to first token (the whole prompt in one forward pass) and decode throughput. On the dense Qwen3-1.7B, prefill is 1.43–1.72× faster than MLX MXFP4 over both clock regimes (Table 12) and 1.70–2.44× faster than llama.cpp. On the MoEs the gain grows with prompt length, because each expert sees only about $8L/E$ of an $L$-token prompt’s rows and short prompts are bound by streaming expert weights for every method: 1.21–1.60× on OLMoE-1B-7B (64 experts) and 1.14–1.36× on Qwen3.5-35B-A3B (256 experts; 8-wide format 1.12–1.34×; at 512 tokens only in a session of its own, see Table 3), where W4A8 covers 99.93% of the block-linear parameters and 86–96% of prefill FLOPs. The packed weights equal the fake-quantized reference for every matrix of all three models, every integer accumulation we checked is exact, and WikiText-2 perplexity on the kernels equals the reference (Qwen3.5: 6.052 vs. 6.051; 16-wide 5.909 vs. 5.909). Decode runs from the same 4.1-bit weights at 0.98× MLX’s speed on Qwen3-1.7B and OLMoE and 1.01× on Qwen3.5-35B-A3B and is 1.12–1.24× faster than llama.cpp; with the 8-wide format it runs at 0.90–0.91× on Qwen3.5-35B-A3B (both formats in one process) and 0.93× on Qwen3-1.7B.

**More accurate formats on the same kernels.** Switching formats changes only the packer. On Qwen3-1.7B perplexity on the kernels is 10.387 (16-wide) and 10.271 (8-wide) against references 10.394 and 10.268, and prefill speed is unchanged: in the same sessions the 8-wide and 16-wide formats are 1.41–1.72× MLX at 512–8192 tokens, SC-MXFP4 1.43–1.72× (Appendix K).

Table 4: Qwen3.8-Flash-Next, WikiText-2 test perplexity (145 windows of 2048 tokens; FP8 checkpoint: 4.662). All methods quantize the same matrices (every projection and expert); NVIDIA’s NVFP4 release quantizes only routed experts (NVIDIA, 2026). bits/w: for this model’s matrices (row scales add 32/$K$; expert down projections have $K = 640$). “vs. FP8”: W4A8 column from unrounded perplexities; “–”: not run (INT8 acts cost ≤0.3% elsewhere). Perplexities use the reference DeltaNet recurrence. Last column: execution on M5 (∗INT8 with 64-element group correction, oMLX (oMLX contributors, 2026a)).

| Format | bits/w | W4A16 | W4A8 | vs. FP8 | on M5 |
|---|---|---|---|---|---|
| **8-wide, $m \le 10$ (ours)** | 4.53 | – | **4.842** | +3.9% | **INT8, exact** |
| NVFP4, E4M3 scale search | 4.50 | 4.904 | 4.917 | +5.5% | FP16 |
| NVFP4, amax/6 rule | 4.50 | 4.918 | 4.928 | +5.7% | FP16 |
| 16-wide, $m \le 10$ (ours) | 4.27 | 4.970 | 4.969 | +6.6% | **INT8, exact** |
| Affine INT4, g64 (MLX 4-bit) | 4.50 | 4.995 | 4.996 | +7.2% | FP16 / INT8∗ |
| SC-MXFP4 (ours, std. MXFP4) | 4.09 | 5.097 | 5.107 | +9.6% | **INT8, exact** |
| MXFP4, OCP rule (MLX) | 4.25 | 5.199 | 5.212 | +11.8% | FP16 |
| *Routed experts only (the scope of the public NVFP4 and FP8 releases)* | | | | | |
| **8-wide, $m \le 10$ (ours)** | 4.53 | – | **4.658** | −0.1% | **INT8, exact** |
| NVFP4, E4M3 scale search | 4.50 | 4.656 | 4.661 | −0.0% | FP16 |
| 16-wide, $m \le 10$ (ours) | 4.28 | 4.668 | 4.664 | +0.1% | **INT8, exact** |
| SC-MXFP4 (ours, std. MXFP4) | 4.09 | 4.666 | 4.671 | +0.2% | **INT8, exact** |
| NVFP4, amax/6 rule | 4.50 | 4.674 | 4.678 | +0.4% | FP16 |
| Affine INT4, g64 (MLX 4-bit) | 4.50 | 4.754 | 4.761 | +2.1% | FP16 / INT8∗ |
| MXFP4, OCP rule (MLX) | 4.25 | 4.621 | 4.619 | −0.9% | FP16 |

**Tokens per step.** Speculative decoding and small batches run steps of a few tokens. On Qwen3.5-35B-A3B (Table 15), steps of 2–32 tokens run our prefill path, whose fixed cost (about 18 ms) makes them 0.43–0.96× MLX’s; at 48–96 tokens we are 1.08–1.60× faster, largely because MLX’s own time rises steeply there, at 128–256 tokens the two are tied (0.95–1.07×), and at 384–512 tokens we are 1.08–1.19× faster. A multi-row GEMV would help below 48 tokens; we have not built it.

## 7 A 125B MIXTURE OF EXPERTS: QWEN3.8-FLASH-NEXT

Qwen3.8-Flash-Next, released in August 2026 (Qwen Team, 2026), has 125B language-model parameters: 48 layers of Gated DeltaNet and sparse attention (3:1), each with 512 routed experts of 2560 × 640 (top-10) and a shared expert, four gated residual streams, and a 51B-parameter n-gram embedding table that is only ever indexed. We start from the official FP8 checkpoint (173 GB; routed experts and the n-gram table in FP8, the rest BF16) and run it with the model code of mlx-lm pull request 1788 (mlx-lm contributors, 2026). In BF16 the model does not fit in 128 GB, so perplexity is evaluated layer by layer: the hidden states of all 145 WikiText-2 windows are kept for every method, each layer is read once from the checkpoint, quantized once per format and applied to every method’s states. W4A8 covers every DeltaNet and attention projection and every routed and shared expert (98% of the parameters outside the n-gram table); the router, gates, mixers and n-gram table stay as in the checkpoint. All formats use round-to-nearest without calibration data.

**Accuracy.** Table 4 reports perplexity on Qwen3.8-Flash-Next. INT8 activations cost ≤0.3% for every format; the 4-bit loss sits in the dense projections (2–3% of weights), whereas quantizing only the 73,728 routed experts costs ≤0.4% (≤0.2% for ours). There perplexity stops separating formats (OCP MXFP4 even scores below FP8), but KL divergence from FP8 separates them (32 windows, INT8 activations): 0.0557 (16-wide), 0.0553 (NVFP4 search), 0.0628 (affine INT4), 0.0802 (SC-MXFP4), and 0.0940 (OCP MXFP4; Appendix O). With all matrices quantized, 8-wide is most accurate (4.842 vs. 4.917 NVFP4 search, −0.075 [−0.095, −0.056], and 4.996 affine INT4), and 16-wide (4.27 bits) beats both deployed Mac formats. Mixed dense projections help more than on 35B (Appendix H): 16-wide experts reach 4.711 with 8-bit dense projections (−0.131) and 4.852 with 8-wide ones (tied, 0.25 fewer bits). Row compliance is 99.929% across 95.4M rows; packed weights match fake quantization (0/298M differ), and kernel perplexity matches within 0.4% on 8 windows. On 1319 GSM8K problems (5-shot, greedy), W4A8 solves 92.65±0.72% (SC-MXFP4), 94.84±0.61% (16-wide), and 95.30±0.58% (8-wide) vs. 92.80±0.71% (MLX on SC-MXFP4) and 90.98±0.79% (MLX MXFP4; 8-wide vs. MLX MXFP4: $p < 10^{-9}$; vs. SC-MXFP4: $p = 10^{-4}$; INT8 acts: $p = 0.87$).

**Speed.** In Table 26 (Appendix O), prefill runs 1.27–1.35× faster than MLX MXFP4 at 512–2048 tokens and 1.18–1.22× at 8192 (1.33–1.65× on isolated MoE blocks; ∼0.5 s is shared outside W4A8). Streaming-bound batch-1 decode matches MLX (1.03× SC-MXFP4 using MLX dense GEMVs; 1.01 and 0.98× for 16- and 8-wide). Vs. oMLX’s per-group kernels (oMLX contributors, 2026a), dense projections run 0.89–1.24× and experts 0.76–0.94× (its down projection stays W4A16).

## 8 RELATED WORK

**W4A8 and integer scales.** Outlier-aware 8/4-bit methods establish W4A16 compression (Dettmers et al., 2022; Lin et al., 2024; Dettmers et al., 2023; Frantar et al., 2025). For W4A8, VS-Quant (Dai et al., 2021) pairs float row and integer block scales (like llama.cpp k-quants and IQ4_KS (Gerganov et al., 2023; Kawrakow, 2024)); QQQ (Zhang et al., 2024) and Integer Scale (Li et al., 2024) apply integer scales to partial sums, whereas QServe (Lin et al., 2025) and DGQ (Zhang et al., 2023) bound INT4×scale inside INT8 for one GEMM. We use E2M1 and $m \le 10$ inside that budget, cutting 1.7B output error from 12.38 to 7.36 × 10$^{-3}$ (Table 5).

**FP4 on integer hardware.** Existing kernels apply E8M0 scales to partial sums (ggml-org, 2025; Georganas et al., 2025; vLLM contributors, 2026; Jang & Tambe, 2025); ZeroQuant-FP enforces power-of-two shifts (Wu et al., 2023), shared microexponents window sub-block shifts (Rouhani et al., 2023a), and AdaMX exploits narrow channel ranges in custom silicon (Luo et al., 2026a). We give the exact row-level folding condition and quantizer.

**FP4 formats.** Beyond OCP MXFP4 (Open Compute Project, 2023) and NVFP4 (NVIDIA, 2025), MR-GPTQ (Egiazarian et al., 2026), Four Over Six (Cook et al., 2025), and scale searches (Gupta et al., 2026; Lin & Wan, 2026; Zhao et al., 2026; Ben David et al., 2026) refine block scales, and Chhugani et al. (2026) rescale 128-element partial sums; alternate formats (Hu et al., 2026; Lo et al., 2024; Luo et al., 2026b; Zou et al., 2026; Cook et al., 2026) require new hardware rather than INT8 units. Because dense projections dominate MoE loss (§4, §7), expert-balanced, low-rank, mixed-precision, and KV-compression MoE methods (Huang et al., 2025; Hu et al., 2025; Duanmu et al., 2025; Lui et al., 2026) compose with us, plus SmoothQuant (Xiao et al., 2023), Sinkhorn (Müller et al., 2025), and rotations (Ashkboos et al., 2024; Liu et al., 2025).

**Apple Silicon.** BaseRT (Waschkowski et al., 2026) runs on M5 without operand details. Cider (Mininglamp-AI, 2026) runs per-channel INT4×INT8, while oMLX (oMLX contributors, 2026a;b) and scratchy (scratchy contributors, 2026) correct partial sums per group; folding scales yields exact cross-vendor GEMMs and stronger FP4 formats (Appendix P).

## 9 LIMITATIONS AND CONCLUSION

End-to-end timing covers one M5 Max and one NVIDIA L4 (A100 is layer-level). GPTQ, bypass, SmoothQuant and per-class formats are simulated. With 8-wide blocks, decode is 2–10% slower than MLX; steps of 2–32 tokens are slower, and 128–256 tokens are tied. Folding scales buys exactness and stronger formats rather than speed over concurrent per-group kernels (Appendix Q).

On INT8×INT8 units, 4-bit formats need not trade away accurate block scales: integer multipliers keep each row an exact INT8 vector with one scale, and $m \le 10$ for E2M1 beats calibration-free NVFP4 search on all eight models (plus calibrated and W4A16 NVFP4 across three dense models under folded SmoothQuant) at the INT8 rate.

**Reproducibility.** The code repository, https://github.com/shinyoungkang1/mxfp4-int8-m5, contains every kernel, harness and evaluation script, from which all reported numbers come; all models and datasets are public.

## IMPACT STATEMENT

This work lowers the cost of running large language models on personal hardware, which can improve privacy and reduce dependence on hosted services. It does not change what the models can do, and local deployment also removes the safeguards a hosted service can apply; the formats inherit the risks and licenses of the models they compress. End-to-end speed is measured on one M5 Max and one L4 and may not transfer without measurement.

## AI DISCLOSURE STATEMENT

The authors conceived the research problem, hypotheses, format family, mathematical analysis, and experimental design. Under the authors’ direction, generative AI coding assistants (Anthropic’s Claude and Google’s Gemini) assisted in implementing the kernels, benchmark harnesses, and quantization and evaluation scripts, as well as in editing and polishing the manuscript. The authors reviewed, tested, and verified all code, proofs, experimental results, references, and text, and take full responsibility for the content of this paper.

## REFERENCES

- Advanced Micro Devices, Inc. Introducing AMD CDNA 3 architecture. Technical report, AMD, 2023.
- Keivan Alizadeh, Iman Mirzadeh, Dmitry Belenko, Karen Khatamifard, Minsik Cho, Carlo C. Del Mundo, Mohammad Rastegari, and Mehrdad Farajtabar. LLM in a Flash: Efficient large language model inference with limited memory, 2023. arXiv:2312.11514.
- Apple. Discover Metal 4 tensors and Metal Performance Primitives. WWDC25, 2025.
- Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, and James Hensman. QuaRot: Outlier-free 4-bit inference in rotated LLMs. In Advances in Neural Information Processing Systems, 2024. arXiv:2404.00456.
- Neriah Ben David, Ori Meir, and Or Ordentlich. OSFP4: Joint optimization of diagonal smoothing and block scales for NVFP4 quantization, 2026. arXiv:2610.08231.
- Afsara Benazir and Felix Xiaozhu Lin. Profiling large language model inference on Apple silicon: A quantization perspective, 2025. arXiv:2508.08531.
- Mengzhao Chen, Meng Wu, Hui Jin, Zhihang Yuan, Jing Liu, Chaoyi Zhang, Yunshui Li, Jie Huang, Jin Ma, Zeyue Xue, Zhiheng Liu, Xingyan Bin, and Ping Luo. INT v.s. FP: A comprehensive study of fine-grained low-bit quantization formats, 2025. arXiv:2510.25602.
- Jatin Chhugani, Geonhwa Jeong, Bor-Yiing Su, Yunjie Pan, Hanmei Yang, Aayush Ankit, Jiecao Yu, Summer Deng, Yunqing Chen, Nadathur Satish, and Changkyu Kim. Unveiling the potential of quantization with MXFP4: Strategies for quantization error reduction. In Proceedings of the 43rd International Conference on Machine Learning, volume 306 of Proceedings of Machine Learning Research, pp. 19376–19394. PMLR, 2026. arXiv:2603.08713.
- Jack Cook, Junxian Guo, Guangxuan Xiao, Yujun Lin, Keith Wyss, Mahdi Nazemi, Asit Mishra, Carlo del Mundo, Tijmen Blankevoort, and Song Han. Four over six: More accurate NVFP4 quantization with adaptive block scaling, 2025. arXiv:2512.02010.
- Jack Cook, Hyemin S. Lee, Kathryn Le, Junxian Guo, Giovanni Traverso, Anantha P. Chandrakasan, and Song Han. Adaptive block-scaled data types, 2026. arXiv:2603.28765.
- Steve Dai, Rangharajan Venkatesan, Haoxing Ren, Brian Zimmer, William J. Dally, and Brucek Khailany. VS-Quant: Per-vector scaled quantization for accurate low-precision neural network inference. In Proceedings of Machine Learning and Systems, 2021. arXiv:2102.04503.
- Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. LLM.int8(): 8-bit matrix multiplication for transformers at scale. In Advances in Neural Information Processing Systems, 2022.
- Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. QLoRA: Efficient finetuning of quantized LLMs. In Advances in Neural Information Processing Systems, 2023.
- Haojie Duanmu, Xiuhong Li, Zhihang Yuan, Size Zheng, Jiangfei Duan, Xingcheng Zhang, and Dahua Lin. MxMoE: Mixed-precision quantization for MoE with accuracy and performance co-design, 2025. arXiv:2505.05799.
- Vage Egiazarian, Roberto L. Castro, Denis Kuznedelev, Andrei Panferov, Eldar Kurtic, Shubhra Pandit, Alexandre Marques, Mark Kurtz, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. Bridging the gap between promise and performance for microscaling FP4 quantization. In International Conference on Learning Representations, 2026. arXiv:2509.23202.
- Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. GPTQ: Accurate post-training quantization for generative pre-trained transformers. In International Conference on Learning Representations, 2023.
- Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, and Dan Alistarh. MARLIN: Mixed-precision auto-regressive parallel inference on large language models. In Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP), pp. 239–251, 2025. arXiv:2408.11743.
- Evangelos Georganas, Dhiraj Kalamkar, Alexander Kozlov, and Alexander Heinecke. ML-SpecQD: Multi-level speculative decoding with quantized drafts, 2025. arXiv:2503.13565.
- Georgi Gerganov et al. llama.cpp: LLM inference in C/C++. https://github.com/ggml-org/llama.cpp, 2023.
- ggml-org. llama.cpp: add gpt-oss (MXFP4; doubled E2M1 values as an INT8 table). https://github.com/ggml-org/llama.cpp/pull/15091, 2025.
- Tanmaey Gupta, Hayden Prairie, Xiaoxia Wu, Reyna Abhyankar, Qingyang Wu, Austin Silveria, Pragaash Ponnusamy, Jue Wang, Ben Athiwaratkun, Leon Song, Tri Dao, Daniel Y. Fu, and Chris De Sa. Search your block floating point scales!, 2026. arXiv:2605.12464.
- Awni Hannun, Jagrit Digani, Angelos Katharopoulos, and Ronan Collobert. MLX: Efficient and flexible machine learning on Apple silicon. https://github.com/ml-explore/mlx, 2023.
- Shun-ichiro Hayashi, Daichi Mukunoki, Tetsuya Hoshino, and Takahiro Katagiri. DGEMM with Ozaki scheme I/II on FP4 tensor cores: A base-13 E2M1 limb representation, 2026. arXiv:2608.06812.
- Weiming Hu, Zihan Zhang, Haoyan Zhang, Chen Zhang, Cong Guo, Yu Feng, Tianchi Hu, Guanglin Li, Guipeng Hu, Junsong Wang, and Jingwen Leng. M2XFP: A metadata-augmented microscaling data format for efficient low-bit quantization, 2026. arXiv:2601.19213.
- Xing Hu, Zhixuan Chen, Dawei Yang, Zukang Xu, Chen Xu, Zhihang Yuan, Sifan Zhou, and Jiangyong Yu. MoEQuant: Enhancing quantization for mixture-of-experts large language models via expert-balanced sampling and affinity guidance, 2025. arXiv:2505.03804.
- Beichen Huang, Yueming Yuan, Zelei Shao, and Minjia Zhang. MiLo: Efficient quantized MoE inference with mixture of low-rank compensators. In Proceedings of Machine Learning and Systems, 2025. arXiv:2504.02658.
- Hugging Face. SmolLM3: smol, multilingual, long-context reasoner. https://huggingface.co/blog/smollm3, 2025.
- Intel Corporation. Intel Architecture Instruction Set Extensions and Future Features Programming Reference (Intel AMX). Intel Corporation, 2024.
- Wonsuk Jang and Thierry Tambe. BlockDialect: Block-wise fine-grained mixed format quantization for energy-efficient LLM inference. In International Conference on Machine Learning, 2025. arXiv:2501.01144.
- Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, Lélio Renard Lavaud, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Thibaut Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. Mistral 7B, 2023. arXiv:2310.06825.
- Iwan Kawrakow. New SOTA quantization: 4.25 bpw IQ4_KS. https://github.com/ikawrakow/ik_llama.cpp/pull/83, 2024.
- Qingyuan Li, Ran Meng, Yiduo Li, Bo Zhang, Yifan Lu, Yerui Sun, Lin Ma, and Yuchen Xie. Integer scale: A free lunch for faster fine-grained quantization of LLMs, 2024. arXiv:2405.14597.
- Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration. In Proceedings of Machine Learning and Systems, 2024.
- Li Lin and Xiaojun Wan. ScaleSweep: Accurate NVFP4 post-training quantization of LLMs via block scale initialization, 2026. arXiv:2606.07618.
- Yujun Lin, Haotian Tang, Shang Yang, Zhekai Zhang, Guangxuan Xiao, Chuang Gan, and Song Han. QServe: W4A8KV4 quantization and system co-design for efficient LLM serving. In Machine Learning and Systems, 2025.
- Zechun Liu, Changsheng Zhao, Igor Fedorov, Bilge Soran, Dhruv Choudhary, Raghuraman Krishnamoorthi, Vikas Chandra, Yuandong Tian, and Tijmen Blankevoort. SpinQuant: LLM quantization with learned rotations. In International Conference on Learning Representations, 2025. arXiv:2405.16406.
- Yun-Chen Lo, Gu-Yeon Wei, and David Brooks. Nanoscaling floating-point (NxFP): NanoMantissa, adaptive microexponents, and code recycling for direct-cast compression of large language models, 2024. arXiv:2412.19821.
- Anthony Lui, Mohamed Elsaied, and N. P. Savani. RotaryQuant: Fitting 120B MoE models on consumer hardware via fused compressed-space attention, 2026. arXiv:2608.08081.
- Junyi Luo, Xinting Jiang, Tai-Hao Wen, Ruichen Qi, Minxing Chu, Hongyi Wu, Gregory Kielian, Ben Laurie, Qirui Zhang, Quan Cheng, Dennis Sylvester, and Mehdi Saligane. Heterogeneity-aware microscaling for efficient low-bit LLM inference, 2026a. arXiv:2608.03867.
- Yuanyong Luo, Jing Huang, Yu Cheng, Ziwei Yu, Kaihua Tang, Xinda Ma, Xin Wang, Anping Tong, Guipeng Hu, Yun Xu, Mehran Taghian, Peng Wu, Guanglin Li, Yunke Peng, Tianchi Hu, Minqi Chen, Michael Bi Mi, Hu Liu, Xiping Zhou, Junsong Wang, Qiang Lin, and Heng Liao. HiFloat4 format for language model inference, 2026b. arXiv:2602.11287.
- Haoqian Meng, Yilun Luo, Yafei Zhao, Wenyuan Liu, Peng Zhang, and Xindian Ma. ARCQuant: Boosting NVFP4 quantization with augmented residual channels for LLMs, 2026. arXiv:2601.07475.
- Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer sentinel mixture models, 2016. arXiv:1609.07843.
- Mininglamp-AI. Cider: W8A8/W4A8 inference and optimized SDPA on Apple silicon, built as MLX custom primitives. https://github.com/Mininglamp-AI/cider, 2026.
- MLX issue 4627. qmm: stage dequantized weights as int8/fp8 instead of fp16 to use the 8-bit matrix lanes. https://github.com/ml-explore/mlx/issues/4627, 2026.
- mlx-lm contributors. Add Qwen3.8-Flash-Next (qwen4_exp) model support. https://github.com/ml-explore/mlx-lm/pull/1788, commit 2097324, 2026.
- MLX PR 4722. Add optional int8 path for quantized matmul with affine weights. https://github.com/ml-explore/mlx/pull/4722, open as of November, 2026.
- MLX PR 4802. [Metal] add affine qqmm with int8 NAX MMAs. https://github.com/ml-explore/mlx/pull/4802, open as of November, 2026.
- Niklas Muennighoff, Luca Soldaini, Dirk Groeneveld, Kyle Lo, Jacob Morrison, Sewon Min, Weijia Shi, Pete Walsh, Oyvind Tafjord, Nathan Lambert, Yuling Gu, Shane Arora, Akshita Bhagia, Dustin Schwenk, David Wadden, Alexander Wettig, Binyuan Hui, Tim Dettmers, Douwe Kiela, Ali Farhadi, Noah A. Smith, Pang Wei Koh, Amanpreet Singh, and Hannaneh Hajishirzi. OLMoE: Open mixture-of-experts language models. In International Conference on Learning Representations, 2025. arXiv:2409.02060.
- Lorenz K. Müller, Philippe Bich, Jiawei Zhuang, Ahmet Çelik, Luca Benfenati, and Lukas Cavigelli. SINQ: Sinkhorn-normalized quantization for calibration-free low-precision LLM weights, 2025. arXiv:2509.22944.
- NVIDIA. Pretraining large language models with NVFP4, 2025. arXiv:2509.25149.
- NVIDIA. Qwen3.8-Flash-Next-NVFP4 model card. https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4, 2026.
- NVIDIA Corporation. NVIDIA A100 tensor core GPU architecture. Technical report, NVIDIA Corporation, 2020.
- NVIDIA Corporation. NVIDIA Ada lovelace GPU architecture. Technical report, NVIDIA Corporation, 2022.
- oMLX contributors. oMLX: INT8-activation prefill kernels on M5 (PR 3548) and routed MoE gate/up on A8 for Qwen3.8-Flash-Next (PR 4320). https://github.com/jundot/omlx, merged September 11 and October 7, 2026a.
- oMLX contributors. oMLX: A8 prefill for MXFP4 and MXFP8 weights (PR 5058) and for dense projections and affine experts (PR 5083). https://github.com/jundot/omlx/pull/5058, merged November 3; https://github.com/jundot/omlx/pull/5083, merged November 10, 2026b.
- Open Compute Project. OCP microscaling formats (MX) specification, version 1.0. Technical report, Open Compute Project, 2023.
- Qwen Team. Qwen3 technical report, 2025. arXiv:2505.09388.
- Qwen Team. Qwen3.8-Flash-Next. https://huggingface.co/Qwen/Qwen3.8-Flash-Next, 2026.
- Prabod Rathnayaka, Fabian Waschkowski, and Lukas Wesemann. BaseRT: Best-in-class LLM inference on Apple silicon via native Metal, 2026. arXiv:2607.00501.
- Stefan Remke and Alexander Breuer. Hello SME! Generating fast matrix multiplication kernels using the Scalable Matrix Extension, 2024. arXiv:2409.18779.
- Bita Darvish Rouhani, Ritchie Zhao, Venmugil Elango, Rasoul Shafipour, Mathew Hall, Maral Mesmakhosroshahi, Ankit More, Levi Melnick, Maximilian Golub, Girish Varatkar, Lei Shao, Gaurav Kolhe, Dimitry Melts, Jasmine Klar, Renee L’Heureux, Matt Perry, Doug Burger, Eric Chung, Zhaoxia Deng, Sam Naghshineh, Jongsoo Park, and Maxim Naumov. With shared microexponents, a little shifting goes a long way. In International Symposium on Computer Architecture, 2023a. arXiv:2302.08007.
- Bita Darvish Rouhani, Ritchie Zhao, Ankit More, Mathew Hall, Alireza Khodamoradi, Summer Deng, Dhruv Choudhary, Marius Cornea, Eric Dellinger, Kristof Denolf, Stosic Dusan, Venmugil Elango, Maximilian Golub, Alexander Heinecke, Phil James-Roxby, Dharmesh Jani, Gaurav Kolhe, Martin Langhammer, Ada Li, Levi Melnick, Maral Mesmakhosroshahi, Andres Rodriguez, Michael Schulte, Rasoul Shafipour, Lei Shao, Michael Siu, Pradeep Dubey, Paulius Micikevicius, Maxim Naumov, Colin Verrilli, Ralph Wittig, Doug Burger, and Eric Chung. Microscaling data formats for deep learning, 2023b. arXiv:2310.10537.
- scratchy contributors. scratchy: faster 4-bit prefill and batched decode on M5 (W4A8), dense and MoE (PR 168). https://github.com/AI-native-Systems-Research/scratchy/pull/168, merged October 1, 2026.
- vLLM contributors. W4A8 int8-dot MXFP4 GEMV for RDNA3/RDNA3.5. https://github.com/vllm-project/vllm/pull/60413, open as of October, 2026.
- Fabian Waschkowski, Prabod Rathnayaka, and Lukas Wesemann. BaseRT: Advancing best-in-class LLM inference with Apple M5 Neural Accelerators, 2026. arXiv:2607.19438.
- Dan Woods. Flash-MoE: running a 397B-parameter mixture-of-experts model from SSD on Apple silicon. https://github.com/danveloper/flash-moe, 2026.
- Xiaoxia Wu, Zhewei Yao, and Yuxiong He. ZeroQuant-FP: A leap forward in LLMs post-training W4A8 quantization using floating-point formats, 2023. arXiv:2307.09782.
- Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. SmoothQuant: Accurate and efficient post-training quantization for large language models. In International Conference on Machine Learning, 2023.
- Luoming Zhang, Wen Fei, Weijia Wu, Yefei He, Zhenyu Lou, and Hong Zhou. Dual grained quantization: Efficient fine-grained quantization for LLM, 2023. arXiv:2310.04836.
- Ying Zhang, Peng Zhang, Mincong Huang, Jingyang Xiang, Yujie Wang, Chao Wang, Yineng Zhang, Lei Yu, Chuan Liu, and Wei Lin. QQQ: Quality quattuor-bit quantization for large language models, 2024. arXiv:2406.09904.
- Pengxiang Zhao, Xing Li, Hui-Ling Zhen, Weizhe Lin, Xianzhi Yu, and Zhenhua Dong. SoScale: Second-order scale search for FP4 quantization, 2026. arXiv:2611.16426.
- Jiaxiang Zou, Yonghao Chen, Ruilong Wu, and Xinyu Chen. MixFP4: Enhancing NVFP4 with adaptive FP4/INT4 block representations, 2026. arXiv:2605.31035.

## A PROOFS

**Proposition 1.** Since $0 < a \le A$,

$$0<a/(\beta C)\leq A/(\beta C)=M,$$

so $m \in \{1, \ldots, M\}$. Then $s = \beta m \ge a/C$, so no element of the block exceeds the codebook’s top, and

$$s<\beta(a/(\beta C)+1)=a/C+\beta=(a/C)(1+A/(Ma)),$$

using $\beta C = A/M$. Round-to-nearest errs by at most half the local gap times $s$, hence by at most $gs/2$. The quantizer of §3.1 picks the multiplier with the least squared error and searches $\beta$ per row, so its row’s total squared error is at most that of this choice. For $\{1, 2, 4, 8\}$, a block whose peak is just above $2^i C$ times the base must use $2^{i+1}$, with scale just below $2a/C$.

**Proposition 2.** $2v_{n,k}$ is an integer and $e_{n,b(k)} - E_n$ is a non-negative integer, so $q_{n,k}$ is an integer, and

$$2^{E_{n}-1}q_{n,k}=2^{e_{n,b(k)}}v_{n,k}$$

term by term. Since $|2v| \le 12$ and $e_{n,b(k)} - E_n \le s_n$, $|q_{n,k}| \le 12 \cdot 2^{s_n} \le 96$ for $s_n \le 3$. If $s_n \ge 4$ and a block at exponent $E_n + s_n$ contains $v = \pm 4$ or $\pm 6$, then $|q| \ge 8 \cdot 2^{s_n} \ge 128$, outside the symmetric INT8 range. Under the OCP rule a block’s maximum lies in $[4 \cdot 2^{e_b}, 8 \cdot 2^{e_b})$ and rounds to $\pm 4$ or $\pm 6$.

**Proposition 3.** Let block $b$ have exponent $e_b \le E_* - 4$ before the constraint and $L = E_* - 3$ after, and let

$$e_{O}=\lfloor\log_{2}\max_{k}|w_{k}|\rfloor-2$$

be its OCP exponent, so that $|w| < 8 \cdot 2^{e_O}$. Exponent search picks $e_b \in \{e_O - 1, e_O, e_O + 1\}$, so $e_O \le L - 1$ except when $e_b = L - 1$ and $e_O = L$. If $e_O \le L - 1$, every value satisfies $|w| < 8 \cdot 2^{L-1} = 4 \cdot 2^L$; for $|w|$ in $[0, 4 \cdot 2^L]$ (the grid is symmetric) the scaled E2M1 grid $\{0, \frac{1}{2}, 1, \frac{3}{2}, 2, 3, 4\} \cdot 2^L$ has spacing at most $2^L$, so round-to-nearest at exponent $L$ errs by at most $2^{L-1} = 2^{E_* - 4}$. In the remaining case the search preferred exponent $L - 1$ to $L$ although the block maximum lies in $[4 \cdot 2^L, 8 \cdot 2^L)$. The two grids coincide on $[2^L, 3 \cdot 2^L]$; below $2^L$ the finer grid of $L - 1$ lowers an element’s squared error by at most $(2^{L-2})^2 = 2^{2L}/16$, and above $3 \cdot 2^L$ it clips to $3 \cdot 2^L$, which never lowers the squared error: on $(3, \frac{7}{2}] \cdot 2^L$ both grids round to $3 \cdot 2^L$; on $(\frac{7}{2}, 5] \cdot 2^L$, where exponent $L$ rounds to $4 \cdot 2^L$, clipping raises it by $(2|w| - 7 \cdot 2^L) 2^L$; on $(5, 8) \cdot 2^L$, where $L$ rounds or saturates to $6 \cdot 2^L$, by $3 \cdot 2^L(2|w| - 9 \cdot 2^L) > 3 \cdot 2^{2L}$. At most 31 elements can gain, so $L - 1$ wins only if every element above $4 \cdot 2^L$ has $|w| \le \frac{143}{32} \cdot 2^L$; at exponent $L$ such an element rounds to $4 \cdot 2^L$ with error at most $\frac{15}{32} \cdot 2^L < 2^{L-1}$, and the other elements are below $4 \cdot 2^L$, covered above. In a block at exponent $E_*$, the grid spacing between 4 and 6 is $2 \cdot 2^{E_*}$, so round-to-nearest can err by up to $2^{E_*}$ between grid points (values above $6 \cdot 2^{E_*}$ saturate and can err more).

## B THE FORMAT SPACE

sim/format_space.py scores every combination of eleven codebook shapes (doubled E2M1, uniform INT4, five hand-picked shapes and four Lloyd shapes rounded to integers), block widths 8, 16, 32 and 64 and three multiplier sets using the whole INT8 budget (all integers, eight, or four, roughly geometric), and $M = 1, \ldots, 10$ for E2M1, 134 formats in all, on Qwen3-1.7B, Qwen3-4B and SmolLM3 (every third layer), with an oracle for each shape and width that gives each block a free float scale (32 candidates over two octaves) and is not INT8-constrained. results/16_space_*.csv hold all of them. Weight error relative to that oracle at 16-wide blocks falls as 1.79, 1.61, 1.46, 1.32, 1.17, 1.12, 1.08, 1.05, 1.02, 1.00 for $M = 1, \ldots, 10$ (Qwen3-1.7B; the other two models agree within 0.04), against the scale-excess factor of §3.2, 3.31, 2.16, 1.69, 1.49, 1.39, 1.31, 1.27, 1.23, 1.20, 1.18; the factor is computed from block peaks alone and is not itself a bound on squared error, which stays below it at every $M$.

Table 5: Integer-exact formats (Eq. 1) vs. standard 4-bit formats on Qwen3-1.7B: layer-output error tr(∆$WH$∆$W^\top$)/tr($WHW^\top$) with $H$ from WikiText-2 train activations, every third layer, round-to-nearest. Bits include block codes and one FP32 scale per row ($K = 4096$). “+ rotation”: randomized Hadamard transform of each 32-wide input block. Scale search (a simple form of (Gupta et al., 2026; Lin & Wan, 2026)): each NVFP4 block’s E4M3 scale and its two neighbors on either side; exponent search: the OCP exponent and its two neighbors (least squared weight error).

| Format | Bits | Output error (×10$^3$) | INT8-exact |
|---|---|---|---|
| NVFP4, scale search | 4.50 | 5.70 | no |
| E2M1, 8-blocks, $m \in \{1..10\}$ | 4.51 | 5.99 | yes |
| NVFP4 (amax/6 rule) | 4.50 | 6.02 | no |
| E2M1, 16-blocks, $m \in \{1..10\}$ | 4.26 | 7.36 | yes |
| E2M1, 16-blocks, $m \in \{1..8\}$ | 4.19 | 7.97 | yes |
| E2M1, 32-blocks, $m \in \{1..8\}$ | 4.10 | 8.88 | yes |
| E2M1, 32-blocks, $m \in \{1..10\}$ | 4.13 | 8.99 | yes |
| MXFP4 (OCP rule) | 4.25 | 9.86 | no |
| INT4, 16-blocks, $m \in \{1..16\}$ + rotation | 4.26 | 10.52 | yes |
| MXFP4, exponent search | 4.25 | 10.59 | no |
| SC-MXFP4 (standard MXFP4 file) | 4.07 | 10.61 | yes |
| E2M1, 16-blocks, $m \in \{1, 2, 4, 8\}$ | 4.13 | 11.68 | yes |
| INT4, 16-blocks, $m \in \{1..16\}$ | 4.26 | 12.38 | yes |
| E2M1, 16-blocks, $m \in \{1..8\}$ + rotation | 4.19 | 12.42 | yes |
| INT4, 16-blocks, $m \in \{1..8\}$ | 4.19 | 13.03 | yes |
| E2M1, 32-blocks, $m \in \{1..10\}$ + rotation | 4.13 | 14.01 | yes |
| E2M1, 32-blocks, $m \in \{1, 2, 4, 8\}$ (float row scale) | 4.07 | 14.07 | yes |
| NVFP4 + rotation | 4.50 | 14.17 | no |
| INT4 affine g64 (MLX) | 4.50 | 14.27 | no |
| INT4, 32-blocks, $m \in \{1..16\}$ | 4.13 | 15.12 | yes |
| SC-MXFP4 (standard MXFP4 file) + rotation | 4.07 | 19.45 | yes |

## C CONFIDENCE INTERVALS

Table 6: Perplexity differences, WikiText-2, INT8 activations, fake quantization: point estimate and 95% paired bootstrap interval (10000 resamples of the same 140–163 windows for both methods; bold: excludes zero). Windows are neighboring text from one test set, so this is an interval over that set, not over text in general. results/17_bootstrap.csv, results/54_bootstrap_olmoe_b8.csv, and results/57_mistral7b_bootstrap.csv.

| Difference | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B | SmolLM3 | Mistral-7B | OLMoE |
|---|---|---|---|---|---|---|
| 16-wide − SC-MXFP4 | -0.959 [-1.044, -0.880] | -0.596 [-0.644, -0.549] | -0.322 [-0.351, -0.293] | -0.275 [-0.296, -0.254] | -0.074 [-0.083, -0.066] | -0.262 [-0.297, -0.231] |
| 16-wide − NVFP4 | -0.318 [-0.359, -0.276] | -0.114 [-0.138, -0.089] | -0.049 [-0.065, -0.033] | -0.010 [-0.023, +0.003] | +0.006 [-0.001, +0.012] | -0.072 [-0.083, -0.060] |
| 16-wide − NVFP4, search | -0.034 [-0.066, -0.004] | +0.058 [+0.034, +0.084] | -0.015 [-0.032, +0.003] | +0.045 [+0.033, +0.058] | +0.026 [+0.020, +0.032] | +0.014 [+0.002, +0.025] |
| 8-wide − NVFP4, search | -0.437 [-0.485, -0.392] | -0.069 [-0.094, -0.043] | -0.070 [-0.089, -0.052] | -0.048 [-0.060, -0.036] | -0.013 [-0.019, -0.006] | -0.070 [-0.083, -0.057] |
| 8-wide − NVFP4 | -0.720 [-0.781, -0.662] | -0.240 [-0.269, -0.212] | -0.104 [-0.124, -0.086] | -0.103 [-0.118, -0.090] | -0.033 [-0.040, -0.026] | -0.156 [-0.170, -0.141] |
| 8-wide {.., 10}, $m \le 12$ − 8-wide | -0.181 [-0.215, -0.148] | -0.025 [-0.049, -0.001] | +0.017 [-0.000, +0.034] | -0.024 [-0.035, -0.013] | – | – |
| 8-wide {.., 10}, $m \le 12$ − NVFP4, search | -0.617 [-0.670, -0.569] | -0.093 [-0.121, -0.066] | -0.054 [-0.074, -0.033] | -0.072 [-0.086, -0.059] | – | – |
| 8-wide − 16-wide | -0.402 [-0.444, -0.362] | -0.127 [-0.151, -0.103] | -0.056 [-0.072, -0.040] | -0.094 [-0.107, -0.080] | -0.038 [-0.045, -0.032] | -0.084 [-0.097, -0.071] |
| 16-wide {.., 10}, $m \le 12$ − 16-wide | -0.161 [-0.203, -0.122] | +0.376 [+0.341, +0.410] | +0.038 [+0.018, +0.058] | -0.013 [-0.027, +0.000] | – | – |
| 16-wide {.., 14}, $m \le 9$ − 16-wide | -0.022 [-0.061, +0.015] | +0.026 [-0.004, +0.054] | +0.070 [+0.051, +0.090] | -0.026 [-0.038, -0.014] | – | – |
| 32-wide, $m \le 8$ − NVFP4 | +0.027 [-0.023, +0.077] | +0.348 [+0.308, +0.391] | +0.098 [+0.079, +0.119] | +0.059 [+0.045, +0.072] | +0.020 [+0.013, +0.026] | – |

## D HARDWARE CHARACTERIZATION

**A second kind of matrix unit (Arm SME).** On the M5 CPU’s SME unit (512-bit vectors, one thread), INT8 SMOPA on real Qwen3-1.7B operands equals the exact integer product on all six layer/format pairs we ran, and takes 0.27–0.30× the time of widening FP16 and of FP32 FMOPA on the same matrices (3.3–3.6× faster, $M = 256$ synthetic activation rows, $K$ and $N$ up to 6144); its INT8 outer product computes four products per output element and instruction, FP16 two. This is another unit on the same chip, not another vendor; we did not run AMD or Intel hardware.

**NVIDIA INT8 Tensor Cores.** Table 7 reports single-layer benchmarks (bench/nvidia_int8_bench.py) on NVIDIA A100-SXM4-40GB (sm_80, PyTorch 2.14.1+cu130, Triton 3.8.0) and NVIDIA L4 (sm_89), with the L2 cache flushed before every timed call (median of 15 interleaved repetitions). Across all ten shapes (the six prefill shapes in Table 7, small-batch $M \in \{32, 128\}$ at 4096 × 4096, and MoE dense shapes 2048 × 6144 × 2048 and 2048 × 2560 × 6144) and all three formats (SC-MXFP4, 16-wide, 8-wide), Triton unpacking has 0 mismatches, INT32 accumulation has 0 errors against int64, and our autotuned Triton fused-epilogue INT8 tl.dot kernel matches torch._int_mm plus separate FP16 rescale with 0 FP16 mismatches; Triton K-loop W4A16 fused has 3.3–4.3 × 10$^{-4}$ relative L2 error vs. FP16. Latency across the three integer-exact formats agrees within 1–4% across Table 7 (at $M = 512$ on A100, 8-wide and 16-wide at 0.121–0.123 ms are 8–9% faster than SC-MXFP4 at 0.133 ms).

Table 7: Linear-layer latency (ms, median of 15 interleaved repetitions, L2 flushed) on NVIDIA A100 and L4 using the same SC-MXFP4 weights and Table 11 shapes (results/nvidia/nvidia_int8_{a100_sxm4_40gb,l4}.csv). Marlin W4A16 (Frantar et al., 2025) uses marlin.Layer(g128). W4A8 reports the faster of two-pass (torch._int_mm + Triton rescale) and Triton fused-epilogue INT8 GEMM ($\star$); W8A8† assumes pre-unpacked INT8 weights. Speedups are medians of per-repetition ratios. The 16-wide and 8-wide formats run on the same kernel at nearly identical latency.

| $M \times N \times K$ | cuBLAS FP16 | Marlin W4A16 | W4A16 fused | W4A16 2-pass | **W4A8 (ours)** | W8A8† | W4A8 vs. FP16 | vs. Marlin |
|---|---|---|---|---|---|---|---|---|
| *NVIDIA A100-SXM4-40GB (sm_80, 40 GB; torch 2.14+cu130)* | | | | | | | | |
| 512×4096×4096 | **0.092** | 0.100 | 0.295 | 0.129 | 0.133 | 0.102 | 0.70× | 0.76× |
| 1024×4096×4096 | **0.157** | 0.182 | 0.480 | 0.195 | 0.174 | 0.140 | 0.90× | 1.05× |
| 2048×4096×4096 | **0.261** | 0.358 | 0.777 | 0.300 | 0.279 | 0.244 | 0.94× | 1.29× |
| 4096×4096×4096 | 0.527 | 0.709 | 1.494 | 0.566 | **0.490** | 0.461 | 1.08× | 1.44× |
| 2048×14336×4096 | 0.969 | 1.155 | 2.533 | 1.096 | **0.833** | 0.739 | 1.17× | 1.39× |
| 2048×4096×14336 | 0.889 | 1.151 | 2.590 | 1.018 | **0.834** | 0.736 | 1.07× | 1.38× |
| *NVIDIA L4 (sm_89, 24 GB; $\star$Triton fused-epilogue INT8 GEMM when faster)* | | | | | | | | |
| 512×4096×4096 | 0.354 | 0.310 | 0.507 | 0.465 | **0.309** | 0.200$\star$ | 1.15× | 1.00× |
| 1024×4096×4096 | 0.563 | 0.548 | 0.908 | 0.702 | **0.472**$\star$ | 0.368$\star$ | 1.19× | 1.16× |
| 2048×4096×4096 | 1.012 | 1.093 | 1.881 | 1.163 | **0.880** | 0.786 | 1.15× | 1.25× |
| 4096×4096×4096 | 1.863 | 2.195 | 3.800 | 2.035 | **1.686**$\star$ | 1.584$\star$ | 1.11× | 1.30× |
| 2048×14336×4096 | 3.282 | 4.192 | 6.651 | 3.924 | **2.952**$\star$ | 2.465$\star$ | 1.11× | 1.42× |
| 2048×4096×14336 | 3.472 | 4.221 | 6.694 | 4.024 | **2.861** | 2.376 | 1.22× | 1.48× |

On A100 (sm_80, 1.55 TB/s HBM, cuBLASLt INT8 reaching up to 421 TOPS isolated), cuBLASLt two-pass outperforms Triton fused-epilogue at $M \ge 512$, and W4A8 beats W4A16 fused (2.20–3.11×), W4A16 2-pass (1.08–1.32× at $M \ge 1024$), Marlin W4A16 (1.05–1.44× at $M \ge 1024$), and cuBLAS FP16 (1.07–1.17× on the largest three shapes). On L4 (sm_89, 300 GB/s HBM), fusing the row-scale epilogue into Triton’s INT8 tl.dot eliminates the 0.07–0.82 ms INT32 global write/read and wins on 4 of 6 shapes, so W4A8 beats all four baselines across Table 7 (1.11–1.22× vs. FP16, 1.00–1.48× vs. Marlin, 1.20–1.51× vs. W4A16 2-pass, 1.65–2.34× vs. W4A16 fused). PyTorch’s decode-oriented _weight_int4pack_mm stays at 18 TFLOPS (A100) and 7–8.4 TFLOPS (L4) at $M \ge 512$ (6.6–16.0× slower than W4A8). On MoE dense shapes (2048 × 6144 × 2048, 2048 × 2560 × 6144), W4A8 beats Marlin by 1.02–1.22× on A100 and 1.21–1.39× on L4; at small batch ($M = 32, 128$), weight bandwidth dominates and Marlin leads (0.031/0.042 ms on A100, 0.060/0.112 ms on L4), matching the decode bound on M5.

**End-to-end NVIDIA L4 prefill and kernel accuracy.** Table 8 wraps the same verified Triton unpack + INT8 tl.dot / torch._int_mm W4A8Linear modules (bench/nvidia_e2e_bench.py) end-to-end into Qwen3-4B-Base and Mistral-7B-v0.3 on NVIDIA L4 (sm_89, 24 GB; A100 remains layer-level in Table 7). Checking layer 0 q_proj on both models and formats finds 0 unpack mismatches, 0 INT32 GEMM errors vs. int64, and 0 fused-vs-unfused FP16 mismatches, with quantized weight-MSE parity $\le 8.2 \times 10^{-10}$ against NumPy reference quantization. End-to-end WikiText-2 kernel perplexity matches fake quantization within 0.011 (Qwen3-4B: 8.742 vs. 8.745 for SC-MXFP4, 8.357 vs. 8.368 for 8-wide; Mistral-7B: 5.592 vs. 5.592 and 5.479 vs. 5.480). On Mistral-7B, W4A8 cuts peak VRAM from 14.0 GiB (FP16) to 4.7–5.1 GiB (2.7–3.0×) and beats both FP16 (1.18–1.35×) and Marlin W4A16 (1.22–1.68×) across all prompt lengths $L = 512$–4096; on Qwen3-4B it cuts peak VRAM from 7.8 GiB to 3.0–3.2 GiB (2.4–2.6×) and leads at $L \ge 1024$ (1.18–1.37× vs. FP16, 1.29–1.46× vs. Marlin), trailing at $L = 512$ (0.90× / 0.85–0.86×) due to fixed activation-quantization and unpack overhead.

Table 8: End-to-end NVIDIA L4 (sm_89, PyTorch 2.14.1+cu130, Triton 3.8.0) prefill TTFT (ms, median of 15 repetitions, L2 flushed), peak VRAM at $L = 4096$, and full WikiText-2 kernel perplexity vs. fake-quant simulation (results/nvidia/e2e_nvidia_l4.csv). Marlin uses marlin.Layer(g128).

| Model | System | Wt / Peak (GiB) | PPL (sim) | Prefill TTFT (ms) 512 | 1024 | 2048 | 4096 | W4A8 vs. FP16 | Marlin |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | FP16 | 7.49 / 7.80 | 7.894 (7.898) | 100.4 | 226.3 | 399.8 | 927.1 | – | – |
| | Marlin W4A16 | 2.47 / 2.78 | – | **95.1** | 216.5 | 489.3 | 1130.6 | 0.82–1.06× | 1.00× |
| | W4A8, SC-MXFP4 | 2.45 / 3.03 | 8.742 (8.745) | 111.6 | 168.1 | 337.6 | **778.5** | 0.90–1.35× | 0.85–1.45× |
| | **W4A8, 8-wide** | 2.63 / 3.22 | 8.357 (8.368) | 111.0 | **165.7** | **335.4** | 782.7 | 0.90–1.37× | 0.86–1.46× |
| Mistral-7B | FP16 | 13.50 / 13.96 | 5.318 (5.318) | 179.9 | 330.4 | 684.4 | 1422.3 | – | – |
| | Marlin W4A16 | 3.85 / 4.32 | – | 186.8 | 396.5 | 854.2 | 1801.3 | 0.79–0.96× | 1.00× |
| | W4A8, SC-MXFP4 | 3.81 / 4.73 | 5.592 (5.592) | **150.6** | **263.1** | 511.7 | **1080.9** | 1.20–1.34× | 1.24–1.67× |
| | **W4A8, 8-wide** | 4.16 / 5.09 | 5.479 (5.480) | 153.1 | 264.2 | **508.5** | 1091.4 | 1.18–1.35× | 1.22–1.68× |

Storing weights $K \times N$ instead of $N \times K$ (reduction dimension contiguous) is about 2× slower for every operand type. FP16 output is no faster than FP32 output under sustained load. On battery with Low Power Mode, sustained throughput drops to about a third (FP16 ≈ 23 TFLOPS) with unchanged INT8/FP16 ratios (1.85–2.04×), so the ratio is not a power-state artifact.

Figure 3: matmul2d throughput on the M5 Max Neural Accelerators by operand type (left × right operand) for $M \times N \times K$ shapes. INT8×INT8 reaches 1.8–2.0× FP16; every mixed float×integer combination is slower than FP16.

Table 9: matmul2d throughput (TFLOPS or TOPS, median of 15 interleaved repetitions) on the M5 Max, AC power, High Power mode; speedup vs. FP16 in parentheses (median of per-repetition ratios). One matmul2d call per 128 × 64 output tile, 4 simdgroups, grouped tile order, weights $N \times K$. All outputs bit-exact.

| $M \times N \times K$ | FP16 | INT8×INT8 | INT8×INT4 | FP16×INT8 | FP16×INT4 |
|---|---|---|---|---|---|
| 512 × 4096 × 4096 | 54.9 | 108.7 (1.97) | 95.5 (1.74) | 45.9 (0.84) | 48.9 (0.89) |
| 1024 × 4096 × 4096 | 55.6 | 110.2 (1.98) | 94.9 (1.70) | 50.3 (0.90) | 49.5 (0.89) |
| 4096 × 4096 × 4096 | 64.4 | 126.7 (1.97) | 116.3 (1.81) | 58.5 (0.91) | 60.8 (0.94) |
| 2048 × 8192 × 8192 | 59.6 | 118.9 (1.98) | 108.1 (1.81) | 53.2 (0.90) | 55.8 (0.93) |
| 4096 × 14336 × 4096 | 65.4 | 127.4 (1.95) | 117.8 (1.80) | 60.5 (0.92) | 62.8 (0.96) |
| 4096 × 4096 × 14336 | 63.9 | 114.2 (1.79) | 111.5 (1.74) | 43.5 (0.68) | 50.7 (0.79) |
| 8192 × 8192 × 4096 | 65.6 | 127.3 (1.94) | 119.3 (1.82) | 60.1 (0.92) | 62.8 (0.96) |

**macOS 27.2 FP4, FP8, and MXFP4 operands.** Table 10 repeats the same matmul2d microbenchmark on macOS 27.2 including the newly exposed FP8, FP4, and block-scaled MXFP4 (one E8M0 scale per 32 weights) operand types (results/53_microbench_macos27_fp.csv, AC power, 15 interleaved repetitions, max_abs_err = 0.0 across all tested integer-valued inputs). E4M3 and E5M2 run at the FP16 rate (0.97–1.00× on the six clean shapes; FP16×FP8: 0.96–1.00×), FP4 runs below FP16 (0.78–0.85×), and attaching per-32 MXFP4 scales drops throughput to 0.41–0.46× (FP16×MXFP4) and 0.27–0.31× (MXFP4×MXFP4), while INT8×INT8 maintains 1.91–1.97×. Thus even on macOS 27.2, M5’s 2× speedup requires integer operands for both activations and weights.

Table 10: matmul2d speedup vs. FP16×FP16 (TFLOPS in column 2) on M5 Max under macOS 27.2 (AC power, High Power mode, median of 15 interleaved repetitions; kernels/bench_fp.swift). FP8 is E4M3 (E5M2 matches at 0.97–1.00×). On 4096 × 4096 × 14336, the FP16 baseline dipped to 41.8 TFLOPS, lifting ratios to 2.23× (INT8×INT8), 1.23× (FP8), 1.01× (FP4), 0.54× (FP16×MXFP4), and 0.34× (MXFP4); INT8×INT8 still leads FP4 by 2.2× and MXFP4 by 4.2–6.8×.

| $M \times N \times K$ | FP16 (TF) | INT8×INT8 | FP8×FP8 | FP4×FP4 | FP16×FP4 | FP16×MXFP4 | MXFP4×MXFP4 |
|---|---|---|---|---|---|---|---|
| 512 × 4096 × 4096 | 46.6 | 1.93× | 0.98× | 0.78× | 0.86× | 0.41× | 0.30× |
| 1024 × 4096 × 4096 | 46.5 | 1.93× | 0.97× | 0.83× | 0.87× | 0.45× | 0.31× |
| 4096 × 4096 × 4096 | 61.9 | 1.97× | 1.00× | 0.85× | 0.92× | 0.45× | 0.29× |
| 2048 × 8192 × 8192 | 45.3 | 1.91× | 0.98× | 0.85× | 0.91× | 0.43× | 0.29× |
| 4096 × 14336 × 4096 | 54.5 | 1.96× | 0.97× | 0.82× | 0.90× | 0.46× | 0.27× |
| 8192 × 8192 × 4096 | 58.2 | 1.96× | 0.99× | 0.84× | 0.92× | 0.46× | 0.28× |

## E KERNEL DETAILS

**Fused vs. two-pass.** A single kernel that unpacks each 64 × 128 weight tile (64 output channels by 128 reduction elements) into threadgroup memory inside the K-loop and calls matmul2d on it runs at 0.39–0.48× FP16 on LLM-sized layers, although it is still 1.2–1.3× faster than the identical kernel with FP16 tiles: every M-tile re-unpacks the same weights, and the scalar unpack competes with the matrix unit. Unpacking each layer once into an INT8 buffer (about 1.5 bytes moved per weight; 0.03 ms for 4096 × 4096, 0.15 ms for 14336 × 4096) and running a plain INT8 matmul2d from device memory is 1.36–1.51× faster than FP16 with 16-bit weights. In Table 11 this path also includes the activation quantization (0.04 ms at 2048×4096) and the scaling of the outputs (0.12 ms at 2048 × 4096 outputs), both linear in the number of tokens; the W8A8 bound of Table 11 includes the activation quantization but neither unpack nor scaling, which is why the gap between them grows with $M$.

**Epilogues.** Scales applied through the tensor API’s cooperative destination tensor in the GEMM’s registers are about 10% slower than an INT32 output plus a separate scaling pass on single layers, but in the fused model the in-register epilogue (scale; scale and residual; SwiGLU on gate/up rows interleaved in pairs) is 1.04–1.12× faster at 2048–8192 tokens, where the INT32 round trip of the 12288-wide gate/up output dominates.

**MoE.** One counting-sort kernel groups token–expert assignments by expert (replacing two argsorts and gathers; identical logits) and returns each assignment’s position in expert order; the INT8 activation rows are gathered into that order, one per assignment, and the combine kernel reads each token’s top-$k$ output rows back by position, weights them by the routing scores and adds the residual, fused with the next RMSNorm and activation quantization. The grouped GEMM is one dispatch over all experts; each threadgroup finds its expert and row tile from a prefix sum of per-expert tile counts. With in-kernel unpack each threadgroup unpacks its expert’s 64 × 64 weight tile per K-chunk of 64 into threadgroup memory (K-chunk 64 beats 128 at every length: half the threadgroup memory, twice the occupancy). The two-pass variant unpacks all of a layer’s experts into an INT8 temporary of $E \cdot N \cdot K$ bytes (0.27 GB for OLMoE’s stacked gate/up projections, 0.54 GB for Qwen3.5-35B-A3B’s). Two-pass is 0.82× MLX at 512 tokens on OLMoE and 0.66× on Qwen3.5-35B-A3B, because unpacking every expert costs more than the few-row GEMMs; from about 256 rows per expert the two variants are even.

**Decode.** The GEMV turns each 4-bit code $c$ (sign and E2M1 index) into the half-precision number $2v \cdot 2^{-15}$ with one bit operation whose 16-bit result is reinterpreted as a half, $((c \& 7) \ll 9) \mid ((c \& 8) \ll 12)$ (index 1 becomes the subnormal $2^{-15}$), multiplies it by the INT8 activations held as floats and sums each 32-block exactly in FP32 (a multiple of $2^{-15}$ below 2). It multiplies the block sum by the block multiplier ($2^{e_{n,b} - E_n}$, or $m$ for the integer-multiplier formats), accumulates a lane’s blocks in FP32, which stays exact below $2^{24}$ units of $2^{-15}$, converts the lane sum exactly to the integer $\sum_k a_{m,k} q_{n,k}$ as $\mathrm{rint}(2^{15}\,\mathrm{acc})$, reduces across lanes in INT32 and applies the same epilogues. A row’s reduction is split over the 32 lanes of a SIMD group, 32 codes per lane per step, so a lane accumulates $K/32$ products of at most $127 \cdot 120$ (16-wide format) or $127 \cdot 96$ (SC-MXFP4) units of $2^{-15}$, which stays below $2^{24}$ for $K$ up to 35k or 44k (448 products per lane at $K = 14336$); for MoE models it gathers the selected experts’ rows itself. Folding the activation quantization into the GEMV prologue made decode 0.61–0.74× slower with two SIMD groups per threadgroup, because every threadgroup recomputes the row statistics; for Qwen3.5-35B-A3B’s output projections (2048×4096) with 16 SIMD groups per threadgroup (64 threadgroups instead of 256) it saves 0.2 ms per token against a separate quantization kernel, with identical logits; on Qwen3-1.7B’s o and down projections the change is within session noise (0.98× either way). Table 3 uses it for both models.

## F LINEAR-LAYER LATENCY

Table 11: Linear-layer latency (ms, median) on M5 Max; all W4 variants except MLX read the same SC-MXFP4 weights. Our kernels are timed with GPU timestamps: the elapsed time of one command buffer that runs a pipeline’s kernels back to back, divided by the number of runs it contains, so gaps between a pipeline’s kernels count: matmul2d FP16 is a plain FP16 GEMM; W4A16 fused unpacks to FP16 tiles inside the K-loop; W4A16 2-pass unpacks to an FP16 buffer and runs an FP16 GEMM with the row scales; W4A8 quantizes the activations, unpacks to an INT8 buffer and runs an INT8 GEMM, scaling in registers or in a separate pass, whichever is faster; †W8A8 quantizes the activations and runs an INT8 GEMM with INT32 output from 8-bit weights (no unpack, no scaling), a bound on the achievable speed. MLX’s kernels are timed by wall clock in a separate process (10 calls per evaluation), which includes some host overhead, so the “mixed” vs-MLX column mixes two timing methods. “Alike”: our MLX-integrated kernels (the ones used end to end) and MLX’s, called from MLX and timed alike by wall clock in one process, interleaved; at $K = 14336$ the MLX-integrated W4A8 is slower than the standalone one (3.90 vs. 2.70 ms). Like for like are this column and the comparisons against matmul2d FP16 and W4A16 2-pass.

| $M \times N \times K$ | MLX FP16 | matmul2d FP16 | MLX MXFP4 | W4A16 fused | W4A16 2-pass | **W4A8 (ours)** | W8A8† | vs MLX mixed | MXFP4 alike |
|---|---|---|---|---|---|---|---|---|---|
| 512×4096×4096 | 0.321 | 0.300 | 0.346 | 0.934 | 0.361 | **0.220** | 0.168 | 1.57× | **1.48×** |
| 1024×4096×4096 | 0.677 | 0.583 | 0.716 | 1.824 | 0.666 | **0.423** | 0.319 | 1.69× | **1.69×** |
| 2048×4096×4096 | 1.360 | 1.178 | 1.446 | 3.443 | 1.242 | **0.838** | 0.628 | 1.72× | **1.80×** |
| 4096×4096×4096 | 2.957 | 2.273 | 3.212 | 6.330 | 2.420 | **1.581** | 1.259 | 2.03× | **1.86×** |
| 2048×14336×4096 | 4.954 | 4.000 | 5.358 | 11.198 | 4.348 | **2.703** | 1.992 | 1.98× | **1.90×** |
| 2048×4096×14336 | 6.718 | 4.071 | 5.189 | 13.455 | 4.314 | **2.696** | 2.374 | 1.92× | **1.37×** |

## G MEASUREMENT PROTOCOL

All measurements are on one Apple M5 Max (128 GB, macOS 26.6.2 unless marked 27.2) on AC power in High Power mode. Kernel microbenchmarks use GPU timestamps; every repetition times all compared kernels back to back after a 1 s clock warm-up, and speedups are medians of per-repetition ratios. End-to-end measurements use wall clock in one process, with 1 s warm-up, two warm-up passes per configuration and rotated interleaving of methods and lengths; medians of 7–15 repetitions. The GPU runs in two clock regimes: isolated prompts on an idle GPU (burst) are faster than prompts following long ones (sustained), and the speedup can differ between the two, so we report both where they differ (e.g. OLMoE prefill at 512 tokens: 1.21× burst, 1.25× sustained). Every timing run waits until GPU utilization is at most 6% and starts after 5 min of idle time; it is rejected if utilization stays above 15% after it or if MLX MXFP4 deviates from its reference time by more than 7% (prefill, burst), 10% (prefill, sustained) or 4% (decode) (MLX’s kernels are the same in every run, so a slower MLX time flags interference; the check can only remove runs whose baseline was slowed, and in the rejected multi-length Qwen3.5-35B sessions (which bundled 512, 2048, and 8192 tokens together) both MLX and our 512-token runs slowed—ours to 0.6–0.7× MLX for reasons not diagnosed—whereas in dedicated single-length 512-token sessions ours reaches 1.16× MLX). OLMoE and the 125B model have no reference values, and the 35B burst reference predates macOS 27.2, on which MLX runs about 11% faster, so that check is loose. This check was automated only for the final measurements; earlier sessions were re-scored offline against the same references, and the cells from the four sessions that failed were re-timed. Across a configuration’s repetitions, the range of prefill times is a median 11% (ours) and 13% (MLX) of the median. MLX baselines are timed in the same process as ours; the layer-level MLX comparison (Appendix F) is timed by wall clock in a separate process. Table 12 lists every prefill measurement behind the ranges in the text. The default MoE configuration unpacks expert weights inside the grouped GEMM below 256 rows per expert and in a separate pass from there on; where a forced variant runs the same kernels as the default (OLMoE: in-kernel at 512 tokens, two-pass from 2048; Qwen3.5: in-kernel up to 2048 tokens, two-pass at 8192), the medians differ by up to 10%, the run-to-run spread of these measurements.

Table 12: Prefill time to first token (ms, median of 7–10) by clock regime, with the speedup over MLX MXFP4 in the same run in parentheses (ratio of medians). MoE: the default configuration (W4A8) and the two expert-weight paths forced at every length (OLMoE: one session of their own with its own MLX baseline). Qwen3-1.7B and OLMoE: macOS 27.2, default rows the mean of two sessions. – = not measured. †Re-timed on macOS 27.2 after the layout fix, five methods per process. ‡Final protocol (Table 3): three methods per process, anchor-checked; 2048/8192 mean of two sessions with both formats loaded, 512 a session of its own.

| Regime | System | 512 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|
| *Qwen3-1.7B (dense)* | | | | | |
| burst | MLX MXFP4 | 31.4 | 121.0 | – | – |
| | W4A8 | 21.9 (1.43) | 70.5 (1.72) | – | – |
| sustained | MLX MXFP4 | 34.0 | 127.4 | – | 682.3 |
| | W4A8 | 23.8 (1.43) | 74.6 (1.71) | – | 406.0 (1.68) |
| *OLMoE-1B-7B (MoE, 64 experts)* | | | | | |
| burst | MLX MXFP4 | 35.2 | 111.2 | 223.9 | – |
| | W4A8 | 29.2 (1.21) | 83.2 (1.34) | 155.6 (1.44) | – |
| sustained | MLX MXFP4 | 39.6 | 115.9 | 234.9 | 559.5 |
| | W4A8 | 31.8 (1.25) | 84.3 (1.37) | 162.7 (1.44) | 350.8 (1.60) |
| forced | MLX MXFP4 | 37.0 | 114.2 | 259.2 | 554.7 |
| (sustained) | in-kernel | 31.8 (1.16) | 97.5 (1.17) | 198.6 (1.30) | 436.9 (1.27) |
| | two-pass | 44.8 (0.82) | 84.8 (1.35) | 169.4 (1.53) | 354.7 (1.56) |
| *Qwen3.5-35B-A3B (MoE, 256 experts)* | | | | | |
| burst | MLX MXFP4 | 126.7 | 370.1 | – | – |
| | W4A8 | 109.9 (1.15) | 300.5 (1.23) | – | – |
| | in-kernel | 109.8 (1.15) | 296.1 (1.25) | – | – |
| | two-pass | 198.8 (0.64) | 361.7 (1.02) | – | – |
| sustained | MLX MXFP4 | 134.9 | 386.0 | – | 1630.6 |
| | W4A8 | 122.7 (1.10) | 317.5 (1.22) | – | 1140.2 (1.43) |
| | in-kernel | 111.5 (1.21) | 306.0 (1.26) | – | 1183.2 (1.38) |
| | two-pass | 202.9 (0.66) | 367.2 (1.05) | – | 1158.0 (1.41) |
| re-timed† | MLX MXFP4 | 136.5 | 370.6 | – | 1555.2 |
| | W4A8 | 116.0 (1.18) | 296.9 (1.25) | – | 1140.6 (1.36) |
| | in-kernel | 105.7 (1.29) | 297.2 (1.25) | – | 1142.1 (1.36) |
| | two-pass | 198.6 (0.69) | 349.5 (1.06) | – | 1105.2 (1.41) |
| final‡ | MLX MXFP4 | 113.0 | 380.0 | – | 1530.0 |
| | W4A8 | 97.7 (1.16) | 332.6 (1.14) | – | 1127.9 (1.36) |
| | 8-wide | 101.1 (1.12) | 322.6 (1.18) | – | 1144.3 (1.34) |

**Qwen3.8-Flash-Next.** The model code is mlx-lm pull request 1788 at a pinned commit. Weights are read layer by layer from memory-mapped safetensors of the official FP8 checkpoint (E4M3 decoded exactly with a 256-entry table, times the per-128 × 128-tile scales). The 51B-parameter n-gram table is never loaded: the rows a batch addresses are gathered from the mapped FP8 shards on the host, for every system alike. Our system replaces only the W4A8 projections: the model’s own DeltaNet, attention and residual-mixing code runs with stub modules that return our GEMMs’ outputs, and the output projections’ inputs are quantized and multiplied by our kernels, so every operation between the GEMMs is the reference implementation’s. The layer-streamed perplexity keeps, for each method, the hidden states of all 145 windows (four residual streams, BF16, about 6 GB per method); a method’s weights are fake-quantized once per layer, experts 64 at a time. The perplexity tables use the model’s op-by-op reference recurrence for Gated DeltaNet; its Metal kernel, which both timed systems use, changes the perplexity of the first 8 windows by −0.3 to +0.6% and not the order of the formats (FP8: 2.326 vs. 2.325; fake-quantized SC-MXFP4 2.640 vs. 2.638, 16-wide 2.514 vs. 2.521, MLX MXFP4 W4A16 2.756 vs. 2.764; on our kernels 2.647 vs. 2.633 and 2.511 vs. 2.511); the GSM8K runs use the Metal kernel. Packing the 125B model takes about 30 min for SC-MXFP4 and 52 min for the 16-wide format. The timed systems need 59 (SC-MXFP4), 62 (16-wide) and 65 GiB (8-wide; MLX MXFP4 65 GiB) and are measured in separate processes, alternating, each session under the protocol above.

## H FORMATS PER CLASS OF MATRICES IN MOE MODELS

On both models the dense projections are a small share of the weights (3.8% and 2.2%) and about half of the bytes a batch-1 decode step reads. Giving them 8 bits removes most of the 4-bit loss at a few hundredths of a bit per weight (on the 125B model it also halves the KL divergence from the FP8 model, 0.071 against 0.145), but raises the bytes per decode step by 40–50%; it suits prefill-heavy use. With 8-wide dense projections, the experts can drop to 16-wide blocks on the 125B model at no measurable cost, and to SC-MXFP4 at +0.05 (125B) to +0.06 (35B). Our kernels hold one format per model, so none of these mixed configurations has been timed.

Table 13: Qwen3.5-35B-A3B, WikiText-2 perplexity (145 windows, fake quantization, INT8 activations at every W4A8 matrix) when the routed and shared experts and the dense projections (DeltaNet in_proj_qkv / in_proj_z / out_proj, attention q / k / v / o) get different weights. bits/w: over all W4A8 weights, row scales included; GB/step: W4A8 weight bytes one decode step reads (every dense projection, 9 of 257 experts per layer). Intervals: 95% paired bootstrap against the 8-wide format everywhere. results/36_ppl_qwen35.csv, 36_bootstrap.csv; BF16 5.723.

| Experts | Dense projections | bits/w | GB/step | Perplexity | −8-wide everywhere |
|---|---|---|---|---|---|
| BF16 | BF16 | 16 | | 5.779 | |
| 8-wide | BF16 | | | 5.828 | |
| BF16 | 8-wide | | | 5.839 | |
| SC-MXFP4 | BF16 | | | 5.891 | |
| 8-wide | 8-wide | 4.53 | 1.36 | **5.887** | |
| NVFP4, search | NVFP4, search | 4.50 | 1.36 | 5.907 | +0.020 [+0.012, +0.029] |
| 16-wide | 16-wide | 4.28 | 1.29 | 5.909 | |
| SC-MXFP4 | SC-MXFP4 | 4.09 | 1.23 | 6.051 | |
| 8-wide | INT8 (per row) | 4.66 | 1.92 | **5.829** | −0.058 [−0.067, −0.050] |
| SC-MXFP4 | INT8 (per row) | 4.24 | 1.86 | 5.892 | +0.005 [−0.003, +0.014] |
| 16-wide | 8-wide | 4.29 | 1.33 | 5.902 | +0.015 [+0.009, +0.022] |
| SC-MXFP4 | 8-wide | 4.11 | 1.30 | 5.950 | +0.063 [+0.055, +0.071] |

Table 14: Qwen3.8-Flash-Next (125B), WikiText-2 perplexity (145 windows, layer-streamed fake quantization, INT8 activations at every W4A8 matrix; FP8 checkpoint 4.662). Columns as in Table 13; GB/step counts 11 of 513 experts per layer. Intervals: 95% paired bootstrap against the 8-wide format everywhere. results/30_ppl_qwen38.csv, 37_ppl_qwen38.csv, 37_bootstrap_qwen38.csv; the other rows from Table 4. ∗Routed experts only; the shared expert and the dense projections keep the checkpoint’s weights and 16-bit inputs (the scope of the public releases), so this row is not comparable in scope with the others. KL: mean per-token KL divergence from the FP8 model over the first 32 windows (40_kl_qwen38.csv, 11_kl_qwen38.csv).

| Experts | Dense projections | bits/w | GB/step | Perplexity | −8-wide everywhere | KL |
|---|---|---|---|---|---|---|
| 8-wide, routed only∗ | as checkpoint | | | 4.658 | | |
| 8-wide | 8-wide | 4.53 | 2.98 | 4.842 | | 0.145 |
| NVFP4, search | NVFP4, search | 4.50 | 2.96 | 4.917 | +0.075 [+0.056, +0.095] | |
| 16-wide | 16-wide | 4.27 | 2.81 | 4.969 | | 0.177 |
| SC-MXFP4 | SC-MXFP4 | 4.09 | 2.69 | 5.107 | | 0.257 |
| 16-wide | INT8 (per row) | 4.36 | 4.06 | **4.711** | −0.131 [−0.147, −0.115] | **0.071** |
| SC-MXFP4 | INT8 (per row) | 4.17 | 4.00 | 4.746 | −0.097 [−0.115, −0.078] | |
| 16-wide | 8-wide | 4.28 | 2.89 | 4.852 | +0.010 [−0.001, +0.021] | 0.151 |
| SC-MXFP4 | 8-wide | 4.10 | 2.83 | 4.890 | +0.048 [+0.034, +0.062] | 0.179 |

## I TOKENS PER STEP

Table 15: Qwen3.5-35B-A3B on an M5 Max (macOS 27.2): time of one forward step of $T$ new tokens on a cache of 512 or 2048 tokens, with the logits of all $T$ positions, synchronized after each step; median of 25 ($T \le 32$) or 15 steps, methods interleaved, idle-GPU gate (no MLX reference exists for this protocol, so no anchor check). Ours: $T = 1$ decode GEMVs, $T \ge 2$ the prefill path; MLX’s MXFP4 output projection for both systems. “vs. MLX”: MLX MXFP4 time / ours. MLX’s own time is not monotone in $T$ (81 ms at 96 tokens, 59 ms at 128), which makes the 48–96 column look better for us than the trend. results/37_tokens_qwen35_*.csv ($T \le 32$), 38_tokens_qwen35_*.csv ($T \ge 48$); paper/make_tokens_table.py.

| $T$ | 8-wide, 512 ms | vs. MLX | 8-wide, 2048 ms | vs. MLX | SC-MXFP4, 512 ms | vs. MLX | SC-MXFP4, 2048 ms | vs. MLX |
|---|---|---|---|---|---|---|---|---|
| 1 | 9.0 | 0.93 | 9.2 | 0.94 | 8.7 | 0.91 | 8.9 | 0.96 |
| 2 | 21.1 | 0.44 | 21.0 | 0.46 | 20.4 | 0.43 | 20.3 | 0.47 |
| 3 | 22.3 | 0.46 | 23.1 | 0.48 | 21.5 | 0.48 | 22.3 | 0.49 |
| 4 | 23.7 | 0.51 | 25.0 | 0.50 | 23.1 | 0.52 | 24.7 | 0.51 |
| 6 | 26.0 | 0.57 | 27.7 | 0.56 | 25.7 | 0.58 | 27.3 | 0.57 |
| 8 | 28.8 | 0.60 | 30.8 | 0.59 | 28.1 | 0.61 | 30.2 | 0.60 |
| 12 | 33.3 | 0.67 | 35.0 | 0.67 | 32.3 | 0.69 | 33.6 | 0.69 |
| 16 | 34.5 | 0.74 | 36.0 | 0.73 | 32.8 | 0.78 | 34.3 | 0.76 |
| 24 | 37.0 | 0.88 | 40.0 | 0.86 | 35.8 | 0.92 | 37.2 | 0.90 |
| 32 | 39.2 | 0.93 | 41.5 | 0.91 | 37.9 | 0.96 | 38.7 | 0.95 |
| 48 | 44.2 | 1.13 | 47.2 | 1.08 | 42.6 | 1.17 | 45.3 | 1.14 |
| 64 | 46.3 | 1.25 | 50.9 | 1.18 | 44.6 | 1.30 | 49.0 | 1.25 |
| 96 | 53.0 | 1.53 | 56.5 | 1.49 | 50.5 | 1.60 | 54.4 | 1.56 |
| 128 | 57.3 | 1.03 | 63.8 | 0.98 | 55.0 | 1.07 | 61.8 | 1.03 |
| 192 | 69.9 | 0.98 | 76.9 | 0.95 | 67.4 | 1.02 | 74.1 | 0.99 |
| 256 | 80.9 | 1.02 | 86.4 | 0.99 | 78.9 | 1.04 | 84.8 | 1.02 |
| 384 | 97.8 | 1.12 | 106.3 | 1.08 | 95.6 | 1.15 | 104.0 | 1.12 |
| 512 | 115.9 | 1.15 | 125.5 | 1.13 | 111.9 | 1.19 | 122.7 | 1.17 |

## J ACCURACY ABLATIONS

GPTQ (calibrated on WikiText-2 train, non-sequential, exponents fixed) lowers Qwen3-1.7B W4A8 perplexity on the deployed kernels from 10.99 to 10.53 but lowers the zero-shot mean from 61.9 to 60.6 (ARC-e −4.1, ARC-c −3.3, HellaSwag and PIQA −1.1, LAMBADA +1.8), consistent with overfitting or scale-coarseness sensitivity. That does not hold across formats: in the simulated runs below, the zero-shot mean of the 8-wide format rises from 63.3 to 64.0 and that of the 16-wide format is 62.8 (62.7 on the kernels without GPTQ), indicating that SC-MXFP4’s coarser power-of-two block scales make it more sensitive to fixed-scale GPTQ error compensation. Testing out-of-domain calibration on 128 × 2048 C4 train tokens (sim/colab_j5_c4_gptq.py, simulated) confirms that most of the WikiText-2 perplexity gain was domain-specific—C4 GPTQ improves WikiText-2 perplexity only modestly over RTN (10.98 → 10.89, −0.092 [−0.131, −0.054], vs. 10.55 on WikiText-2 train for SC-MXFP4; 10.27 → 10.24, −0.033 [−0.059, −0.007], vs. 10.09 for 8-wide)—while the SC-MXFP4 zero-shot drop persists (61.95% RTN → 61.02% WT2-GPTQ → 60.95% C4-GPTQ; 8-wide 63.71% → 63.61% / 63.04%), supporting calibration-free RTN as our primary configuration. The two paths also differ slightly on the same weights: the simulated 8-wide format scores 63.3 against 63.5 on the kernels, with perplexity within 0.003, so simulated and kernel zero-shot means are not comparable to better than about 0.2.

Table 16: WikiText-2 perplexity ablations (same protocol as Table 1). The two W4A16 rows with exponent search show three decimals for the comparison in §4. – = not run.

| Method | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B | SmolLM3-3B | OLMoE-1B-7B‡ | Qwen3.5-35B-A3B‡ |
|---|---|---|---|---|---|---|
| BF16 weights, INT8 activations | 12.98 | 9.64 | 8.13 | 8.00 | 7.59 | 5.78 |
| MXFP4, OCP exponent rule, W4A16 | 15.19 | 10.81 | 8.54 | 8.71 | – | – |
| MXFP4, exponent search, W4A16 | 15.198 | 10.697 | 8.506 | 8.550 | – | – |
| SC-MXFP4 W4A16 | 15.195 | 10.704 | 8.506 | 8.548 | 8.036 | 6.001 |
| SC-MXFP4 + GPTQ W4A16 | – | 10.22 | – | – | – | – |
| SC-MXFP4 W4A8 | 15.55 | 10.99 | 8.75 | 8.62 | 8.11 | 6.05 |
| SC-MXFP4 W4A8 + Hadamard (128-blocks) | 17.45 | 13.31 | 8.96 | – | – | – |
| SC-MXFP4 W4A8 + Hadamard (32-blocks) | – | 13.18 | 8.80 | – | – | – |
| E2M1, 16-blocks, $m \le 10$ W4A16 | – | 10.13 | – | – | – | – |

**Rotations.** Block-wise Hadamard rotations, which MR-GPTQ (Egiazarian et al., 2026) combines with GPTQ to improve MXFP4, increase the error of every E2M1-based format and of NVFP4 under round-to-nearest in our measurements (Table 5), and raise SC-MXFP4 W4A8 perplexity from 10.99 to 13.18 on Qwen3-1.7B and from 8.75 to 8.80 on Qwen3-4B; they help only the uniform INT4 grid. Rotated weights are a poorer match for the E2M1 grid under direct rounding.

Table 17: Perplexity with GPTQ and with GPTQ plus rotations (fake quantization, WikiText-2 test; GPTQ calibrated on WikiText-2 train, exponents fixed; Hadamard rotation of each 32-wide input block, before the INT8 step). The “round” column is round-to-nearest, from Tables 1 and 16; the BF16-weights “+rot.” value has rotation only. BF16 without INT8 activations: 9.40, 7.90, 7.91.

| Weights, INT8 activations | Qwen3-1.7B round | GPTQ | +rot. | Qwen3-4B round | GPTQ | +rot. | SmolLM3-3B round | GPTQ | +rot. |
|---|---|---|---|---|---|---|---|---|---|
| BF16 weights | 9.64 | – | 9.44 | 8.13 | – | 7.95 | 8.00 | – | 7.92 |
| NVFP4, scale search (4.50 bits) | 10.34 | 10.13 | 9.68 | 8.44 | 8.26 | 8.08 | 8.30 | 8.17 | 8.07 |
| SC-MXFP4 (4.07) | 10.99 | 10.52 | 9.75 | 8.75 | 8.35 | 8.17 | 8.62 | 8.30 | 8.19 |
| E2M1, 16-blocks, $m \le 10$ (4.26) | 10.39 | 10.18 | 9.67 | 8.42 | 8.27 | 8.08 | 8.35 | 8.17 | 8.08 |
| E2M1, 8-blocks, $m \le 10$ (4.51) | **10.27** | **10.08** | **9.61** | **8.37** | **8.23** | **8.04** | **8.25** | **8.14** | **8.04** |

With GPTQ, MR-GPTQ’s setting, the result reverses (Table 17): rotations lower perplexity on all three models and all formats, and the spread constraint does not prevent it. Compared with GPTQ alone, the 95% paired bootstrap interval of the change is [−0.50, −0.43], [−0.20, −0.17] and [−0.11, −0.09] for the 8-wide format on Qwen3-1.7B, 4B and SmolLM3. Part of the gain is not about weights: with BF16 weights, rotations lower the perplexity of INT8 activations from 9.64 to 9.44, 8.13 to 7.95 and 8.00 to 7.92, nearly to BF16. That change is about as large as the 8-wide format’s gain from rotations on Qwen3-4B and SmolLM3, and under half of it on Qwen3-1.7B. So INT8 activations do benefit from having outliers spread across a block.

Under the same treatment the 8-wide format stays ahead of NVFP4 with scale search on all three models: by 0.05, 0.04 and 0.03 with GPTQ, and 0.06, 0.04 and 0.03 with GPTQ and rotations (all intervals exclude zero). The 16-wide format is within 0.06 of it. SC-MXFP4 trails in both settings, by 0.08–0.13 with GPTQ and rotations. These are intervals over one test set’s windows. With GPTQ and rotations on Qwen3-1.7B, the zero-shot mean is 63.6 for SC-MXFP4 and 64.5 for the 8-wide format (simulated; BF16 64.6). None of these GPTQ-plus-rotation dense models has run on our kernels (for round-to-nearest rotation on the Qwen3.5-35B-A3B kernels, see §4).

**Activation-aware NVFP4 scale search.** Table 18 isolates stronger E4M3 scale searches for NVFP4 on Qwen3-1.7B and Qwen3-4B (both W4A8, WikiText-2 test, 146 windows; results/55_nvfp4_actaware.csv). Among calibration-free searches, neither Four-Over-Six (Cook et al., 2025) nor a wider E4M3 search (±6 steps around amax/6 plus amax/4) matches calibration-free 8-wide RTN: 8-wide stays ahead by −0.185 [−0.210, −0.160] and −0.076 [−0.109, −0.047] on Qwen3-1.7B, and by −0.115 [−0.133, −0.097] and −0.034 [−0.049, −0.019] on Qwen3-4B (95% paired bootstrap intervals).

Table 18: Stronger NVFP4 E4M3 scale searches against integer-exact 8-wide on Qwen3-1.7B and Qwen3-4B (W4A8, WikiText-2 test perplexity over 146 windows of 2048 tokens; results/55_nvfp4_actaware.csv). Activation-aware variants minimize block-Hessian output error Tr(∆$WH$∆$W^\top$) using 128 × 2048 WikiText-2 train tokens.

| Method (W4A8 except BF16) | Scale objective / calibration | Qwen3-1.7B | Qwen3-4B |
|---|---|---|---|
| BF16 | Unquantized reference | 9.396 | 7.899 |
| *Calibration-free (weight MSE, no training data)* | | | |
| NVFP4 (amax/6) | Analytic E4M3 scale | 10.510 | 8.478 |
| NVFP4 Four-Over-Six | Best of {amax/6, amax/4} (W-MSE) | 10.450 | 8.480 |
| NVFP4 search (±2) | ±2 E4M3 steps (W-MSE) | 10.334 | 8.429 |
| NVFP4 wide search (±6 + amax/4) | ±6 E4M3 steps ∪{amax/4} (W-MSE) | 10.341 | 8.399 |
| **8-wide RTN (ours)** | Row base + $m \in \{1..10\}$ (W-MSE) | **10.265** | **8.365** |
| *Activation-aware (128 × 2048 WikiText-2 train block Gram $H = E[x_b^\top x_b]$)* | | | |
| NVFP4 act-diag | Wide E4M3 candidates, diagonal $H_{ii}$ | 10.013 | 8.341 |
| NVFP4 act-gram | Wide E4M3 candidates, 16 × 16 $H$ | 10.025 | **8.325** |
| **8-wide act-gram (ours)** | Row base + $m \in \{1..10\}$, 8 × 8 $H$ | **9.932** | 8.351 |

Adding activation-aware Gram calibration ($H = E[x_b^\top x_b]$ on 128 × 2048 WikiText-2 train tokens), following output-aware scale searches (Zhao et al., 2026; Ben David et al., 2026), cuts NVFP4 perplexity by −0.310 [−0.341, −0.280] on Qwen3-1.7B (to 10.025; diagonal 10.013) and by −0.104 [−0.121, −0.088] on Qwen3-4B (to 8.325; diagonal 8.341), overtaking uncalibrated 8-wide RTN. When the same 8 × 8 block-Gram objective chooses the 8-wide row base and integer multipliers, however, the comparison splits 1–1: on Qwen3-1.7B, 8-wide act-gram drops by −0.333 [−0.368, −0.301] to 9.932 and beats NVFP4 act-gram by −0.093 [−0.112, −0.075] (and NVFP4 act-diag by −0.081 [−0.099, −0.064]); on Qwen3-4B, 8-wide improves modestly to 8.351 (−0.014 [−0.028, −0.000]) and trails NVFP4 act-gram by +0.027 [+0.011, +0.043], reflecting shared-row-scale coupling across channels when rounding without GPTQ column compensation.

**Diagnosing the 1.36× layer-error gap, multi-octave bases, and folded SmoothQuant.** Evaluating every third layer of Qwen3-1.7B against oracle block scales (results/56_k1_diag_136x.csv) confirms that 16-wide RTN matches oracle *weight* MSE (0.996×) yet has 1.354× higher weighted output MSE (0.00736 vs. 0.00543). By projection, mlp.down_proj accounts for 94.3% of the total excess tr(∆$WH$∆$W^\top$)—dominated by final layer 27 mlp.down_proj (1.498×)—where unmodeled activation spikes amplify tiny weight-scale differences; minimizing block-Gram error reduces down_proj excess from 1.477× to 0.107× (0.278× overall). Next, widening the 8-wide act-gram row-base search from 1 to 2–3 downward octaves saturates immediately (9.932 → 9.934 → 9.932 on 1.7B; 8.348 → 8.348 → 8.345 on 4B, intervals including zero; Table 19), confirming that single-octave clipping is not the bottleneck. Instead, folding diagonal per-channel SmoothQuant (Xiao et al., 2023) ($\alpha = 0.5$) offline into preceding RMSNorm weights and up/gate projections leaves BF16 unchanged within 0.002 perplexity at zero inference FLOPs/latency, cuts pure W16A8 activation loss (−0.145 on 1.7B, −0.117 on 4B, −0.015 on SmolLM3), and preserves block structure. Paired with folded SmoothQuant, calibrated 8-wide act-gram flips Qwen3-4B (−0.049 [−0.062, −0.036]) and beats calibrated NVFP4 on all three dense models (9.768 vs. 9.802, −0.034 [−0.048, −0.019] on 1.7B; 8.167 vs. 8.216 on 4B; 8.191 vs. 8.202, −0.011 [−0.022, −0.001] on SmolLM3) as well as unfolded W4A16 NVFP4 (−0.470, −0.095, and −0.097, all intervals excluding zero). SmoothQuant+RTN alone also beats SmoothQuant+NVFP4 search on all four dense models, including Mistral-7B-v0.3 (5.430 vs. 5.439, −0.009 [−0.014, −0.004], surpassing W4A16 NVFP4 at 5.451). On Qwen3-1.7B RTN, $\alpha = 0.7$ (9.900) improves slightly over $\alpha = 0.5$ (9.908) and $\alpha = 0.3$ (10.048), while smoothing down_proj alone recovers 10.051 (> 59% of the total RTN gain).

Table 19: Multi-octave row-base search and zero-overhead folded SmoothQuant ($\alpha = 0.5$) across dense models (WikiText-2 test perplexity over 141–163 windows of 2048 tokens; results/56_k1_hypotheses.csv, 56_bootstrap_k1.csv, and 57_mistral7b_ppl.csv). All SmoothQuant scales fold offline with zero runtime overhead.

| Method / calibration | Acts | Qwen3-1.7B | Qwen3-4B | SmolLM3-3B | Mistral-7B |
|---|---|---|---|---|---|
| *Multi-octave row-base search (block-Gram act-gram, 128 × 2048 WikiText-2 train)* | | | | | |
| NVFP4 act-gram | INT8 | 10.019 | **8.328** | – | – |
| 8-wide act-gram, 1 octave | INT8 | 9.932 | 8.348 | – | – |
| 8-wide act-gram, 2 octaves | INT8 | 9.934 | 8.348 | – | – |
| 8-wide act-gram, 3 octaves | INT8 | **9.932** | 8.345 | – | – |
| *Zero-overhead folded SmoothQuant ($\alpha = 0.5$; folded into preceding norm / up projections)* | | | | | |
| BF16 (orig / SmoothQuant) | BF16 | 9.396 / 9.396 | 7.898 / 7.900 | 7.906 / 7.907 | 5.318 / 5.319 |
| BF16 weights W16A8 (orig → SQ) | INT8 | 9.638 → 9.493 | 8.123 → 8.006 | 7.994 → 7.979 | – |
| NVFP4 W4A16 (unfolded ref.) | BF16 | 10.239 | 8.262 | 8.287 | 5.451 |
| 8-wide RTN (unfolded) | INT8 | 10.269 | 8.372 | 8.248 | 5.480 |
| NVFP4 search + SmoothQuant | INT8 | 9.956 | 8.291 | 8.272 | 5.439 |
| **8-wide RTN + SmoothQuant** | INT8 | **9.908** | **8.254** | **8.209** | **5.430** |
| NVFP4 act-gram + SmoothQuant | INT8 | 9.802 | 8.216 | 8.202 | – |
| **8-wide act-gram + SmoothQuant** | INT8 | **9.768** | **8.167** | **8.191** | – |

**Why rotations help INT8 activations.** Symmetric per-token INT8 sets one step from the token’s largest coordinate. Real activations contain single-coordinate spikes: one down-projection input has a coordinate of 14400 in a block whose other coordinates are below 1. The following bound shows how far a rotation can reduce that step.

**Proposition 4** (Rotated INT8 step). *Let $x \in \mathbb{R}^n$ have blocks $x_1, \ldots, x_B$ of width $b$, a power of two, and let $M = \max_j \lVert x_j \rVert_2$. Let $R = (H_b \oplus \cdots \oplus H_b)D$, with $H_b$ the normalized Hadamard matrix and $D$ a diagonal of independent uniform random signs, and let $\Delta(z) = \lVert z \rVert_\infty/127$ be the INT8 step of $z$. Then $\lVert Rx \rVert_\infty \ge M/\sqrt{b}$ always, and for $\delta \in (0, 1)$, with probability at least $1 - \delta$ over $D$,*

$$\lVert Rx \rVert_\infty \le M\sqrt{2\ln(2n/\delta)/b}.$$

*Hence a rotation divides the step by at most $\sqrt{b}$. If the rounding error of $z$ has mean zero and covariance $\Delta(z)^2 I/12$, then for any $W$, with $Rx$ multiplied by $WR^\top$ so that the exact product is unchanged, the expected squared output error is $\lVert W \rVert_F^2 \Delta(Rx)^2/12$, so the rotation divides it by $(\lVert x \rVert_\infty/\lVert Rx \rVert_\infty)^2 \le b$.*

*Proof.* A coordinate of $Rx$ in block $j$ is $b^{-1/2} \sum_k \pm s_k x_{jk}$ with independent signs $s_k$. Hoeffding’s inequality gives probability at most $2\exp(-t^2/(2\lVert x_j \rVert_2^2)) \le \delta/n$ that the sum exceeds $t = M\sqrt{2\ln(2n/\delta)}$; take the union over $n$ coordinates. For the lower bound, $R$ is orthogonal, so $\lVert x_j \rVert_2 = \lVert (Rx)_j \rVert_2 \le \sqrt{b}\lVert Rx \rVert_\infty$. Since $\lVert x \rVert_\infty \le M$, the step falls by at most $\sqrt{b}$. For the output error, $E\lVert WR^\top e \rVert_2^2 = \Delta^2 \lVert WR^\top \rVert_F^2/12 = \Delta^2 \lVert W \rVert_F^2/12$.

A block with one spike reaches the lower bound, which is the best case. The high-probability bound guarantees a gain only when $b > 2\ln(2n/\delta)$ in that case, about 26 for $n = 2048$, $\delta = 0.01$, and it is loose in practice: on 4096 sampled tokens per layer of each of the three models with BF16 weights, $\lVert Rx \rVert_\infty$ averages 1.25–2.72 times the lower bound, against an upper limit of about 5.1, and no token exceeds that limit. About 0.002% of tokens at $b = 8$ fall slightly below the lower bound in float32; the six we recomputed in float64 satisfy it.

The white-noise model predicts each layer’s measured output error to within 0.2% in the median layer. It fails in a few layers, by more than 10% in 10–15 layers without rotation and 2–4 at $b = 32$, out of 196–252, carrying at most 13% and 4% of the summed relative error. The largest misses are down-projections, where the predicted error is far too high, consistent with rare tokens whose step exceeds nearly every coordinate, so that the error is the coordinate itself; there $|e_i| \le \min(|x_i|, \Delta/2)$ is the bound that applies. We did not explain the misses in the other direction (down to a factor of 0.10).

Table 20 compares the measured output-error gain with the gain in the perplexity gap to BF16, $\ln(\mathrm{ppl}_0/\mathrm{ppl}_{\mathrm{BF16}})/\ln(\mathrm{ppl}_b/\mathrm{ppl}_{\mathrm{BF16}})$, with BF16 weights. Predictions for $b \ne 32$ were written before those runs. Rotation without INT8 stays within 0.004 of BF16 at every $b$, so the rotation adds no measurable noise of its own. The gains rise with $b$, apart from one small reversal on SmolLM3, and Qwen3-4B’s flatter curve appears in both, but this is an empirical trend and not a consequence of the proposition: across the 15 cells the perplexity gain is 0.46–1.47 times the error gain. On Qwen3-1.7B at $b \le 32$, perplexity improves roughly half as much as single-layer output MSE predicts; applying INT8 to one kind at a time sums to 96% of the full gap with down-projections carrying 62%, and down-projections alone show the same ratio (gain 5.6 against an error gain of 14.6 at $b = 32$), pointing to cross-layer error interactions beyond single-layer MSE.

Table 20: Rotation gains with BF16 weights and INT8 activations (fake quantization; output error on 4096 sampled tokens per layer of a clean forward pass, summed relative error over layers; perplexity on WikiText-2 test). Crest factor$^2$ is $n\lVert x \rVert_\infty^2/\lVert x \rVert_2^2$, mean over tokens and layers.

| Model | Crest factor$^2$ $b=0$ | 32 | Output-error gain, block $b$ 8 | 16 | 32 | 64 | 128 | Perplexity-gap gain, block $b$ 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 404 | 29 | 5.5 | 8.6 | 12.8 | 16.4 | 19.0 | 2.6 | 4.0 | 6.1 | 9.4 | 19.7 |
| Qwen3-4B | 507 | 100 | 3.2 | 4.4 | 5.0 | 5.7 | 7.7 | 2.7 | 4.2 | 4.3 | 5.0 | 8.0 |
| SmolLM3 | 210 | 23 | 4.6 | 6.4 | 8.1 | 9.3 | 10.1 | 6.3 | 9.4 | 8.8 | 12.5 | 14.8 |

**Where the activation loss enters, and an outlier bypass.** Table 21 quantizes activations at one class of sites at a time (BF16 weights) and then keeps the $k$ largest-magnitude inputs of every token in float at every site, quantizing the rest to INT8 with a scale taken from the rest. Unlike a rotation, this leaves the weight basis alone, so it composes with round-to-nearest weights; in a kernel it is a rank-$k$ float correction per token, which we have not implemented.

Table 21: WikiText-2 perplexity, fake quantization (146 windows). Top: INT8 activations at the input of one class of linear layers only, BF16 weights. Bottom: INT8 activations everywhere with the $k$ largest $|x|$ of each token in float. Rotation and GPTQ rows from Table 17. results/24_ppl.csv, 37_ppl_dense.csv.

| | Qwen3-1.7B | Qwen3-4B |
|---|---|---|
| BF16 | 9.40 | 7.90 |
| INT8 at q / k / v / o only | 9.40–9.41 | 7.90–7.91 |
| INT8 at gate / up only | 9.42 / 9.43 | 7.94 / 7.93 |
| INT8 at down only | 9.55 | 8.02 |
| INT8 everywhere | 9.64 | 8.13 |
| $k = 1 / 2 / 4$ in float | 9.54 / 9.47 / 9.44 | 8.00 / 7.95 / 7.93 |
| block rotation ($b = 32$) | 9.44 | 7.95 |
| 8-wide weights, INT8 everywhere | 10.27 | 8.37 |
| $k = 2 / 4$ in float | 10.11 / **10.07** | 8.22 / **8.20** |
| GPTQ | 10.08 | 8.23 |
| GPTQ + rotation | 9.61 | 8.04 |

## K THE INTEGER-EXACT FORMATS ON THE KERNELS

Table 22: SC-MXFP4 and the 16-wide and 8-wide integer-multiplier formats on the same INT8 kernels (Qwen3-1.7B, M5 Max, macOS 27.2, the two sessions of Table 3, mean, all four systems in each; prefill at 512 and 2048 tokens in the burst regime, at 8192 in the sustained regime; decode in one process per format with MLX MXFP4 and SC-MXFP4, whose values are the mean of the two; Table 3 reports a separate decode session). Perplexity: WikiText-2, W4A8, measured on the kernels; NVFP4 is fake-quantized (it has no exact INT8 execution; ∗with scale search 10.34). Tasks: mean zero-shot accuracy over six lm-evaluation-harness tasks, on the kernels. bits/w: average over this model’s quantized matrices.

| | bits/w | PPL | Tasks mean | Prefill TTFT (ms) 512 | 2048 | 8192 | Decode tok/s |
|---|---|---|---|---|---|---|---|
| MLX MXFP4 (W4A16) | 4.25 | – | 61.8 | 31.4 | 121.0 | 682.3 | 364 |
| NVFP4 (W4A8, fake quant)∗ | 4.50 | 10.51 | – | – | – | – | – |
| SC-MXFP4 (W4A8) | 4.08 | 10.99 | 61.9 | 21.9 | 70.5 | 406.0 | 356 |
| 16-wide, $m \le 10$ (W4A8) | 4.26 | 10.39 | 62.7 | 22.2 | 70.6 | 397.4 | 342 |
| **8-wide, $m \le 10$ (W4A8)** | 4.51 | **10.27** | **63.5** | 22.3 | 70.7 | **397.2** | 340 |

The kernels never assume MXFP4: they read a weight as a 4-bit code times an integer block multiplier from a table, times one FP32 scale per row. Switching to 16-wide blocks with multipliers 1, . . . , 10 (4-bit block codes, 4.26 bits per weight; $|q| \le 120$) therefore changes only the packer. On Qwen3-1.7B the packed weights equal the fake-quantized ones, all integer accumulations are exact, decode is bit-identical to prefill, and WikiText-2 perplexity on the kernels is 10.387 (reference 10.394) versus 10.985 for SC-MXFP4 and 10.508 for NVFP4 at the same INT8 activations, which removes 38% of SC-MXFP4’s perplexity loss. Speed is unchanged: in the two sessions of Table 3, prefill takes 22.2, 70.6 and 397 ms at 512, 2048 and 8192 tokens (SC-MXFP4: 21.9, 70.5, 406; MLX MXFP4: 31.4, 121.0, 682), i.e. 1.42–1.72× faster than MLX MXFP4, and decode runs at 342 vs. 355 tokens/s (MLX: 361 in the same process; Table 22 reports the two-process means). On the 125B MoE of §7 the prefill gain stays (1.20–1.34× vs. 1.22–1.35× for SC-MXFP4) and decode runs at 1.01× MLX’s speed (Table 26). Zero-shot accuracy on the kernels rises to a mean of 62.7 over six tasks (SC-MXFP4: 61.9; MLX MXFP4 W4A16 on the same matrices: 61.8; BF16: 64.5), with significant gains on LAMBADA (+2.4) and HellaSwag (+1.4) (paired, McNemar $p < 10^{-4}$) and no task worse by more than its standard error; the format needs no calibration data.

The 8-wide format ($B = 8$, 4-bit block codes, 4.51 bits per weight) was run the same way on macOS 27.2 (e2e/queue_format.sh): all 1,409,286,144 weights equal the fake-quantized ones, the integer accumulations checked are exact, and none of 9.7M decode logits differs from one-token-at-a-time prefill. Perplexity on the kernels is 10.271 against 10.268 for fake quantization, and a few activation codes differ between the kernels’ and the reference’s quantizer (rounding ties). In the same two sessions, prefill takes 22.3, 70.7 and 397 ms at 512, 2048 and 8192 tokens, and decode runs at 340 vs. 357 (SC-MXFP4) and 367 tokens/s (MLX MXFP4) in one process. Zero-shot accuracy reaches 73.0, 44.8, 65.2, 74.6, 63.4 and 60.2 on the six tasks of Table 2 (mean 63.5).

## L ZERO-SHOT PAIRED TESTS AND KL DIVERGENCE FROM BF16

Zero-shot (Table 2), paired over the same examples (mean over the six tasks, bootstrap 95% intervals). On Qwen3-1.7B the 8-wide format is ahead of MXFP4 W4A16 by 1.8 [1.1, 2.4], of the 16-wide format by 0.9 [0.2, 1.5] and of MLX’s default conversion by 2.9 [2.2, 3.6], and 1.0 [0.4, 1.6] below BF16; without LAMBADA its lead over MXFP4 W4A16 is +0.5 [−0.2, 1.3]. On Qwen3.5-35B-A3B it is 0.9 [0.3, 1.6] below MXFP4 W4A16, tied with the 16-wide format (−0.4 [−0.9, 0.2]) and MLX’s default conversion (−0.6 [−1.3, 0.1]) and 1.7 [1.2, 2.3] below BF16. Its gap to SC-MXFP4 and MXFP4 W4A16 there is concentrated in the two ARC tasks (ARC-Challenge −2.8 and −2.2, ARC-Easy −0.9 and −1.2); on the other four tasks it is −0.15 and −0.55, with intervals that include zero. On both ARC tasks the other 4-bit systems shift the margin between the gold answer and the distractors above BF16’s and the 8-wide format slightly below it, on both models.

Table 23: Per-token KL divergence of each deployed system’s next-token distribution from BF16’s, and the share of tokens whose top-1 prediction differs from BF16’s (%), on the LAMBADA test passages (outside WikiText), first 32 windows of 2048 tokens; the systems of Table 2, every W4A8 pass on our kernels. BF16 against itself gives 0.

| | Qwen3-1.7B KL | top-1 | Qwen3.5-35B-A3B KL | top-1 |
|---|---|---|---|---|
| MXFP4 W4A16 (default) | 0.399 | 42.0 | 0.079 | 18.3 |
| MXFP4 W4A16 | 0.199 | 28.2 | 0.046 | 12.6 |
| W4A8, SC-MXFP4 | 0.188 | 28.2 | 0.049 | 13.2 |
| W4A8, 16-wide | 0.123 | 22.2 | 0.032 | 10.5 |
| **W4A8, 8-wide** | **0.110** | **22.1** | **0.029** | **10.0** |

The 8-wide format’s KL is 41–45% below SC-MXFP4’s and MXFP4 W4A16’s on Qwen3-1.7B and 36–40% on Qwen3.5-35B-A3B. Paired over the 32 windows (bootstrap 95% intervals), its KL is below the 16-wide format’s by 0.0133 [0.0123, 0.0143] on Qwen3-1.7B and 0.0026 [0.0020, 0.0032] on Qwen3.5-35B-A3B, and below SC-MXFP4’s by 0.079 and 0.020. On Qwen3.5-35B-A3B SC-MXFP4 is slightly further from BF16 than MLX MXFP4 on the same matrices (0.049 vs. 0.046), the reverse of Qwen3-1.7B.

## M SPREAD STATISTICS

On Qwen3-4B (2.1% of rows violating), violations concentrate in down_proj (9.0% of its rows; 82% of those caused by a near-zero block, i.e. dead intermediate channels) and gate_proj (3.6%; all but one caused by an outlier block, i.e. outlier input channels), and stay below 1.3% elsewhere.

Figure 4: Block-exponent spread per weight row. Spread above 3 (shaded) needs an exponent adjustment. Logarithmic axis; its bottom tick marks 0 (no rows).

For reference, on the seven smaller models the relative weight MSE of NVFP4 is 8.99–9.02 × 10$^{-3}$ and of MLX’s affine INT4 (group 64) 8.19–8.43 × 10$^{-3}$, against 12.5–12.8 × 10$^{-3}$ for MXFP4 and SC-MXFP4 (Table 24). On Qwen3.5-35B-A3B, 1.1% of routed-expert gate/up rows are numerically dead ($|w| \approx 10^{-38}$); their row scale is a float32 subnormal that the GPU flushes to zero, so they contribute exactly 0 instead of ∼10$^{-37}$, far below BF16 resolution.

Table 24: Rows whose block exponents (MXFP4 with exponent search) span at most 3 over the whole row, and relative weight MSE (×10$^3$) before and after enforcing the constraint, over all transformer-block linear layers. †Every W4A8 matrix of the FP8 checkpoint (95.4M rows; 73,728 of the 74,028 matrices are routed experts), with the FP8 experts decoded exactly.

| Model | Matrices | $s_n \le 3$ | Max $s_n$ | MSE, MXFP4 → SC |
|---|---|---|---|---|
| Qwen3-0.6B | 196 | 99.8% | 6 | 12.70 → 12.70 |
| Qwen3-1.7B | 196 | 99.7% | 6 | 12.72 → 12.72 |
| Qwen3-4B | 252 | 97.9% | 8 | 12.74 → 12.74 |
| SmolLM3-3B | 252 | 99.7% | 8 | 12.65 → 12.66 |
| Mistral-7B-v0.3 | 224 | 99.5% | 7 | 12.77 → 12.77 |
| OLMoE-1B-7B (MoE) | 3136 | 99.9% | 8 | 12.53 → 12.53 |
| Qwen3.5-35B-A3B (MoE) | 30970 | 99.97% | 7 | 12.71 → 12.71 |
| Qwen3.8-Flash-Next (MoE)† | 74028 | 99.93% | 9 | 12.83 → 12.84 |

## N COMPARISON WITH LLAMA.CPP’S 4-BIT TYPES

Table 25 compares llama.cpp’s 4-bit types with ours under one perplexity protocol. llama.cpp’s Q4_K_M (a k-quant that keeps some tensors at 6 bits) and IQ4_XS (non-uniform 4-bit levels with a 6-bit scale per 32 weights; IQ4_KS, the type closest to our format family, is only in the ik_llama.cpp fork) are quantized from the BF16 GGUFs without an importance matrix, like every format in this paper, and scored with llama-perplexity, which splits the text into disjoint 2048-token windows and scores only the second half of each. We score our fake-quantized formats the same way (same text, windows and scored tokens); our BF16 is within 0.11% of llama.cpp’s on all three models, so each format’s change against its own BF16 compares across the two. The coverage still differs: llama.cpp’s types also quantize the token embedding (4–6 bits; MXFP4_MOE: 8) and keep the output layer at 6–8 bits, Q4_K_M and IQ4_XS keep some attention and FFN matrices at 5–6 bits, and MXFP4_MOE keeps every matrix outside the routed experts at 8 bits, whereas ours quantize every attention and MLP matrix to 4 bits and keep the embedding and output layer in BF16.

Table 25: llama.cpp’s 4-bit types and ours, scored the same way: llama-perplexity’s protocol on the WikiText-2 test set (disjoint 2048-token windows, second half of each scored; not comparable with Table 1), each against its own BF16. llama.cpp: commit f74e2fa, Metal. Ours: fake-quantized as in Table 1 (W4A8 is what our kernels compute), about 4.1 (SC-MXFP4) and 4.3 (16-wide) bits per weight in the quantized matrices, embedding and output layer in BF16. Speed: relative to Q4_0 in the same session, prefill at 512, 2048 and 8192 tokens (OLMoE: 4096; the faster of two batch sizes) and decode at a 512-token context; MXFP4_MOE’s speed is in Table 3. – = not run or not applicable.

| | Qwen3-1.7B | OLMoE-1B-7B | Qwen3.5-35B-A3B |
|---|---|---|---|
| *BF16 perplexity, llama.cpp / ours* | | | |
| BF16 | 8.436 / 8.445 | 6.724 / 6.727 | 5.131 / 5.133 |
| *llama.cpp: change against its BF16 (bits per weight of the file)* | | | |
| Q4_0 | +14.9% (4.90) | +4.3% (4.54) | +3.2% (4.55) |
| Q4_K_M | +4.8% (5.15) | +2.2% (4.87) | +1.9% (4.89) |
| IQ4_XS | +8.9% (4.73) | +2.7% (4.34) | +1.7% (4.37) |
| MXFP4_MOE | – | +4.2% (4.55) | +1.8% (4.57) |
| *Ours: change against our BF16* | | | |
| SC-MXFP4 W4A16 | +13.1% | +6.9% | +4.9% |
| SC-MXFP4 W4A8 | +15.9% | +8.3% | +5.6% |
| 16-block, $m \le 10$ W4A16 | +7.7% | +3.8% | – |
| 16-block, $m \le 10$ W4A8 | +10.4% | +5.1% | – |
| *llama.cpp speed relative to Q4_0: prefill (range over lengths) / decode* | | | |
| Q4_K_M | 0.90–0.95 / 0.95 | 0.87–0.89 / 0.96 | 0.91–0.92 / 0.89 |
| IQ4_XS | 0.82–0.96 / 0.98 | 0.84–0.90 / 1.00 | 0.92 / 0.92 |

With 16-bit activations, as llama.cpp’s Metal kernels compute, SC-MXFP4 loses slightly less than Q4_0 on the dense Qwen3-1.7B (13.1 vs. 14.9%) but more than every llama.cpp type on the two MoEs (6.9 and 4.9% against 1.7–4.3%), consistent with standard MXFP4’s power-of-two block scales being coarser than Q4_0’s 16-bit ones and with MXFP4_MOE keeping attention at 8 bits. The integer-exact 16-wide format loses less than Q4_0 on both models where we ran it, less than IQ4_XS on Qwen3-1.7B and less than MXFP4_MOE on OLMoE, with every attention matrix at 4 bits; Q4_K_M, at about 5 bits per weight, is more accurate than our formats throughout. INT8 activations, which our kernels use, add 0.7–2.8 points. Q4_K_M and IQ4_XS prefill more slowly than Q4_0, so the prefill speedups over llama.cpp in Table 3, which use Q4_0, are the smallest over any of its 4-bit types we measured: its MXFP4_MOE type is 11–29% slower than Q4_0 on the two MoEs, its Q4_K_M and IQ4_XS prefill at 0.82–0.96× Q4_0’s speed, and every prefill ratio against Q4_0 is at least 1.14×.

## O QWEN3.8-FLASH-NEXT: SPEED DETAILS AND CONCURRENT KERNELS

**Accuracy details.** KL divergence from the FP8 model with only the routed experts quantized (32 windows; 16-bit / INT8 activations): 0.0534 / 0.0557 for the 16-wide format, 0.0539 / 0.0553 for NVFP4 with scale search, 0.0610 / 0.0628 for affine INT4, 0.0796 / 0.0802 for SC-MXFP4 and 0.0931 / 0.0940 for MXFP4 with the OCP rule, the format with the lowest perplexity. The rate of tokens whose top-1 prediction changes orders them the same way, with the 16-wide format and NVFP4 within 0.2 points (7.7–7.9%). Quantizing the dense projections as well triples the divergence (0.177 for the 16-wide format); the public NVFP4 and FP8 releases leave them at higher precision. SC-MXFP4 is more accurate than MXFP4 as MLX quantizes it, because exponent search matters more than the spread constraint. Of the expert rows, 0.004–0.087% violate the spread condition (the expert down projections have only 20 blocks per row). With SC-MXFP4 weights, INT8 activations change nothing measurable on GSM8K (McNemar $p = 0.87$, against MLX’s kernels on the same weights) whereas the weight quantizer does ($p = 0.010$); the 16-wide format solves more problems than SC-MXFP4 ($p = 0.001$). With the 8-wide format (whose pack is within 0.3% of the reference on 8 windows), our system solves 95.30 ± 0.58% of GSM8K, significantly beating MLX’s MXFP4 ($p < 10^{-9}$) and SC-MXFP4 ($p = 1.0 \times 10^{-4}$), and numerically edging 16-wide (+0.46 points, $p = 0.43$).

Table 26: Qwen3.8-Flash-Next on an M5 Max, macOS 27.2: time to first token (ms) and batch-1 decode (tokens/s) on exactly the same matrices. Two sessions per system (one process per system and session), each after a 5 min pause, mean. Across the two sessions our prefill times agree within 2.4% and MLX’s within 8%; decode was faster in the second session for every system (MLX 39.7 and 43.0 tokens/s, ours by 3–6%). ∗Dense projections decode with MLX’s W4A16 GEMV on the same bytes, experts with ours; the 16-wide and 8-wide rows are all ours.

| | 512 | 2048 | 8192 | decode |
|---|---|---|---|---|
| MLX MXFP4 (W4A16) | 335 | 1077 | 4919 | 41.4 |
| **W4A8, SC-MXFP4 (ours)** | **248** | **825** | **4049** | 42.6∗ |
| W4A8, 16-wide (ours) | 250 | 847 | 4104 | 41.8 |
| W4A8, 8-wide (ours) | 253 | 840 | 4183 | 40.4 |
| SC-MXFP4 vs. MLX | 1.35× | 1.30× | 1.22× | 1.03×∗ |
| 16-wide vs. MLX | 1.34× | 1.27× | 1.20× | 1.01× |
| 8-wide vs. MLX | 1.32× | 1.28× | 1.18× | 0.98× |

**Speed.** Table 26 details the 125B timings. In isolation our MoE blocks (router, routed and shared experts) at this model’s shapes, where an expert sees only 10, 40 or 160 rows of a 512-, 2048- or 8192-token prompt, are 1.33–1.65× faster than MLX’s (random weights, chained calls). End to end the gain is 1.22–1.35× (SC-MXFP4): at 2048 tokens the difference (251 ms) is mostly the experts’ difference (48×4.6 ms), and about 0.5 s of each prefill is work outside the W4A8 matrices that both systems share (the DeltaNet recurrence, attention, 96 residual-stream mixers, the n-gram lookup on the host), a larger share at 8192 tokens. MLX’s affine INT4 (68.6 GiB) is no faster than its MXFP4: in earlier sessions its prefill is within about 2% and its decode within 1%. At batch 1 decode is different: every weight is read once for one multiply-add (over 1.3 GB of expert weights per token), so a step is bound by streaming weights and by per-kernel latency, and INT8 arithmetic gives no gain.

**Expert layout.** Building the expert tensors by fancy indexing leaves the interleaved gate|up block codes and row scales in a strided layout, and a Metal kernel call copies a non-contiguous input whole: about 13 MB (SC-MXFP4) or 52 MB (16-wide, four times the block-code bytes) for each of the model’s 48 gate|up calls. Values are unaffected. In a per-step profile (macOS 27.2, three sessions per row, medians) the expert GEMVs take 12.4 ms (SC-MXFP4) and 21.1 ms (16-wide) with the strided layout and 8.8 and 8.2 ms when contiguous; the full step goes from 29.4 to 25.6 ms and from 38.3 to 24.0 ms. Every timing in this paper uses the contiguous layout, which raised Qwen3.5-35B-A3B decode from 0.90× to 0.99×. Perplexity on the kernels is the same with either layout (2.511 over 8 windows for 16-wide, 6.052 for SC-MXFP4 on Qwen3.5). Sessions started soon after another process freed 60+ GB ran up to 1.6× slow in prefill, so Table 26 uses a 5 min pause before each session.

**GSM8K details.** Lenient answer extraction gives 92.95% for our W4A8 system on SC-MXFP4, 93.40% for MLX’s W4A16 kernels on the same weights, 92.42% on MLX’s own MXFP4, 95.15% for the 16-wide format and 95.45% for the 8-wide format. Paired (strict match): W4A8 vs. W4A16 on SC-MXFP4, 17 vs. 19 problems solved by only one of the two ($p = 0.87$; same answer on 1261 of 1319); SC-MXFP4 vs. MLX’s MXFP4, both W4A16, 52 vs. 28 ($p = 0.010$; lenient $p = 0.15$); 16-wide vs. SC-MXFP4, 52 vs. 23 ($p = 0.001$), vs. MLX’s MXFP4, 70 vs. 19 ($p < 10^{-4}$); 8-wide vs. MLX’s MXFP4, 73 vs. 16 ($p < 10^{-9}$; lenient 60 vs. 20, $p < 10^{-5}$), vs. SC-MXFP4 W4A8, 57 vs. 22 ($p = 1.0 \times 10^{-4}$), vs. 16-wide, 23 vs. 17 ($p = 0.43$, same answer on 1272 of 1319). All with the model’s Metal DeltaNet kernel. Over the first 8 windows, perplexity on our kernels is 2.633 against 2.638 for the reference with BF16 rounding, and 2.511 against 2.521 for the 16-wide format (reference DeltaNet recurrence; with the Metal kernel, 2.647 against 2.640 and 2.511 against 2.514).

**Against concurrent INT8 kernels.** oMLX’s INT8-activation kernels (oMLX contributors, 2026a) (release 0.7.1rc1, the same MLX version) multiply MLX’s affine INT4 weights against INT8 activations and correct every 64-element group. At this model’s shapes (random weights, chained calls), our dense projections run at 0.89–1.11× their speed at 512 tokens and 1.07–1.24× at 2048–8192 tokens; for the routed experts their gate/up kernel, which decodes weights directly into the matrix unit’s register fragments, is faster than our grouped GEMMs, which stage them in threadgroup memory, although their down projection stays in W4A16 (ours: 0.94, 0.86 and 0.76× their speed at 512, 2048 and 8192 tokens). The per-group correction therefore costs well-engineered kernels little; what the integer-exact formats add is accuracy (with INT8 activations affine INT4 loses +2.1% on the routed experts, ours at most +0.2%, Table 4), exactness, and, for SC-MXFP4, compatibility with standard MXFP4 files, and register-level decoding is an optimization our kernels can adopt. We did not run oMLX end to end: its checkpoint for this model keeps the n-gram table in memory (30 GB at 4 bits), which with the weights would take about 120 GB of the 128 GB.

## P FULL RELATED WORK

**W4A8 and integer scales.** Foundational 8- and 4-bit LLM quantization methods mitigate activation outliers via mixed-precision decomposition (Dettmers et al., 2022) and preserve salient weight channels or normal distributions for W4A16 execution (Lin et al., 2024; Dettmers et al., 2023; Frantar et al., 2025). VS-Quant (Dai et al., 2021) introduced a coarse float scale times small integer per-vector scales, the structure of llama.cpp’s k-quants and of IQ4_KS (a float row scale, 7-bit integer block scales and an INT8 codebook at 4.25 bits) (Gerganov et al., 2023; Kawrakow, 2024); its block scales times its codebook exceed the INT8 range, so its kernels scale each block’s partial sum. QServe (Lin et al., 2025) and DGQ (Zhang et al., 2023) bound INT4 codes times integer group scales so that the weights are INT8 operands of one GEMM; QQQ (Zhang et al., 2024) and Integer Scale (Li et al., 2024) apply amplified integer group scales to partial sums. Cross-vendor INT8 matrix units on NVIDIA Ampere/Ada (NVIDIA Corporation, 2020; 2022), AMD CDNA (Advanced Micro Devices, Inc., 2023), Intel AMX (Intel Corporation, 2024), Arm SME (Remke & Breuer, 2024), and Apple M5 motivate targeting unmodified INT8 GEMMs. Our format family (§3.1) is the INT8-closed instance of this structure with the FP4 codebook instead of INT4, which is where its accuracy comes from (Table 5).

**FP4 weights on integer hardware.** That doubled E2M1 values are integers is used by llama.cpp’s MXFP4 and NVFP4 kernels (an INT8 lookup table, dot products against INT8 activations), by a CPU W4A8 MXFP4 kernel in ML-SpecQD, by BlockDialect mixed-format execution (Jang & Tambe, 2025), and by an open vLLM GEMV for AMD GPUs that reads MXFP4 checkpoints unchanged; all apply the E8M0 scale to each 32-element block’s partial sum (ggml-org, 2025; Georganas et al., 2025; vLLM contributors, 2026); in the other direction, FP64 GEMMs have been emulated on FP4 tensor cores with integer limbs held in E2M1 (Hayashi et al., 2026). ZeroQuant-FP constrains group scales to powers of two so that casting FP4 to FP8 is a shift (Wu et al., 2023), shared microexponents confine sub-block exponents to a window (Rouhani et al., 2023a), and AdaMX reports that over 90% of output channels have block exponents within a range of three, which its accelerator exploits with a per-channel bias (Luo et al., 2026a). We give the exact row-level condition under which every per-block scale folds into INT8 operands, the quantizer and bound that enforce it, and the consequence that a standard MXFP4 layer is one INT8 GEMM with one rescale per output.

**FP4 formats and accuracy.** MX formats (Open Compute Project, 2023; Rouhani et al., 2023b) and NVFP4 (NVIDIA, 2025) target native FP4 hardware. MR-GPTQ (Egiazarian et al., 2026) combines block rotations with GPTQ to bring MXFP4 close to NVFP4, Four Over Six (Cook et al., 2025) chooses NVFP4 block scales adaptively on existing hardware, and recent scale-search and smoothing methods (Gupta et al., 2026; Lin & Wan, 2026; Zhao et al., 2026; Ben David et al., 2026) optimize block scales directly against layer-output Hessian error; Chhugani et al. (2026) add a fractional 128-element partial-sum scale for MXFP4, trading partial-sum work for range. By contrast, M2XFP (Hu et al., 2026), NxFP (Lo et al., 2024), HiFloat4 (Luo et al., 2026b), MixFP4 (Zou et al., 2026), IF4 (Cook et al., 2026), and AdaMX (Luo et al., 2026a) refine block scales or element formats for new hardware rather than integer matrix units; INT v.s. FP (Chen et al., 2025) and ARCQuant (Meng et al., 2026) compare formats under direct casting. Like the round-to-nearest ablations of MR-GPTQ and INT v.s. FP, we find that block rotations do not help E2M1 formats or NVFP4 without GPTQ, and extend this to W4A8; with GPTQ they help every format we tested, in simulation (Appendix J). Rotations (Ashkboos et al., 2024; Liu et al., 2025), smoothing (Xiao et al., 2023), and GPTQ (Frantar et al., 2023) remain compatible with SC-MXFP4. MoE-specific methods—low-rank expert compensators (Huang et al., 2025), expert-balanced calibration (Hu et al., 2025), mixed-precision routing/expert allocation (Duanmu et al., 2025), and compressed-space attention (Lui et al., 2026)—complement our finding (§4, §7) that MoE dense projections hold most of the quantization error and decode bytes, while calibration-free Sinkhorn normalization (Müller et al., 2025) improves base weight conditioning orthogonally.

**LLM inference on Apple Silicon.** MLX (Hannun et al., 2023) and llama.cpp’s Metal backend (Gerganov et al., 2023) dequantize 4-bit weights to 16 bits inside their kernels. BaseRT (Waschkowski et al., 2026) routes prefill GEMMs through the M5 Neural Accelerators with 4- and 8-bit weights but does not report operand types or activation quantization, and its engine is distributed as a binary (Rathnayaka et al., 2026). Concurrently with this work, the open-source projects oMLX (oMLX contributors, 2026a) and scratchy (scratchy contributors, 2026) added INT8-activation prefill on the M5 for MLX’s affine INT4 weights, applying the affine correction at every 64-element group; in the version we compared against (October 2026) oMLX routes the expert gate and up projections of Qwen3.8-Flash-Next this way and leaves the down projection in W4A16. Since November 2026 oMLX also runs standard MXFP4 experts against INT8 activations, applying each 32-element block’s E8M0 scale to that block’s partial sum, and INT8 activations at the dense and shared-expert projections (oMLX contributors, 2026b); Cider (Mininglamp-AI, 2026) ran per-channel INT4 weights (the trivial member of our family) against INT8 activations on the M5 earlier in 2026, and open MLX proposals stage weights as INT8 or correct groups inside the kernel (MLX issue 4627, 2026; MLX PR 4722, 2026; MLX PR 4802, 2026). Ours differs in folding every block scale into the operands (one exact INT8 GEMM and one rescale per output, no per-block work in the reduction), in the integer-exact formats that this makes possible, which are more accurate than NVFP4, and in exactness: our integer matrix products are exact, and we measure the accuracy of the deployed W4A8 path. On Apple’s CPU matrix units, INT8 outer products run at 2× the rate of FP16 with FP32 accumulation (Remke & Breuer, 2024). Benazir & Lin (2025) identify dequantization as a limiter of quantized inference on Apple Silicon. Systems that stream weights of models larger than memory from flash (Alizadeh et al., 2023; Woods, 2026) target decode and are complementary.

## Q FULL LIMITATIONS

End-to-end speed is measured on one M5 Max (GPU and CPU matrix units) and one NVIDIA L4 (prefill on Qwen3-4B and Mistral-7B-v0.3; NVIDIA A100 remains measured only on isolated linear layers, Appendix D). Tables mix macOS 26.6 and 27.2 where marked. Activation-aware NVFP4 search without SmoothQuant was measured only on Qwen3-1.7B and 4B (1–1 split), while folded SmoothQuant + act-gram was tested across three dense models (Qwen3-1.7B, Qwen3-4B, and SmolLM3-3B) plus SmoothQuant + RTN on Mistral-7B-v0.3 (Appendix J). On Qwen3.8-Flash-Next the 16-wide format is 1.1% behind NVFP4 in perplexity (the 8-wide format is 1.5% ahead of it), main results use round-to-nearest without calibration, GPTQ results are simulated on three small models and rotation runs on our kernels only for Qwen3.5-35B-A3B (§4), and the 125B model is quantized from its FP8 release rather than from BF16. Under llama.cpp’s perplexity protocol (Appendix N) its Q4_K_M (about 5 bits per weight) is more accurate than our formats, and SC-MXFP4 also trails its other 4-bit types on the two MoEs. End-to-end gains are bounded by the work outside the quantized matrices, which is large in hybrid models such as Qwen3.8-Flash-Next (1.18–1.35× end to end versus 1.33–1.65× for its expert layers), and batch-1 decode does not benefit from INT8 arithmetic: it runs at 0.98–1.03× MLX’s speed with SC-MXFP4 (on the 125B model with MLX’s GEMV for the dense projections) and 0.90–0.98× with the 8-wide format, and steps of 2 to 32 tokens run slower than MLX’s (§6). The model’s Metal kernel for the DeltaNet recurrence is less precise than its reference implementation, which we use for the perplexity tables (it changes 8-window perplexity by −0.3 to +0.6%, Appendix G). The integer-exact formats are no longer standard MXFP4 files. INT8-activation prefill on the M5 has been developed concurrently in open-source projects for per-channel and affine INT4 weights and for MXFP4 with per-block partial sums (Mininglamp-AI, 2026; oMLX contributors, 2026a; scratchy contributors, 2026; oMLX contributors, 2026b), and at the kernel level our design is not faster than theirs (§7): the advantage of folding the scales is exactness and the formats it enables, not speed over carefully engineered per-group corrections.
