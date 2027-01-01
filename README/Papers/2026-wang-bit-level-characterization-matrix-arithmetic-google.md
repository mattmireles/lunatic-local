# Bit-Level Characterization of Matrix Arithmetic in Google TPUs and AWS Trainium3

> **Paper metadata**
>
> - **Authors:** Jiayi Wang, Zhichen Zeng, Jingqun Zhang, Ang Li
> - **Published:** 2026-12-20
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.33741v1`
> - **Source URL:** https://arxiv.org/abs/2612.33741v1
> - **Edition:** arxiv:2612.33741v1
> - **Ingest source:** `README/Papers/pdfs/2026-wang-bit-level-characterization-matrix-arithmetic-google.pdf`
> - **PDF SHA-256:** `042ce62f5ea8370f9b3b92c758ad7deeadf9114fd11b9fe4c763228c4982ab8b`
> - **HTML SHA-256:** `5869473b1309d6a439218fcb77a1dc3bf77fb287a89e87e02422c3552fe92b62`
> - **Evidence Digest:** `f1065fc34fa3988a6baccbb2f300232141cc44df522ecb511c2be3a407af261f`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [FTTN: Feature-Targeted Testing for Numerical Properties of NVIDIA & AMD Matrix Accelerators](./2024-li-fttn-feature-targeted-testing-numerical-properties.md) — cited in references (arXiv:2403.00232)
- **Papers:** [Bit-Exact AI Inference Verification Without Performance Tradeoffs](./2026-cankaya-bit-exact-ai-inference-verification-without.md) — cited in references (arXiv:2606.00279)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

While a matrix-multiply unit specifies the floating-point formats of its inputs and outputs, its internal arithmetic is typically not disclosed. This arithmetic can differ in the accumulation width, in the order of accumulation and in the stages at which partial results are rounded, which affects the output bits and can in turn affect model training and inference. Previous work has studied the internal arithmetic of GPU tensor cores, while that of commonly used systolic-array-based AI accelerators remains unclear. This work fills the gap by characterizing representative ones, the Google TPU series (v5e, v6e and v7) and AWS Trainium3. From numerical probes on the devices, we recover the arithmetic microarchitecture of their processing elements and model it bit-exactly at the instruction level for the BF16 and FP8 formats. Like GPU tensor cores, the TPU processing elements are dot-product units, but with fewer products. For BF16, the TPU processing element has evolved from two four-product dot products on TPU v5e to four on TPU v6e and to two eight-product dot products on TPU v7, while Trainium3 adds one product at a time like a fused multiply-add. In our evaluation, their BF16 layer error is five to six times lower than that of a Blackwell-style tensor-core unit, mostly because they round to nearest, but no BF16 arithmetic meaningfully changes language-model perplexity (within 0.05%), and their area per FLOP is 1.6$\times$ to 3.1$\times$ that of the Blackwell-style unit. For FP8, a TPU v7 processing element adds up to eight products to a running sum of only nine significant bits, while a Trainium3 processing element adds two products to one of 24 bits. The TPU v7 arithmetic raises the perplexity of GPT-2 by 2.2% in emulated inference, while the Trainium3 arithmetic preserves it at 2.1$\times$ the area and 1.7$\times$ the energy per FLOP.

## I Introduction

Matrix multiplication dominates the cost of training and serving neural networks, and AI accelerators implement it in a dedicated matrix-multiply unit. These units take inputs in reduced-precision floating-point formats of 16, 8 and more recently 4 bits, which lower memory, bandwidth and arithmetic cost with little loss of model accuracy [1, 2, 3, 4], and they accumulate the products in a wider format to keep the sums numerically stable. Many of them are built from dot-product units [5], which align and sum several products in one datapath and round once, at less area and energy per product than a chain of fused multiply-adds (FMAs) [6, 7, 8, 9]. IEEE 754 defines an FMA exactly, but it leaves the order and the intermediate precision of a multi-term dot product to the implementation [10]. Each vendor therefore chooses its own grouping, alignment, accumulation width and rounding. As a result, software can specify the input format and the output or accumulation format of a matrix product, yet the bits it receives can differ from one accelerator to another, and the arithmetic that produces them is rarely documented.

Prior work has recovered this arithmetic for GPUs. Numerical probes first characterized NVIDIA tensor cores and AMD matrix cores [11, 12], and bit-accurate models now exist for both [13, 14]. They show that the hidden arithmetic can affect both training and inference. The FP8 tensor cores of NVIDIA Hopper GPUs, for example, keep only about 14 bits during accumulation [13, 14]. DeepSeek-V3 reports that this constrains training accuracy and moves the partial sums to FP32 registers every 128 elements to work around it [15], and its authors ask hardware designers for a wider accumulator [16]. SageAttention2 finds the same limit in FP8 attention kernels [17]. In inference, Kim et al. [18] connect these models to language-model accuracy and hardware cost and find that the same FP8 model changes 1.6–5.2% of its benchmark predictions between Hopper and Blackwell. Yuan et al. [19] report that the benchmark accuracy of a bfloat16 (BF16) model varies by up to 9% with the GPU type, the GPU count and the batch size.

Besides GPUs, modern systolic-array-based AI accelerators such as Google’s Tensor Processing Units (TPUs) [20, 21] and AWS Trainium [22, 23] are also widely deployed for AI workloads, yet their arithmetic has not been characterized. Reproducing a result across machines, verifying an inference bit for bit [24] and deciding how much accumulation precision a new design needs all require knowing this arithmetic exactly.

This paper studies representative and widely used systolic-array accelerators, the Google TPU series (v5e, v6e and v7) and AWS Trainium3. With specially designed numerical probes, we characterize the BF16 and FP8 arithmetic [25, 26, 22] of their processing elements and build bit-exact models of their instructions. With these models we compare the four accelerators with published models of NVIDIA Hopper and Blackwell tensor cores in single-layer error, in emulated language-model inference and in hardware cost. This paper makes three contributions.

- •

Instruction-level, bit-exact models of the matrix arithmetic, for BF16 on TPU v5e, v6e, v7 and Trainium3 and for FP8 on TPU v7 and Trainium3, recovered from device probes and tested against device outputs. The TPU processing elements are dot-product units of four or eight products, the TPU v7 FP8 element keeps only a nine-bit running sum, and Trainium3 adds one BF16 product or one pair of FP8 products at a time.

- •

The effect of this arithmetic on the error of real model layers and on emulated language-model inference, compared with tensor cores. For BF16, the layer error of the TPUs and Trainium3 is five to six times lower than that of a Blackwell-style tensor core, and no BF16 arithmetic changes perplexity by more than 0.05%. For FP8, the TPU v7 arithmetic raises the perplexity of GPT-2 by 2.2% and the Trainium3 arithmetic does not.

- •

The hardware cost of the recovered design choices, from register-transfer-level (RTL) implementations of the recovered units and of tensor-core reference units. For BF16, the area per floating-point operation (FLOP) of the TPU and Trainium3 units is 1.6$\times$ to 3.1$\times$ that of a Blackwell-style tensor-core unit. For FP8, the Trainium3 unit takes 2.1$\times$ the area and 1.7$\times$ the energy per FLOP of the TPU v7 unit.

Our TPU models are open-source and have been merged into MMA-Sim [13], the simulator of GPU matrix units, at `https://github.com/microsoft/MMA-Sim`.

## II Background

### II-A _Systolic-array-based matrix-multiply units_

A general matrix multiplication (GEMM) computes $D=AB+C$ for $A_{M\times K}$, $B_{K\times N}$ and an addend $C_{M\times N}$. A systolic matrix-multiply unit computes it in a grid of processing elements (PEs) [20]. Fig. 1(a) shows the weight-stationary form, which is commonly used in commercial AI accelerators [20, 27]. The weights are first shifted into the grid from the top. Activations then enter at one edge and move across the grid one PE per cycle, and partial sums move along the other axis toward the outputs.

Software drives the array through a few instructions that load the weights and run the multiplication. A TPU program is compiled from a JAX operation by XLA [28, 29, 30], and its instruction dump shows `vmatpush` instructions that load weights into the matrix-multiply unit (MXU) [31, 32, 26], `vmatmul` instructions that stream activations through it, and `vpop` instructions that read the results back. On Trainium3 a kernel written in the Neuron Kernel Interface (NKI) issues `nc_matmul` instructions on the TensorEngine itself [22, 27, 23]. One instruction covers a bounded tile, which a compiled TPU program calls a window, and a larger product is split into tiles whose partial sums are merged afterwards. We call the way one instruction combines the results of its PEs and the incoming partial sum its _composition_, and the sequence of instructions that implements a whole GEMM the _schedule_. Our models are defined at the instruction level and take the schedule as an input.

Fig. 1: A weight-stationary systolic array. (a) A $3\times 3$ array with weights in blue, activations in red and partial sums in black. (b) A PE with one fused multiply-add (FMA).

In the classic design of Fig. 1(b) each PE is one FMA. It holds one weight and multiplies it by the activation passing through. It aligns the partial sum received from its neighbor to the product, adds the two, normalizes and rounds the sum, and hands the new partial sum to the next PE. Production arrays do not have to keep this one-product-per-step structure. In a chain of FMAs every product passes through the normalization and rounding stages of Fig. 1(b). A PE that aligns several products and sums them in one adder, as in Fig. 1(a), normalizes and rounds once per group and saves these stages for every intermediate sum. Google reports that TPUv4i replaced the chain of 128 two-input adders by groups of four products, each summed by a custom four-input floating-point adder and then added to the partial sum, so that only 32 two-input additions remain on the chain [33]. The four-input adder normalizes and rounds only its final sum, and the authors note that the result is therefore no longer numerically equivalent to the original chain. AWS likewise documents that each PE of the $128\times 128$ Trainium3 array multiplies four operand pairs and accumulates the four products per cycle in its MX formats [23].

### II-B _Local arithmetic design space and numerical behavior_

Fig. 2: The design space of dot-product arithmetic. (a) A dot-product accumulator (DPA) aligns $n$ products to their largest exponent $E$, keeps $F$ fractional bits below it and rounds the sum once. The dashed parts are optional. (b) DPA results are added to the partial sum one by one or are first added in pairs. (c) The parameters of the units in this paper. (Footnote 1: In Fig. 1(c), the Hopper and Blackwell rows are from prior work [13, 14], and the TPU and Trainium3 rows are from this work (Section III).) BF16 (bfloat16), FP8 and FP32 values have 8, 3 or 4, and 24 significant bits. RNE rounds to nearest with ties to even, and RZ rounds toward zero.

A PE can thus compute a small dot product instead of a single multiply-add. Fig. 1(a) shows such a dot-product accumulator (DPA) in a general form. It multiplies $n$ operand pairs, aligns the products to their largest exponent $E$, keeps $F$ fractional bits below $E$ and truncates the rest, adds the aligned terms, and normalizes and rounds the sum once. The input and output formats do not constrain its parameters, which the figure numbers. The designer chooses the number of products $n$, the alignment width $F$, whether the incoming partial sum is fused into the aligned sum or added to the rounded result, whether sticky bits of the truncated products still correct the sum, and the rounding mode and the width of the result. We call these choices the _local arithmetic_ of the unit. The results of several DPAs must then be combined (Fig. 1(b)). They can be added to the partial sum one after another, or added to each other in pairs first, and the partial sum has a width of its own.

These choices change the result, because floating-point addition is not associative. Consider a dot product whose only nonzero products are $2^{r}$, $1$ and $-2^{r}$, so that its exact value is one. If the three products meet in one DPA, the small product lies $r$ positions below the largest exponent, and the result is one when $F\geq r$ and zero when the alignment truncates it. If $2^{r}$ and $1$ are added first and their sum is rounded to $p$ significant bits, the result is one when $p\geq r+1$ and zero otherwise. A unit that adds $2^{r}$ and $-2^{r}$ first returns one at any width. For $r=25$ the devices we study return both answers, and on TPU v6e and v7 the answer depends on which positions of the reduction a PE combines.

### II-C _Previous work on GPU matrix units_

Previous work has characterized the dedicated matrix units of GPUs, such as the tensor cores of NVIDIA GPUs and the matrix cores of AMD GPUs, and has modeled them bit-exactly [11, 12, 13, 14]. In the terms of Fig. 1(a), a tensor core is composed of an array of large DPAs, one for each output element, that fuse the partial sum. Each DPA forms the exact products and fuses them with the accumulator input $C$ before any rounding. It takes the exponent of a product as the sum of its operand exponents, aligns all terms to the largest exponent among the products and $C$, truncates what falls more than $F$ fractional bits below that exponent, adds the aligned terms in fixed point, and normalizes and rounds once. We call such a unit _fused_. The group size has grown from four products in the first generation to 16 BF16 or 32 FP8 products in Hopper and Blackwell. Blackwell keeps $F=25$ and rounds its FP32 result toward zero. Hopper’s FP8 path keeps only $F=13$ and returns a result with eight exponent and thirteen fraction bits (E8M13), also rounded toward zero [13, 14]. Fig. 1(c) lists these parameters next to the ones that we recover for the TPUs and Trainium3. We use the published models as references and make no new GPU measurements.

These models build on earlier probes of matrix arithmetic [5, 11, 12] and of reduction order [34]. The parameters that they expose affect both training and inference. The narrow FP8 accumulation of Hopper has been reported to limit the accuracy of FP8 training [15] and of FP8 attention kernels [17], and Kim et al. [18] relate language-model inference and hardware cost to alignment width, accumulator coupling and grouping, with truncation as the only rounding mode. We add the rounding mode as a cost axis. Our error analysis draws on studies of accumulation precision and chunking [35, 36] and of summation [37, 38, 39].

## III Characterization Method and Recovered Arithmetic

This section introduces the method that we use to probe these commercial AI accelerators and the local arithmetic that it recovers for each of them. It then validates the resulting models against device outputs.

### III-A _Method_

Our method follows the one established for tensor cores [11, 13, 14]. We treat the device as a black box and propose candidate rules for each design choice of Section II. We then construct probes, that is inputs on which two candidate rules produce different output bits, and run them on the device. Each probe eliminates candidates, and the loop repeats until one model reproduces every recorded output.

#### III-A1 Probe programs

We probe one v5litepod-1, one v6e-1 and one TPU7x instance on Google Cloud and one trn3.48xlarge instance on AWS. These accelerators offer no single matrix instruction to call, so a probe has to reach one instruction through a compiled program. On the TPUs we compile small JAX programs and keep the high-level optimizer (HLO) text and the serialized executable, whose window and bundle dumps show the instructions that were issued. On v6e the way the weights are loaded selects the composition, so we change the load instructions of our own executables and keep the rest of the program. We write K128 for 128 terms of the reduction and N128 for 128 output columns. Kernels with a single load locate the bytes that encode the load mode, inputs with a single active lane recover the routing, and cancellation inputs such as that of Section II-B distinguish the order of additions. With the full $256\times 256$ weight matrix loaded, the patched program returns one on that input, whereas independent K128 halves or a merge after pairs of four-product groups would return zero. We run each patched program in a fresh process, with compilation disabled, and change nothing in the drivers, the firmware or the access controls. On v7 we use JAX and Pallas programs for BF16 and FP8 and record the output bits, the HLO and the opcodes, which ties each observation to the instructions that produced it.

On Trainium3, NKI kernels issue ordinary and double-row `nc_matmul` instructions on scratch operands. The first call overwrites the partial-sum buffer and later calls accumulate into it. Moving the instruction boundaries in K and permuting the operands separates the rounding inside one instruction from the accumulation across instructions.

#### III-A2 Probe inputs

A probe is a dot product in which a few products at chosen positions are nonzero and all others are zero, so that one parameter of Fig. 1 decides the output bits. Table I lists the probes for the BF16 path of TPU v5e, and the other paths use the same forms with their own widths.

TABLE I: Probes for each parameter, shown for the BF16 path of TPU v5e. All other products are zero.

| Parameter              | Probe          | Nonzero products                             |
| ---------------------- | -------------- | -------------------------------------------- |
| Alignment width $F$    | Cancellation   | $1$, $-1$, $2^{-r}$ in one group             |
| Exponent $E$           | Normalization  | $\pm 1.5{\times}1.5$, $2^{-r}$ in one group  |
| Sticky bits            | Sticky         | unequal exponents, bits below the grid       |
| Rounding, result width | Midpoint       | $\pm 1$, $\pm m\,2^{-25}$ for $m=1,\ldots,7$ |
| Group size $n$         | Position sweep | $1$ at 0, $2^{-25}$ at 1, $-1$ at $j$        |
| Order of additions     | Group order    | $2^{r}$, $-2^{r}$, $1$ in three groups       |
| Fused sum, sum width   | Cross-group    | $1$, then $-1$, $2^{-q}$ in the next group   |

_Alignment width $F$:_ A cancellation probe puts the products $(1,-1,2^{-r},0)$ in one group. Their exact sum is $2^{-r}$, and a unit that formed the exact sum and then rounded would return $2^{-r}$ for every $r$, since FP32 represents this value. The hardware returns $2^{-26}$ at $r=26$ and zero at $r=27$, so it discards the bits of a product that lie more than 26 positions below the largest product before it adds. Scaling all operands by powers of two shows that this grid follows the exponent.

_Exponent $E$:_ A normalization probe replaces the large products of the cancellation probe by $\pm 1.5\times 1.5$. The operand exponents of this product add to 0, but its value $2.25$ has exponent 1, so the two ways of taking $E$ place the grid one position apart. The hardware now loses $2^{-26}$, so $E$ is the exponent of the normalized product.

_Sticky bits:_ A sticky probe gives the products unequal exponents, so that nonzero bits fall below the grid. With BF16 operand encodings $(\mathtt{c6fb},\mathtt{b80d})$ and $(\mathtt{c273},\mathtt{48c9})$ in positions 0 and 3 of a group, a model that only truncates predicts the FP32 result `cbbecb00`, and the hardware returns `cbbecaff`, one unit in the last place (ULP) away, which reveals the correction described in Section III-B.

_Rounding mode and result width:_ A midpoint probe adds $\pm m\,2^{-25}$ to $\pm 1$ for $m=1,\ldots,7$, which places the exact sum below, on and above two consecutive midpoints of the result format. This separates rounding to nearest even (RNE) from rounding toward zero (RZ) and gives the width of the result.

_Group size $n$:_ A position sweep keeps $1$ at position 0 and $2^{-25}$ at position 1 and moves $-1$ through every other position $j$. While $j$ lies in the same group, the large products cancel inside the DPA and the output is $2^{-25}$. Once $j$ leaves the group, $1+2^{-25}$ has already been rounded to FP32 and the output is zero. The positions at which the output changes mark the group boundaries, and repeating the sweep from other starting positions shows that the boundaries repeat.

_Order of additions:_ A group-order probe places $2^{r}$ and $-2^{r}$ in two groups and $1$ in a third, as in Section II-B. The output is one only if the two large products meet before the small one is absorbed, which shows which groups are added first.

_Fused partial sum and sum width:_ A cross-group probe puts $1$ in one group and $-1$ and $2^{-q}$ in the next. The value of $q$ at which the small product is lost shows whether the partial sum enters the alignment of the next group, in which case the limit is $F$, or is added to its rounded result, in which case the limit is the width of that result.

Fig. 3: Recovered BF16 processing elements (PEs). (a)–(c) One TPU PE on v5e and in the cross-half compositions of v6e and v7. A PE takes the FP32 partial sum $C_{j}$ from the previous PE and passes $C_{j+1}$ to the next, and the numbers are the positions that the first PE of a K256 block covers. (d) The Trainium3 PE adds one exact product to a 24-bit sum. Each DP$n$ block is the DPA of Fig. 1(a) without a fused partial sum.

### III-B _Bit-exact BF16 models_

Fig. 1(c) summarizes the arithmetic that the probes recover. For each accelerator we give the bit-exact model and one hardware structure that produces the same bits, in Fig. 3 for BF16 and in Fig. 4 for FP8. The probes fix the output bits and not the circuit, so each structure is one possible realization. The BF16 models cover finite operands without product overflow.

#### III-B1 TPU v5e

A TPU PE rounds its local dot product to FP32 before it adds the incoming partial sum. Let $x_{i}=a_{i}b_{i}$ be an exact product and let $E=\max_{x_{i}\neq 0}\lfloor\log_{2}|x_{i}|\rfloor$ be the largest exponent among the nonzero products of a group. As in Fig. 1(a), the group aligns every product to a grid $F$ fractional positions below $E$, truncates it toward zero and adds the aligned integers,

$$
s=2^{E-F},\qquad q_{i}=\operatorname{trunc}(x_{i}/s),\qquad S=\sum_{i}q_{i}. \tag{1}
$$

A group whose result is zero returns positive zero. We write DP$n$ for such a local dot product of $n$ products, and $\operatorname{RN}_{32}$ for rounding to FP32 with RNE.

TPU v5e uses four products and $F=26$, the same group size as the four-input adder that Google describes for TPUv4i [33]. It also applies a signed sticky-bit correction. The PE keeps one sticky bit for each sign, $t_{+}$ and $t_{-}$, and a bit is set when a product of that sign has both a nonzero aligned integer $q_{i}$ and nonzero discarded bits. With $t=t_{+}-t_{-}$ and with $w(S)$ the number of magnitude bits of a nonzero $S$, the corrected local result is

$$
d=\begin{cases}0,&S=0,\\
\operatorname{RN}_{32}((2S+t)s/2),&w(S)>24,\\
\operatorname{RN}_{32}((S-\operatorname{sgn}S)s),&w(S)\leq 24,\ St<0,\\
\operatorname{RN}_{32}(Ss),&\text{otherwise}.\end{cases} \tag{2}
$$

A sum that is too long for FP32 is thus moved half a grid step in the direction of the discarded bits before it is rounded, and a shorter sum loses one grid step when the discarded bits oppose its sign.

On all TPU BF16 paths, subnormal operands, products below the FP32 normal range and subnormal local results are flushed to positive zero, and an addition whose result is subnormal returns a zero with the sign of that result. We write $u\oplus v$ for the measured FP32 addition, which uses RNE and this flush-to-zero (FTZ) policy.

Two DP4 results form one eight-product update (Fig. 3(a)),

$$
C_{j+1}=C_{j}\oplus(d_{2j}\oplus d_{2j+1}),\quad j=0,\ldots,15, \tag{3}
$$

where $C_{0}=+0$ and $d_{i}$ reduces positions $4i$ through $4i+3$. One instruction covers a K128 block, and the results of successive blocks are merged sequentially in FP32.

#### III-B2 TPU v6e

TPU v6e keeps the local arithmetic of v5e and adds a cross-half composition, which combines four DP4 results per update. With $d_{i}$ indexing consecutive groups of four in a K256 block,

$$
C_{j+1}=C_{j}\oplus\bigl[(d_{2j}\oplus d_{2j+32})\oplus(d_{2j+1}\oplus d_{2j+33})\bigr], \tag{4}
$$

for $j=0,\ldots,15$ and $C_{0}=+0$, so that the first PE combines positions 0 to 7 with positions 128 to 135 (Fig. 3(b)). A program has this composition when its `vmatpush1` and `vmatpush2` instructions together load the full $256\times 256$ weight matrix. When `vmatpush3` loads the two K128 halves separately, the program has the independent-half composition, which runs the v5e recurrence on each K128 half and then adds the two results. The compiler uses it only for a stripe of 128 output columns with at most 256 rows, so large products use the cross-half composition. The results of successive K256 blocks are merged sequentially. In the independent-half composition a final block uses independent halves only when at least 249 of its 256 positions are active, and the cross-half recurrence otherwise. With at most 128 active positions the second half is empty and the two recurrences coincide, so the exception is visible only for 129 to 248 active positions, which do not occur when K is a multiple of 128.

#### III-B3 TPU v7

The local dot product of TPU v7 has eight product positions, $F=27$ and no sticky-bit correction, so its DP8 result is $\operatorname{RN}_{32}(Ss)$. One BF16 instruction reduces a K256 block, again with a cross-half composition. Let $d_{j,0}$ reduce positions $8j$ through $8j+3$ together with positions $8j+128$ through $8j+131$, and let $d_{j,1}$ reduce the next four positions in each half. Both are DP8 results, and the recurrence is

$$
C_{j+1}=C_{j}\oplus(d_{j,0}\oplus d_{j,1}),\quad j=0,\ldots,15. \tag{5}
$$

When a product has at most 128 terms, the second half of the block is zero and each DP8 has at most four active positions. Beyond one block, the order in which block results are merged belongs to the schedule. In the K1024 and K2048 programs that we used for characterization, the blocks form two contiguous chains of equal length whose totals are added, and our inference emulation keeps this two-chain form.

#### III-B4 Trainium3

We study the ordinary BF16 mode and the double-row FP8 mode of Trainium3 and exclude formats with block-shared scales. A BF16 instruction (Fig. 3(d)) accumulates contiguous chains of 32 products with a 24-bit significand, $c_{j+1}=Q_{24}(c_{j}+a_{j}b_{j})$ starting from zero, where $Q_{p}$ rounds to $p$ significant bits with RNE and sufficient exponent range, so each exact product is added to the chain and the sum is rounded to nearest after every step, as in a fused multiply-add. A K128 instruction merges its four chains through a balanced $Q_{24}$ tree and packs the result to FP32. The results of the instructions that a kernel issues are added in FP32 with gradual underflow. Inside an instruction the exponent range is wider than that of FP32, which we call extended exponents. The products $2^{127}\cdot 2$, $-2^{127}\cdot 2$ and $1$ return $1$, although the first two overflow FP32, because they cancel before the final conversion.

Fig. 4: Recovered FP8 processing elements. (a) A TPU v7 PE adds the nine-bit result of one local dot product to a nine-bit partial sum. A block chains 32 PEs, and block results are merged in FP32. The cross-half path adds positions $4j{+}128$ to $4j{+}131$. (b) The local dot product aligns its products to $2^{E-8}$ and rounds their sum toward zero to nine bits. (c) A Trainium3 PE in double-row mode rounds the sum of two exact products to eleven bits and adds it to the 24-bit sum of its chain.

### III-C _Bit-exact FP8 models_

We recover FP8 models for TPU v7 and Trainium3 (Fig. 4).

#### III-C1 TPU v7

The v7 FP8 model (Fig. 4(a)) uses Equation 1 with $F=8$ and then rounds the local sum toward zero to nine significant bits, $g_{j}=\operatorname{RZ}_{9}(Ss)$. The running sum also keeps nine significant bits. It starts at $C_{0}=+0$ and updates as

$$
C_{j+1}=\operatorname{RN}_{9}(C_{j}+g_{j}),\qquad j=0,\ldots,31. \tag{6}
$$

Here $\operatorname{RN}_{9}$ rounds to nine significant bits with RNE. A block has 256 products, and group $j$ combines positions $4j$ through $4j+3$ with positions $4j+128$ through $4j+131$. Partial blocks are zero-padded, so a block with at most 128 products has at most four active products in each group. Block results are represented and merged in FP32. The recorded results do not identify the order of this merge uniquely, and our emulator uses a balanced tree of adjacent pairs.

Four probes illustrate how these rules are separated. The products $+1$, $-1$ and $2^{-9}$ in one group return zero, whereas $F=9$ would retain $2^{-9}$. A dense dot product returns 333, whereas rounding its local sum $651\cdot 2^{-4}$ to nearest, which gives 40.75 against 40.625 under $\operatorname{RZ}_{9}$, would return 335. Across two groups, the sum $1-2^{-10}$ returns $1$, which excludes an $\operatorname{RZ}_{9}$ running sum, since that would return $1-2^{-9}$. Finally, a $1$ at position 0 and $2^{-12}$ at position 511 return $1+2^{-12}$, which a nine-bit merge could not represent, and FP32 merges reproduce all FP8 observations.

The probes use the E4M3FN format, which has four exponent and three fraction bits and a maximum of 448, and the E5M2 format, which has five and two. Our emulator rejects nonfinite inputs and checks that every nonzero product, intermediate value and output lies in the FP32 normal range, which we call the FP32-normal scope. We do not characterize exceptional values or the physical exponent width of the datapath.

#### III-C2 Trainium3

In the double-row FP8 mode (Fig. 4(c)) a PE receives two operand pairs in each step. It adds the two exact products and rounds their sum to eleven significant bits with RNE. For K256, pair $i$ is $Q_{11}(a_{i}b_{i}+a_{i+128}b_{i+128})$ for $i=0,\ldots,127$, so each pair takes one product from each half of the reduction. The pairs then enter the same 32-term $Q_{24}$ chains and tree as BF16 products, and the pair rounding is the only step that the FP8 mode adds to the BF16 path.

### III-D _Comparison with tensor cores_

Fig. 1(c) shows three differences from the tensor cores of Section II-C. The systolic accelerators sum fewer products in one DPA, at most eight against 16 or 32. The TPUs keep the partial sum out of the DPA, so the products of a group are aligned only to each other, whereas a large accumulator in a tensor core pushes small products off the grid. On the BF16 paths every result is rounded to nearest, whereas the tensor cores round toward zero. For FP8, TPU v7 keeps the fewest bits inside a block and relies on FP32 merges between blocks, and Trainium3 keeps its 24-bit sum.

### III-E _Validation_

Each model reproduces bit for bit every observation that was used to build it, and every output of programs that were not used to build it (Table II). On v5e, v6e and Trainium3 these test programs are drawn from GPT-2 and Qwen layers and from synthetic shapes, and we compare sampled output elements. On v7 each test case is the product of one instruction, in BF16 with K128 and K256 and in both FP8 formats with K256, built from directed operand patterns, random matrices and masked reductions with finite, normal operands. The v7 cases led to one correction of the model, the sign of the zero returned by an underflowing sum, in 376 of them.

TABLE II: Outputs compared with the models. All match bit for bit.

| Accelerator | Used to build the model                              | Not used to build the model           |
| ----------- | ---------------------------------------------------- | ------------------------------------- |
| TPU v5e     | 61,011 dot products                                  | 70,090 output elements                |
| TPU v6e     | 37,011 dot products                                  | 11,342 output elements of 34 programs |
| TPU v7      | 6,524 BF16 dot products and 385,760 FP8 observations | 45,871 single-instruction products    |
| Trainium3   | 23,640 cases                                         | 10,496 output elements of 41 programs |

## IV Layer Error and Impact on Inference

This section measures how the recovered arithmetic affects the output of a single layer and the inference of a complete language model. We first fix the operands of real layers and change only the arithmetic, for BF16 and then for FP8. We then substitute the arithmetic into complete language models.

### IV-A _BF16 layer error_

The operands are the inputs and weights of 35 linear projections of GPT-2 [40] and Qwen2.5-0.5B [41], rounded to BF16 and captured on WikiText-2 text [42]. We sample 64 rows and 64 columns of each layer, that is 4,096 elements of the matrix product before the bias and the activation function are applied. The reference, which we call exact-dot, sums the exact products and rounds once to FP32. For a nonzero reference value $y$, the relative error of a result $\hat{y}$ is $|\hat{y}-y|/|y|$, and the p99 error of a layer is the 99th percentile over these elements. Fig. 5(a) compares each path with this reference. The median over layers of the p99 error is $3\times 10^{-6}$ for Trainium3, $4\times 10^{-6}$ for the TPUs and $2\times 10^{-5}$ for a Blackwell-style tensor core, which is five to six times higher. Software summation in FP32 is at the same level, $6\times 10^{-6}$ in sequential and $3\times 10^{-6}$ in pairwise order.

Fig. 5: Layer p99 relative error against the exact-dot reference for (a) BF16 and (b) FP8 operands. Markers give the median over the 35 layers and lines span the smallest and largest layer.

Fig. 6: Fraction of 143,360 real-layer output elements on which two emulated BF16 paths disagree, in FP32 above the diagonal and after BF16 rounding below it.

Fig. 6 shows how often two paths disagree. Two TPU generations disagree on 37% to 72% of FP32 outputs, and every accelerator disagrees with the Blackwell reference on 99%. The paths differ only in the last bits of the FP32 result, however. After rounding to BF16, the precision at which a following layer reads its operands, the TPUs and Trainium3 disagree with each other on at most 17 of the 143,360 outputs, and with Blackwell on fewer than 0.10%.

For BF16 the systolic accelerators are thus equally accurate without being bit-compatible. The three TPU generations differ in group size, alignment width and sticky bits, yet their median p99 errors agree within 2%, so these changes did not alter the accuracy of a typical layer. The tensor core is less accurate because it truncates its result. When only its output rounding is changed from RZ to RNE, its p99 error falls $4.7\times$ to $3.9\times 10^{-6}$, the level of the TPUs, so the rounding mode accounts for the gap. The TPU generations did alter the bits of a layer, and a result computed on one generation cannot be reproduced bit for bit on another, since any two accelerators differ on more than a third of the FP32 outputs. A model that reads these outputs in BF16 sees almost none of the differences. Section IV-C tests whether the few that remain change the output of a model.

### IV-B _FP8 layer error_

For FP8, activations and weights are quantized from the captured FP32 operands to E4M3FN with a power-of-two scale per tensor, chosen from its absolute maximum so that no value saturates. Let $y_{0}$ be the exact-dot result on the BF16-rounded operands, $y_{q}$ the exact-dot result on the FP8-quantized operands, and $y_{h}$ the result of an arithmetic path on those same operands. The accumulation error $e_{a}$ of a layer is the difference between the path and the exact result, and its quantization error $e_{q}$ is the difference that FP8 quantization alone makes. We define $\rho$ as the ratio of their norms,

$$
e_{a}=y_{h}-y_{q},\quad e_{q}=y_{q}-y_{0},\quad\rho=\frac{\|e_{a}\|_{2}}{\|e_{q}\|_{2}},
$$

so $\rho=0.1$ means that accumulation adds an error one tenth as large as that of quantization. We also report the relative increase of the total error norm, $\Delta=\|e_{a}+e_{q}\|_{2}/\|e_{q}\|_{2}-1$. Both are computed on 64 fixed rows and all columns of each layer. Besides the 35 layers of Section IV-A, we include 22 layers of Qwen2.5-7B, which has longer reductions. The median quantization error is 2.91% of the signal norm on the small models and 2.64% on the 7B model.

TABLE III: FP8 accumulation error relative to the quantization error ($\rho$) and median increase $\Delta$ of the total error in percent.

|            | 35 small-model layers |        |          | 22 Qwen-7B layers |        |          |
| ---------- | --------------------- | ------ | -------- | ----------------- | ------ | -------- |
| Path       | med.                  | max.   | $\Delta$ | med.              | max.   | $\Delta$ |
| TPU v7     | 0.130                 | 0.239  | 0.828    | 0.127             | 0.183  | 0.933    |
| Hopper     | 0.0225                | 0.346  | 0.0311   | 0.0693            | 2.07   | 0.464    |
| + FP32/128 | 0.0048                | 0.0179 | 0.0040   | 0.0049            | 0.0212 | 0.0098   |
| Trainium3  | 0.0039                | 0.0050 | 9e-4     | 0.0038            | 0.0054 | 4e-4     |
| Blackwell  | 3e-6                  | 1e-4   | 4e-6     | 2e-5              | 4e-4   | 6e-5     |

Fig. 5(b) gives the p99 error against $y_{q}$ on the sampled elements of Section IV-A, and the order of tensor cores and systolic accelerators reverses. The median over layers is 0.24 for v7, $1.3\times 10^{-2}$ for a Hopper-style tensor core and $7\times 10^{-3}$ for Trainium3, whereas Blackwell stays at $5\times 10^{-7}$, the level of FP32 summation in software. Table III relates these errors to the quantization error, and the median $\rho$ of v7 is 0.13. With $c$ the cosine of the angle between the two errors, $\Delta=\sqrt{1+2c\rho+\rho^{2}}-1$. For v7 the cosine is small at the median, so $\Delta\approx\rho^{2}/2$ and v7 adds 0.83–0.93% to the total error norm of a typical layer, and up to 3.0% on a single layer. In terms of operand precision, the v7 accumulation costs a typical layer about 0.01 bit, since one bit less would double the quantization error. For designs with a much smaller $\rho$ the term $c\rho$ dominates and $\Delta$ can take either sign. The error of v7 does not grow with K, because the nine-bit sum is confined to a block and blocks are merged in FP32, as in chunked accumulation [35, 36]. The order of this merge, which the device results do not identify, changes no layer’s $\rho$ by more than $2.4\times 10^{-8}$.

The Hopper row is a hypothetical schedule in which one accumulator runs over the whole reduction without promotion. Its median is lower than that of v7, but its error grows with the reduction length, and its maximum is 2.07, on the final MLP down-projection of the 7B model, where $K=18{,}944$. Promoting the partial sums to FP32 every 128 products lowers the maximum to 0.021.

### IV-C _Model-level effects_

We replace every learned linear layer, including the output head, by the emulated arithmetic. Attention products and other operations stay in FP32. We measure perplexity on the WikiText-2 test text. We score 40,960 positions for GPT-2 and 20,480 for Qwen with a context of 1,024 tokens. With exact-dot arithmetic, the BF16 and FP8 perplexities are 26.352 and 27.355 on GPT-2 and 13.922 and 14.452 on Qwen, so quantization alone adds 3.8% on both models with this simple quantization scheme. Table IV gives the change that each FP8 arithmetic adds on top. The 95% confidence intervals come from 1,000 resamples of the 512-token blocks of the text.

TABLE IV: Change in FP8 perplexity with its 95% confidence interval, followed by the top-1 agreement with exact-dot FP8 in percent.

|           | GPT-2                           | Qwen                            |
| --------- | ------------------------------- | ------------------------------- |
| Hopper    | $+0.153$ [0.062,0.255]; 88.6    | $-0.042$ [$-0.097$,0.005]; 91.3 |
| Blackwell | $+0.041$ [$-0.018$,0.102]; 92.8 | $-0.005$ [$-0.055$,0.039]; 91.9 |
| Trainium3 | $-0.010$ [$-0.099$,0.087]; 89.7 | $-0.024$ [$-0.071$,0.019]; 92.0 |
| TPU v7    | $+0.605$ [0.495,0.719]; 84.2    | $+0.008$ [$-0.049$,0.064]; 91.3 |

On GPT-2 v7 raises perplexity by 2.2%, which is 60% of the increase due to quantization alone, although it adds less than 1% to the error of a typical layer. Hopper raises perplexity by 0.6%. On GPT-2 the increase comes from the output head. With v7 arithmetic in the head alone, perplexity rises by 0.595, against 0.605 for all layers, and the head is also the layer on which v7 adds most to the total error (3.0%). On Qwen no change can be distinguished from zero.

The top-1 prediction, that is the most likely next token, is more sensitive than perplexity. Even Blackwell, whose $\rho$ is about $3\times 10^{-6}$, changes 7–8% of the FP8 predictions, measured on 20,480 positions of each model. Layer error therefore does not bound the divergence that propagates through a model.

Fig. 7: Number of prompts, out of 100, on which two emulated BF16 paths produce different greedy continuations, for GPT-2 below the diagonal and Qwen2.5-0.5B above it.

For BF16, no arithmetic changes perplexity by more than 0.05%. Greedy decoding is more sensitive, because the model extends a prompt by its most likely token 128 times and one changed token alters the rest of the output. We emulate BF16 on 100 prompts of 64 tokens. Against exact-dot, the emulated paths change 10 to 19 of the GPT-2 continuations and 32 to 37 of the Qwen continuations (Fig. 7). Two software summation orders, exact-dot and sequential FP32, differ on 17 and 38 prompts. Hardware arithmetic thus changes greedy outputs about as often as software reordering does.

## V Hardware Cost of the Arithmetic Choices

Fig. 8: Cost and error at 4 ns. Panels (a) and (b) plot the median layer error over the 35 small-model layers against area per FLOP, and the bar in (b) reaches the worst of all 57 layers. Panel (c) gives the change in GPT-2 perplexity with its 95% confidence interval and, in parentheses, the largest $\rho$ over the 13 measured GPT-2 layers. The asterisk marks a timing miss and the dashed line in (c) marks $\rho=0.045$.

The recovered designs differ from tensor cores in group size, rounding and width, and this section asks which of these choices are worth their area and energy. The inputs of a matrix product already carry the rounding error of their format, and accumulation error matters only while it is visible next to that error. We therefore look for the cheapest unit that leaves model quality unchanged.

### V-A _Hardware evaluation methodology_

We implemented nine recovered or reference units in RTL and synthesized them with Cadence Genus in a 28 nm technology (TSMC 28HPC+, 0.9 V, 25^∘C). Each unit covers the complete datapath of a PE or of a tensor-core group, from the incoming partial sum to the outgoing one. Logic that a chain of PEs shares, namely the FP32 merge at the end of a v7 FP8 block and the final tree of Trainium3, lies outside the PE and is not included. Each unit is fully combinational, and all units are synthesized to the same delay, at both 4 ns and 5 ns, with 4 ns reported unless noted. We report area and energy per floating-point operation (FLOP), one for each multiply and each add. With a common delay the units are compared at equal throughput, and keeping them combinational removes the effect of how each would be pipelined. Dynamic energy is measured with Cadence Joules under operand activity captured from the real layers of Section IV. (Footnote 1: Each unit and target runs 49,152 products from 96 two-row K256 spans, with 50 ps input transitions and 5 fF loads. The costs exclude timing glitches, registers, array communication, pipelining and format sharing.) These costs compare arithmetic choices in our RTL and do not rank complete arrays or the vendors’ circuits.

Besides these existing designs, we evaluate three modifications. In BF16 we remove the sticky bits of v5e and round the output of the fused unit to nearest. In FP8 we promote the partial sums of the Hopper-style unit to FP32 every 128 or 256 products. The v7 FP8 unit processes two rows that share their weights, and each row performs two successive updates of Fig. 4(a), which gives 64 FLOPs per step. A step of the Trainium3 units is two FLOPs in BF16 and four in FP8.

### V-B _Criterion_

We call a unit sufficient when the 95% confidence interval of the perplexity change that it causes on GPT-2 (Section IV-C) lies within $\pm 0.5\%$. The criterion concerns the inference quality of this model, not training or bit-identical results across devices. As a guide at the layer level, Fig. 8 marks $\rho=0.045$, below which accumulation changes the total error of every measured layer by less than 0.7%. We read $\rho$ on the worst layer, because the error of some designs grows with the reduction length $K$.

### V-C _Hardware cost results_

Fig. 9: Dynamic energy per FLOP at 4 ns, in pJ, for (a) BF16 and (b) FP8 units. Hollow bars are modified units.

#### V-C1 BF16

In BF16 the rounding mode sets the accuracy of a unit and its structure sets the cost. Every recovered and reference BF16 unit is sufficient (Section IV-C), and their p99 layer errors are 200 to 1,200 times below the error of rounding a value to BF16, which reaches $2^{-8}$ in relative terms (Fig. 8(a)). Cost therefore decides, and the fused Blackwell-style unit is the smallest and uses the least energy (Fig. 9). The Trainium3, v7 and v5e units need 1.6 to 2.2 times its area per FLOP and 1.4 to 1.9 times its energy, mainly because they round and normalize after every product or group where the fused unit rounds once per instruction. The v6e unit, which merges four DP4 results in two levels, needs 3.1 times its area and is the only one that misses the 4 ns delay. The lower error of these units does not require their structure, since rounding the output of the fused unit to nearest reaches the same error (Section IV-A) for 5.3% more area and 4.6% more energy at 4 ns, and 6.2% and 1.8% at 5 ns. The signed sticky bits of v5e take 14.5% of its area and lower its p99 error by 1%, and TPU v7 no longer has them.

#### V-C2 FP8

The two recovered FP8 units sit at opposite ends of the trade-off. The v7 unit is cheap, at 0.30 of the area and 0.36 of the energy per FLOP of the v7 BF16 unit, but it is not sufficient, since its $\rho$ reaches 0.24 and it raises the perplexity of GPT-2 (Fig. 8(b)). The Trainium3 step is sufficient ($\rho\leq 0.006$), but it rounds twice per pair of products and takes 2.1 times the area per FLOP of the v7 unit and 1.7 times its energy.

A fused unit is both cheap and accurate, provided that its chain is kept short. The Blackwell-style FP8 unit, with 25 fraction bits, costs 17% more area than the v7 unit at the same energy, and its $\rho$ never exceeds $4\times 10^{-4}$. The Hopper-style DP32 with $F=13$ is 6 to 10% smaller than the v7 unit, but its error grows with the reduction length (Section IV-B). Promoting its partial sums to FP32 every 128 products, as DeepSeek-V3 does in software [15], removes this growth. With one FP32 adder per block counted for both designs, its advantage in area is about 4 to 7%. A merge every 256 products, as in TPU v7, also leaves the perplexity of GPT-2 unchanged ($-0.020$, 95% interval $[-0.098,0.064]$) and gives an advantage of 6 to 9%.

A low median $\rho$ does not make a design sufficient (Fig. 8(c)). The median $\rho$ of the Hopper unit is well below that of v7, yet $\rho$ reaches 0.15 on one GPT-2 layer and the unit raises perplexity, as v7 does (Table IV). The four designs whose $\rho$ stays at or below 0.04 on the GPT-2 layers are sufficient, and their confidence intervals include zero. The smallest of them is the promoted Hopper-style unit, which keeps the block structure of TPU v7, with FP32 merges between blocks, and replaces the nine-bit groups inside a block by one fused alignment. In both formats the cheapest sufficient unit that we synthesized is a fused one.

## VI Conclusion

We characterized the BF16 and FP8 matrix arithmetic of Google TPU v5e, v6e and v7 and of AWS Trainium3 and modeled it bit-exactly at the instruction level. For BF16, their layer error is five to six times lower than that of a tensor core, mostly because they round to nearest, but no BF16 arithmetic changes model perplexity by more than 0.05%, and their area per FLOP is at least 1.6$\times$ that of a Blackwell-style tensor-core unit. For FP8, the nine-bit running sum of TPU v7 raises the perplexity of GPT-2 by 2.2% in emulated inference and leaves that of Qwen unchanged.

## Acknowledgments

We used Anthropic Claude to assist with drafting the text, preparing the figures and polishing the writing, and OpenAI Codex to assist with the code of the experiments.

## References

[1] P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, O. Kuchaiev, G. Venkatesh, and H. Wu, “Mixed Precision Training,” in _International Conference on Learning Representations (ICLR)_, 2018. [Online]. Available: `https://arxiv.org/abs/1710.03740`
[2] D. Kalamkar, D. Mudigere, N. Mellempudi, D. Das, K. Banerjee, S. Avancha, D. T. Vooturi, N. Jammalamadaka, J. Huang, H. Yuen, J. Yang, J. Park, A. Heinecke, E. Georganas, S. Srinivasan, A. Kundu, M. Smelyanskiy, B. Kaul, and P. Dubey, “A Study of BFLOAT16 for Deep Learning Training,” 2019. [Online]. Available: `https://arxiv.org/abs/1905.12322`
[3] P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, N. Mellempudi, S. Oberman, M. Shoeybi, M. Siu, and H. Wu, “FP8 Formats for Deep Learning,” 2022. [Online]. Available: `https://arxiv.org/abs/2209.05433`
[4] B. D. Rouhani, R. Zhao, A. More, M. Hall, A. Khodamoradi, S. Deng, D. Choudhary, M. Cornea, E. Dellinger, K. Denolf, D. Stosic, V. Elango, M. Golub, A. Heinecke, P. James-Roxby, D. Jani, G. Kolhe, M. Langhammer, A. Li, L. Melnick, M. Mesmakhosroshahi, A. Rodriguez, M. Schulte, R. Shafipour, L. Shao, M. Siu, P. Dubey, P. Micikevicius, M. Naumov, C. Verrilli, R. Wittig, D. Burger, and E. Chung, “Microscaling Data Formats for Deep Learning,” 2023. [Online]. Available: `https://arxiv.org/abs/2310.10537`
[5] B. Hickmann and D. Bradford, “Experimental analysis of matrix multiplication functional units,” in _2019 IEEE 26th Symposium on Computer Arithmetic (ARITH)_, 2019, pp. 116–119.
[6] D. R. Lutz, A. Saini, M. Kroes, T. Elmer, and H. Valsaraju, “Fused FP8 4-Way Dot Product With Scaling and FP32 Accumulation,” in _IEEE 31st Symposium on Computer Arithmetic (ARITH)_, 2024, pp. 40–47. [Online]. Available: `https://www.ac.uma.es/arith2024/papers/Fused%20FP8%204-Way%20Dot%20Product%20with%20Scaling%20and%20FP32%20Accumulation.pdf`
[7] L. Bertaccini, G. Paulin, T. Fischer, S. Mach, and L. Benini, “MiniFloat-NN and ExSdotp: An ISA extension and a modular open hardware unit for low-precision training on RISC-V cores,” in _2022 IEEE 29th Symposium on Computer Arithmetic (ARITH)_, 2022, pp. 1–8.
[8] J. Wang, M. Nie, S.-C. Lin, C.-J. R. Shi, and A. Li, “TransDot: An area-efficient reconfigurable floating-point unit for trans-precision dot-product accumulation for FPGA AI engines,” in _2026 IEEE 34th Annual International Symposium on Field-Programmable Custom Computing Machines (FCCM)_, 2026, pp. 171–175.
[9] J. Wang, K. Bishop, and A. Li, “MFSA: A multi-format systolic array with native micro scaling support,” 2026. [Online]. Available: `https://arxiv.org/abs/2610.19645`
[10] _IEEE Standard for Floating-Point Arithmetic_, IEEE Std. 754-2019, 2019. [Online]. Available: `https://standards.ieee.org/ieee/754/6210/`
[11] M. Fasi, N. J. Higham, M. Mikaitis, and S. Pranesh, “Numerical behavior of NVIDIA tensor cores,” _PeerJ Computer Science_, vol. 7, p. e330, 2021. [Online]. Available: `https://pmc.ncbi.nlm.nih.gov/articles/PMC7959640/`
[12] X. Li, A. Li, B. Fang, K. Swirydowicz, I. Laguna, and G. Gopalakrishnan, “FTTN: Feature-targeted testing for numerical properties of NVIDIA & AMD matrix accelerators,” in _2024 IEEE 24th International Symposium on Cluster, Cloud and Internet Computing (CCGrid)_, 2024, pp. 39–46. [Online]. Available: `https://arxiv.org/abs/2403.00232`
[13] P. Xie, S. Xu, Y. Wang, F. Yang, and M. Yang, “Bit-accurate modeling of GPU matrix multiply-accumulate units: Demystifying numerical discrepancy and accuracy,” in _IEEE/ACM International Symposium on Microarchitecture (MICRO)_, 2026, camera-ready version, arXiv:2511.10909v3. [Online]. Available: `https://arxiv.org/abs/2511.10909v3`
[14] F. A. Khattak and M. Mikaitis, “Accurate models of NVIDIA tensor cores,” _ACM Transactions on Architecture and Code Optimization_, vol. 23, no. 3, pp. 1–25, 2026. [Online]. Available: `https://doi.org/10.1145/3830409`
[15] DeepSeek-AI, A. Liu, B. Feng, B. Xue, B. Wang, B. Wu, C. Lu, C. Zhao, C. Deng, C. Zhang, C. Ruan, D. Dai, D. Guo, D. Yang, D. Chen, D. Ji, E. Li, F. Lin, F. Dai, F. Luo, G. Hao, G. Chen, G. Li, H. Zhang, H. Bao, H. Xu, H. Wang, H. Zhang, H. Ding, H. Xin, H. Gao, H. Li, H. Qu, J. L. Cai, J. Liang, J. Guo, J. Ni, J. Li, J. Wang, J. Chen, J. Chen, J. Yuan, J. Qiu, J. Li, J. Song, K. Dong, K. Hu, K. Gao, K. Guan, K. Huang, K. Yu, L. Wang, L. Zhang, L. Xu, L. Xia, L. Zhao, L. Wang, L. Zhang, M. Li, M. Wang, M. Zhang, M. Zhang, M. Tang, M. Li, N. Tian, P. Huang, P. Wang, P. Zhang, Q. Wang, Q. Zhu, Q. Chen, Q. Du, R. J. Chen, R. L. Jin, R. Ge, R. Zhang, R. Pan, R. Wang, R. Xu, R. Zhang, R. Chen, S. S. Li, S. Lu, S. Zhou, S. Chen, S. Wu, S. Ye, S. Ye, S. Ma, S. Wang, S. Zhou, S. Yu, S. Zhou, S. Pan, T. Wang, T. Yun, T. Pei, T. Sun, W. L. Xiao, W. Zeng, W. Zhao, W. An, W. Liu, W. Liang, W. Gao, W. Yu, W. Zhang, X. Q. Li, X. Jin, X. Wang, X. Bi, X. Liu, X. Wang, X. Shen, X. Chen, X. Zhang, X. Chen, X. Nie, X. Sun, X. Wang, X. Cheng, X. Liu, X. Xie, X. Liu, X. Yu, X. Song, X. Shan, X. Zhou, X. Yang, X. Li, X. Su, X. Lin, Y. K. Li, Y. Q. Wang, Y. X. Wei, Y. X. Zhu, Y. Zhang, Y. Xu, Y. Xu, Y. Huang, Y. Li, Y. Zhao, Y. Sun, Y. Li, Y. Wang, Y. Yu, Y. Zheng, Y. Zhang, Y. Shi, Y. Xiong, Y. He, Y. Tang, Y. Piao, Y. Wang, Y. Tan, Y. Ma, Y. Liu, Y. Guo, Y. Wu, Y. Ou, Y. Zhu, Y. Wang, Y. Gong, Y. Zou, Y. He, Y. Zha, Y. Xiong, Y. Ma, Y. Yan, Y. Luo, Y. You, Y. Liu, Y. Zhou, Z. F. Wu, Z. Z. Ren, Z. Ren, Z. Sha, Z. Fu, Z. Xu, Z. Huang, Z. Zhang, Z. Xie, Z. Zhang, Z. Hao, Z. Gou, Z. Ma, Z. Yan, Z. Shao, Z. Xu, Z. Wu, Z. Zhang, Z. Li, Z. Gu, Z. Zhu, Z. Liu, Z. Li, Z. Xie, Z. Song, Z. Gao, and Z. Pan, “DeepSeek-V3 Technical Report,” 2024. [Online]. Available: `https://arxiv.org/abs/2412.19437`
[16] C. Zhao, C. Deng, C. Ruan, D. Dai, H. Gao, J. Li, L. Zhang, P. Huang, S. Zhou, S. Ma, W. Liang, Y. He, Y. Wang, Y. Liu, and Y. X. Wei, “Insights into DeepSeek-V3: Scaling challenges and reflections on hardware for AI architectures,” in _Proceedings of the 52nd Annual International Symposium on Computer Architecture (ISCA)_, 2025, pp. 1731–1745.
[17] J. Zhang, H. Huang, P. Zhang, J. Wei, J. Zhu, and J. Chen, “SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization,” in _Proceedings of the 42nd International Conference on Machine Learning_, ser. Proceedings of Machine Learning Research, vol. 267, 2025. [Online]. Available: `https://arxiv.org/abs/2411.10958`
[18] J. Kim, C. Kim, and J. Park, “Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps,” in _59th IEEE/ACM International Symposium on Microarchitecture (MICRO)_, 2026, pp. 32–47. [Online]. Available: `https://doi.org/10.1109/MICRO67795.2026.00019`
[19] J. Yuan, H. Li, X. Ding, W. Xie, Y.-J. Li, W. Zhao, K. Wan, J. Shi, X. Hu, and Z. Liu, “Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference,” in _Advances in Neural Information Processing Systems_, vol. 38, 2025. [Online]. Available: `https://papers.nips.cc/paper_files/paper/2025/hash/f80094a824ba5912d4a2de169c404a40-Abstract-Conference.html`
[20] N. P. Jouppi, C. Young, N. Patil, D. Patterson, G. Agrawal, R. Bajwa, S. Bates, S. Bhatia, N. Boden, A. Borchers, R. Boyle, P.-l. Cantin, C. Chao, C. Clark, J. Coriell, M. Daley, M. Dau, J. Dean, B. Gelb, T. V. Ghaemmaghami, R. Gottipati, W. Gulland, R. Hagmann, C. R. Ho, D. Hogberg, J. Hu, R. Hundt, D. Hurt, J. Ibarz, A. Jaffey, A. Jaworski, A. Kaplan, H. Khaitan, D. Killebrew, A. Koch, N. Kumar, S. Lacy, J. Laudon, J. Law, D. Le, C. Leary, Z. Liu, K. Lucke, A. Lundin, G. MacKean, A. Maggiore, M. Mahony, K. Miller, R. Nagarajan, R. Narayanaswami, R. Ni, K. Nix, T. Norrie, M. Omernick, N. Penukonda, A. Phelps, J. Ross, M. Ross, A. Salek, E. Samadiani, C. Severn, G. Sizikov, M. Snelham, J. Souter, D. Steinberg, A. Swing, M. Tan, G. Thorson, B. Tian, H. Toma, E. Tuttle, V. Vasudevan, R. Walter, W. Wang, E. Wilcox, and D. H. Yoon, “In-Datacenter Performance Analysis of a Tensor Processing Unit,” in _Proceedings of the 44th Annual International Symposium on Computer Architecture (ISCA)_, 2017, pp. 1–12. [Online]. Available: `https://arxiv.org/abs/1704.04760`
[21] N. P. Jouppi, G. Kurian, S. Li, P. Ma, R. Nagarajan, L. Nai, N. Patil, S. Subramanian, A. Swing, B. Towles, C. Young, X. Zhou, Z. Zhou, and D. Patterson, “TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings,” in _Proceedings of the 50th Annual International Symposium on Computer Architecture (ISCA)_, 2023, pp. 1–14. [Online]. Available: `https://arxiv.org/abs/2304.01433`
[22] Amazon Web Services, _NeuronCore-v4 Architecture_, 2026, accessed November 24, 2026. [Online]. Available: `https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/neuron-core-v4.html`
[23] ——, _Trainium3 Architecture Guide for NKI_, 2026, accessed November 24, 2026. [Online]. Available: `https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium3_arch.html`
[24] N. Cankaya, “Bit-Exact AI Inference Verification Without Performance Tradeoffs,” 2026. [Online]. Available: `https://arxiv.org/abs/2606.00279`
[25] Google Cloud, “Improve your model’s performance with bfloat16,” 2026, accessed November 25, 2026. [Online]. Available: `https://docs.cloud.google.com/tpu/docs/bfloat16`
[26] ——, _TPU7x (Ironwood)_, 2026, accessed November 24, 2026. [Online]. Available: `https://docs.cloud.google.com/tpu/docs/tpu7x`
[27] Amazon Web Services, _nki.isa.nc_matmul_, 2026, accessed November 24, 2026. [Online]. Available: `https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html`
[28] JAX authors, _jax.lax.dot_general_, 2026, accessed November 24, 2026. [Online]. Available: `https://docs.jax.dev/en/latest/_autosummary/jax.lax.dot_general.html`
[29] OpenXLA Project, _Operation semantics_, 2026, accessed November 24, 2026. [Online]. Available: `https://openxla.org/xla/operation_semantics`
[30] JAX authors, _Ahead-of-time lowering and compilation_, 2026, accessed November 24, 2026. [Online]. Available: `https://docs.jax.dev/en/latest/aot.html`
[31] Google Cloud, _TPU v5e_, 2026, accessed November 24, 2026. [Online]. Available: `https://docs.cloud.google.com/tpu/docs/v5e`
[32] ——, _TPU v6e_, 2026, accessed November 24, 2026. [Online]. Available: `https://docs.cloud.google.com/tpu/docs/v6e`
[33] N. P. Jouppi, D. H. Yoon, M. Ashcraft, M. Gottscho, T. B. Jablin, G. Kurian, J. Laudon, S. Li, P. Ma, X. Ma, T. Norrie, N. Patil, S. Prasad, C. Young, Z. Zhou, and D. Patterson, “Ten Lessons From Three Generations Shaped Google’s TPUv4i: Industrial Product,” in _2021 ACM/IEEE 48th Annual International Symposium on Computer Architecture (ISCA)_, 2021, pp. 1–14.
[34] P. Xie, Y. Gao, Y. Wang, and J. Xue, “Revealing Floating-Point Accumulation Orders in Software/Hardware Implementations,” in _2025 USENIX Annual Technical Conference (USENIX ATC 25)_, 2025, pp. 1425–1440. [Online]. Available: `https://arxiv.org/abs/2411.00442`
[35] N. Wang, J. Choi, D. Brand, C.-Y. Chen, and K. Gopalakrishnan, “Training deep neural networks with 8-bit floating point numbers,” in _Advances in Neural Information Processing Systems_, vol. 31, 2018. [Online]. Available: `https://proceedings.neurips.cc/paper/2018/hash/335d3d1cd7ef05ec77714a215134914c-Abstract.html`
[36] C. Sakr, N. Wang, C.-Y. Chen, J. Choi, A. Agrawal, N. Shanbhag, and K. Gopalakrishnan, “Accumulation bit-width scaling for ultra-low precision training of deep networks,” in _International Conference on Learning Representations_, 2019. [Online]. Available: `https://arxiv.org/abs/1901.06588`
[37] N. J. Higham, _Accuracy and Stability of Numerical Algorithms_, 2nd ed. SIAM, 2002. [Online]. Available: `https://nhigham.com/accuracy-and-stability-of-numerical-algorithms/`
[38] P. Blanchard, N. J. Higham, and T. Mary, “A class of fast and accurate summation algorithms,” _SIAM Journal on Scientific Computing_, vol. 42, no. 3, pp. A1541–A1557, 2020.
[39] J. Demmel and H. D. Nguyen, “Fast reproducible floating-point summation,” in _2013 IEEE 21st Symposium on Computer Arithmetic (ARITH)_, 2013, pp. 163–172. [Online]. Available: `https://www.acsel-lab.com/arithmetic/arith21/papers/p54.pdf`
[40] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, “Language Models are Unsupervised Multitask Learners,” OpenAI, Tech. Rep., 2019. [Online]. Available: `https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf`
[41] Qwen, A. Yang, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Li, D. Liu, F. Huang, H. Wei, H. Lin, J. Yang, J. Tu, J. Zhang, J. Yang, J. Yang, J. Zhou, J. Lin, K. Dang, K. Lu, K. Bao, K. Yang, L. Yu, M. Li, M. Xue, P. Zhang, Q. Zhu, R. Men, R. Lin, T. Li, T. Tang, T. Xia, X. Ren, X. Ren, Y. Fan, Y. Su, Y. Zhang, Y. Wan, Y. Liu, Z. Cui, Z. Zhang, and Z. Qiu, “Qwen2.5 Technical Report,” 2024. [Online]. Available: `https://arxiv.org/abs/2412.15115`
[42] S. Merity, C. Xiong, J. Bradbury, and R. Socher, “Pointer Sentinel Mixture Models,” 2016. [Online]. Available: `https://arxiv.org/abs/1609.07843`
