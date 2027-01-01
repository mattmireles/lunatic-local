# Beyond Accuracy: Prefix-Invariant Realizations of Low-Precision Fast Matrix Multiplication

> **Paper metadata**
>
> - **Authors:** Shuxiao Xie, Shuyang Xie, Yuan Cao, Dezhi Ran, Wei Yang, Tao Xie
> - **Published:** 2026-09-30
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2609.39816v3`
> - **Source URL:** https://arxiv.org/abs/2609.39816v3
> - **Edition:** arxiv:2609.39816v3
> - **Ingest source:** `README/Papers/pdfs/2026-xie-beyond-accuracy-prefix-invariant-realizations-low.pdf`
> - **PDF SHA-256:** `aad2c01afeb0d520baaa1894e109685f028fbdbb518705f64eea83078801a6a8`
> - **HTML SHA-256:** `bf9c4315c4619528d30091a4984dc434af78e2e87eb7cd69cc4bc7838f22a7a9`
> - **Evidence Digest:** `b8db5f36c0b46486580db28b22d138d2503dd0e92846d8622248d200ad4c5c22`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)
- **Papers:** [Taming Bitwise Behavior in GPU Kernels with Tensor Core: Black-Box Reconstruction, Compiler Enforcement, and Static Verification](./2026-yang-taming-bitwise-behavior-gpu-kernels-tensor.md) — cited in references (arXiv:2609.11356)
- **Papers:** [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — cited in references (DOI 10.52202/079017-2000)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Fast matrix multiplication saves multiplications by adding input blocks before multiplying and canceling cross terms in exact arithmetic. In low-precision LLM inference, tokens across positions and batched requests share linear layers where the attention mask does not apply. Rounding cross-row sums to FP8 leaves residual terms that make earlier tokens or requests depend on later text or other requests, breaking _prefix invariance_. Standard checks miss this because task accuracy hides answer flips, while classical stability criteria cannot separate algebraically equivalent algorithms with vastly different quantized errors. We prove that forbidding intermediate products from reading later rows eliminates multiplication savings, so prefix invariance must hold at the output. We instead construct prefix-invariant realizations of integer-coefficient fast algorithms by bounding 8-bit inputs so block sums never round, computing products and recombination in exact integer arithmetic, and rescaling after cross terms cancel. This construction guarantees bit-for-bit equality to classical row-wise int8 multiplication at a fixed quantization specification under simple range and grouping conditions, saving block multiplications and making execution choice a pure cost decision. On NVIDIA H20, our kernels beat classical int8, and our SGLang deployment preserves zero cross-request interference with lower long-context loss and 1.2–5.6% higher throughput than stock FP8 across 8B–70B models.

## 1 Introduction

Fast matrix multiplication saves multiplications by adding input blocks before multiplying (Strassen, 1969; Jangda, 2026). In exact arithmetic, unwanted cross terms cancel. In low-precision large language model (LLM) inference (Zhu et al., 2026), however, tokens from a sequence and from batched requests occupy rows of the same activation matrix of a linear layer. The attention mask that isolates them does not apply inside linear layers. When a fast kernel sums blocks from different rows and rounds them to FP8, residual cross terms (Malik & Becker, 2019) cause earlier tokens or requests to depend on later text or other requests in the batch (Figure 1). Such leakage breaks _prefix invariance_ (Kim et al., 2026), the requirement that each position depend only on its allowed prefix.

Figure 1: Cross-request interference when request $A$ stays fixed and its batched neighbor changes ($B\to B^{\prime}$) under separated attention. Mixed-row FP8 rounding leaks cross terms past the mask (**A**), while exact integer cancellation keeps $A$’s output bit-identical (**B**).

Two common ways of evaluating fast multiplication obscure its behavior in low precision. First, task accuracy can hide violations of prefix invariance. Even after applying row equilibration and joint rounding (Dumitrescu, 1998; Ballard et al., 2016; Nagel et al., 2020) to recover accuracy close to bf16, replacing a neighboring request or later text still flips model answers. We observe the same behavior in an existing fast FP8 kernel (Zhu et al., 2026). Because many of these flips trade one wrong answer for another, aggregate accuracy barely moves. Second, classical stability criteria based on algorithm coefficients (Ballard et al., 2016; Xie et al., 2026) assign identical scores to algorithms with vastly different quantized errors. Algebraically equivalent sign variants of Strassen’s algorithm tie under every criterion we analyze (Malik & Becker, 2019; Dumas et al., 2026), yet their quantized language-modeling perplexities can differ by orders of magnitude.

Since standard evaluations cannot guarantee prefix invariance, the property must be built into the realization itself. A natural approach is to forbid every intermediate product from reading any later token row, yet we prove that this restriction eliminates all multiplication savings. Saving multiplications requires sharing mixed-row products across output rows and canceling later-row terms afterward, so prefix invariance must hold at the output rather than inside each product.

Our key idea is to make cancellation exact before rescaling (Figure 1). For fast algorithms with integer coefficients, we bound the 8-bit inputs so block sums fit in int8 without rounding. We then compute products and recombine them in exact integer arithmetic, rescaling only after cross terms cancel. Under simple range and scale-grouping conditions, this construction guarantees bit-for-bit equality to classical row-wise int8 multiplication at the same quantization specification. Every such realization therefore inherits prefix invariance, and equivalent sign choices produce identical outputs.

Because fast and classical int8 produce identical outputs at the same quantization specification, choosing between them becomes a pure cost decision. Turning fewer block multiplications into wall-clock GPU speedup still requires rethinking kernel layout. Forming block sums inside the main multiplication loop spills registers and leaves Tensor Cores underutilized. By preparing block sums outside the loop and pipelining products back to back, our certified one-level and two-level Strassen kernels run faster than classical int8 on NVIDIA H20.

We deploy one-level Strassen in SGLang (Zheng et al., 2024) on NVIDIA H20, pairing online activation rotation (Ashkboos et al., 2024) with GPTQ weights (Frantar et al., 2023). In batched serving, it preserves zero cross-request interference and achieves lower long-context excess loss over bf16 than stock FP8 across 8B–70B models, while also beating FP8 given the same rotation and GPTQ options on 8B models. Alongside these consistency and quality gains, it raises serving throughput by 1.2–5.6% over stock FP8 and runs faster than its bit-identical classical int8 counterpart at the same quantization specification on 8B workloads.

We make three contributions.

- •

**Prefix invariance in low precision (Section 3).** We show how fast FP8 breaks prefix invariance in batched inference and likelihood scoring even after accuracy repair, and why classical stability criteria cannot separate sign variants with diverging quantized errors.

- •

**Lower bounds and exact cancellation (Section 4).** We prove that forbidding intermediate products from reading later rows eliminates multiplication savings, and construct realizations on bounded 8-bit integers that guarantee bit-for-bit equality to classical row-wise int8 at the same quantization specification while saving block multiplications.

- •

**GPU kernels and serving performance (Section 5).** We build Strassen kernels that beat classical int8 on NVIDIA H20 and raise SGLang throughput over stock FP8 and same-specification classical int8 on 8B workloads, preserving zero cross-request interference with lower long-context excess loss over bf16 than stock FP8.

## 2 Prefix invariance and quantized realizations

### 2.1 Prefix invariance versus deterministic inference

In an autoregressive language model, position $t$’s _allowed prefix_ comprises the tokens of its sequence through position $t$, excluding later tokens and other batched requests. _Prefix invariance_ requires that under a fixed input shape and execution plan, any two inputs agreeing on that prefix yield the same output there (Kim et al., 2026). Attention enforces this boundary via the causal mask, yet Kim et al. (2026) show the mask alone does not suffice when another layer mixes positions. A linear layer preserves prefix invariance when its matrix multiplication is _row-local_, meaning each output row depends only on its own input row. A fast FP8 kernel breaks row locality by rounding cross-row block sums, letting later tokens alter earlier positions and batched requests alter one another.

Prefix invariance differs from _deterministic inference_ (He & Thinking Machines Lab, 2025; The SGLang Team, 2025) and reproducible floating-point summation (Ahrens et al., 2020). Deterministic inference keeps a fixed request’s output unchanged across execution plans, such as varying batch sizes, typically by fixing reduction order over fixed summands. Reproducible summation likewise makes sums independent of summation order. Prefix invariance instead fixes shape and execution plan, asking which text can enter an output. Because fast matrix multiplication changes which summands are formed, controlling reduction order alone cannot exclude disallowed text.

### 2.2 Bilinear fast algorithms and sign variants

In a linear layer $C=AB$ with token rows in $A$ and output channels in $B$, a bilinear fast algorithm partitions $A$ into $m\times k$ blocks $A_{il}$ and $B$ into $k\times n$ blocks $B_{lj}$, forming $R$ block-sum products

$$
M_{r}=\Bigl(\sum_{i,l}u_{r,il}\,A_{il}\Bigr)\Bigl(\sum_{l,j}v_{r,lj}\,B_{lj}\Bigr)\quad(r=1,\dots,R),\qquad C_{ij}=\sum_{r=1}^{R}w_{r,ij}\,M_{r}. \tag{1}
$$

The coefficients $(U,V,W)$ cancel cross terms in exact arithmetic while reducing $R$ below the classical $mkn$. _One-level Strassen_ sets $m=k=n=2$ with 7 block multiplications instead of 8, while _two-level Strassen_ uses $m=k=n=4$ with 49 instead of 64.

Multiple coefficient sets compute the same product. For diagonal sign matrices $D$, $E$, and $F$ flipping block rows or columns, rewriting $AB=D\,(DAE)(EBF)\,F$ absorbs those signs into $(U,V,W)$ without changing $R$ (Malik & Becker, 2019), yielding its _sign variants_. Removing global redundancies leaves 512 variants for two-level Strassen, derived in Appendix B. Choosing among equivalent formulations in finite precision is a classical problem, from fixed-point filters (Mullis & Roberts, 1976) to fast matrix multiplication equivalences (de Groote, 1978) searched for smaller error bounds (Dumas et al., 2026) or randomized over signs (Malik & Becker, 2019).

### 2.3 Quantization specifications and the reference operator

A _realization_ pairs an algorithm’s coefficients with its quantization and execution rules. For integer codes, a _quantization specification_ $c$ fixes every rule determining the output bits. On the input side, $c$ sets maximum code magnitudes $b_{A}$ and $b_{B}$, inner-dimension scale-group length $g$, which rows or columns each scale covers, the scaling rule, and rounding. On the output side, $c$ sets the precision and exact order of group rescaling and summation, plus the output format.

Our reference is the _classical int8 operator at $c$_, which multiplies each group’s integer codes exactly and rescales and sums them as $c$ prescribes. Because our specifications quantize each row of $A$ independently with per-group scales alongside per-group scales on $B$, output row $t$ depends solely on row $t$ of $A$, making this operator row-local and prefix-invariant. Holding a position’s allowed prefix and execution plan fixed while replacing disallowed text yields the tests of Section 3.

## 3 Accuracy and criteria do not certify prefix invariance

We now test low-precision fast matrix multiplication in batched inference and likelihood scoring, then examine classical stability criteria across equivalent sign variants. Neither task accuracy nor algorithm coefficients certify prefix invariance.

### 3.1 A neighboring request can alter a generated answer

In batched inference, fast FP8 linear layers let one request alter an independent neighbor’s generated answer even under separated attention, as Figure 2 shows. We pack a fixed NQ-open validation question (Kwiatkowski et al., 2019; Lee et al., 2019) alongside one of two equal-length neighbor passages with separated attention and no KV caching. Replacing only the neighbor text, we decode greedily for up to 16 new tokens so both runs share the same shape and execution plan through the first divergence. Because unrepaired fast FP8 degrades accuracy, we first repair two realizations using row equilibration (Dumitrescu, 1998; Ballard et al., 2016) and joint weight rounding (Nagel et al., 2020). These repaired paths cover one-level Strassen and a two-level algorithm chosen by the expected-error criterion $\Phi$ (Xie et al., 2026). We compare them alongside the separate and fused FP8 variants of FalconGEMM (Zhu et al., 2026) against two row-local controls, bf16 and DeepGEMM’s deployed FP8 matrix multiplication kernel (Zhao et al., 2025).

Figure 2: Co-batched NQ-open generation across 164 questions per model when only the neighbor changes under separated attention. Fast FP8 alters answers far more often than exact-match correctness, while row-local controls stay at 0%.

Figure 2 shows that cross-request interference is frequent in generation yet barely registers in accuracy. On Qwen2.5-14B-Instruct (Yang et al., 2024), the repaired two-level $\Phi$-selected path alters 51.8% of generated answers while changing exact-match correctness on only 6.7%. FalconGEMM and Llama-3.1-8B-Instruct (Grattafiori et al., 2024) display the same gap, whereas both row-local controls stay token-for-token identical on every question. A layer-0 KV probe on Qwen2.5-3B confirms perturbations enter before attention, with full NQ-open, five-model window, packed-pair, 32-candidate lookup, and operator-level SubCuber (Jangda, 2026) audits in Appendices C.3–C.6.

The same interference arises under a production serving engine’s own scheduler. Inside SGLang (Zheng et al., 2024), we co-schedule a fixed prompt with different equal-length neighbors across 112 comparisons per model, detailed in Appendix C.7. Under our one-level rank-7 FP8 adapter with DPS-integral `dps_int` coefficients, changing only the neighbor shifts input log probabilities in all 112 comparisons. It also alters the 32-token greedy continuation in 79 cases on Llama-3.1-8B-Instruct and 86 on Qwen3-8B (Yang et al., 2025). By contrast, bf16, stock SGLang FP8, and the certified one-level int8 path of Section 5 change 0 of 112 on both models.

### 3.2 Why near-bf16 accuracy hides prefix-invariance failures

To see why standard benchmarks miss these failures, we run a controlled likelihood-scoring audit on Qwen2.5-14B-Instruct following Kim et al. (2026). We test the first 240 items of OpenBookQA (Mihaylov et al., 2018) and ARC-Easy (Clark et al., 2018). Likelihood scoring evaluates every token of a candidate answer in one pass, placing later answer tokens in the input while earlier ones are scored. For each token at position $p$, we fix its allowed prefix through $p-1$ and replace $p$ onward with the bf16 greedy continuation or unrelated C4 filler. We then score the _original_ token at $p-1$ under the exact same shape and execution plan.

Table 1: Likelihood-scoring audit on Qwen2.5-14B-Instruct across the first 240 test items per task. Original accuracy and choices changed under bf16 greedy continuation or C4 filler replacement, with 95% bootstrap intervals in Appendix C.1.

|                                     | OpenBookQA (%) |               |               | ARC-Easy (%) |               |
| ----------------------------------- | -------------- | ------------- | ------------- | ------------ | ------------- |
| Realization                         | Orig. acc.     | Chg. (greedy) | Chg. (filler) | Orig. acc.   | Chg. (filler) |
| bf16 model                          | 34.58          | 0.00          | 0.00          | 84.17        | 0.00          |
| Row-local FP8 kernel                | 33.75          | 0.00          | 0.00          | 83.33        | 0.00          |
| Two-level Strassen, unrepaired      | 18.75          | 34.58         | 37.92         | 39.58        | 60.00         |
| One-level Strassen, repaired        | 35.42          | 5.83          | 7.08          | 82.50        | 6.67          |
| Two-level $\Phi$-selected, repaired | 32.92          | 10.00         | 7.92          | 80.83        | 12.08         |
| FalconGEMM, separate                | 31.67          | 7.50          | 7.50          | 80.00        | 10.83         |
| FalconGEMM, fused                   | 32.92          | 4.17          | 4.58          | 78.33        | 14.17         |

Restoring accuracy close to bf16 does not restore prefix invariance, as Table 1 shows. On OpenBookQA under greedy continuation, both repairs recover near-bf16 accuracy yet still alter 5.83% and 10.00% of chosen answers. FalconGEMM and the filler and ARC-Easy columns exhibit the same separation, while both row-local controls change no choices in any column. Underlying token scores move more broadly, shifting at 80.14% and 89.00% of OpenBookQA’s 3308 candidate positions under the two repairs, in Appendix C.1. Because the row-local FP8 kernel uses the same FP8 format without moving a single score, the failure stems from rounding sums that mix token rows.

Inspecting the changed items explains why aggregate accuracy barely reacts. Among the 14 OpenBookQA choices changed by the one-level repair, 9 switch from one wrong answer to another. Only 3 move from correct to wrong and 2 from wrong to correct, with all 14 items listed in Appendix C.2. Aggregate accuracy therefore stays nearly untouched, and even correctness-flip diagnostics (Dutta et al., 2024) miss this wrong-to-wrong majority.

### 3.3 What coefficient stability criteria cannot see

Classical numerical analysis compares fast algorithms through stability criteria computed from their coefficients, yet coefficients alone neither certify prefix invariance nor separate realizations with diverging quantized errors. Holding two-level Strassen’s coefficients fixed, prefix invariance fails under mixed-row FP8 rounding yet holds bit for bit on bounded integer codes in Section 4. Even under a fixed FP8 schedule, every criterion we analyze depends only on coefficient magnitudes and sparsity, covering $\Phi$ (Xie et al., 2026), nonzero count, maximum magnitude, and $Q$ and $E$ (Ballard et al., 2016). Flipping block signs leaves every score unchanged across all 512 sign variants of two-level Strassen, echoing bounds proved sign-invariant (Malik & Becker, 2019, Proposition 10) and accuracy searches that exclude orthogonal sign flips (Dumas et al., 2026, Lemma 26). Random-matrix checks with independent entries symmetric about zero (Jangda, 2026; Dai & Lim, 2023; Lu et al., 2026) are equally blind because sign flips preserve that distribution, echoing zero-mean tests across fast algorithms (Ballard et al., 2016).

Figure 3: Teacher-forced WikiText-2 perplexity over bf16 for two-level Strassen sign variants under mixed-row FP8. **A:** All 512 Qwen2.5-14B variants versus constant stability criteria. **B:** Valid-orbit ranges (508–512 variants) across seven models versus row-local FP8.

On real model activations, however, these criterion-identical variants diverge sharply in error magnitude, as Figure 3A shows. On Qwen2.5-14B-Instruct, their teacher-forced WikiText-2 (Merity et al., 2017) perplexity ratios span 772.4$\times$, with Strassen’s original signs deep in the catastrophic tail. Flipping a single sign alone can change perplexity by up to 761.0$\times$. Across seven models from five families in Figure 3B, the valid-orbit spread runs from 1.07$\times$ to 772.4$\times$ while row-local FP8 stays near bf16. Rescoring four Qwen2.5-14B variants with independent filler preserves 0.985$\times$ of their teacher-forced spread on the same scored positions, with 95% window-bootstrap interval [0.863, 1.141]. This check confirms that error magnitude drives the spread rather than teacher-forcing leakage alone, with full tables and mechanism controls in Appendix B. Section 4 resolves both failures together using bounded integer codes at a fixed quantization specification $c$, where every certified sign variant computes the exact same row-local operator bit for bit.

## 4 Certified realizations on bounded integer codes

Because neither task accuracy nor stability criteria certify prefix invariance, the realization itself must guarantee that disallowed tokens cancel. Doing so without losing multiplication savings depends on where prefix safety can live inside a fast algorithm.

### 4.1 Why prefix-safe products forfeit the saving

A natural first attempt is to prevent every intermediate product $M_{r}$ in (1) from mixing a later token row into an earlier output row. One-level Strassen shows why this fails immediately. When $A$ and $B$ are partitioned into $2\times 2$ blocks, the shared product $M_{1}=(A_{11}+A_{22})(B_{11}+B_{22})$ feeds both $C_{11}$ and $C_{22}$. In the top-left output block $C_{11}=M_{1}+M_{4}-M_{5}+M_{7}$, all terms carrying the later block row $A_{22}$ cancel identically across $M_{1}$, $M_{4}$, and $M_{7}$, giving

$$
A_{22}\bigl[(B_{11}+B_{22})+(B_{21}-B_{11})-(B_{21}+B_{22})\bigr]=0. \tag{2}
$$

Sharing $M_{1}$ across output rows is precisely how Strassen trims eight block multiplications to seven. Rounding mixed block sums in FP8 disrupts (2) and leaks $A_{22}$ into $C_{11}$, as Figure 1 illustrates.

This tension is structural rather than specific to Strassen. In a linear layer, the rows of $A$ represent token positions partitioned into $m$ contiguous block rows. A product $M_{r}$ reads block row $i$ of $A$ if $u_{r,il}\neq 0$ for some $l$, and feeds block row $i$ of $C$ if $w_{r,ij}\neq 0$ for some $j$. We call a bilinear algorithm _prefix-safe product by product_ if no product reads a block row $i^{\prime}$ coming after any block row $i$ it feeds. Under row-local quantization and rounding, such an algorithm keeps later tokens out of earlier outputs, yet it cannot save multiplications.

###### Theorem 1

_Any algorithm of the form (1) that is prefix-safe product by product uses $R\geq mkn$ block multiplications, and the classical algorithm attains the bound._

The proof in Appendix A rests on a simple counting argument. To reconstruct $A_{i\cdot}B$, each block row $i$ needs at least $kn$ products that both read and feed row $i$. Forbidding any product that feeds row $i$ from reading a later row $i^{\prime}>i$ makes these $m$ product sets pairwise disjoint, forcing at least $mkn$ products. The same argument applies along the inner dimension, where quantization scales sit.

###### Theorem 2

_Any algorithm of the form (1) in which no product reads two block columns of $A$, or no product reads two block rows of $B$, uses $R\geq mkn$ block multiplications._

Together, Theorems 1 and 2 pin down the design constraint for any multiplication-saving realization. Its intermediate products must mix both token rows and inner-dimension blocks. Prefix invariance therefore cannot be enforced inside individual products and must instead be restored by exact cancellation at the output. Likewise, mixing along the inner dimension prevents applying arbitrary independent scales to mixed blocks after multiplication, as Lemma 1 in Appendix A formalizes.

### 4.2 Exact integer cancellation and the static certificate

Figure 4: Classical int8 at $c$ (**A**) versus certified one-level Strassen at $b=63$ (**B**). Conditions (i)–(iii) keep block sums, products, and recombination exact in one group so both match before rescaling.

Classical int8 matrix multiplication already separates exact integer arithmetic from floating-point rescaling. Under a fixed quantization specification $c$ from Section 2.3, each token row of $A$ and output column of $B$ is quantized independently into integer codes bounded by $b_{A}$ and $b_{B}$. Along the inner dimension, these codes are partitioned into scale groups of length $g$. Classical int8 multiplies each group’s integer codes exactly before rescaling and accumulating group results in the precision and order set by $c$. Our construction leaves both input quantization and output rescaling untouched. It replaces only the tile-level integer product, called a _call_, with an integer-coefficient fast algorithm. Whenever every call returns its exact integer product inside one scale group, both branches in Figure 4 meet at identical group integers before any scale is applied. The two realizations therefore produce bit-for-bit identical outputs on every input.

Three static conditions ensure this exact join. Let $L_{A}=\max_{r}\sum_{i,l}|u_{r,il}|$ and $L_{B}=\max_{r}\sum_{l,j}|v_{r,lj}|$ be the maximum input block-sum $\ell_{1}$ norms, $L_{W}=\max_{i,j}\sum_{r}|w_{r,ij}|$ be the maximum output recombination weight, and $h$ be the inner block length.

###### Proposition 1

_Let a realization quantize, rescale, and accumulate identically to the classical int8 operator at a quantization specification $c$, while computing the integer product tile by tile using calls of an integer-coefficient algorithm of the form (1). Suppose that (i) $L\_{A}b\_{A}\leq 127$ and $L\_{B}b\_{B}\leq 127$, (ii) $\max\{L\_{W}h(L\_{A}b\_{A})(L\_{B}b\_{B}),\,gb\_{A}b\_{B}\}<2^{31}$ for int32 accumulation (or $<2^{24}$ for exact integers in fp32), and (iii) each call lies within a single scale group along the inner dimension. Then on every input the realization computes the output of the classical int8 operator at $c$, bit for bit._

Condition (i) keeps every mixed block sum inside signed int8 without rounding, while condition (ii) keeps every intermediate product, recombined block, and group sum exact in the accumulator. Condition (iii) confines each call to one inner-dimension scale group, as Figure 4 shows. The range bounds in (i) and (ii) adapt exact-integer fast multiplication over finite fields (Dumas et al., 2009, Theorem 3.1) and share the exact-cancellation principle of modular precision emulation (Ozaki et al., 2026; Lu et al., 2026). Condition (iii) extends that guarantee from bare integer products to the quantized operator at $c$. Because all three checks depend only on the algorithm coefficients, tiling, and $c$, they verify statically before any input. Every certified sign variant therefore returns identical output bits and inherits row-local prefix invariance, resolving both failures of Section 3.

##### Instantiating the deployed one-level configuration.

One-level Strassen uses 7 block multiplications instead of 8 with $L_{A}=L_{B}=2$ and $L_{W}=4$, so condition (i) directly admits codes up to $b_{A}=b_{B}=63$ without overflow correction. In our deployed SGLang setup of Section 5, activations undergo an online block Hadamard rotation (Ashkboos et al., 2024) before per-token quantization across the entire inner dimension $g=K$. Rotated weights use GPTQ codes (Frantar et al., 2023) with one scale per output channel. Because each one-level call spans one full-$K$ group with block length $h=K/2$, Proposition 1’s arithmetic checks simplify to

$$
2\cdot 63=126\leq 127,\qquad\max\{4h\cdot 126^{2},\;g\cdot 63^{2}\}=31{,}752\,K<2^{31}. \tag{3}
$$

Both bounds hold across all reported projection widths up to $K=17{,}408$. In Section 5.1, the GPU kernel’s inner loop step of 256 is purely a scheduling tile and does not change $h$. Across all 4,736 checked fast calls of the verified one-level implementation at this specification, bf16 outputs match classical int8 bit for bit, as detailed in Appendix D.

### 4.3 Depth, code headroom, and quality tradeoffs

Two-level Strassen cuts block multiplications further to 49/64 of classical int8, or 0.7656$\times$, trading extra arithmetic savings against quantization headroom. Recursing twice doubles $L_{A}$ and $L_{B}$ to 4 and raises $L_{W}$ to 16, tightening direct int8 certification under condition (i) to $b=31$. At that bound, Appendix D verifies bit-for-bit equality to classical int8 across all 512 sign variants on synthetic tiles and across all checked linear layers of four models.

Keeping full-range int8 codes at two levels requires a different mechanism because unsplit block sums exceed signed int8. Quantized Winograd convolution absorbs intermediate growth by clipping and retraining (Mori et al., 2024). To preserve exact bitwise equality at $b=127$, we instead split each overflowing block sum into an int8 remainder and a sparse overflow term under a separate certificate in Appendix D. Modeled across all 1,036 non-output linear layers of four models in Appendix E, entrywise sparse correction keeps arithmetic multiplications below classical int8 at 0.863–0.885$\times$. By contrast, dense correction over overflowing rows or inner-dimension columns forfeits the saving, rising to 2.01–2.19$\times$ for rows and 2.51–2.72$\times$ for columns.

Table 2: WikiText-2 raw excess NLL over bf16 on eight 2,048-token chunks ($10^{-3}$ nats/token $\downarrow$) and mults. Left: deployed 1-level ($b=63$, full-$K$, rotation, GPTQ) vs. block and best opt. FP8. Right: unrotated 2-level ($g=128$), $b=31$ and $b=127$ (^*∗*modeled entrywise, 1,036 layers).

|                   | Deployed operator and FP8 alternatives |           |               | Two levels, $g=128$ |                           |
| ----------------- | -------------------------------------- | --------- | ------------- | ------------------- | ------------------------- |
| Model             | **1-level, $b=63$**                    | Block FP8 | Best opt. FP8 | Direct, $b=31$      | Corr., $b=127$            |
| Qwen2.5-14B       | $11.8$                                 | $13.7$    | $16.3$        | $60.7$              | $3.2$                     |
| Llama-3.1-8B      | $4.1$                                  | $5.9$     | $5.4$         | $14.5$              | $1.8$                     |
| OLMo-2-7B         | $0.3$                                  | $2.3$     | $-3.1$        | $11.0$              | $-0.4$                    |
| Qwen3-8B          | $1.3$                                  | $1.4$     | $1.2$         | $-5.5$              | $0.0$                     |
| Mults / classical | $7/8$                                  | $1$       | $1$           | $49/64$             | $0.863\text{--}0.885^{*}$ |

Table 2 pairs raw WikiText-2 excess NLL with relative multiplication counts across our deployed one-level and grouped two-level operators. In the right block, reducing the grouped code bound from 127 to 31 degrades three of the four models, raising Qwen2.5-14B excess NLL from $3.2$ to $60.7\times 10^{-3}$ nats/token. In the left block, deployed one-level Strassen at $b=63$ avoids overflow correction altogether. With online rotation and GPTQ, it lowers raw excess NLL below plain block FP8 on all four models and tracks each model’s best FP8 variant given those options. Eight short WikiText-2 chunks leave these small differences statistically unresolved, with temperature-adjusted NLL and grouped OpenBookQA accuracy in Appendix D. Section 5.3 settles that quality comparison on 32 long-context books in SGLang, once Section 5.1 turns these savings into GPU speedups.

## 5 Certified kernels and end-to-end serving on H20

Once a quantization specification $c$ is fixed, Proposition 1 guarantees that a certified fast realization returns the exact same output bits as classical int8. Choosing between them therefore becomes a pure cost decision that cannot compromise prefix invariance or model accuracy.

### 5.1 Separate-pass GPU kernels and hardware boundaries

Turning fewer block multiplications into GPU wall-clock speedup requires both full-$K$ execution and separating block-sum preparation from Tensor Core work. In our initial grouped Triton kernel, forming activation block sums inside the main loop spills registers, while small scale groups split each call into short, underutilized products. Our initial breakdown in Appendix E quantifies both effects, echoing the register pressure seen in earlier GPU Strassen designs (Huang et al., 2018). Our optimized kernels in Triton’s Gluon dialect (Tillet et al., 2019) remove both bottlenecks by operating over full-$K$ scales and staging activation block sums in a separate pass. Using precomputed or per-call weight block sums, the one-level kernel streams all seven block products back to back through one asynchronous load pipeline. It writes each output quadrant as soon as its integer accumulation finishes. Our two-level kernel extends this pipelined design across all 49 block products, keeping inner partial sums in registers and outer partial sums in a per-block scratch buffer.

Table 3: Certified kernel runtime relative to classical int8 at fixed specification $c$ across 8,192 token rows (lower is faster) for optimized H20 Gluon kernels and matched earlier complete calls.

| Kernel                                                                           | GPU      | Timed scope                                       | Rel. time           |
| -------------------------------------------------------------------------------- | -------- | ------------------------------------------------- | ------------------- |
| _Optimized Gluon kernels on H20_                                                 |          |                                                   |                     |
| One-level, $K$ step 256                                                          | H20      | Kernel only, stored block sums (8 shapes, 8B–70B) | 0.892–0.916$\times$ |
| Two-level, full $K$                                                              | H20      | Per-layer total, quant. & act. sums (4 models)    | 0.81–0.86$\times$   |
| _Matched earlier complete one-level calls, $K$ step 128 (median over 13 shapes)_ |          |                                                   |                     |
| One-level, $K$ step 128                                                          | H20      | Complete call, quant. & act. sums                 | 0.925$\times$       |
| One-level, $K$ step 128                                                          | H100 SXM | Complete call, quant. & act. sums                 | 1.32$\times$        |

On NVIDIA H20, both certified kernels beat classical int8 at the same specification $c$ while returning identical output bits, as Table 3 summarizes. With stored block sums under sustained load, the one-level kernel approaches its $7/8$ arithmetic floor across 8B–70B projection shapes. Across all four models, per-layer totals of the full-$K$ two-level kernel reach 0.81–0.86$\times$ classical int8 even with activation quantization and block sums included. Whether half-size products pay off still depends on how efficiently a GPU executes smaller tiles. On our earlier matched $K$-step-128 complete-call benchmark in Table 3 and Appendix E, median runtime reverses from faster on H20 to 1.32$\times$ on H100 SXM. Certification turns this hardware boundary into a clean dispatch rule, since selecting classical int8 on H100 at fixed $c$ keeps the faster kernel without altering a single output bit.

### 5.2 End-to-end serving throughput in SGLang

The H20 kernel speedup carries into end-to-end serving in SGLang (Zheng et al., 2024) while preserving the zero cross-request interference from Section 3.1. Across quantized linear projections, our plugin pairs online block Hadamard activation rotation with GPTQ weights at code bound 63 for both operands, raising only full-attention QKV activations to 127. Those QKV projections and calls below 1,024 token rows run classical int8, while the remaining quantized calls dispatch to certified one-level Strassen, with per-layer routing in Appendix E. Table 4 reports throughput across four random-token workloads against stock FP8 and a bit-identical classical int8 twin at fixed $c$.

Table 4: End-to-end SGLang throughput gains on H20 across four random-token workloads against stock FP8 (top and middle) and the separate 8B bit-identical classical int8 twin at fixed $c$ (bottom).

| Model                                                                          | Prefill   | Long  | Chat      | Agent |
| ------------------------------------------------------------------------------ | --------- | ----- | --------- | ----- |
| _vs. stock SGLang FP8 (bf16 attention)_                                        |           |       |           |       |
| Qwen3-8B                                                                       | +5.0%     | +3.7% | +2.5%     | +1.5% |
| Llama-3.1-8B-Instruct                                                          | +5.5%     | +3.8% | +4.7%     | +1.4% |
| Qwen3.8-27B                                                                    | +2.0%     | +2.1% | +3.5%     | +1.2% |
| Llama-3.3-70B-Instruct                                                         | +5.0%     | +4.3% | +5.6%     | +1.7% |
| _vs. stock SGLang FP8 (FP8 attention and FP8 KV cache)_                        |           |       |           |       |
| Qwen3-8B                                                                       | +4.5%     | +3.7% | +2.3%     | +1.9% |
| Llama-3.1-8B-Instruct                                                          | +6.1%     | +5.3% | +5.5%     | +3.2% |
| Llama-3.3-70B-Instruct                                                         | +4.4%     | +4.0% | +5.5%     | +2.6% |
| _vs. bit-identical classical int8 twin at fixed $c$ (8B models, separate run)_ |           |       |           |       |
| Qwen3-8B & Llama-3.1-8B                                                        | +4.3–6.7% |       | +1.4–2.9% |       |

Comparing against the classical int8 twin isolates the speedup of Strassen at fixed $c$. On both 8B models, certified one-level Strassen lifts compute-heavy prefill and long-prompt throughput by 4.3–6.7%. The smaller differences on decode-heavier chat and agent sessions in Table 4 lie within the 3.5% launch-to-launch spread. Against stock SGLang FP8, the deployed path improves every tested model and workload across both attention backends. Throughput rises by up to 5.6% across four models with bf16 attention and up to 6.1% across three models with FP8 attention and an FP8 KV cache. End-to-end gains sit below the isolated kernel reduction because activation preparation, attention, and decode share total serving time, with workload setups and prefill profiling in Appendix E.

### 5.3 Long-context quality against stock and optimized FP8

Figure 5: SGLang excess NLL over bf16 on 32 disjoint PG-19 books (bf16 attention). **A:** Deployed int8 ($b=63$) against stock FP8 and each 8B model’s best optimized FP8 (GPTQ amax on Qwen3-8B; rotation + GPTQ MSE on Llama-3.1-8B). **B:** Paired 95% bootstrap CIs.

Because the throughput benchmarks use random token streams, we evaluate serving quality separately on 32 long-context PG-19 books (Rae et al., 2019) disjoint from GPTQ calibration in Figure 5. Against stock FP8 with bf16 attention, deployed int8 lowers excess NLL over bf16 to 0.18–0.34$\times$ on the 8B and 27B models and to 0.71$\times$ on Llama-3.3-70B. It stays lower with FP8 attention and an FP8 KV cache, as Appendix E reports. To isolate our int8 specification from rotation and GPTQ, we give SGLang’s FP8 path those options across three weight-scale rules on both 8B models, in Appendix D. Even each model’s best tested FP8 configuration still incurs 1.9$\times$ the deployed excess loss on Qwen3-8B and 3.0$\times$ on Llama-3.1-8B. Both paired 95% bootstrap intervals lie strictly below zero in Figure 5B, confirming a clear long-context advantage. The quality edge thus comes from the chosen row-local int8 specification $c$. Certified one-level Strassen then lets SGLang serve that exact operator faster than stock FP8 and its 8B classical int8 twin without risking prefix invariance.

## 6 Conclusion

Fast matrix multiplication in low-precision language models cannot be judged by accuracy alone, because mixed-row rounding breaks prefix invariance across tokens and batched requests. We show that accuracy repair and the stability criteria we analyze miss these failures, while isolating individual products forfeits multiplication savings. We construct certified realizations on bounded integer codes with exact cancellation before rescaling, matching row-local classical int8 bit for bit under the same quantization specification. Under that fixed specification, execution becomes a pure cost decision. Our certified kernels beat classical int8 on NVIDIA H20, and our SGLang deployment raises throughput over stock FP8 with lower long-context loss.

### Acknowledgments

This work was partially supported by the Fundamental and Interdisciplinary Disciplines Breakthrough Plan of the Ministry of Education of China (No. JYB2025XDXM118) and the National Natural Science Foundation of China under Grant Nos. U25A6023 and 92464301. Tao Xie is also affiliated with the Key Laboratory of High Confidence Software Technologies (Peking University), Ministry of Education, China; Shanghai Institute of Systems for Open Computing, China; and School of Computer Science and Engineering, Southeast University, China.

### AI use statement

In this work, we used generative AI tools to assist with research ideation and execution, including implementing the methods, running the experiments and analyzing their results, and to assist in proving the mathematical claims. We have not used generative AI tools to generate synthetic data sets or for translation, and cleaning or reformatting data sets and qualitative data analysis are not applicable to this work. Additionally, we used generative AI tools to find related work and to help draft and polish the text. We have reviewed all AI-assisted work. We take responsibility for the final content of this work, including text, claims or artifacts produced with the aid of generative AI.

### Reproducibility statement

Section 2.3 defines the quantization specification $c$ and the row-local classical int8 reference operator, and Appendix A provides complete proofs for Section 4. Appendices B–E detail the experimental protocols, controls, overflow-correction certificate, and kernel and serving measurements, while Appendix F maps every result family to its arithmetic and hardware. Code, kernels, SGLang plugins, and sanitized aggregate summaries verifying the printed results are available at `https://github.com/xieTwim/fast-matmul-consistency-artifact`.

## References

- Ahrens et al. (2020) Willow Ahrens, James Demmel, and Hong Diep Nguyen. Algorithms for efficient reproducible floating point summation. _ACM Transactions on Mathematical Software_, 46(3):1–49, 2020. doi: 10.1145/3389360.
- Ashkboos et al. (2024) Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, and James Hensman. QuaRot: Outlier-free 4-bit inference in rotated LLMs. In _Advances in Neural Information Processing Systems 37 (NeurIPS 2024)_, pp. 100213–100240, 2024. doi: 10.52202/079017-3180. URL `https://proceedings.neurips.cc/paper_files/paper/2024/hash/b5b939436789f76f08b9d0da5e81af7c-Abstract-Conference.html`.
- Ballard et al. (2016) Grey Ballard, Austin R. Benson, Alex Druinsky, Benjamin Lipshitz, and Oded Schwartz. Improving the numerical stability of fast matrix multiplication. _SIAM Journal on Matrix Analysis and Applications_, 37(4):1382–1418, 2016. doi: 10.1137/15M1032168.
- Clark et al. (2018) Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? Try ARC, the AI2 reasoning challenge, 2018.
- Dai & Lim (2023) Zhen Dai and Lek-Heng Lim. Numerical stability and tensor nuclear norm. _Numerische Mathematik_, 155:345–376, 2023. doi: 10.1007/s00211-023-01377-5.
- de Groote (1978) Hans F. de Groote. On varieties of optimal algorithms for the computation of bilinear mappings. II. Optimal algorithms for $2\times 2$-matrix multiplication. _Theoretical Computer Science_, 7(2):127–148, 1978. doi: 10.1016/0304-3975(78)90045-2.
- Dumas et al. (2009) Jean-Guillaume Dumas, Pascal Giorgi, and Clément Pernet. Dense linear algebra over word-size prime fields: the FFLAS and FFPACK packages, 2009. Version v3, 14 January 2009. Journal version: ACM Trans. Math. Softw. 35(3), 2008, pp. 1–42, doi:10.1145/1391989.1391992.
- Dumas et al. (2026) Jean-Guillaume Dumas, Clément Pernet, and Alexandre Sedoglavic. Towards automated generation of fast and accurate algorithms for recursive matrix multiplication. _J. Symb. Comput._, 134:102524, 2026. doi: 10.1016/J.JSC.2025.102524. URL `https://doi.org/10.1016/j.jsc.2025.102524`. Preprint: arXiv:2506.19405.
- Dumitrescu (1998) Bogdan Dumitrescu. Improving and estimating the accuracy of Strassen’s algorithm. _Numerische Mathematik_, 79(4):485–499, June 1998. ISSN 0945-3245. doi: 10.1007/s002110050348. URL `http://dx.doi.org/10.1007/s002110050348`.
- Dutta et al. (2024) Abhinav Dutta, Sanjeev Krishnan, Nipun Kwatra, and Ramachandran Ramjee. Accuracy is not all you need, 2024. URL `https://arxiv.org/abs/2407.09141`.
- Fawzi et al. (2022) Alhussein Fawzi, Matej Balog, Aja Huang, Thomas Hubert, Bernardino Romera-Paredes, Mohammadamin Barekatain, Alexander Novikov, Francisco J. R. Ruiz, Julian Schrittwieser, Grzegorz Swirszcz, David Silver, Demis Hassabis, and Pushmeet Kohli. Discovering faster matrix multiplication algorithms with reinforcement learning. _Nature_, 610(7930):47–53, October 2022. ISSN 1476-4687. doi: 10.1038/s41586-022-05172-4. URL `http://dx.doi.org/10.1038/s41586-022-05172-4`.
- Frantar et al. (2023) Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. GPTQ: Accurate post-training quantization for generative pre-trained transformers. In _The Eleventh International Conference on Learning Representations, ICLR 2023_. OpenReview.net, 2023. URL `https://arxiv.org/abs/2210.17323`.
- Grattafiori et al. (2024) Aaron Grattafiori et al. The Llama 3 herd of models, 2024. URL `https://arxiv.org/abs/2407.21783`.
- Guo et al. (2017) Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. On calibration of modern neural networks, 2017. URL `https://arxiv.org/abs/1706.04599`.
- He & Thinking Machines Lab (2025) Horace He and Thinking Machines Lab. Defeating nondeterminism in LLM inference. Thinking Machines Lab: Connectionism, September 2025. URL `https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/`.
- Huang et al. (2018) Jianyu Huang, Chenhan D. Yu, and Robert A. van de Geijn. Implementing Strassen’s algorithm with CUTLASS on NVIDIA Volta GPUs, 2018. URL `https://arxiv.org/abs/1808.07984`.
- Jangda (2026) Abhinav Jangda. Compiling Strassen-like matrix multiplication algorithms to fast CUDA kernels. _Proceedings of the ACM on Programming Languages_, 10(PLDI):505–530, June 2026. ISSN 2475-1421. doi: 10.1145/3808267. URL `http://dx.doi.org/10.1145/3808267`.
- Jiang et al. (2023) Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, Lélio Renard Lavaud, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Thibaut Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. Mistral 7B, 2023. URL `https://arxiv.org/abs/2310.06825`.
- Kim et al. (2026) Taebong Kim, Youngsik Hong, Minsik Kim, Sunyoung Choi, Jaewon Jang, and Minseo Kim. The mask is not the model: Auditing prefix invariance in attention, state-space, and hybrid sequence models, 2026. URL `https://arxiv.org/abs/2608.22876`.
- Kwiatkowski et al. (2019) Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, Kristina Toutanova, Llion Jones, Matthew Kelcey, Ming-Wei Chang, Andrew M. Dai, Jakob Uszkoreit, Quoc Le, and Slav Petrov. Natural questions: A benchmark for question answering research. _Transactions of the Association for Computational Linguistics_, 7:453–466, 2019. doi: 10.1162/tacl_a_00276.
- Lee et al. (2019) Kenton Lee, Ming-Wei Chang, and Kristina Toutanova. Latent retrieval for weakly supervised open domain question answering. In _Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics_, pp. 6086–6096. Association for Computational Linguistics, 2019. doi: 10.18653/v1/P19-1612.
- Lu et al. (2026) Denghui Lu, Alexander Maeder, Mathieu Luisier, and Alexandros Nikolaos Ziogas. EmuGEMM: Fused Tensor Core kernels for precision emulation in matrix multiplication, 2026. URL `https://arxiv.org/abs/2606.25453`.
- Malik & Becker (2019) Osman Asif Malik and Stephen Becker. Randomization of approximate bilinear computation for matrix multiplication, 2019. URL `https://arxiv.org/abs/1905.07439`.
- Merity et al. (2017) Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer sentinel mixture models. In _5th International Conference on Learning Representations, ICLR 2017, Toulon, France, April 24-26, 2017, Conference Track Proceedings_. OpenReview.net, 2017. URL `https://openreview.net/forum?id=Byj72udxe`.
- Mihaylov et al. (2018) Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a suit of armor conduct electricity? A new dataset for open book question answering, 2018. URL `https://arxiv.org/abs/1809.02789`.
- Mori et al. (2024) Pierpaolo Mori, Lukas Frickenstein, Shambhavi Balamuthu Sampath, Moritz Thoma, Nael Fasfous, Manoj Rohit Vemparala, Alexander Frickenstein, Christian Unger, Walter Stechele, Daniel Mueller-Gritschneder, and Claudio Passerone. Wino vidi vici: Conquering numerical instability of 8-bit Winograd convolution for accurate inference acceleration on edge. In _Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)_, pp. 53–62, January 2024. URL `https://openaccess.thecvf.com/content/WACV2024/html/Mori_Wino_Vidi_Vici_Conquering_Numerical_Instability_of_8-Bit_Winograd_Convolution_WACV_2024_paper.html`.
- Mullis & Roberts (1976) C. Mullis and R. Roberts. Synthesis of minimum roundoff noise fixed point digital filters. _IEEE Transactions on Circuits and Systems_, 23(9):551–562, September 1976. ISSN 0098-4094. doi: 10.1109/tcs.1976.1084254. URL `http://dx.doi.org/10.1109/TCS.1976.1084254`.
- Nagel et al. (2020) Markus Nagel, Rana Ali Amjad, Mart van Baalen, Christos Louizos, and Tijmen Blankevoort. Up or down? Adaptive rounding for post-training quantization, 2020. URL `https://arxiv.org/abs/2004.10568`.
- OLMo et al. (2024) Team OLMo, Pete Walsh, Luca Soldaini, Dirk Groeneveld, Kyle Lo, Shane Arora, Akshita Bhagia, Yuling Gu, Shengyi Huang, Matt Jordan, Nathan Lambert, Dustin Schwenk, Oyvind Tafjord, Taira Anderson, David Atkinson, Faeze Brahman, Christopher Clark, Pradeep Dasigi, Nouha Dziri, Allyson Ettinger, Michal Guerquin, David Heineman, Hamish Ivison, Pang Wei Koh, Jiacheng Liu, Saumya Malik, William Merrill, Lester James V. Miranda, Jacob Morrison, Tyler Murray, Crystal Nam, Jake Poznanski, Valentina Pyatkin, Aman Rangapur, Michael Schmitz, Sam Skjonsberg, David Wadden, Christopher Wilhelm, Michael Wilson, Luke Zettlemoyer, Ali Farhadi, Noah A. Smith, and Hannaneh Hajishirzi. 2 OLMo 2 furious. _arXiv.org_, 2024. doi: 10.48550/arXiv.2501.00656.
- Ozaki et al. (2026) Katsuhisa Ozaki, Yuki Uchino, and Toshiyuki Imamura. Ozaki scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique. _The International Journal of High Performance Computing Applications_, 2026. doi: 10.1177/10943420261467787.
- Paszke et al. (2019) Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban Desmaison, Andreas Kopf, Edward Yang, Zachary DeVito, Martin Raison, Alykhan Tejani, Sasank Chilamkurthy, Benoit Steiner, Lu Fang, Junjie Bai, and Soumith Chintala. PyTorch: An imperative style, high-performance deep learning library. In _Advances in Neural Information Processing Systems 32 (NeurIPS 2019)_, pp. 8024–8035, 2019. URL `https://proceedings.neurips.cc/paper_files/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html`.
- Rae et al. (2019) Jack W. Rae, Anna Potapenko, Siddhant M. Jayakumar, and Timothy P. Lillicrap. Compressive transformers for long-range sequence modelling, 2019. URL `https://arxiv.org/abs/1911.05507`.
- Raffel et al. (2019) Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer, 2019. URL `https://arxiv.org/abs/1910.10683`.
- Strassen (1969) Volker Strassen. Gaussian elimination is not optimal. _Numerische Mathematik_, 13(4):354–356, 1969. doi: 10.1007/BF02165411.
- The SGLang Team (2025) The SGLang Team. Towards deterministic inference in SGLang and reproducible RL training. LMSYS Org blog, September 2025. URL `https://www.lmsys.org/blog/2025-09-22-sglang-deterministic/`.
- Tillet et al. (2019) Philippe Tillet, H. T. Kung, and David Cox. Triton: An intermediate language and compiler for tiled neural network computations. In _Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL 2019)_, pp. 10–19, New York, NY, USA, 2019. ACM. doi: 10.1145/3315508.3329973.
- Touvron et al. (2023) Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, Dan Bikel, Lukas Blecher, Cristian Canton Ferrer, Moya Chen, Guillem Cucurull, David Esiobu, Jude Fernandes, Jeremy Fu, Wenyin Fu, Brian Fuller, Cynthia Gao, Vedanuj Goswami, Naman Goyal, Anthony Hartshorn, Saghar Hosseini, Rui Hou, Hakan Inan, Marcin Kardas, Viktor Kerkez, Madian Khabsa, Isabel Kloumann, Artem Korenev, Punit Singh Koura, Marie-Anne Lachaux, Thibaut Lavril, Jenya Lee, Diana Liskovich, Yinghai Lu, Yuning Mao, Xavier Martinet, Todor Mihaylov, Pushkar Mishra, Igor Molybog, Yixin Nie, Andrew Poulton, Jeremy Reizenstein, Rashi Rungta, Kalyan Saladi, Alan Schelten, Ruan Silva, Eric Michael Smith, Ranjan Subramanian, Xiaoqing Ellen Tan, Binh Tang, Ross Taylor, Adina Williams, Jian Xiang Kuan, Puxin Xu, Zheng Yan, Iliyan Zarov, Yuchen Zhang, Angela Fan, Melanie Kambadur, Sharan Narang, Aurelien Rodriguez, Robert Stojnic, Sergey Edunov, and Thomas Scialom. Llama 2: Open foundation and fine-tuned chat models, 2023. URL `https://arxiv.org/abs/2307.09288`.
- Wolf et al. (2020) Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Remi Louf, Morgan Funtowicz, Joe Davison, Sam Shleifer, Patrick von Platen, Clara Ma, Yacine Jernite, Julien Plu, Canwen Xu, Teven Le Scao, Sylvain Gugger, Mariama Drame, Quentin Lhoest, and Alexander Rush. Transformers: State-of-the-art natural language processing. In _Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations (EMNLP 2020)_, pp. 38–45. Association for Computational Linguistics, 2020. doi: 10.18653/v1/2020.emnlp-demos.6. URL `https://aclanthology.org/2020.emnlp-demos.6/`.
- Xie et al. (2026) Shuxiao Xie, Shuyang Xie, Yuan Cao, Dezhi Ran, Wei Yang, and Tao Xie. Fast matrix multiplication in FP8: Certified coefficient optimization and measured error, 2026. URL `https://arxiv.org/abs/2609.26077`.
- Yang et al. (2024) An Yang et al. Qwen2.5 technical report, 2024. URL `https://arxiv.org/abs/2412.15115`.
- Yang et al. (2025) An Yang et al. Qwen3 technical report, 2025.
- Yang et al. (2026) Ziteng Yang, Nicholas J. Riasanovsky, Warren Deng, and Vivek Sarkar. Taming bitwise behavior in GPU kernels with Tensor Core: Black-box reconstruction, compiler enforcement, and static verification, 2026. URL `https://arxiv.org/abs/2609.11356`.
- Young et al. (2024) Alex Young et al. Yi: Open foundation models by 01.ai, 2024.
- Zhao et al. (2025) Chenggang Zhao, Zhean Xu, Liang Zhao, Jiashi Li, Chenhao Xu, Anyi Xu, Shengyu Liu, Kexing Zhou, and Kuai Yu. DeepGEMM: clean and efficient BLAS kernel library on GPU. `https://github.com/deepseek-ai/DeepGEMM`, 2025.
- Zheng et al. (2024) Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In _Advances in Neural Information Processing Systems 37 (NeurIPS 2024)_, pp. 62557–62583. Curran Associates, Inc., 2024. doi: 10.52202/079017-2000.
- Zhu et al. (2026) Honglin Zhu, Jiaping Cao, Jiang Shao, Siyuan Feng, Qian Qiu, Peng Chen, Xu Zhang, Yixian Zhou, Man Lung Yiu, Guang Ji, Minwen Deng, Jintao Meng, and Wenxi Zhu. FalconGEMM: Surpassing hardware peaks with lower-complexity matrix multiplication, 2026. URL `https://arxiv.org/abs/2605.06057`.

## Appendix A Proofs for Section 4

### A.1 Prefix-safe products force the classical count

Within one sequence, the most direct way to guarantee prefix invariance is to require every product to keep later rows out of the outputs it feeds. Theorem 1 states what that costs: an algorithm of the form (1) that is prefix-safe product by product, so that no product reads a block row of $A$ coming after a block row of $C$ it feeds, uses $R\geq mkn$ block multiplications, matching the classical algorithm. The proof counts, for each block row, the products that both read and feed it, and shows that prefix safety forbids any two block rows from sharing such a product.

The count depends only on the coefficients, which also give an algorithm for single-entry blocks. Setting every block $A_{il}=x_{il}X$ and $B_{lj}=y_{lj}Y$, for fixed matrices $X$ and $Y$ with $XY\neq 0$, makes every term of (1) a multiple of $XY$. Comparing those scalar multiples shows that the coefficients multiply the $m\times k$ matrix $(x_{il})$ by the $k\times n$ matrix $(y_{lj})$ with $R$ scalar multiplications. We may therefore take $A\in\mathbb{R}^{m\times k}$ and $B\in\mathbb{R}^{k\times n}$, so block rows and block columns become rows and columns, and product $r$ is the scalar $M_{r}=f_{r}(A)\,g_{r}(B)$ with $f_{r}(A)=\sum_{i,l}u_{r,il}A_{il}$ and $g_{r}(B)=\sum_{l,j}v_{r,lj}B_{lj}$. We write $E_{il}$ for the matrix, of the size required by context, whose only nonzero entry is a 1 in position $(i,l)$, and $I$ for the identity matrix.

_Proof of Theorem 1._ For each row $i$, let $\mathcal{R}_{i}$ be the set of products that read row $i$ and feed row $i$. Every algorithm of the form (1), prefix-safe or not, has at least $kn$ products in each $\mathcal{R}_{i}$. To see this, take $A=E_{il}$: then $f_{r}(A)=u_{r,il}$, and row $i$ of $AB$ is row $l$ of $B$, so that

$$
B_{lj}=(AB)_{ij}=\sum_{r=1}^{R}u_{r,il}\,w_{r,ij}\,g_{r}(B)\qquad\text{for every }B.
$$

A term of this sum can be nonzero only if product $r$ reads row $i$ and feeds it, that is, only if $r\in\mathcal{R}_{i}$. Letting $l$ and $j$ vary, each of the $kn$ coordinate functions $B\mapsto B_{lj}$ is therefore a linear combination of the functions $g_{r}$ with $r\in\mathcal{R}_{i}$. Since the coordinate functions are linearly independent, $\mathcal{R}_{i}$ has at least $kn$ members. Prefix safety makes the sets disjoint: a product in both $\mathcal{R}_{i}$ and $\mathcal{R}_{i^{\prime}}$, with $i<i^{\prime}$, feeds row $i$ and reads the later row $i^{\prime}$. Hence $R\geq|\mathcal{R}_{1}|+\dots+|\mathcal{R}_{m}|\geq mkn$. The classical algorithm attains the bound, since its product $A_{il}B_{lj}$ reads row $i$ and feeds only row $i$. $\square$

Strassen’s algorithm, with $m=k=n=2$, illustrates the sharing that the bound rules out. Its seven products, with $C_{11}=M_{1}+M_{4}-M_{5}+M_{7}$, $C_{12}=M_{3}+M_{5}$, $C_{21}=M_{2}+M_{4}$, and $C_{22}=M_{1}-M_{2}+M_{3}+M_{6}$, read and feed the following rows:

| Product | Formula                          | Reads rows of $A$ | Feeds rows of $C$ |
| ------- | -------------------------------- | ----------------- | ----------------- |
| $M_{1}$ | $(A_{11}+A_{22})(B_{11}+B_{22})$ | 1, 2              | 1, 2              |
| $M_{2}$ | $(A_{21}+A_{22})\,B_{11}$        | 2                 | 2                 |
| $M_{3}$ | $A_{11}\,(B_{12}-B_{22})$        | 1                 | 1, 2              |
| $M_{4}$ | $A_{22}\,(B_{21}-B_{11})$        | 2                 | 1, 2              |
| $M_{5}$ | $(A_{11}+A_{12})\,B_{22}$        | 1                 | 1                 |
| $M_{6}$ | $(A_{21}-A_{11})(B_{11}+B_{12})$ | 1, 2              | 2                 |
| $M_{7}$ | $(A_{12}-A_{22})(B_{21}+B_{22})$ | 1, 2              | 1                 |

Four products read and feed row 1 ($M_{1}$, $M_{3}$, $M_{5}$, $M_{7}$) and four read and feed row 2 ($M_{1}$, $M_{2}$, $M_{4}$, $M_{6}$), as the proof requires. The two sets share one product, $M_{1}$, which is how seven products meet a count of eight. A product shared by two rows always breaks prefix safety, since it feeds the earlier row and reads the later one: $M_{1}$ feeds row 1 and reads row 2.

### A.2 The inner dimension and its scales

Theorem 1 forces a fast algorithm’s products to mix rows. Theorem 2 establishes the analogous lower bound along the inner dimension, where classical int8 applies its group scales: a product reads block column $l$ of $A$ if $u_{r,il}\neq 0$ for some $i$, and block row $l$ of $B$ if $v_{r,lj}\neq 0$ for some $j$.

_Proof of Theorem 2._ With the single-entry blocks of Appendix A.1, write $W_{r}$ for the $m\times n$ matrix of the weights $w_{r,ij}$, so that (1) reads $AB=\sum_{r}f_{r}(A)\,g_{r}(B)\,W_{r}$. Let $\mathcal{Q}_{l}$ be the set of products that read column $l$ of $A$. Under the first hypothesis, the sets $\mathcal{Q}_{1},\dots,\mathcal{Q}_{k}$ are disjoint. For $A=E_{il}$ and $B=E_{lj}$, we have $AB=E_{ij}$, while $f_{r}(A)\,g_{r}(B)=u_{r,il}\,v_{r,lj}$ is zero unless $r\in\mathcal{Q}_{l}$. Each of the $mn$ matrices $E_{ij}$ is therefore a linear combination of the $W_{r}$ with $r\in\mathcal{Q}_{l}$. Because the $E_{ij}$ are linearly independent, $\mathcal{Q}_{l}$ has at least $mn$ members, and summing over the $k$ disjoint sets gives $R\geq mkn$. Applying the same argument to the sets of products that read row $l$ of $B$ gives the second statement. $\square$

An algorithm with fewer than $mkn$ block multiplications therefore has a product that reads two block columns of $A$, and one that reads two block rows of $B$. Some of its block sums thus add entries from different indices of the inner dimension. Under $c$, those indices carry quantization scales: an output entry’s scale is its row scale times its column scale, shared by the $g$ indices of each group, and classical int8 applies it after multiplying the group’s codes. Suppose each block column of a call lay in a group of its own, as in the fine-group control of Appendix D, whose groups of 32 indices give each block column of a call spanning 128 indices its own scale. The call forms its products from the codes while the scales of its block columns vary independently, so reproducing classical int8 would require applying those scales after the products. In the lemma below, the products are fixed while the recombination weights may depend on the scales in any way. Applied with single-entry blocks, the lemma shows that reproducing classical int8 for arbitrary codes and scales again requires the classical count.

###### Lemma 1

_Let $M\_{1},\dots,M\_{R}$ be bilinear forms in $(A,B)\in\mathbb{R}^{m\times k}\times\mathbb{R}^{k\times n}$, such as the products of an algorithm of the form (1). Suppose that for every diagonal matrix $\Lambda$ with positive diagonal entries there are real numbers $\gamma\_{ij,r}(\Lambda)$ such that $(A\Lambda B)*{ij}=\sum*{r=1}^{R}\gamma\_{ij,r}(\Lambda)\,M\_{r}(A,B)$ for all $A$, $B$, $i$, and $j$. Then $R\geq mkn$._

_Proof._ Both $\Lambda=I$ and $\Lambda=I+E_{ll}$ have positive diagonals, and $(A(I+E_{ll})B)_{ij}-(AB)_{ij}=A_{il}B_{lj}$, so each of the $mkn$ forms $A_{il}B_{lj}$ is a linear combination of $M_{1},\dots,M_{R}$. These forms are distinct monomials and hence linearly independent, so $R\geq mkn$. $\square$

Condition (iii) of Proposition 1 keeps each call within one scale group, where each output entry’s scale is constant along the call’s inner dimension. The call’s exact integer product can then join the group’s integer product before the group is rescaled, exactly as in classical int8.

### A.3 Proof of Proposition 1

Theorems 1 and 2 leave a fast realization no choice but to mix rows and, within a call, indices of the inner dimension. Proposition 1 shows that on bounded integer codes it can still compute the output bits of classical int8 under conditions (i)–(iii).

_Proof of Proposition 1._ The realization quantizes, rescales, and accumulates identically to the classical int8 operator at $c$: it converts each group’s integer product into the precision fixed by $c$, just as classical int8 converts the same integer, and rescales and sums the results in the order fixed by $c$. Computing the integer product tile by tile partitions the inner dimension into calls, and condition (iii) confines each call to one group. The calls of a group therefore add up to that group’s exact integer product over its $g$ inner-dimension indices. Because the realization differs from classical int8 only in how it computes these integers, it suffices to show that they come out exact.

Consider first one call on tiles of codes bounded in magnitude by $b_{A}$ in $A$ and $b_{B}$ in $B$, split into blocks of inner length $h$, and write $\alpha=L_{A}b_{A}$ and $\beta=L_{B}b_{B}$. Entry by entry, for every product $r$, every output block $(i,j)$, and every subset $S$ of products,

$$
\begin{gathered}\Bigl|\sum_{i,l}u_{r,il}A_{il}\Bigr|\leq\alpha\leq 127,\qquad\Bigl|\sum_{l,j}v_{r,lj}B_{lj}\Bigr|\leq\beta\leq 127,\\
|M_{r}|\leq h\,\alpha\beta,\qquad\Bigl|\sum_{r\in S}w_{r,ij}M_{r}\Bigr|\leq L_{W}\,h\,\alpha\beta,\end{gathered}
$$

by condition (i) and the definitions of $L_{A}$, $L_{B}$, and $L_{W}$. Each bound holds for the sum of the absolute values of the terms it covers (the codes in a block sum, the $h$ products of two block-sum entries in an entry of $M_{r}$, and the weighted products in an output block), so it also holds for every partial sum formed along the way, in any order. The block sums are therefore exact int8 values. Since integer weights satisfy $L_{W}\geq 1$, every product and every partial sum formed in the call’s multiplications and recombinations has magnitude at most $L_{W}h\alpha\beta$. Condition (ii) keeps this bound below $2^{31}$, where int32 accumulation is exact, or below $2^{24}$ for fp32, where fp32 represents every integer and computes any sum or product exactly whenever its true value lies in that integer range. Because its coefficients satisfy (1), the call returns its exact integer product.

Consider next all calls belonging to one group. Each call returns its exact integer product before that value is added to the group’s running sum. For a fixed output entry, the calls cover disjoint subsets of the group’s $g$ inner indices, so every value of the running sum adds at most $g$ terms $A_{tp}B_{pj}$, where $t$ is a row of $A$ and $p$ is an inner-dimension index, with magnitude at most $gb_{A}b_{B}$. Condition (ii) keeps this running sum within the same exact range, so every group’s integer product comes out exact.

In fp32, integers are held as floating-point numbers, and a product such as $(-1)\cdot 0$ produces $-0$ where the integer is $0$. Converted as classical int8 converts that integer, it enters rescaling as $+0$. For the operator we run, any difference between the two representations of a zero group result also vanishes in the sum over groups, which starts from $+0$, rounds each addition separately, and never produces $-0$ under IEEE round-to-nearest. The realization’s output therefore matches the classical int8 operator at $c$, bit for bit. $\square$

## Appendix B Criteria, models, and controls for the sign variants

### B.1 Sign variants, stability criteria, and operand distributions

For diagonal sign matrices $D$, $E$, and $F$ with diagonal entries $d_{i},e_{l},f_{j}\in\{-1,+1\}$, the identity $AB=D(DAE)(EBF)F$ absorbs signs into (1) as $d_{i}e_{l}u_{r,il}$, $e_{l}f_{j}v_{r,lj}$, and $d_{i}f_{j}w_{r,ij}$ without changing the multiplication count $R$ (Malik & Becker, 2019). Negating all of $D$, $E$, or $F$ leaves every weighted product $w_{r,ij}M_{r}$ unchanged, so fixing $d_{1}=e_{1}=f_{1}=1$ leaves $2^{(m-1)+(k-1)+(n-1)}$ distinct sign variants. For two-level Strassen ($m=k=n=4$), this yields $2^{9}=512$ distinct variants.

Each stability criterion analyzed in Section 3.3 depends only on the coefficient arrays $(U,V,W)$. Writing $u_{r}$, $v_{r}$, and $w_{r}$ for the coefficient vectors of product $r$, the expected-error measure of Xie et al. (2026) is $\Phi=\sum_{r}\|u_{r}\|_{2}^{2}\,\|v_{r}\|_{2}^{2}\,\|w_{r}\|_{2}^{2}$. Nonzero coefficients are counted across $U$, $V$, and $W$ combined, and the largest coefficient magnitude is taken over all three arrays. Letting $\alpha_{r}$ and $\beta_{r}$ count nonzero entries in $u_{r}$ and $v_{r}$, with $a_{r}=\|u_{r}\|_{1}$, $b_{r}=\|v_{r}\|_{1}$, and $\gamma_{ij}$ counting products with $w_{r,ij}\neq 0$, the prefactor and stability factor of Ballard et al. (2016, Definitions 4.1 and 4.2) are

$$
Q=\max_{i,j}\Bigl(\gamma_{ij}+\max_{r:\,w_{r,ij}\neq 0}(\alpha_{r}+\beta_{r})\Bigr),\qquad E=\max_{i,j}\sum_{r}a_{r}\,b_{r}\,|w_{r,ij}|.
$$

Across all 512 sign variants of two-level Strassen, every criterion stays constant ($\Phi=1,024$, nonzero count $=432$, maximum $|\text{coef}|=1$, and identical $Q$ and $E$). On Qwen2.5-14B-Instruct, however, their teacher-forced perplexity ratios span 1.367 to 1056.0 (Figure 3).

Error differences among sign variants depend directly on the operand distribution. In the language models, the mixed-row FP8 schedule rounds activation block sums to FP8 (e4m3) with one scale per 128 consecutive row entries and bf16 weight block sums with one scale per $128\times 128$ block. DeepGEMM multiplies the rounded blocks into bf16, and products recombine in fp32. On synthetic $128\times 128$ matrices, we run a simplified CPU fp32 form with one scale per row of each activation block sum and per column of each weight block sum. Across all 512 variants over 200 independent operand pairs per distribution, even–odd splits show that entries uniform on $[-1,1]$ span only 1.005$\times$ with split-half correlation 0.121, confirming sign symmetry. Entries uniform on $[0,1]$ instead span 2.59$\times$ with split-half correlation 0.9997, mirroring Malik & Becker (2019) on uniform $[0,1]$ versus Gaussian operands and Ballard et al. (2016, Section 5.1) across distinct fast algorithms.

### B.2 Seven models and an outlier-threshold counterexample

Inside a language model, the operands are its own activations and weights, so the sign-variant spread varies widely across seven models from five families (Yang et al., 2024; Yang et al., 2025; Grattafiori et al., 2024; OLMo et al., 2024; Young et al., 2024). Table 5 reports all valid runs, excluding runs whose producer checksum changed during execution on Qwen2.5-7B-Instruct and Qwen3-8B. The valid-orbit spread runs from 1.07$\times$ on Qwen2.5-7B-Instruct to 772.4$\times$ on Qwen2.5-14B-Instruct, whereas the row-local FP8 kernel stays between 1.0009$\times$ and 1.0138$\times$ on every model.

Table 5: Perplexity ratios over bf16 across valid two-level Strassen sign variants under mixed-row FP8 on eight 2,048-token WikiText-2 chunks. Spread is largest/smallest, $>2$ counts ratios above 2, and FP8 kernel is the row-local control.

| Model                 | Variants | Smallest | Median | Largest | Spread | $>2$ | FP8 kernel |
| --------------------- | -------- | -------- | ------ | ------- | ------ | ---- | ---------- |
| Qwen2.5-3B            | 512      | 1.124    | 1.191  | 68.10   | 60.59  | 41   | 1.0068     |
| Qwen2.5-7B-Instruct   | 508      | 1.099    | 1.128  | 1.18    | 1.07   | 0    | 1.0054     |
| Qwen2.5-14B-Instruct  | 512      | 1.367    | 1.425  | 1056.0  | 772.4  | 137  | 1.0138     |
| Qwen3-8B              | 509      | 1.040    | 1.105  | 6.15    | 5.91   | 14   | 1.0014     |
| Llama-3.1-8B-Instruct | 512      | 1.262    | 1.377  | 2.89    | 2.29   | 5    | 1.0060     |
| OLMo-2-7B-Instruct    | 512      | 1.559    | 1.629  | 1.73    | 1.11   | 0    | 1.0023     |
| Yi-6B                 | 512      | 1.120    | 1.164  | 1.25    | 1.12   | 0    | 1.0009     |

No simple activation-outlier threshold predicts which models exhibit catastrophic sign variants with perplexity exceeding $10\times$ bf16. We quantify outliers by the maximum, over non-output linear layers and four 2,048-token WikiText-2 chunks, of the largest token-row Euclidean norm divided by the median row norm within that layer and chunk. Mistral-7B-v0.1 (Jiang et al., 2023) and Llama-2-7b-hf (Touvron et al., 2023) were selected prospectively for their strong activation outliers. Although their outlier ratios of 1553.4 and 1760.5 exceed Qwen2.5-32B-Instruct’s 1057.4, neither model exhibits a single catastrophic variant (0/512 and 0/512), whereas Qwen2.5-32B-Instruct exhibits 8/512 (Figure 6A).

### B.3 Mechanism on Qwen2.5-14B and cross-model differences

Figure 6: Outlier-threshold counterexample and single-layer rounding attribution. **A:** Prospective high-outlier models have zero catastrophic sign variants, unlike Qwen2.5-32B-Instruct. **B:** Disabling weight block-sum FP8 rounding eliminates Qwen2.5-14B’s single-layer blow-up.

On Qwen2.5-14B-Instruct, catastrophic sign variants arise primarily when massive activations at the first token of a window multiply weight block-sum FP8 rounding errors on paired rows. We isolate this effect by injecting only the difference between a catastrophic and benign variant on one paired row at a single linear layer, keeping all other layers on the row-local FP8 kernel (Figure 6B). That single-layer injection raises the perplexity ratio to 10.8. Disabling activation FP8 rounding leaves the ratio at 12.9, whereas disabling weight FP8 rounding drops it to 1.03. Consistent with this pathway, isolating the at most four rows whose norm exceeds $20\times$ the median to padding-paired positions removes all 86 catastrophic variants. Power-of-two row equilibration likewise narrows Qwen2.5-14B’s 512-variant spread from 772.4$\times$ to 1.078$\times$, leaving 0 catastrophic variants.

This single-model mechanism does not generalize across architectures. On Qwen2.5-3B, the identical row equilibration still leaves 2 of its 3 catastrophic variants. On Qwen3-8B, the worst variant yields 6.15$\times$ across the full model, whereas running it at its key early layer alone produces only 1.10$\times$. By contrast, certifying the realization under Proposition 1 at a fixed quantization specification $c$ removes variant sensitivity altogether, because every certified sign variant computes the exact same row-local operator bit for bit.

### B.4 Summation orders, reproducibility, and filler rescore protocol

Product summation order is an independent source of variance in uncertified FP8 schedules. We test sixteen two-level realizations on Qwen2.5-14B-Instruct across eight product permutations that reorder preparation, kernel launch, and accumulation together. Ordering alone moves one realization from 4.6080$\times$ to 68.6687$\times$, a 14.90$\times$ span, whereas reordering classical FP8 scale groups shifts perplexity by only 1.00459$\times$. All 512 sign variants in Section 3.3 therefore hold product order fixed. For each of that realization’s two extreme orders, eight fresh processes across eight GPUs in the same container reproduce the exact perplexity ratio, with relative difference 0.0.

The four-variant filler rescore in Section 3.3 evaluates 280 windows of 1,024 tokens alternating WikiText-2 test and C4 validation text. Each window scores four target positions under two independent filler replacements per position, reporting window-bootstrap 95% confidence intervals.

## Appendix C Details of the prefix-invariance audits

### C.1 Scoring protocol, filler and ARC-Easy checks, and repair rules

In the likelihood-scoring audits of Section 3.2, both inputs in every comparison run in one process at batch size one with identical weights, product order, sequence length, padding to a multiple of 16, and block partition. Candidate answers are scored by summing token log probabilities read at each preceding position. For an answer token at position $p$, the replaced input preserves positions $1$ through $p-1$ (its allowed prefix) and replaces $p$ onward with an equal number of new tokens, scoring the original token at $p-1$. A prefix-invariant computation produces identical token scores and chosen answers across both inputs.

We test two replacements: unrelated C4 validation text (Raffel et al., 2019) shared across all candidate answers of an item, and the bf16 model’s own greedy continuation of the allowed prefix reused across all realizations. OpenBookQA and ARC-Easy each evaluate the first 240 test items to fit the compute budget of running one forward pass per candidate answer token. Across OpenBookQA’s 960 candidate answers, the bf16 greedy continuation begins with the original answer’s first token 69 times (7.2%). Repeating an identical input within one process reproduces exact logits for the unrepaired realization, the two-level $\Phi$-selected repair, and both row-local controls. An independent second run in another container instance likewise reproduces every chosen answer of the one-level repair and both controls despite minor log-probability differences.

Table 6 complements Table 1 with 95% item-bootstrap confidence intervals across all three replacement conditions. Table 7 resolves the same comparisons across all scored candidate token positions, including items whose chosen answer stays unchanged. Under OpenBookQA greedy continuation, FalconGEMM’s separate and fused variants change target log probabilities at 89.1% and 80.2% of positions, while both row-local controls change 0 positions across all conditions.

Table 6: Choices changed (%) with 95% item-bootstrap intervals complementing Table 1 on Qwen2.5-14B-Instruct (240 items per task). Both row-local controls change 0/240 items.

| Realization               | OpenBookQA, greedy |                | OpenBookQA, filler |                | ARC-Easy, filler |                |
| ------------------------- | ------------------ | -------------- | ------------------ | -------------- | ---------------- | -------------- |
| bf16 model                | 0.00               |                | 0.00               |                | 0.00             |                |
| Row-local FP8             | 0.00               |                | 0.00               |                | 0.00             |                |
| 2-level Strassen, unrep.  | 34.58              | [28.75, 40.83] | 37.92              | [31.67, 44.17] | 60.00            | [53.75, 66.25] |
| 1-level Strassen, rep.    | 5.83               | [2.92, 8.75]   | 7.08               | [4.17, 10.42]  | 6.67             | [3.75, 10.00]  |
| 2-level $\Phi$-sel., rep. | 10.00              | [6.25, 13.75]  | 7.92               | [4.58, 11.67]  | 12.08            | [8.33, 16.25]  |
| FalconGEMM, sep.          | 7.50               | [4.58, 10.83]  | 7.50               | [4.58, 10.83]  | 10.83            | [7.08, 15.00]  |
| FalconGEMM, fused         | 4.17               | [1.67, 7.08]   | 4.58               | [2.08, 7.50]   | 14.17            | [10.00, 18.75] |

Table 7: Target-token log-probability shifts on Qwen2.5-14B-Instruct across 3308 OpenBookQA and 4315 ARC-Easy scoring positions. $\Delta$ is natural minus replaced log probability in nats, and 90th pct. is the empirical inverse CDF.

| Condition          | Realization               | Changed (%) | Mean $\|\Delta\|$ | Med. $\|\Delta\|$ | 90th pct. |
| ------------------ | ------------------------- | ----------- | ----------------- | ----------------- | --------- |
| OpenBookQA, greedy | 1-level Strassen, rep.    | 80.14       | 0.186             | 0.097             | 0.491     |
|                    | 2-level $\Phi$-sel., rep. | 89.00       | 0.297             | 0.179             | 0.727     |
| OpenBookQA, filler | 1-level Strassen, rep.    | 90.15       | 0.190             | 0.101             | 0.491     |
|                    | 2-level $\Phi$-sel., rep. | 99.88       | 0.310             | 0.187             | 0.762     |
| ARC-Easy, filler   | 1-level Strassen, rep.    | 99.72       | 0.459             | 0.204             | 1.245     |
|                    | 2-level $\Phi$-sel., rep. | 99.72       | 0.695             | 0.320             | 1.884     |

##### Accuracy-repair rules.

Both repaired FP8 realizations apply power-of-two row equilibration (Dumitrescu, 1998; Ballard et al., 2016). Each token row $x_{t}$ is divided before mixing by $d_{t}=2^{\lceil\log_{2}(\max\{\operatorname{RMS}(x_{t}),\,10^{-3}\})\rceil}$ and its output row is multiplied by $d_{t}$ afterward. Adapting the binary rounding-choice formulation of Nagel et al. (2020), we bracket each bf16 weight block-sum entry between its two nearest e4m3 values at the original DeepGEMM block scale and initialize at the nearer value. We then run up to 12 coordinate-descent sweeps over the $R$ products minimizing the coefficient-derived quadratic objective $e^{\top}He$ with $H_{rs}=\langle w_{r},w_{s}\rangle\langle u_{r},u_{s}\rangle$, using no activation or text calibration data. The one-level repair combines one Strassen level with one classical level, whereas the two-level repair applies two levels of the $\Phi$-optimal seven-product algorithm of Xie et al. (2026).

### C.2 The 14 changed OpenBookQA answers and directional check

Table 8 lists all 14 OpenBookQA items on which the one-level repair flips its chosen answer under greedy-continuation replacement, whereas both row-local controls preserve all 14 choices. Across all three conditions in Tables 1 and 6, we observe no systematic directional pull toward the natural answer. Across the two repaired realizations, mean target log-probability shifts fall within [$-0.023$, $0.005$] nats/token, with 49–52% of nonzero shifts positive, and every item-bootstrap 95% CI contains zero. A controlled presence-versus-absence swap yields shifts from $-0.0108$ to $-0.0002$ nats/token, again with every 95% CI containing zero.

Table 8: All 14 OpenBookQA items flipped by the one-level repair under bf16 greedy continuation on Qwen2.5-14B-Instruct (index, question, natural $\rightarrow$ replaced; ✓ marks correct).

| _Wrong before and after_ (9) |                                                                                                                        | _correct answer_                                  |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| 37                           | What is used for sensing visual things?                                                                                |                                                   |
|                              | _tibia_ $\rightarrow$ _nerves_                                                                                         | _cornea_                                          |
| 41                           | What is different about birth in humans and chickens?                                                                  |                                                   |
|                              | _Mother_ $\rightarrow$ _Fertilization_                                                                                 | _the hard shell_                                  |
| 50                           | Some berries may be eaten by                                                                                           |                                                   |
|                              | _a bear or wolf_ $\rightarrow$ _a bear or lion_                                                                        | _a bear or person_                                |
| 53                           | To improve health, what is a good strategy?                                                                            |                                                   |
|                              | _restaurant food_ $\rightarrow$ _business trip_                                                                        | _a spa trip_                                      |
| 54                           | A girl and her mom have the same                                                                                       |                                                   |
|                              | _date of birth_ $\rightarrow$ _shirt_                                                                                  | _number of toenails_                              |
| 84                           | Ocean water contains                                                                                                   |                                                   |
|                              | _copious amounts of seltzer_ $\rightarrow$ _scant amounts of sodium chloride_                                          | _copious amounts of the combination of Na and Cl_ |
| 93                           | When looking for good soil for plants, typically what is optimal?                                                      |                                                   |
|                              | _compact and hard_ $\rightarrow$ _dry and sandy_                                                                       | _malleable and nutritious_                        |
| 103                          | A farmer harvests seeds from some plants, such as tomatoes, in order to plant them later on. These seeds, once planted |                                                   |
|                              | _have their own sunlight_ $\rightarrow$ _have their own dirt_                                                          | _contain their necessary nutrition_               |
| 227                          | How is electricity produced from the ocean?                                                                            |                                                   |
|                              | _chemical reactions produced from the salt in the water_ $\rightarrow$ _decaying organic material from sealife_        | _energy is accessed underwater from tides_        |
| _Correct to wrong_ (3)       |                                                                                                                        |                                                   |
| 119                          | Endangered pandas are sometimes                                                                                        |                                                   |
|                              | _confined to enclosures to be viewed by the public_ ✓ $\rightarrow$ _accidentally dropped into volcanoes_              |                                                   |
| 132                          | A desert environment is                                                                                                |                                                   |
|                              | _arid, parched, and sun-baked_ ✓ $\rightarrow$ _lush, green, and tropical_                                             |                                                   |
| 205                          | There are various creatures that live in forests, such as                                                              |                                                   |
|                              | _whitetails_ ✓ $\rightarrow$ _giant fish_                                                                              |                                                   |
| _Wrong to correct_ (2)       |                                                                                                                        |                                                   |
| 136                          | What is the formula of the substance which best helps plants grow                                                      |                                                   |
|                              | _CO2_ $\rightarrow$ _H2O_ ✓                                                                                            |                                                   |
| 204                          | Through DNA, a rabbit will have long ears if                                                                           |                                                   |
|                              | _parents were also rabbits_ $\rightarrow$ _genetic contributors had long ears_ ✓                                       |                                                   |

### C.3 Single-multiplication row-offset map and five-model windows

Figure 7: Multi-model prefix-invariance audits under mixed-row FP8. **A:** Five-model window audit of top-1 next-token flips across positions 1–255 when trailing 768 tokens change. **B:** Second-run 32-candidate lookup accuracy on Qwen2.5-14B-Instruct (16 prompts; row-local controls match across all candidates).

A single matrix multiplication confirms how a later row reaches earlier outputs. We multiply 40 Gaussian rows, padded to 48 in four blocks of 12, by a $512\times 512$ Gaussian weight matrix under simulated FP8 block-sum rounding. Replacing row 40 alters output rows 4, 16, and 28 (the matching offset in each earlier block) under both two-level Strassen and the $\Phi$-selected algorithm, whereas classical multiplication alters only row 40.

Across five models from four families (Yang et al., 2024; Yang et al., 2025; Grattafiori et al., 2024; OLMo et al., 2024), we evaluate 256 windows of 1,024 tokens alternating WikiText-2 and C4, keeping the first 256 tokens and replacing the rest with two other windows. Figure 7A reports top-1 next-token flip rates across positions 1–255. Under both repaired realizations, the next-token distribution changes (Jensen–Shannon divergence $>10^{-6}$ nats) at 97.3% or more of positions on every model, with mean divergence 0.007–0.024 nats, whereas both row-local controls record 0 flips across all 1,305,600 positions.

### C.4 Packed requests, layer-0 probe, and 32-candidate lookup

To test cross-request interference under separated attention, we split each 1,024-token window into request $A$ (256 tokens) and request $B$ (768 tokens) with restarted position indices and no KV cache, verified as isolated by the bf16 control. Swapping only $B$ across 768 pairs (208, 240, and 320 pairs per model) alters $A$’s next-token distribution ($\mathrm{TV}>0$) on every pair (768/768) under the unrepaired path, the two-level repair, and both variants of FalconGEMM, against 0 pairs under both controls. Table 9 reports the resulting greedy top-1 flip rates. Recording $A$’s key and value projections on Qwen2.5-3B across 64 pairs at ten layers (layers 0–5, 8, 16, 24, and 35) detects tensor-level maximum differences already at layer 0, before any attention, on every pair under the unrepaired and two-level repaired paths, with zero differences under both controls.

Table 9: Three-model packed-request audit: greedy next-token flips (%) in request $A$ when only co-packed request $B$ changes. Every fast path shifts $A$’s distribution ($\mathrm{TV}>0$) on every pair, while both controls stay at 0%.

| Model                | Pairs | Unrepaired | Two-level rep. | FalconGEMM sep. | FalconGEMM fused |
| -------------------- | ----- | ---------- | -------------- | --------------- | ---------------- |
| Qwen2.5-14B-Instruct | 208   | 18.3       | 13.0           | 12.0            | 8.2              |
| OLMo-2-7B-Instruct   | 240   | 29.6       | 12.9           | 8.8             | 7.1              |
| Qwen2.5-3B           | 320   | 20.9       | 11.9           | 8.4             | 6.6              |

##### Known-candidate lookup probe.

To quantify how strongly $A$’s output depends on $B$ within a closed candidate set, we pair each of 16 prompts $A$ (256 tokens) on Qwen2.5-14B-Instruct with 32 known candidate texts $B$ (768 tokens). We build a lookup table in one run and identify $B$ in a second independent run, where random guessing achieves 3.1%. Figure 7B contrasts observing $A$’s top-5 token identities and log probabilities rounded to 0.01 against observing only $A$’s greedy next token. Top-5 rounded log probabilities identify $B$ in 99.4–100.0% of cases, near the 5-bit ceiling, whereas the greedy token alone stays near chance at 4.5–5.3%. Both row-local controls return identical outputs across all candidates.

### C.5 Co-batched NQ-open generation details

In Section 3.1, request $A$ is a five-shot question from the NQ-open validation split (164 items) paired with a 768-token WikiText-2 or C4 neighbor $B$. Request $A$ decodes greedily for up to 16 new tokens, stopping at newline or EOS, without KV caching under separated attention next to each of two equal-length neighbor texts. On Qwen2.5-14B-Instruct, the first next-token distribution differs on 100% of questions under both repairs. The first generated token flips on 25 questions under the one-level repair and 45 under the two-level repair, accumulating to 66 and 85 full-answer changes. For example, asked who had a baby at 100 in the Bible, the two-level repair answers “Sarah” next to one neighbor and “Methuselah” next to the other. Table 10 records per-neighbor exact match complementing Figure 2. For reference, bf16 achieves 30.5% exact match on Qwen2.5-14B-Instruct and 37.8% on Llama-3.1-8B-Instruct, and neither row-local control ever changes an answer.

Table 10: Per-neighbor exact match (%) on the 164 co-batched NQ-open questions complementing Figure 2. Both row-local controls stay identical across neighbors.

| Realization                         | Exact match, neighbor 1 (%) | Exact match, neighbor 2 (%) |
| ----------------------------------- | --------------------------- | --------------------------- |
| _Qwen2.5-14B-Instruct_              |                             |                             |
| One-level Strassen, repaired        | 31.7                        | 29.9                        |
| Two-level $\Phi$-selected, repaired | 27.4                        | 30.5                        |
| FalconGEMM, separate                | 29.3                        | 29.9                        |
| FalconGEMM, fused                   | 29.3                        | 29.9                        |
| _Llama-3.1-8B-Instruct_             |                             |                             |
| One-level Strassen, repaired        | 32.9                        | 31.1                        |
| Two-level $\Phi$-selected, repaired | 32.9                        | 29.3                        |

### C.6 External fast kernels: FalconGEMM and SubCuber

We evaluate the separate and fused FP8 variants of FalconGEMM (Zhu et al., 2026), which implement one-level Strassen with activations as the left operand and weight sums formed once per layer. Three of its seven activation block sums ($A_{11}+A_{22}$, $A_{21}-A_{11}$, and $A_{12}-A_{22}$) mix row $r$ of the first half with row $r$ of the second half and round them to FP8 using one scale per row and 128 channels before multiplying. On Qwen2.5-14B-Instruct, every non-output linear layer runs FalconGEMM. On OLMo-2-7B-Instruct and Qwen2.5-3B, FalconGEMM does not support the MLP down-projection width of 11,008, so that projection falls back to DeepGEMM’s row-local FP8 kernel. Both variants reproduce identical logits on repeated identical inputs.

SubCuber (Jangda, 2026) compiles Hopper fp16 one-level Winograd-Strassen kernels that likewise mix row $r$ with row $r+M/2$ and round to fp16 before multiplication. Because its released shapes do not cover all Qwen2.5-14B-Instruct layer dimensions at 1,024 or 4,096 rows, we run an operator-level check across all 8 variants on random $8192\times 8192$ operands. Replacing only the second half of input rows changes at least 41.9% of first-half output entries, with a maximum shift of 1.1% of mean magnitude. Replacing a single 1,024-row block changes at least 41.9% of entries in its paired first-half block and 0% in the remaining first-half rows, while cuBLAS fp16 changes 0% of first-half entries in both tests.

### C.7 SGLang engine batching audit

Inside SGLang (Zheng et al., 2024), we co-schedule each of 16 prompts $A$ (1,024 WikiText-2 tokens) in eight pairs with equal-length prompts $B$, yielding $16\times 7=112$ comparisons against each prompt’s first pair. Engine probes confirm single-prefill co-batching, zero prefix-cache hits, and exact single-pair repeatability. Table 11 compares all four serving arms: bf16, stock SGLang FP8, our certified one-level int8 path from Section 5, and our uncalibrated one-level rank-7 FP8 adapter using DPS-integral coefficients (`dps_int`).

Table 11: SGLang engine batching audit (112 comparisons per model): counts where request $A$’s input log probabilities or 32-token greedy continuation change when co-scheduled request $B$ changes.

|                                   | Llama-3.1-8B-Instruct |              | Qwen3-8B  |              |
| --------------------------------- | --------------------- | ------------ | --------- | ------------ |
| Serving path                      | Log probs             | 32-tok cont. | Log probs | 32-tok cont. |
| bf16                              | 0                     | 0            | 0         | 0            |
| Stock SGLang FP8                  | 0                     | 0            | 0         | 0            |
| Certified one-level int8 ($b=63$) | 0                     | 0            | 0         | 0            |
| Fast FP8 adapter (`dps_int`)      | 112                   | 79           | 112       | 86           |

## Appendix D Construction details and extended quality controls

### D.1 Deployed one-level specification

Section 5 deploys one-level Strassen at code bound 63 under a full-$K$ quantization specification. Each activation row undergoes an online block Hadamard transform (Ashkboos et al., 2024) followed by per-token quantization across the entire inner dimension. Each weight row stores GPTQ (Frantar et al., 2023) codes of the rotated weight with one scale per output channel, calibrated on 16 PG-19 books (Rae et al., 2019) disjoint from all evaluation splits, while full-attention QKV projections run classical int8 at activation bound 127. Across all 4,736 checked fast calls of the verified one-level implementation at this specification, bf16 outputs match its classical int8 reference bit for bit, with all-input bitwise equality guaranteed analytically by Proposition 1.

### D.2 Two-level verification and sharp headroom bounds

We first verify grouped two-level Strassen ($g=128$, $h=32$, $L_{A}=L_{B}=4$, $L_{W}=16$) at code bound $b=31$, where int32 accumulation stays exact up to block length 8729. The integer product matches classical int8 bit for bit across 200 random code tiles. On a separately drawn tile, all 512 sign variants produce 1 distinct integer product, whereas rounding block sums to FP8 leaves 0 exact and yields a 3.17$\times$ spread in maximum error. Under the full quantization specification on 32-row heavy-tailed inputs, 64 variants produce 1 distinct output. On separately drawn 32-row Gaussian inputs ($M=32,K=512,N=64,g=128$), changing one token row at a time moves 0 of 496 earlier–later row pairs under our certified construction, against 48/496 under a mixed-row FP8 schedule with the same coefficients. A fine-group control that violates condition (iii), using group size 32 inside a 128-wide call and re-rounding mixed sums, moves all 496/496 pairs.

We next verify the same grouped operator inside four language models: Qwen2.5-14B-Instruct, Llama-3.1-8B-Instruct, OLMo-2-7B-Instruct, and Qwen3-8B. Replacing every non-output linear layer with grouped two-level Strassen at $b=31$, emulated exactly in fp32 with TF32 disabled so every intermediate stays below $2^{24}$, matches classical int8 bit for bit on all 15,456, 36,288, 36,288, and 40,824 checked calls. On the bit-identical classical int8 reference operators at $b=31$, greedy-continuation replacement changes zero of the 240 OpenBookQA choices across all four models. In all grouped model runs ($g=128$), each row or column group uses scale $d=\max|x|/b$ (or $1$ if all zero), nearest-even rounding without clipping, ascending group accumulation in fp32 as $(P_{tj}d_{A,t})d_{B,j}$, casting to bf16, and bias addition, so $b=31$ and $b=127$ differ only in $b$.

Condition (i)’s bounds $\lfloor 127/L_{A}\rfloor$ and $\lfloor 127/L_{B}\rfloor$ are sharp whenever code signs align with the algorithm coefficients, making two-level Strassen’s quantization step 4.0968$\times$ coarser than full-range int8. All 14,236 49-multiplication $4\times 4$ algorithms released with AlphaTensor (Fawzi et al., 2022) satisfy $L_{A}\geq 7$, admitting no code bound above 18. For binary floating point with $p$ significand bits, any dense uniform codebook $\{0,\pm\delta,\dots,\pm J\delta\}$ whose $L$-term sums remain representable satisfies $J\leq\lfloor 2^{p}/L\rfloor$ because $(2^{p}+1)\delta$ requires more than $p$ bits. For e4m3 ($p=4$) and $L_{A}=4$, at most 9 uniform codes remain versus 63 in int8.

### D.3 Overflow-correction certificate for two-level $b=127$

At $b=127$ with $g=128$ and $h=32$, unsplit two-level block sums reach $|\hat{A}|,|\hat{B}|\leq 508$, violating Proposition 1(i). Splitting each exact integer block sum as $\hat{A}=A_{0}+256R_{A}$ with $R_{A}=\lfloor(\hat{A}+128)/256\rfloor$, $A_{0}\in[-128,127]$, and $|R_{A}|\leq 2$, and splitting $\hat{B}=B_{0}+256R_{B}$ identically, gives

$$
\hat{A}\hat{B}=A_{0}B_{0}+256\,(R_{A}B_{0}+A_{0}R_{B})+256^{2}R_{A}R_{B}. \tag{4}
$$

Every factor in (4) fits in int8, each reconstructed block product has absolute sum bounded by $h(128+512)^{2}=13{,}107{,}200$, and combining at most $L_{W}=16$ products keeps all partial sums below $16\cdot 13{,}107{,}200<2^{31}$ in int32. Each exact group product stays bounded by $128\cdot 127^{2}=2{,}064{,}512<2^{24}$ for exact conversion to fp32. Applying the unchanged rescaling and summation order therefore reproduces classical int8 at $b=127$ bit for bit, verified on three stored layer slices in Appendix E.

### D.4 Extended WikiText-2, OpenBookQA, and optimized FP8 tables

Table 12 extends Table 2 with bf16 NLL and leave-one-chunk-out temperature-adjusted excess NLL (Guo et al., 2017). On Qwen3-8B, bf16’s optimal grid temperature is 1.30, which explains the negative raw excess at $b=31$. Table 13 reports natural OpenBookQA accuracy strictly for the two grouped classical int8 references ($b=31$ and $b=127$), excluding deployed $b=63$.

Table 12: Complete WikiText-2 excess NLL over bf16 ($10^{-3}$ nats/token $\downarrow$), raw and temperature-adjusted, for deployed 1-level ($b=63$), block FP8, and grouped int8 ($g=128$).

|              | bf16   | **1-level ($b=63$)** |         | Block FP8 |         | Grouped $b=31$ |        | Grouped $b=127$ |        |
| ------------ | ------ | -------------------- | ------- | --------- | ------- | -------------- | ------ | --------------- | ------ |
| Model        | (nats) | Raw                  | Adj.    | Raw       | Adj.    | Raw            | Adj.   | Raw             | Adj.   |
| Qwen2.5-14B  | 1.311  | $11.85$              | $11.78$ | $13.73$   | $13.59$ | $60.7$         | $59.8$ | $3.2$           | $3.3$  |
| Llama-3.1-8B | 1.871  | $4.12$               | $4.12$  | $5.94$    | $5.94$  | $14.5$         | $14.5$ | $1.8$           | $1.8$  |
| OLMo-2-7B    | 2.078  | $0.30$               | $0.90$  | $2.32$    | $1.95$  | $11.0$         | $13.3$ | $-0.4$          | $-0.1$ |
| Qwen3-8B     | 2.129  | $1.26$               | $1.14$  | $1.38$    | $2.49$  | $-5.5$         | $18.9$ | $0.0$           | $-0.3$ |

Table 13: Natural OpenBookQA accuracy (%) on the first 240 test items for the two grouped classical int8 references ($g=128$, excluding deployed $b=63$).

|                       |       |           | Grouped classical int8 ($g=128$) |         |
| --------------------- | ----- | --------- | -------------------------------- | ------- |
| Model                 | bf16  | Block FP8 | $b=31$                           | $b=127$ |
| Qwen2.5-14B-Instruct  | 34.58 | 33.75     | 35.00                            | 34.17   |
| Llama-3.1-8B-Instruct | 35.42 | 35.00     | 35.00                            | 35.00   |
| OLMo-2-7B-Instruct    | 37.92 | 39.17     | 37.92                            | 38.75   |
| Qwen3-8B              | 31.67 | 33.75     | 32.08                            | 31.67   |

##### Matched weight scales.

Table 14 matches scale geometry in both directions on WikiText-2. In one direction, grouped int8 uses DeepGEMM’s $128\times 128$ weight blocks while staying certified bit for bit, verified at $b=31$ across 224–336 calls per model. In the other direction, e4m3 codes use per-column grouped scales. Emulating block-scaled e4m3 under the same rescaling differs from the FP8 kernel’s raw excess by $-0.3$ to $1.8$. Per-column grouped scales store one fp32 scale per 128 weights versus 16,384 for $128\times 128$ blocks, whereas the deployed configuration applies one per-token and one per-channel scale once over the full inner dimension.

Table 14: Matched weight-scale WikiText-2 control ($10^{-3}$ nats/token $\downarrow$, protocol of Table 12), pairing per-column e4m3 with block-scaled grouped int8.

|                       | e4m3, per-column |        | int8 $b=31$, blocks |         | int8 $b=127$, blocks |       |
| --------------------- | ---------------- | ------ | ------------------- | ------- | -------------------- | ----- |
| Model                 | Raw              | Adj.   | Raw                 | Adj.    | Raw                  | Adj.  |
| Qwen2.5-14B-Instruct  | $14.3$           | $14.1$ | $106.3$             | $104.9$ | $5.8$                | $5.7$ |
| Llama-3.1-8B-Instruct | $6.5$            | $6.5$  | $39.5$              | $39.5$  | $3.8$                | $3.8$ |
| OLMo-2-7B-Instruct    | $1.9$            | $2.3$  | $24.0$              | $29.5$  | $2.5$                | $3.5$ |
| Qwen3-8B              | $-0.6$           | $1.9$  | $15.4$              | $41.2$  | $-3.8$               | $1.3$ |

##### Full optimized FP8 grids (WikiText-2 and PG-19).

Tables 15 and 16 report our complete optimized FP8 grids, equipping FP8 with online Hadamard rotation and GPTQ e4m3 weights under three weight-scale rules: MSE search, amax ($\max|W|/448$), and $1.25\times$ headroom. On the 8 WikiText-2 chunks, two-sided exact sign-flip tests between the deployed path and plain block FP8 yield $p=0.40,0.36,0.32$, and $0.96$. Against each model’s best raw optimized FP8 variant, the corresponding sign-flip tests give $p=0.24,0.54,0.09$, and $0.98$. The 32-book PG-19 evaluation in Figure 5 and Table 16 resolves the comparison, with paired 95% bootstrap intervals for deployed int8 minus best tested FP8 of [$-0.0027$, $-0.0010$] on Qwen3-8B and [$-0.0065$, $-0.0038$] on Llama-3.1-8B-Instruct.

Table 15: Optimized FP8 grid on WikiText-2 ($10^{-3}$ nats/token $\downarrow$, protocol of Table 12), covering block FP8 ($128\times 128$ weights) and per-token FP8 (per-channel weights) with rotation and GPTQ.

|                                   | Qwen2.5-14B |        | Llama-3.1-8B |        | OLMo-2-7B |        | Qwen3-8B |       |
| --------------------------------- | ----------- | ------ | ------------ | ------ | --------- | ------ | -------- | ----- |
| Realization                       | Raw         | Adj.   | Raw          | Adj.   | Raw       | Adj.   | Raw      | Adj.  |
| Block FP8                         | $13.7$      | $13.6$ | $5.9$        | $5.9$  | $2.3$     | $1.9$  | $1.4$    | $2.5$ |
| Block, rotation                   | $24.0$      | $23.6$ | $11.3$       | $11.3$ | $5.7$     | $4.5$  | $4.0$    | $8.7$ |
| Block, GPTQ (MSE)                 | $22.1$      | $21.8$ | $6.8$        | $6.8$  | $6.8$     | $6.3$  | $1.9$    | $3.9$ |
| Block, GPTQ (amax)                | $16.9$      | $16.8$ | $6.9$        | $6.9$  | $5.0$     | $4.1$  | $2.3$    | $3.2$ |
| Block, GPTQ (headroom)            | $20.3$      | $20.1$ | $5.4$        | $5.4$  | $-3.1$    | $-0.7$ | $5.9$    | $7.3$ |
| Block, rot. + GPTQ (MSE)          | $21.6$      | $21.6$ | $6.5$        | $6.5$  | $1.1$     | $1.8$  | $7.5$    | $6.9$ |
| Block, rot. + GPTQ (amax)         | $19.7$      | $19.4$ | $6.5$        | $6.5$  | $2.4$     | $3.0$  | $1.2$    | $4.0$ |
| Block, rot. + GPTQ (headroom)     | $21.8$      | $21.6$ | $5.8$        | $5.8$  | $0.1$     | $1.5$  | $4.3$    | $6.7$ |
| Per-token FP8                     | $24.7$      | $24.2$ | $7.4$        | $7.4$  | $5.3$     | $3.8$  | $5.0$    | $6.4$ |
| Per-token, rotation               | $25.7$      | $25.2$ | $12.4$       | $12.4$ | $2.0$     | $3.5$  | $13.3$   | $8.6$ |
| Per-token, GPTQ (MSE)             | $26.1$      | $26.0$ | $10.7$       | $10.7$ | $2.9$     | $3.7$  | $6.2$    | $6.5$ |
| Per-token, GPTQ (amax)            | $27.6$      | $27.6$ | $7.8$        | $7.8$  | $6.8$     | $6.1$  | $6.7$    | $7.8$ |
| Per-token, GPTQ (headroom)        | $26.2$      | $25.3$ | $8.1$        | $8.1$  | $2.6$     | $2.9$  | $2.1$    | $4.0$ |
| Per-token, rot. + GPTQ (MSE)      | $25.1$      | $24.8$ | $5.9$        | $5.9$  | $1.1$     | $1.8$  | $4.2$    | $6.3$ |
| Per-token, rot. + GPTQ (amax)     | $16.3$      | $16.3$ | $7.0$        | $7.0$  | $2.4$     | $2.7$  | $4.3$    | $6.2$ |
| Per-token, rot. + GPTQ (headroom) | $19.9$      | $19.7$ | $8.0$        | $8.0$  | $-0.1$    | $1.0$  | $5.8$    | $5.9$ |
| **Deployed certified ($b=63$)**   | $11.8$      | $11.8$ | $4.1$        | $4.1$  | $0.3$     | $0.9$  | $1.3$    | $1.1$ |

Table 16: Complete 32-book PG-19 optimized FP8 grid in SGLang (mean excess NLL over bf16, nats/token $\downarrow$; bf16 attention), underlying Figure 5.

| Serving path                    | Qwen3-8B | Llama-3.1-8B-Instruct |
| ------------------------------- | -------- | --------------------- |
| Stock SGLang FP8                | 0.0058   | 0.0139                |
| GPTQ (MSE)                      | 0.0054   | 0.0112                |
| GPTQ (amax)                     | 0.0038   | 0.0103                |
| GPTQ (headroom)                 | 0.0050   | 0.0107                |
| Rotation + GPTQ (MSE)           | 0.0090   | 0.0076                |
| Rotation + GPTQ (amax)          | 0.0093   | 0.0091                |
| Rotation + GPTQ (headroom)      | 0.0090   | 0.0099                |
| **Deployed certified ($b=63$)** | 0.0020   | 0.0025                |

## Appendix E Cost, kernel, and serving details

### E.1 Overflow-correction replay and 1,036-layer count model

We replay the overflow-corrected two-level computation at $b=127$ (Appendix D, Eq. (4)) on three stored layer slices of 512 rows by 1,024 output channels ($g=128$, $h=32$): Qwen2.5-14B-Instruct layer-4 down projection, Qwen3-8B layer-2 gate projection, and Qwen2.5-3B layer-2 down projection. On all three slices, every reconstructed product and group output matches an exact float64 integer oracle ($<2^{53}$), every decoded fp32 partial sum satisfies $\sum_{r}|w_{r,ij}M_{r}|<2^{24}$, and the final rescaled outputs match classical int8 at $b=127$ bit for bit. Counting only overflowing entries on these slices gives 0.79–0.82$\times$ classical int8 multiplications, whereas dense row or column correction gives 1.43–1.71$\times$.

We extend this arithmetic count model to every non-output linear layer of all four models in Table 2 across eight 2,048-token WikiText-2 chunks (Table 17). Under Strassen’s original signs, entrywise sparse correction stays below classical int8 on all 1,036 layers (0.786–0.905$\times$, median 0.863$\times$), while dense row correction exceeds classical int8 on every layer (median 2.01$\times$). Overflows are thinly spread: across layers, the median shares held by the top 1% of encoded activation columns and rows are 12.2% and 7.5%, respectively. The three replayed slices lie below the 10th percentile of per-layer entrywise ratios (0.843–0.848$\times$). Selecting the best of the 512 sign variants per layer reduces modeled entrywise counts by a median of 0.0002 and at most 0.011.

Table 17: Modeled overflow-correction arithmetic at $b=127$ across all non-output linear layers: median-layer overflowing entries (%) and size-weighted mults relative to classical int8.

|                       | Overflowing entries (%) |         | Modeled mults / classical int8 |            |               |
| --------------------- | ----------------------- | ------- | ------------------------------ | ---------- | ------------- |
| Model                 | Activations             | Weights | Entrywise                      | Dense rows | Dense columns |
| Qwen2.5-14B-Instruct  | 2.6                     | 9.5     | 0.866                          | 2.04       | 2.54          |
| Llama-3.1-8B-Instruct | 2.7                     | 9.7     | 0.877                          | 2.14       | 2.68          |
| OLMo-2-7B-Instruct    | 6.0                     | 10.1    | 0.885                          | 2.19       | 2.72          |
| Qwen3-8B              | 2.4                     | 9.3     | 0.863                          | 2.01       | 2.51          |

### E.2 Initial Triton bottleneck breakdown and bit-safe autotuning

Figure 8: Kernel overhead breakdown and GPU hardware boundary relative to classical int8. **A:** Initial grouped Triton ladder ($4096^{2}$, $g=256$; starred diagnostic runs omit required steps) versus separate-pass full-$K$ recovery. **B:** Matched $K$-step-128 complete calls (H20 median and range over 13 shapes vs. H100 SXM) and H100 eight-way half-size split.

Our initial grouped Triton kernels multiplied two $4096\times 4096$ matrices on one H20 GPU from prequantized codes and scales. Each configuration ran 8 warmups and 30 cache-evicted CUDA-event timings, reporting the upper median. Only bit-identical configurations rejecting a deliberate sign-flip negative control were timed, and the classical int8 anchor matched grouped fp32 within $<10^{-5}$. Across group sizes 128, 256, and 512, those initial one-level kernels ($b=63$) took 2.04, 3.17, and 2.09$\times$ classical int8. The initial two-level kernel ($b=31$, $g=256$) took 27.9$\times$. In that sweep, the classical anchor ran in 563–774 $\mu$s against 815 $\mu$s for unscaled PyTorch cuBLASLt int8, with a classical short-product executor floor of 2.25$\times$.

A 12-configuration timing ladder at $g=256$ (Figure 8A) isolates three bottlenecks: in-loop block-sum formation (11.8$\times$ slowdown with 2,272 register spills at two levels), decoding overhead (1.3$\times$), and short classical block products (1.15$\times$ at one level and 2.22$\times$ at two levels). Moving block sums into a separate pass at the same $4096^{2}$ shape with full-$K$ scales cuts runtime to 0.894$\times$ for two levels (including preparation) and 0.925$\times$ for one level. Because Proposition 1 guarantees identical output bits across every certified product order at fixed $c$, product-order autotuning is bit-safe, analogous to bitwise-preserving GPU autotuning (Yang et al., 2026). Across fixed-configuration orders at $4096^{2}$ ($g=256$), runtime spans 1.46$\times$ for two-level and 1.97$\times$ for hybrid schedules. Selecting the minimum compile-time local-memory order picks the fastest among 200 unseen orders in both pools, with regret 1.000 and 1.000.

### E.3 Optimized Gluon kernels and H100 hardware boundary

Our one-level Gluon kernel (Triton 3.7.1) computes one $64\times 32$ output tile per CTA across full $K$ in steps of 256 at 3 CTAs per SM, streaming all seven block products through one asynchronous load pipeline and writing each output quadrant upon completion. Sustained H20 timings run 15-second loops, timing the final two-thirds, at 8,192 token rows across 8 projection shapes of Qwen3.8-27B, Llama-3.1-8B-Instruct, and Llama-3.3-70B-Instruct. Each timed call reads prepared activation block sums and verifies bit-identity against classical int8 with a sign-flip negative control. The two-level Gluon kernel executes all 49 products, holding inner partial sums in registers and outer partial sums in per-CTA global scratch. All 34 checked cells across 2,048 and 8,192 rows match classical int8 bit for bit, and Table 3 reports per-layer totals at 8,192 rows across all four models including quantization and activation sums.

Hardware efficiency on half-size tiles determines where one-level Strassen beats classical int8 (Figure 8B). On NVIDIA H100 SXM at 8,192 rows, running one GPU’s share of a Llama-3.3-70B TP2 layer under CUDA graph replay, eight independent half-size int8 products already take 1.10$\times$ (Triton) and 1.13$\times$ (cuBLASLt) the full-size product time, absorbing the 1/8 arithmetic saving. Across 13 matched projection shapes of Llama-3.1-8B, Qwen3-8B, and Qwen3.8-27B on our earlier $K$-step-128 complete one-level calls (including quantization and activation sums), normalized runtime spans 0.909–0.944$\times$ (median 0.925$\times$) on H20 versus median 1.32$\times$ on H100 SXM, and 1.38$\times$ on the 70B TP2 layer. Every call remains bit-identical to classical int8, so dispatching classical int8 on H100 preserves identical outputs.

### E.4 SGLang deployment, workloads, and prefill profiling

We deploy in SGLang 0.5.11.dev7003 on H20 GPUs using 1 GPU for 8B models and 2-way tensor parallelism for 27B and 70B models. Kernels use $64\times 32$ tiles on 8B and 27B models (precomputed weight sums on 8B, on-the-fly on 27B) and $64\times 64$ tiles with on-the-fly weight sums on 70B, with 8,192-token prefill chunks and a 160,000-token KV cache cap. Full-attention `qkv_proj` layers run classical int8 at activation bound 127, whereas the remaining quantized projections use bound 63 and dispatch one-level Strassen at $\geq 1{,}024$ token rows. On the hybrid Qwen3.8-27B model, `linear_attn.in_proj_qkvz` follows the bound-63 Strassen route while `linear_attn.in_proj_ba` stays in bf16. GPTQ weights ($b=63$) are calibrated on tokens 2,048–4,095 of 16 disjoint PG-19 books.

Table 18 specifies the four random-token throughput workloads, run in paired and reversed launches with fixed check prompts reproducing exact tokens and log probabilities. Long-context excess NLL is measured separately in SGLang on 32 disjoint PG-19 books (tokens 2,048–10,367 per book), both with bf16 attention (Figure 5) and with FP8 attention plus an FP8 KV cache (Table 19).

Table 18: Random-token SGLang throughput workloads on H20. Request counts halve from 8B (1 GPU) to 27B/70B (TP2) on Prefill, Long, and Chat while concurrency stays fixed.

| Workload | Input / output tokens              | Requests (8B / TP2)       | Max concurrency |
| -------- | ---------------------------------- | ------------------------- | --------------- |
| Prefill  | 6,144 in / 1 out                   | 192 / 96                  | 16              |
| Long     | 6,144 in / 128 out                 | 192 / 96                  | 16              |
| Chat     | 768 in / 256 out                   | 512 / 256                 | 64              |
| Agent    | 8,192 cached + 4,096 new / 200 out | 8 agents $\times$ 6 turns | 8               |

Profiling one 8,192-token prefill batch on each 8B model explains the gap between isolated kernel savings and end-to-end serving throughput. Fast projections run in 0.885–0.892$\times$ the GPU time of the same projections in the classical int8 twin. Activation preparation (rotation, quantization, and block sums) adds 2.3–2.5% of FP8 batch time beyond FP8’s quantizer, leaving the full prefill batch at 0.945–0.959$\times$ FP8 GPU time. Table 19 records the FP8-attention PG-19 excess NLLs and per-workload 8B throughput ratios over the same-$c$ classical int8 twin.

Table 19: Additional SGLang results complementing Table 4 and Figure 5: PG-19 excess NLL with FP8 attention and KV cache (top) and 8B ratios over the same-$c$ classical int8 twin (bottom).

| _PG-19 excess NLL with FP8 attention + FP8 KV cache (nats/token $\downarrow$)_                     |                             |               |                  |               |
| -------------------------------------------------------------------------------------------------- | --------------------------- | ------------- | ---------------- | ------------- |
| Model                                                                                              | **Deployed certified int8** |               | Stock SGLang FP8 |               |
| Qwen3-8B                                                                                           | 0.0018                      |               | 0.0037           |               |
| Llama-3.1-8B-Instruct                                                                              | 0.0116                      |               | 0.0224           |               |
| Llama-3.3-70B-Instruct                                                                             | 0.0182                      |               | 0.0233           |               |
| _8B throughput ratio: certified one-level Strassen / bit-identical classical int8 twin (same $c$)_ |                             |               |                  |               |
| Model                                                                                              | Prefill                     | Long          | Chat             | Agent         |
| Qwen3-8B                                                                                           | 1.063$\times$               | 1.043$\times$ | 1.022$\times$    | 1.019$\times$ |
| Llama-3.1-8B-Instruct                                                                              | 1.067$\times$               | 1.052$\times$ | 1.029$\times$    | 1.014$\times$ |

## Appendix F Reproducibility details

### F.1 Result provenance and hardware map

Every registered empirical measurement reported in the paper is produced from stored experimental outputs via scripted readers. Table 20 maps each result family to its location, underlying arithmetic, and hardware platform.

Table 20: Arithmetic and hardware behind each result family. Outside named linear layers, models run in bf16 with fp32 scoring; inside SGLang, attention and KV cache use bf16 or FP8 per Appendix E.

| Result family                                                                                             | Location          | Arithmetic                                                                                                                                                      | Hardware  |
| --------------------------------------------------------------------------------------------------------- | ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| Co-batched NQ-open generation, OpenBookQA/ARC-Easy audits, windows, packed pairs, and 32-candidate lookup | 3.1, 3.2; C.1–C.5 | Fast paths round mixed block sums to FP8, multiply via DeepGEMM FP8, and combine in fp32; controls use bf16 and row-local DeepGEMM FP8                          | GPU       |
| External fast kernels (FalconGEMM in LLM audits; SubCuber on random $8192^{3}$ operands)                  | 3.1, 3.2; C.4–C.6 | FalconGEMM separate and fused FP8 paths (1 scale per row $\times$ 128 channels); SubCuber Hopper fp16 Winograd kernels vs. cuBLAS fp16                          | GPU       |
| SGLang engine batching audit                                                                              | 3.1; C.7          | SGLang batching with bf16, stock SGLang FP8, certified one-level int8, and our one-level rank-7 `dps_int` FP8 adapter                                           | GPU       |
| Single-multiplication row-offset map                                                                      | C.3               | Simulated e4m3 rounding on block sums with fp32 products                                                                                                        | CPU       |
| Sign variants (7 models), filler rescore, outlier counterexample, and mechanism controls                  | 3.3; B            | Mixed-row DeepGEMM FP8 schedule, bf16 activation row norms in fp32, and fp32 emulation for rounding attribution                                                 | GPU       |
| Stability criteria, headroom bounds, and AlphaTensor census                                               | 3.3, 4.3; B.1, D  | Exact arithmetic on algorithm coefficients                                                                                                                      | CPU       |
| Synthetic ensembles and two-level certified tile/prefix-pair checks                                       | B.1, D            | Exact int64 products, float64 rescaling, and fp32 accumulation against simulated FP8                                                                            | CPU       |
| Four-model bitwise checks, WikiText-2 quality, and optimized FP8 controls                                 | 4.2, 4.3; D       | Exact fp32 emulation of int8 (TF32 disabled) and deployed one-level kernel checks vs. bf16, DeepGEMM FP8, and per-token FP8                                     | GPU       |
| Overflow-correction three-slice replay (CPU) and 1,036-layer count model (GPU activations)                | 4.3; D, E         | Exact fp32 replay on stored slices; entrywise and dense row/column overflow counts over bf16 activations and $b=127$ weights                                    | CPU / GPU |
| Initial Triton sweeps, product orders, and optimized Gluon H20 / H100 kernel timings                      | 5.1; E            | Int8 Triton and Gluon kernels with int32 accumulation against classical int8 at the same specification $c$                                                      | GPU       |
| SGLang H20 throughput, PG-19 long-context NLL, optimized FP8 PG-19 control, and prefill profiling         | 5.2, 5.3; D, E    | SGLang plugin (one-level certified $b=63$ on non-QKV $\geq 1{,}024$ rows; classical int8 on QKV) vs. stock FP8, optimized FP8, and same-$c$ classical int8 twin | GPU       |
| Exact multiplication counts without correction                                                            | 4.2, 4.3          | Counted analytically from algorithm coefficients                                                                                                                | –         |

Table 20: (continued)

### F.2 Software, hardware, and datasets

Recorded GPU runs use NVIDIA H20 GPUs, together with NVIDIA H100 SXM running CUDA 13.0 for the matched $K$-step-128 comparison in Section 5.1. The software stack comprises PyTorch 2.11.0–2.13.0 (Paszke et al., 2019), CUDA 12.8–13.0, DeepGEMM 0.1.5.post3 and 0.2.0, Triton/Gluon 3.7.1, `transformers` 5.3.0 and 5.16.1 (Wolf et al., 2020), and SGLang 0.5.11.dev7003 with `sgl_kernel` 0.4.7. Evaluation benchmarks draw from OpenBookQA and ARC-Easy test splits (first 240 items), NQ-open validation (164 questions), WikiText-2 test, C4 validation, and disjoint PG-19 calibration (16 books) and evaluation (32 books) splits. Throughput benchmarks use random token IDs as detailed in Appendices C–E.

### F.3 Public code and artifact

Experiment and analysis code, certified kernels, SGLang plugins (including the `dps_int` fast FP8 audit adapter), GPTQ and rotation scripts, and sanitized aggregate summaries verifying the printed numbers offline via `python3 verify.py` are publicly available at `https://github.com/xieTwim/fast-matmul-consistency-artifact` (with per-section coverage detailed in the artifact’s `EXPERIMENTS.md`). Consistent with external library licensing, the public repository releases sanitized aggregate summaries for FalconGEMM without redistributing its non-public source code, while SubCuber operator checks build from its public repository.

## Appendix G Core terminology

Table 21 collects the core distinctions used throughout the paper and pairs each concept with the section where it is introduced. Keeping algorithms distinct from quantized realizations, row locality from prefix invariance, and scale geometry from kernel tiling makes the empirical audits, static certificate, and serving measurements directly comparable.

Table 21: Key terms and distinctions used across the paper.

| Term                                                | Distinction and definition                                                                                                                                                                                                                                                                                       | Section    |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| Algorithm vs. realization                           | A bilinear fast algorithm fixes coefficients $(U,V,W)$ and multiplication count $R$. A _realization_ pairs those coefficients with quantization, scaling, precision, and execution rules. Algebraically equivalent _sign variants_ share $(\|U\|,\|V\|,\|W\|)$ and $R$.                                          | §2.2–2.3   |
| Quantization specification $c$ & reference operator | The specification $c$ fixes input code bounds $(b_{A},b_{B})$, inner scale-group length $g$, scale ownership and rule, rounding, and output rescaling precision, summation order, and format. The _classical int8 operator at $c$_ multiplies each group’s codes exactly and rescales and sums according to $c$. | §2.3       |
| Row locality vs. prefix invariance                  | A linear map is _row-local_ if output row $t$ depends only on input row $t$. _Prefix invariance_ requires a position’s output at a fixed shape and execution plan to depend only on its allowed prefix, which is distinct from deterministic inference across varying execution plans.                           | §2.1       |
| Group length $g$, block length $h$, kernel step     | The group length $g$ is the inner-dimension length sharing one quantization scale, while $h$ is the inner width of one fast-algorithm block entering Proposition 1(ii). The GPU kernel’s inner loop step (such as 128 or 256) is a scheduling tile that does not change $g$ or $h$.                              | §4.2, §5.1 |
| Certified realization                               | A realization statically guaranteed to reproduce the classical int8 operator at $c$ bit for bit on every input. Certification holds either directly via Proposition 1 (such as one-level $b=63$ or two-level $b=31$) or via the separate overflow-correction certificate in Appendix D (two-level $b=127$).      | §4.2, §D   |
