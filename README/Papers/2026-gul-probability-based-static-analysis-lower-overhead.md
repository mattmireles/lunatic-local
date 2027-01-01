# A Probability-Based Static Analysis to Lower Overhead in Floating-Point Exception Detection in NVIDIA GPUs

> **Paper metadata**
>
> - **Authors:** Alishba Gul, Sreepathi Pai
> - **Published:** first posted to arXiv 2026-12-04
> - **Venue:** Proceedings of the SC '26 Workshops of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC-W 2026), Correctness 2026 Workshop, Chicago, IL, USA, pp. 51-60
> - **Identifier:** `arXiv:2612.06994v1`
> - **Source URL:** https://arxiv.org/abs/2612.06994v1
> - **Edition:** arxiv:2612.06994v1
> - **Ingest source:** `README/Papers/pdfs/2026-gul-probability-based-static-analysis-lower-overhead.pdf`
> - **PDF SHA-256:** `0129222332a90c361094264c3fdb75e7d3cca2c25e10cb2b7311ca9a1d620e9c`
> - **HTML SHA-256:** `6dfac09e40a2dc1a016e0c2a73acde857a2e3833b5b9bb20b299145361ae6bdb`
> - **Evidence Digest:** `c5c531a4f58f1ac503876b0ffdc571125deb2a500f86b47354126d8941ba3b34`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Floating-point exceptions, including NaN, infinity, and division by zero, present significant challenges to GPU-accelerated programs. These exceptions can silently propagate in the programs, leading to inaccurate results that might go unnoticed. Existing tools like FPChecker and GPU-FPX detect these exceptions dynamically but impose significant runtime overhead, making them impractical for large-scale GPU applications. We propose a static analysis framework that allows selective instrumentation of only high-risk floating-point instructions in GPU programs. We achieve this selective instrumentation in two ways: first, by analyzing SASS files on a per-instruction basis, comparing IEEE 754 bit-pattern exception probabilities with thresholds; second, by comparing propagated exception probabilities within basic blocks while traversing the data flow graphs. We evaluate our framework by testing 19 programs across four CUDA benchmark suites and demonstrate that our approach can eliminate certain checks with at least 90% exception detection coverage.

###### Index Terms:

floating-point exceptions, probability, static analysis, GPU, SASS, NVBit

## I Introduction

Modern GPUs perform trillions of floating-point operations per second, but offer no mechanism to alert a programmer when an operation leads to an invalid result: a kernel that divides by zero, takes the square root of a negative number, or overflows silently produces a NaN or infinity and continues executing, allowing invalid results to propagate unnoticed through high-performance computing and machine learning applications. IEEE 754 [1] defines five floating-point exceptions—underflow, overflow, invalid operation, division by zero, and inexact. While CPUs provide hardware traps and software flags for these conditions, NVIDIA GPUs do not, despite being the dominant GPU architecture in HPC and ML. Moreover, the GPU code exists only as SASS, an undocumented low-level assembly language with no official specification.

Existing tools address this limitation through dynamic instrumentation. FPChecker [2] instruments at the LLVM IR level, limiting it to LLVM-compiled programs. BinFPE [3] instruments SASS binaries directly using NVBit [4] but at very high runtime overhead. GPU-FPX [5], the state of the art, significantly reduces this overhead through on-device logging, GPU-resident de-duplication through a hash table, and asynchronous host transfer, but its default mode instruments every floating-point instruction. In practice, however, only a small fraction of these instructions ever raises an exception.

This observation is the motivation behind our work: exception risk is not uniform across a kernel, and if it can be estimated statically, before execution, low-risk instructions can be skipped during instrumentation. We add a static, probabilistic analysis front-end layer (Footnote 1: Implementation available at `https://github.com/pyxis-roc/nixnan`) to GPU-FPX’s detector that estimates each floating-point instruction’s exception probability, first from instruction type alone, then more precisely by tracing how risk propagates through the kernel’s data flow, to only instrument high-risk instructions. This paper makes the following contributions:

- •

Analytical probability expressions for NaN and $\pm\infty$ exceptions for major NVIDIA floating-point arithmetic SASS instructions, derived from IEEE 754 bit-pattern semantics and validated by SMT-based formal verification using Z3 [6] (Section III-E).

- •

Instruction Level Analysis (ILA), a per-instruction filtering mechanism requiring no data-flow information.

- •

A Data Flow Graph (DFG) based analysis that uses propagated probability for selective instrumentation.

- •

An empirical evaluation against GPU-FPX’s default instrumentation across four benchmark suites, showing reduction in instrumentation and runtime with preserved exception coverage across most programs.

## II Related Work

FPChecker, the first automatic floating-point exception detection tool for GPUs, instruments kernels at the LLVM IR level and reports the source file and line number of an exception at runtime, but it is limited to LLVM-compiled CUDA applications and incurs dynamic overhead on every check. BinFPE detects exceptions at the binary level, using NVIDIA’s NVBit framework to instrument SASS binaries directly at load time, but its instrumentation density imposes very high runtime overhead. On the CPU side, FPSpy [7] detects floating-point exceptions in hardware using x64’s built-in condition-code registers at near-zero overhead. GPU-FPX, the state of the art, also operates on SASS using NVBit but significantly reduces overhead through on-device exception logging, GPU-resident hash-table de-duplication, and asynchronous transfer of exception records (location, FP type, and exception category) to the host. It further reduces overhead through a kernel whitelist and a frequency-reduction factor that instruments only every $k$-th kernel invocation. Despite these optimizations, GPU-FPX’s default mode instruments every floating-point instruction, with no mechanism to prioritize or exclude instructions based on their likelihood of producing an exception.

## III Instruction Probabilities

Dynamic tools like GPU-FPX instrument every floating-point instruction, even though only a handful of these instructions ever raise an exception. We aim to statically identify which instructions are more prone to exceptions using probabilities, substantially reducing overhead while preserving detection accuracy. We derive these probabilities in two steps: (i) deriving analytical exception-probability expressions from IEEE 754 bit patterns, and (ii) applying these expressions with operand statistics to score each instruction. The following subsections derive these expressions for the primary SASS floating-point instructions. Other instructions are similar and omitted for space. For an operand $X$: $\alpha_{X}=P(X{=}\mathrm{NaN})$; $\beta_{X}^{+},\beta_{X}^{-}=P(X{=}{+\infty}),P(X{=}{-\infty})$; $\gamma_{X}^{0}=P(X{=}0)$, with $\gamma_{X}^{+},\gamma_{X}^{-}$ as its signed-zero components; and $\nu_{X}^{-}=P(X<0\text{ and finite})$.

### III-A _FADD ($Z=X+Y$)_

Addition produces NaN when either operand is NaN, or when one operand is $+\infty$ and the other $-\infty$. Treating operands as independent:

$$
P(Z=\mathrm{NaN}) =\alpha_{X}+\alpha_{Y}-\alpha_{X}\alpha_{Y}
$$

$$
\quad+\beta_{X}^{-}\beta_{Y}^{+}+\beta_{X}^{+}\beta_{Y}^{-}. \tag{1}
$$

The result is $+\infty$ when one operand is $+\infty$ and the other is neither NaN nor $-\infty$; by the inclusion–exclusion principle (symmetrically for $-\infty$):

$$
P(Z=+\infty) =\beta_{X}^{+}(1-\alpha_{Y}-\beta_{Y}^{-})
$$

$$
\quad+\beta_{Y}^{+}(1-\alpha_{X}-\beta_{X}^{-})-\beta_{X}^{+}\beta_{Y}^{+} \tag{2}
$$

$$
P(Z=-\infty) =\beta_{X}^{-}(1-\alpha_{Y}-\beta_{Y}^{+})
$$

$$
\quad+\beta_{Y}^{-}(1-\alpha_{X}-\beta_{X}^{+})-\beta_{X}^{-}\beta_{Y}^{-} \tag{3}
$$

The overall infinity probability adds the two-finite-operand overflow rate:

$$
P(Z=\pm\infty) =P(Z=+\infty)+P(Z=-\infty)
$$

$$
\quad+P(\mathrm{overflow}) \tag{4}
$$

where $P(\mathrm{overflow})$ is the probability that two finite, nonzero operands produce a value outside the representable range.

### III-B _FMUL ($Z=X\cdot Y$)_

Multiplication adds one more NaN condition beyond either operand being NaN: $0\times\infty$ (denoted $E_{0\infty}$). Under independence,

$$
P(E_{0\infty}) =\gamma_{X}^{0}(\beta_{Y}^{-}+\beta_{Y}^{+})
$$

$$
\quad+\gamma_{Y}^{0}(\beta_{X}^{-}+\beta_{X}^{+}) \tag{5}
$$

$$
P(Z=\mathrm{NaN}) =\alpha_{X}+\alpha_{Y}-\alpha_{X}\alpha_{Y}+P(E_{0\infty}) \tag{6}
$$

For infinity, let $f_{X}=1-\alpha_{X}-\beta_{X}^{+}-\beta_{X}^{-}-\gamma_{X}^{0}$ (similarly $f_{Y}$) denote each operand’s finite-nonzero mass, split evenly between signs. The product is infinite when both operands are infinite, or one is infinite and the other finite-nonzero:

$$
\gamma_{XY}^{+} =\beta_{X}^{+}\beta_{Y}^{+}+\beta_{X}^{-}\beta_{Y}^{-}
$$

$$
\quad+\tfrac{f_{Y}}{2}(\beta_{X}^{+}+\beta_{X}^{-})+\tfrac{f_{X}}{2}(\beta_{Y}^{+}+\beta_{Y}^{-}) \tag{7}
$$

$$
\gamma_{XY}^{-} =\beta_{X}^{+}\beta_{Y}^{-}+\beta_{X}^{-}\beta_{Y}^{+}
$$

$$
\quad+\tfrac{f_{Y}}{2}(\beta_{X}^{+}+\beta_{X}^{-})+\tfrac{f_{X}}{2}(\beta_{Y}^{+}+\beta_{Y}^{-}) \tag{8}
$$

differing only in the infinite-times-infinite term, so that

$$
P(Z=+\infty)=\gamma_{XY}^{+},\qquad P(Z=-\infty)=\gamma_{XY}^{-} \tag{9}
$$

since every term in $\gamma_{XY}^{\pm}$ already requires both operands to be non-NaN.

The overall infinity probability is then

$$
P(Z=\pm\infty) =P(Z=+\infty)+P(Z=-\infty)
$$

$$
\quad+P(\mathrm{overflow}) \tag{10}
$$

### III-C _FFMA ($Z=X\cdot Y+W$)_

FFMA fuses multiply-add: the product $P:=X\cdot Y$ is computed and added to $W$, so its NaN/infinity probabilities follow FMUL and are then combined with $W$ using FADD’s logic. $Z$ is NaN if any of $X,Y,W$ is NaN, if $P$ triggers $0\times\infty$ (probability $P(E_{0\infty})$), or if $P$ and $W$ are opposite-signed infinities. By inclusion–exclusion over the three NaN events, plus the cancellation term $\gamma_{XY}^{+}\beta_{W}^{-}+\gamma_{XY}^{-}\beta_{W}^{+}$:

$$
P(Z=\mathrm{NaN}) =\alpha_{X}+\alpha_{Y}+\alpha_{W}
$$

$$
\quad-\alpha_{X}\alpha_{Y}-\alpha_{Y}\alpha_{W}-\alpha_{X}\alpha_{W}
$$

$$
\quad+\alpha_{X}\alpha_{Y}\alpha_{W}+P(E_{0\infty})
$$

$$
\quad+\gamma_{XY}^{+}\beta_{W}^{-}+\gamma_{XY}^{-}\beta_{W}^{+}. \tag{11}
$$

Let $\alpha_{P}=\alpha_{X}+\alpha_{Y}-\alpha_{X}\alpha_{Y}+P(E_{0\infty})$ be the probability that the product is NaN. $Z=+\infty$ when $P=+\infty$ and $W$ is neither NaN nor $-\infty$, or when $W=+\infty$ and $P$ is neither NaN nor $-\infty$; by the inclusion–exclusion principle (symmetrically for $-\infty$):

$$
P(Z=+\infty) =\gamma_{XY}^{+}(1-\alpha_{W}-\beta_{W}^{-})
$$

$$
\quad+\beta_{W}^{+}(1-\alpha_{P}-\gamma_{XY}^{-})-\gamma_{XY}^{+}\beta_{W}^{+} \tag{12}
$$

$$
P(Z=-\infty) =\gamma_{XY}^{-}(1-\alpha_{W}-\beta_{W}^{+})
$$

$$
\quad+\beta_{W}^{-}(1-\alpha_{P}-\gamma_{XY}^{+})-\gamma_{XY}^{-}\beta_{W}^{-} \tag{13}
$$

with overall infinity probability

$$
P(Z=\pm\infty) =P(Z=+\infty)+P(Z=-\infty)
$$

$$
\quad+P(\mathrm{overflow}) \tag{14}
$$

### III-D _MUFU_

The Multi-Function Unit (MUFU) executes reciprocal and reciprocal-square-root operations, each with domain-restriction-driven NaN conditions. For `MUFU.RCP` ($Z=1/X$), NaN arises only from a NaN input and infinity from a $\pm 0$ input:

$$
P(Z=\mathrm{NaN}) =\alpha_{X}, \tag{15}
$$

$$
P(Z=\pm\infty) =\gamma_{X}^{+}+\gamma_{X}^{-}. \tag{16}
$$

For `MUFU.RSQ` ($Z=1/\sqrt{X}$), undefined for negative, nonzero inputs (and $-\infty$) but not $X{=}{-0}$ since $\sqrt{-0}=-0$, NaN and infinity (with sign matching the input) are:

$$
P(Z=\mathrm{NaN}) =\alpha_{X}+\beta_{X}^{-}+\nu_{X}^{-}, \tag{17}
$$

$$
P(Z=+\infty) =\gamma_{X}^{+}, \tag{18}
$$

$$
P(Z=-\infty) =\gamma_{X}^{-}. \tag{19}
$$

Neither variant yet models a very small finite input producing infinity.

### III-E _Verification and Overflow Estimation_

We verify the correctness of our expressions using Z3, an SMT solver, encoding our case analyses for exception conditions with Z3’s native IEEE 754 semantics and proving equivalence by negation across all four NVIDIA-supported rounding modes. This confirms that we have missed no cases in our calculations for every instruction except `MUFU.RCP`, which does not yet account for very small finite operands producing infinity.

For formulas containing an overflow term $P(\mathrm{overflow})$, we sample $N=500{,}000$ operand pairs (triples for FFMA) uniformly across the IEEE 754 bit-pattern space, execute the operation, and record the fraction of finite-operand inputs overflowing to infinity, substituting this rate back into the analytical formulas. Table I reports the resulting per-instruction NaN and infinity probabilities for FADD, FMUL, and FFMA.

TABLE I: Analytical Exception Probabilities for FADD, FMUL, and FFMA (with sampled overflow rate substituted)

| **Instruction** | **Metric**               | **Probability** |
| --------------- | ------------------------ | --------------- |
| FADD            | $P(+\mathrm{NaN})$       | 3.898620e-03    |
| FADD            | $P(-\mathrm{NaN})$       | 3.898620e-03    |
| FADD            | $P(\mathrm{NaN\ Total})$ | 7.797240e-03    |
| FADD            | $P(+\infty)$             | 2.020046e-05    |
| FADD            | $P(-\infty)$             | 2.020046e-05    |
| FADD            | $P(\mathrm{Inf\ Total})$ | 4.040092e-05    |
| FMUL            | $P(+\mathrm{NaN})$       | 3.898620e-03    |
| FMUL            | $P(-\mathrm{NaN})$       | 3.898620e-03    |
| FMUL            | $P(\mathrm{NaN\ Total})$ | 7.797240e-03    |
| FMUL            | $P(+\infty)$             | 6.304860e-02    |
| FMUL            | $P(-\infty)$             | 6.304860e-02    |
| FMUL            | $P(\mathrm{Inf\ Total})$ | 1.260972e-01    |
| FFMA            | $P(+\mathrm{NaN})$       | 5.836516e-03    |
| FFMA            | $P(-\mathrm{NaN})$       | 5.836516e-03    |
| FFMA            | $P(\mathrm{NaN\ Total})$ | 1.167303e-02    |
| FFMA            | $P(+\infty)$             | 6.280560e-02    |
| FFMA            | $P(-\infty)$             | 6.280560e-02    |
| FFMA            | $P(\mathrm{Inf\ Total})$ | 1.256112e-01    |

## IV Instruction Level Analysis

Instruction Level Analysis is our baseline static analysis. It operates directly on the SASS binary and examines every floating-point instruction individually, irrespective of data flow. For each instruction, ILA identifies the type of instruction (`FADD`, `FMUL`, `FFMA`, and `MUFU` variant), looks up its analytical NaN and INF probabilities derived in Section III, and compares against fixed thresholds to decide whether each instruction is instrumented or skipped.

- •

$\mathrm{NaN\ Flag}:=\texttt{True}$ if $P(Z=\mathrm{NaN})\geq\tau_{\mathrm{NaN}}$, else `False`

- •

$\mathrm{INF\ Flag}:=\texttt{True}$ if $P(Z=\pm\infty)\geq\tau_{\mathrm{INF}}$, else `False`

- •

$\mathrm{DIV0\ Flag}:=\texttt{True}$ if the instruction is a division instruction else `False`

Our static analysis (ILA above, and DFG in the next section) examines the SASS binary, computes these flags for every floating-point instruction, and enables the GPU-FPX detector to selectively instrument instructions based on these flags. At kernel load time, the detector checks these flags and instruments only the instructions whose flags are turned on, skipping the rest and thus avoiding JIT compilation cost and runtime overhead for those instructions. Fig. 1 shows this pipeline.

SASS Binary

Static Analysis

(ILA or DFG)

Communicates

NaN/INF/DIV0

GPU-FPX Detector

(Kernel Load)

Flagged for

instr. $n$?

Insert flagged

checks

Skip

More

instr.?

Kernel Executes;

Detector Checks Reg.

yes

no

no

yes: next instr. $n$

Fig. 1: Static analysis communicates per-instruction exception-type decisions to the GPU-FPX detector, which instruments an instruction only when flagged. The detector iterates this decision over each floating-point instruction before the kernel executes.

## V DFG-Based Probabilistic Exception Propagation Analysis

ILA computes each instruction’s exception probability from its opcode alone, ignoring where its operands actually come from, and assuming the conservative uniform bit-pattern distribution in all cases. In practice, however, an operand is often a compile-time constant (`MOV32I`), a guaranteed-zero register (RZ), or the output of a floating-point instruction whose distribution we have already computed—all of which are more informative than the uniform baseline.

Our Data Flow Graph (DFG) analysis exploits this by walking each basic block in program order, tracking which registers are provably safe (finite and non-NaN) and which already have a computed distribution. When a floating-point instruction is processed, its operands’ known or previously computed distributions are substituted into the formulas from Section III to obtain instruction-specific $P(\mathrm{NaN})$ and $P(\mathrm{INF})$ probabilities, which are then compared against the thresholds. This lets DFG eliminate a check not just when an opcode is generally low-risk, but when this particular instance of it is low-risk given what is known about its operands.

We model the data flow graph with nodes $\mathcal{N}$ (instructions), edges $\mathcal{E}$, and registers $\mathcal{R}$, where an edge $(n_{i},n_{j},r)\in\mathcal{E}$ means $n_{i}$ writes register $r$ and $n_{j}$ reads it.

### V-A _Distribution_

Each register’s exception risk is represented as a 4-tuple $D=(\alpha,\beta^{+},\beta^{-},\gamma^{0})$, using the same $\alpha$, $\beta^{+}$, $\beta^{-}$, $\gamma^{0}$ notation as Section III. The analysis assigns each operand the most precise $D$ it can justify, rather than always defaulting to the IEEE 754 baseline. We use two canonical distributions:

$$
D_{\text{base}} =(3.9\times 10^{-3},\ 2.33\times 10^{-10},
$$

$$
\qquad 2.33\times 10^{-10},\ 4.66\times 10^{-10}) \tag{20}
$$

$$
D_{\text{safe}} =(0,0,0,0) \tag{21}
$$

$D_{\text{base}}$ is the distribution used when we have no prior information about an operand’s actual value; we assume the operand is drawn uniformly at random over the IEEE 754 bit-pattern space. $D_{\text{safe}}$ marks a value proven finite and non-NaN, used for RZ, thread/block-ID registers, the predicate register, and `MOV32I` constants. Algorithm 1 shows the traversal; the state maps $\sigma$, $\tau$, $\delta$ and the functions `getD` and $\Phi$ it relies on are defined below while $\omega_{\text{instr}(n)}$ represents the overflow rate per instruction type.

**Algorithm 1** DFG Basic Block Analysis

1: Basic block nodes $\mathcal{N}$ sorted by PC, thresholds $\tau_{\text{NaN}},\tau_{\text{INF}}$

2: **procedure** DFG_Analyze($\mathcal{N}$)

3: $\sigma,\tau,\delta\leftarrow\emptyset,\emptyset,\emptyset$

4: **for** each $n\in\mathcal{N}$ in program order **do**

5: **if** isLiveIn$(n)$ **then**

6: **if** $n$ is RZ or SR_CTAID or SR_TID or PT **then**

7: $\sigma[r_{n}]\leftarrow 1,\ \tau[n]\leftarrow D_{\text{safe}}$

8: **else**

9: $\tau[n]\leftarrow D_{\text{base}}$

10: **end** **if**

11: **else** **if** isMOV32I$(n)$ **then**

12: $\sigma[r_{n}]\leftarrow 1,\ \tau[n]\leftarrow D_{\text{safe}}$

13: **else** **if** isLDG$(n)$ **then**

14: $\sigma[r_{n}]\leftarrow 0,\ \tau[n]\leftarrow D_{\text{base}}$

15: **else** **if** isFP$(n)$ **then**

16: $\vec{D}\leftarrow\{\text{getD}(s,r):(s,r)\in\text{inputs}(n)\}$

17: **if** $\forall D_{i}\in\vec{D}:D_{i}=D_{\text{safe}}$ **then**

18: $P_{\text{NaN}}\leftarrow 0,\ P_{\text{INF}}^{+}\leftarrow\omega_{\text{instr}(n)}/2,\ P_{\text{INF}}^{-}\leftarrow\omega_{\text{instr}(n)}/2$

19: **else**

20: $(P_{\text{NaN}},P_{\text{INF}}^{+},P_{\text{INF}}^{-},0)\leftarrow\Phi(n,\vec{D})$

21: **end** **if**

22: $P_{\text{INF}}\leftarrow P_{\text{INF}}^{+}+P_{\text{INF}}^{-}$

23: $\tau[n]\leftarrow(P_{\text{NaN}},P_{\text{INF}}^{+},P_{\text{INF}}^{-},0)$

24: $\delta[n]\leftarrow(P_{\text{NaN}}\geq\tau_{\text{NaN}},\ P_{\text{INF}}\geq\tau_{\text{INF}},\text{isDIV}(n))$

25: $\sigma[r_{n}]\leftarrow 0$

26: **else**

27: $\sigma[r_{n}]\leftarrow 0$

28: **end** **if**

29: **end** **for**

30: **return** $\delta$

31: **end** **procedure**

### V-B _Analysis State_

The algorithm processes one basic block at a time, in increasing program-counter order, tracking three maps:

- •

$\sigma:\mathcal{R}\rightarrow\{0,1\}$—the **safe tag map**, marking whether a register is currently guaranteed finite and non-NaN. It is cleared whenever the register is overwritten by anything other than a known-safe source.

- •

$\tau:\mathcal{N}\rightarrow D$—the **stored distribution map**, holding each processed instruction’s computed $D$ for later lookup by its consumers.

- •

$\delta:\mathcal{N}\rightarrow\{0,1\}^{3}$—the **flag map**, recording the $(f_{\text{NaN}},f_{\text{INF}},f_{\text{DIV0}})$ decision communicated to the GPU-FPX detector for each instruction.

All three maps start empty and are populated by the initialization rules described in Section V-D.

### V-C _Instruction Classification_

All instructions are classified into categories that determine how they are handled. `isLiveIn` identifies values entering from outside the basic block (thread/block IDs, predicates, or registers carried over from a predecessor block). `isLDG` identifies memory loads, whose values are unknown until runtime. `isMOV32I` identifies instructions that embed a literal 32-bit constant directly into a register, a free source of statically known values. `isFP` identifies floating-point arithmetic instructions. `isDIV` identifies instructions whose operation poses a divide-by-zero risk; these always receive a DIV0 check regardless of operand values.

### V-D _Initialization Rules_

Before traversal, every value entering the block is assigned an initial state. The hardwired zero register, thread/block-ID registers, and the predicate register are finite by construction and marked safe (RZ-INIT, TID-INIT). Other live-in general-purpose registers default to the baseline distribution (LIVEIN-INIT), since nothing is yet known about them. Within the block, `MOV32I` constants are marked safe (MOV32I-INIT), while memory loads default to baseline (LDG-INIT), since their values cannot be known until runtime.

For each node $n\in\mathcal{N}$, these rules are assigned as follows to produce $\sigma_{0}$ and $\tau_{0}$:

$$
\frac{n\text{ is live-in RZ}}{\sigma_{0}(r_{n})=1\quad\tau_{0}(n)=D_{\text{safe}}}\quad \tag{RZ-INIT}
$$

$$
\frac{n\text{ is live-in SR\_CTAID or SR\_TID or PT}}{\sigma_{0}(r_{n})=1\quad\tau_{0}(n)=D_{\text{safe}}}\quad \tag{TID-INIT}
$$

$$
\frac{n\text{ is general-purpose register}}{\tau_{0}(n)=D_{\text{base}}}\quad \tag{LIVEIN-INIT}
$$

$$
\frac{\text{isMOV32I}(n)}{\sigma_{0}(r_{n})=1\quad\tau_{0}(n)=D_{\text{safe}}}\quad \tag{MOV32I-INIT}
$$

$$
\frac{\text{isLDG}(n)}{\tau_{0}(n)=D_{\text{base}}}\quad \tag{LDG-INIT}
$$

### V-E _Operand Distribution Lookup_

For each operand of a floating-point instruction, `getD` resolves its distribution in priority order: if the operand register is tagged safe, it is assigned $D_{\text{safe}}$; otherwise, if it was computed by a floating-point instruction already visited in this traversal, its stored distribution is used; otherwise, it falls back to the conservative baseline $D_{\text{base}}$, the same distribution ILA uses unconditionally. This ordering lets exception risk accumulate correctly as it propagates through the block.

$\text{getD}(n_{\text{src}},r)$ is defined as the lookup function for each operand of a floating-point instruction, reading the current traversal state $\sigma,\tau$:

$$
\text{getD}(n_{\text{src}},r)=\begin{cases}D_{\text{safe}}&\text{if }\sigma(r)=1\\
\tau(n_{\text{src}})&\text{if }n_{\text{src}}\in\text{dom}(\tau)\land\text{isFP}(n_{\text{src}})\\
D_{\text{base}}&\text{otherwise}\end{cases} \tag{22}
$$

Here $\operatorname{dom}(\tau)$ represents the domain of $\tau$. These three cases are evaluated in order—the safe tag takes precedence over stored distribution check, which takes precedence over baseline distribution assignment.

### V-F _Analytical Formula Application_

Once each operand distribution is resolved with `getD`, it is substituted into the corresponding formula from Section III. $\Phi(n,\vec{D})$ denotes this substitution for instruction $n$ with resolved operand distributions $\vec{D}$, returning the 4-tuple $(P_{\text{NaN}},P_{\text{INF}}^{+},P_{\text{INF}}^{-},0)$—the zero-probability component is always $0$ since none of our formulas model a floating-point instruction’s output being exactly zero. The combined infinity probability used for flagging is $P_{\text{INF}}=P_{\text{INF}}^{+}+P_{\text{INF}}^{-}$. The per-instruction expressions below follow directly from Section III with operand distributions substituted in.

#### V-F1 FADD

With operands $X$ and $Y$ and distributions $D_{X}=(\alpha_{X},\beta_{X}^{+},\beta_{X}^{-},\gamma_{X}^{0})$ and $D_{Y}$ defined similarly:

$$
\begin{split}P_{\text{NaN}}&=\alpha_{X}+\alpha_{Y}-\alpha_{X}\alpha_{Y}\\
&\quad+\beta_{X}^{-}\beta_{Y}^{+}+\beta_{X}^{+}\beta_{Y}^{-}\end{split} \tag{23}
$$

$$
\begin{split}P_{\text{INF}}^{+}&=\beta_{X}^{+}(1-\alpha_{Y}-\beta_{Y}^{-})+\beta_{Y}^{+}(1-\alpha_{X}-\beta_{X}^{-})\\
&\quad-\beta_{X}^{+}\beta_{Y}^{+}+\frac{\omega_{\text{FADD}}}{2}\end{split} \tag{24}
$$

$$
\begin{split}P_{\text{INF}}^{-}&=\beta_{X}^{-}(1-\alpha_{Y}-\beta_{Y}^{+})+\beta_{Y}^{-}(1-\alpha_{X}-\beta_{X}^{+})\\
&\quad-\beta_{X}^{-}\beta_{Y}^{-}+\frac{\omega_{\text{FADD}}}{2}\end{split} \tag{25}
$$

where $\omega_{\text{FADD}}$ is the overflow rate estimated from sampling. If both operands result from `FABS`, negatives cannot occur and $P_{\text{NaN}}$ reduces to $\alpha_{X}+\alpha_{Y}-\alpha_{X}\alpha_{Y}$.

#### V-F2 FMUL

With operands $X$, $Y$, let $f_{X}=1-\alpha_{X}-\beta_{X}^{+}-\beta_{X}^{-}-\gamma_{X}^{0}$ and $f_{Y}=1-\alpha_{Y}-\beta_{Y}^{+}-\beta_{Y}^{-}-\gamma_{Y}^{0}$ denote the finite-nonzero probability mass of each operand:

$$
\begin{split}P_{\text{NaN}}&=\alpha_{X}+\alpha_{Y}-\alpha_{X}\alpha_{Y}\\
&\quad+\gamma_{X}^{0}(\beta_{Y}^{+}+\beta_{Y}^{-})+\gamma_{Y}^{0}(\beta_{X}^{+}+\beta_{X}^{-})\end{split} \tag{26}
$$

$$
\begin{split}P_{\text{INF}}^{+}&=\beta_{X}^{+}\beta_{Y}^{+}+\beta_{X}^{-}\beta_{Y}^{-}\\
&\quad+\frac{f_{Y}}{2}(\beta_{X}^{+}+\beta_{X}^{-})+\frac{f_{X}}{2}(\beta_{Y}^{+}+\beta_{Y}^{-})\\
&\quad+\frac{\omega_{\text{FMUL}}}{2}\end{split} \tag{27}
$$

$$
\begin{split}P_{\text{INF}}^{-}&=\beta_{X}^{+}\beta_{Y}^{-}+\beta_{X}^{-}\beta_{Y}^{+}\\
&\quad+\frac{f_{Y}}{2}(\beta_{X}^{+}+\beta_{X}^{-})+\frac{f_{X}}{2}(\beta_{Y}^{+}+\beta_{Y}^{-})\\
&\quad+\frac{\omega_{\text{FMUL}}}{2}\end{split} \tag{28}
$$

#### V-F3 FFMA

With operands $X$, $Y$, $W$, let $\gamma_{XY}^{+}=P(X\cdot Y=+\infty)$ and $\gamma_{XY}^{-}=P(X\cdot Y=-\infty)$ be the FMUL infinity terms for the product, $P(E_{0\infty})$ the probability that the product $X\cdot Y$ is $\mathrm{NaN}$ through the $0\times\infty$ condition, and $\alpha_{P}=\alpha_{X}+\alpha_{Y}-\alpha_{X}\alpha_{Y}+P(E_{0\infty})$ the overall probability that the product is $\mathrm{NaN}$:

$$
\begin{split}P_{\text{NaN}}&=\alpha_{X}+\alpha_{Y}+\alpha_{W}-\alpha_{X}\alpha_{Y}-\alpha_{X}\alpha_{W}-\alpha_{Y}\alpha_{W}\\
&\quad+\alpha_{X}\alpha_{Y}\alpha_{W}+\gamma_{XY}^{+}\beta_{W}^{-}+\gamma_{XY}^{-}\beta_{W}^{+}\end{split} \tag{29}
$$

$$
\begin{split}P_{\text{INF}}^{+}&=\gamma_{XY}^{+}(1-\alpha_{W}-\beta_{W}^{-})\\
&\quad+\beta_{W}^{+}(1-\alpha_{P}-\gamma_{XY}^{-})-\gamma_{XY}^{+}\beta_{W}^{+}\\
&\quad+\frac{\omega_{\text{FFMA}}}{2}\end{split} \tag{30}
$$

$$
\begin{split}P_{\text{INF}}^{-}&=\gamma_{XY}^{-}(1-\alpha_{W}-\beta_{W}^{+})\\
&\quad+\beta_{W}^{-}(1-\alpha_{P}-\gamma_{XY}^{+})-\gamma_{XY}^{-}\beta_{W}^{-}\\
&\quad+\frac{\omega_{\text{FFMA}}}{2}\end{split} \tag{31}
$$

#### V-F4 MUFU

MUFU probabilities follow Section III-D directly with the operand’s distribution substituted. Since we do not track the positive and negative infinity contributions separately for MUFU, the split is approximated as $P_{\text{INF}}^{+}=P_{\text{INF}}^{-}=P_{\text{INF}}/2$ when propagated to downstream instructions.

Each instruction’s computed $(P_{\text{NaN}},P_{\text{INF}})$ is compared against the thresholds $(\tau_{\text{NaN}},\tau_{\text{INF}})$ to decide its NaN and INF flags, while the DIV0 flag is set unconditionally for division-risk instructions.

### V-G _Transition Rules_

Four transition rules define how the state $(\sigma,\tau,\delta)$ evolves as each instruction in the block is processed, covering invalidating safe tags when overwritten, handling loads, and the two ways a floating-point instruction’s operands can be resolved—fully safe, or partially/not safe.

#### V-G1 Non-FP, non-load instruction

An instruction that is neither floating-point arithmetic nor a load is not itself analyzed, but if it overwrites a previously safe-tagged register, that tag is cleared, since the register no longer holds a verified-safe value.

$$
\frac{\neg\text{isFP}(n)\quad\neg\text{isLDG}(n)\quad r_{\text{dst}}=\text{dst}(n)}{\sigma^{\prime}=\sigma[r_{\text{dst}}\mapsto 0]\quad\tau^{\prime}=\tau\quad\delta^{\prime}=\delta} \tag{32}
$$

#### V-G2 Load instruction

Loads are treated conservatively: the destination register is marked unsafe and assigned the baseline distribution, since its runtime value cannot be known statically.

$$
\frac{\text{isLDG}(n)\quad r_{\text{dst}}=\text{dst}(n)}{\sigma^{\prime}=\sigma[r_{\text{dst}}\mapsto 0]\quad\tau^{\prime}=\tau[n\mapsto D_{\text{base}}]\quad\delta^{\prime}=\delta} \tag{33}
$$

#### V-G3 FP instruction with all safe operands

When every operand of a floating-point instruction is safe-tagged, no NaN-producing condition can trigger, so $P_{\text{NaN}}=0$ unconditionally. Two large finite operands can still overflow to infinity, however, so $P_{\text{INF}}$ is set to the sampled overflow rate $\omega_{\text{instr}(n)}$ for that opcode and compared against $\tau_{\text{INF}}$ as usual. This is the case where DFG improves most clearly over ILA’s uniformly conservative treatment.

$$
\frac{\begin{gathered}\text{isFP}(n)\quad\forall D_{i}\in\vec{D}:D_{i}=D_{\text{safe}}\end{gathered}}{\begin{gathered}P_{\text{NaN}}=0\quad P_{\text{INF}}=\omega_{\text{instr}(n)}\quad\\
(f_{\text{NaN}},f_{\text{INF}},f_{\text{DIV0}})=\left(0,\ \ P_{\text{INF}}\geq\tau_{\text{INF}},\ \ \text{isDIV}(n)\right)\end{gathered}} \tag{34}
$$

$$
\sigma^{\prime} =\sigma[r_{\text{dst}}\mapsto 0] \tag{35}
$$

$$
\tau^{\prime} =\tau\left[n\mapsto\left(0,\ \frac{\omega_{\text{instr}(n)}}{2},\ \frac{\omega_{\text{instr}(n)}}{2},\ 0\right)\right] \tag{36}
$$

$$
\delta^{\prime} =\delta[n\mapsto(f_{\text{NaN}},f_{\text{INF}},f_{\text{DIV0}})] \tag{37}
$$

#### V-G4 FP instruction with some or no safe operands

If at least one operand is not safe-tagged, the exception cannot be ruled out, and the full analytical formulas are applied using the resolved distribution for each operand. $D_{\text{safe}}=(0,0,0,0)$ for any safe operand, which zeroes out its contribution to every term. The resulting $(P_{\text{NaN}},P_{\text{INF}})$ is compared against the thresholds for flag assignment.

$$
\frac{\begin{gathered}\text{isFP}(n)\qquad\exists D_{i}\in\vec{D}:D_{i}\neq D_{\text{safe}}\\
(P_{\text{NaN}},P_{\text{INF}}^{+},P_{\text{INF}}^{-},0)=\Phi(n,\vec{D})\\
P_{\text{INF}}=P_{\text{INF}}^{+}+P_{\text{INF}}^{-}\end{gathered}}{\begin{gathered}(f_{\text{NaN}},f_{\text{INF}},f_{\text{DIV0}})=\bigl(P_{\text{NaN}}\geq\tau_{\text{NaN}},\\
P_{\text{INF}}\geq\tau_{\text{INF}},\ \text{isDIV}(n)\bigr)\end{gathered}} \tag{38}
$$

$$
\sigma^{\prime} =\sigma[r_{\text{dst}}\mapsto 0] \tag{39}
$$

$$
\tau^{\prime} =\tau\left[n\mapsto\left(P_{\text{NaN}},\ P_{\text{INF}}^{+},\ P_{\text{INF}}^{-},\ 0\right)\right] \tag{40}
$$

$$
\delta^{\prime} =\delta[n\mapsto(f_{\text{NaN}},f_{\text{INF}},f_{\text{DIV0}})] \tag{41}
$$

Fig. 2 illustrates this on a four-instruction data flow graph, with the resulting state trace shown in Table II. RZ and `MOV32I` are live-in safe sources, so FADD’s operands both resolve to $D_{\text{safe}}$, triggering the all-safe-operands rule: $P_{\text{NaN}}=0$ and $P_{\text{INF}}$ reduces to FADD’s sampled overflow rate. FADD’s destination register is no longer safe, so the subsequent FMUL instead reuses FADD’s stored distribution using `getD`, rather than falling back to baseline.

RZ (live-in)

`RZ-INIT`

MOV32I R2, 1.5

`MOV32I-INIT`

FADD R3, R2, R0

all-safe-operands rule

FMUL R4, R3, R3

some-unsafe-operands rule

R0 ($\sigma=1$, $\tau=D_{\text{safe}}$)

R2 ($\sigma=1$, $\tau=D_{\text{safe}}$)

R3 ($\sigma=0$, $\tau$ stored)

Fig. 2: RZ and MOV32I feed FADD as safe operands; FADD’s output distribution propagates into FMUL rather than falling back to $D_{\text{base}}$.

TABLE II: State evolution for the example in Fig. 2 ($\omega_{\text{FADD}}=4.04\times 10^{-5}$)

| **Instruction** | $\sigma$**value**       | $\tau$**value**                                                         |
| --------------- | ----------------------- | ----------------------------------------------------------------------- |
| RZ              | $\sigma[\texttt{R0}]=1$ | $\tau[\texttt{RZ}]=D_{\text{safe}}=(0,0,0,0)$                           |
| MOV32I R2       | $\sigma[\texttt{R2}]=1$ | $\tau[\texttt{MOV32I}]=D_{\text{safe}}=(0,0,0,0)$                       |
| FADD R3         | $\sigma[\texttt{R3}]=0$ | $\tau[\texttt{FADD}]=(0,\ 2.02\times 10^{-5},\ 2.02\times 10^{-5},\ 0)$ |
| FMUL R4         | $\sigma[\texttt{R4}]=0$ | $\tau[\texttt{FMUL}]=\Phi(\texttt{FMUL},\tau[\texttt{FADD}])$           |

At the end of the block, $\delta$ holds the final $(f_{\text{NaN}},f_{\text{INF}},f_{\text{DIV0}})$ decision for every floating-point instruction, by program counter. This is consumed by the GPU-FPX detector, which instruments only the flagged exception types and skips the rest.

### V-H _Handling Control Flow_

DFG analysis operates within a single basic block and does not propagate distributions across branches. A register live at block entry may have been written by any of the predecessor blocks depending on the control-flow path taken, so we conservatively reset all analysis state, $\sigma$ and $\tau$, at the start of every basic block. Any register live-in to a new block is treated as an unknown live-in under the LIVEIN-INIT rule and assigned $D_{\text{base}}$.

## VI Evaluation

All experiments run on an NVIDIA Quadro P5000 GPU with CUDA 12.9, using the NVBit 1.7.2 binary instrumentation framework. We compare our selective instrumentation against GPU-FPX’s default exhaustive instrumentation, which unconditionally instruments every floating-point instruction and serves as our ground truth for maximum number of instrumented instructions and maximum exception coverage. For each program, we measure the number of instructions instrumented per exception type (NaN, INF, DIV0), wall-clock runtime, and the number of exceptions detected per type. Each configuration is run three times and we report the mean wall-clock time.

We evaluate our frameworks on 19 programs across four benchmark suites chosen to span a range of floating-point instruction density and exception behavior: GPGPU-Sim’s [8] LPS, Parboil [9] (where cutcp and histo raise exceptions), GPU-Rodinia [10] (where myocyte raises exceptions), and PolyBenchGPU [11] (where LU and FDTD-2D raise exceptions). Table III lists all evaluated programs. Red highlights the programs with exceptions.

TABLE III: Evaluated benchmark suites and their programs (Red indicates exceptions were detected)

| **Suite**    | **Programs**                                                          |
| ------------ | --------------------------------------------------------------------- |
| GPGPU-Sim    | LPS                                                                   |
| Parboil      | cutcp, sgemm, histo                                                   |
| PolyBenchGPU | LU, 2DConv, 3DConv, ATAX, BICG, FDTD-2D, GEMVER, GRAMSCHM, mvt, SYR2K |
| GPU-Rodinia  | hotspot3D, backprop, hotspot, heartwall, myocyte                      |

Selective instrumentation reduces to a single comparison: an instruction is instrumented if its computed probability meets or exceeds a threshold. For our testing, we chose these thresholds from the per-instruction probabilities derived in Section III. We use $\tau_{\text{NaN}}=5\times 10^{-3}$ and $\tau_{\text{INF}}=1\times 10^{-3}$. Arithmetic instructions (`FADD`, `FMUL`, `FFMA`) have NaN probabilities of $7.8\times 10^{-3}$–$1.17\times 10^{-2}$, and `MUFU.RSQ` with domain restriction on negative inputs has NaN probability of $5.0\times 10^{-1}$ and sits far above the others, while `MUFU.RCP` sits at the $3.9\times 10^{-3}$ baseline; this choice of $\tau_{\text{NaN}}$ excludes only `MUFU.RCP`. Since most of the exceptions detected are in arithmetic instructions, we chose this threshold so ILA does not skip these instructions entirely. For infinity, `FMUL` and `FFMA`’s overflow-driven probabilities ($\sim 1.26\times 10^{-1}$) are four orders of magnitude above `FADD`’s ($4.04\times 10^{-5}$) and both `MUFU` variants ($\sim 4.7\times 10^{-10}$); $\tau_{\text{INF}}$ sits in this gap, retaining only `FMUL` and `FFMA` for infinity instrumentation.

Each benchmark is run under GPU-FPX, ILA, and DFG with the same threshold pair and input. Comparing ILA (opcode-only) against DFG (data-flow propagated) under identical thresholds lets us analyze the effect of each probability derivation approach on instrumentation reduction and exception coverage.

TABLE IV: Instrumentation Checks by Exception Type Across Frameworks

|              |             | **NaN checks** |          |          | **Inf checks** |          |          | **Div0 checks** |         |         |
| ------------ | ----------- | -------------- | -------- | -------- | -------------- | -------- | -------- | --------------- | ------- | ------- |
| **Suite**    | **Program** | **FPX**        | **ILA**  | **DFG**  | **FPX**        | **ILA**  | **DFG**  | **FPX**         | **ILA** | **DFG** |
| GPGPU-Sim    | LPS         | 18             | **15**   | 18       | 18             | **0**    | **3**    | 0               | 0       | 0       |
| Parboil      | cutcp       | 324            | 324      | **142**  | 324            | **267**  | **160**  | 32              | 32      | 32      |
| Parboil      | sgemm       | 160            | 160      | **90**   | 160            | 160      | **102**  | 0               | 0       | 0       |
| Parboil      | histo       | 71             | **64**   | **56**   | 71             | **37**   | **38**   | 4               | 4       | 4       |
| PolyBenchGPU | LU          | 23             | **21**   | **17**   | 23             | **18**   | **18**   | 3               | 3       | 3       |
| PolyBenchGPU | 2DConv      | 9              | 9        | **8**    | 9              | 9        | 9        | 0               | 0       | 0       |
| PolyBenchGPU | 3DConv      | 15             | 15       | **14**   | 15             | 15       | 15       | 0               | 0       | 0       |
| PolyBenchGPU | ATAX        | 58             | 58       | **34**   | 58             | 58       | **45**   | 0               | 0       | 0       |
| PolyBenchGPU | BICG        | 58             | 58       | **44**   | 58             | 58       | 58       | 0               | 0       | 0       |
| PolyBenchGPU | FDTD-2D     | 8              | 8        | 8        | 8              | **3**    | **3**    | 0               | 0       | 0       |
| PolyBenchGPU | GEMVER      | 120            | 120      | **49**   | 120            | **118**  | **119**  | 0               | 0       | 0       |
| PolyBenchGPU | GRAMSCHM    | 51             | **49**   | **17**   | 51             | **42**   | **47**   | 5               | 5       | 5       |
| PolyBenchGPU | mvt         | 58             | 58       | **44**   | 58             | 58       | 58       | 0               | 0       | 0       |
| PolyBenchGPU | SYR2K       | 41             | 41       | **24**   | 41             | **33**   | 41       | 0               | 0       | 0       |
| GPU-Rodinia  | hotspot3D   | 51             | 51       | 51       | 51             | **27**   | 51       | 0               | 0       | 0       |
| GPU-Rodinia  | backprop    | 21             | **17**   | **11**   | 21             | **13**   | **13**   | 4               | 4       | 4       |
| GPU-Rodinia  | hotspot     | 51             | **42**   | **35**   | 51             | **31**   | **40**   | 10              | 10      | 10      |
| GPU-Rodinia  | heartwall   | 485            | **422**  | **161**  | 485            | **180**  | **181**  | 72              | 72      | 72      |
| GPU-Rodinia  | myocyte     | 3827           | **3454** | **2488** | 3827           | **2462** | **2837** | 391             | 391     | 391     |

### VI-A _Results_

Building on the thresholds established in Section VI, ILA applies a fixed, opcode-level instrumentation rule across all programs. `FFMA` and `FMUL` are instrumented for both NaN and Infinity, since both probabilities exceed their thresholds. `FADD` is instrumented only for NaN, as its Infinity probability ($4.040\times 10^{-5}$) falls below $\tau_{\text{INF}}$. `MUFU.RCP` is skipped for both, since both probabilities fall below threshold, while `MUFU.RSQ` is instrumented only for NaN, due to its domain-restriction-driven probability of $5.020\times 10^{-1}$. Both `MUFU` variants always receive a division-by-zero check regardless of these thresholds, given their inherent DIV0 risk, while `FSET` is skipped entirely as outside our probability model. This gives a fixed rule set of (NaN, INF, DIV0) $=(1,1,0)$ for `FFMA`/`FMUL`, $(1,0,0)$ for `FADD`, $(0,0,1)$ for `MUFU.RCP`, and $(1,0,1)$ for `MUFU.RSQ`, applied identically across every program.

Table IV reports instrumentation counts across all 19 programs for ILA against GPU-FPX. Programs composed entirely of `FFMA`/`FMUL`—e.g., ATAX, BICG, mvt, sgemm, 2DConv, 3DConv—see no reduction in either NaN or Infinity checks, since every instruction in them is already fully instrumented under our rule set. Programs mixing `FADD` or `MUFU.RSQ` alongside `FFMA`/`FMUL`—e.g., cutcp, FDTD-2D, GEMVER, SYR2K, hotspot3D—see Infinity checks drop while NaN stays unchanged, since only the low-risk `FADD` and `MUFU.RSQ` Infinity checks are removed; cutcp alone drops 57 such checks (32 `MUFU.RSQ`, 25 `FADD`). The remaining programs—e.g., LPS, LU, GRAMSCHM, hotspot, heartwall, myocyte—see reductions in both NaN and Infinity checks, driven mainly by skipping below-threshold `MUFU.RCP` checks and `FADD` and `FMUL32I` (FMUL with an immediate operand) Infinity checks, while `FFMA`/`FMUL` remain fully instrumented; myocyte sees the largest reduction, with 373 NaN and 391 Infinity checks eliminated for `MUFU` instructions alone.

Table V reports the FP32 exceptions detected across all frameworks. ILA detects exceptions in every program except histo, where an INF exception in `MUFU.RSQ` goes undetected since ILA skips its INF check—an expected gap, as our model does not yet account for very small finite inputs producing infinity.

TABLE V: FP32 Exceptions Detected in Programs with Exceptions

|              |             | **NaN** |         |         | **INF** |         |         | **Sub** |         |         | **DIV0** |         |         |
| ------------ | ----------- | ------- | ------- | ------- | ------- | ------- | ------- | ------- | ------- | ------- | -------- | ------- | ------- |
| **Suite**    | **Program** | **FPX** | **ILA** | **DFG** | **FPX** | **ILA** | **DFG** | **FPX** | **ILA** | **DFG** | **FPX**  | **ILA** | **DFG** |
| Parboil      | cutcp       | 1       | 1       | 1       | 1       | 1       | 1       | 1       | 1       | 1       | 0        | 0       | 0       |
| Parboil      | histo       | 0       | 0       | 0       | 1       | 0       | 0       | 0       | 0       | 0       | 0        | 0       | 0       |
| PolyBenchGPU | LU          | 2       | 2       | 2       | 1       | 1       | 1       | 1       | 1       | 1       | 1        | 1       | 1       |
| PolyBenchGPU | FDTD-2D     | 3       | 3       | 3       | 3       | 3       | 3       | 0       | 0       | 0       | 0        | 0       | 0       |
| GPU-Rodinia  | myocyte     | 0       | 0       | 0       | 1       | 1       | 1       | 1       | 1       | 1       | 2        | 2       | 1       |

In several other cases, an exception originating at a skipped instruction is still caught downstream; e.g., in cutcp, an INF exception at `MUFU.RSQ` is instead detected at the FMUL instruction it feeds into, and similarly in FDTD-2D, at the FFMA that a skipped FADD feeds into. This shows ILA can still catch an exception through propagation into a later instrumented instruction, though it would go undetected entirely if that instruction never feeds into one. For myocyte and LU, ILA correctly detects the DIV0 exceptions at `MUFU.RCP` and the INF exceptions at FFMA directly.

Unlike ILA, DFG analysis decisions come from propagated probability, so two instances of the same opcode can be instrumented differently depending on their data-flow predecessors. In practice, DFG instruments a per-instance mix of `FADD`, `FMUL`, `FFMA`, and `MUFU` for NaN and Infinity, while, like ILA, always instrumenting `MUFU` for DIV0 and never `FADD`/`FMUL`/`FFMA`.

Table IV compares DFG’s instrumentation counts against FPX and ILA. For cutcp, sgemm, ATAX, GEMVER, heartwall, and myocyte, DFG reduces both NaN and Infinity checks below ILA’s counts (e.g., cutcp: 142 NaN / 160 INF versus ILA’s 324 / 267). For histo, 2DConv, 3DConv, mvt, SYR2K, backprop, and hotspot, DFG improves over ILA on NaN but not on Infinity. FDTD-2D sees no change in NaN but a reduced Infinity count, while hotspot3D sees no reduction in either.

TABLE VI: Wall-Clock Runtime (seconds) Across All Evaluated Programs

| **Suite**    | **Program** | **FPX** | **ILA**     | **DFG**     |
| ------------ | ----------- | ------- | ----------- | ----------- |
| GPGPU-Sim    | LPS         | 0.513   | **0.492**   | **0.478**   |
| Parboil      | cutcp       | 3.114   | **3.079**   | **3.039**   |
| Parboil      | sgemm       | 5.037   | **5.027**   | **3.737**   |
| Parboil      | histo       | 1.154   | **1.124**   | **1.131**   |
| PolyBenchGPU | LU          | 6.192   | **6.132**   | **6.090**   |
| PolyBenchGPU | 2DConv      | 0.709   | 0.714       | 0.711       |
| PolyBenchGPU | 3DConv      | 1.205   | 1.215       | 1.212       |
| PolyBenchGPU | ATAX        | 1.279   | **1.276**   | 1.289       |
| PolyBenchGPU | BICG        | 0.583   | 0.593       | 0.619       |
| PolyBenchGPU | FDTD-2D     | 63.356  | **63.127**  | **63.267**  |
| PolyBenchGPU | GEMVER      | 1.229   | **1.220**   | **1.222**   |
| PolyBenchGPU | GRAMSCHM    | 240.782 | **236.668** | **224.986** |
| PolyBenchGPU | mvt         | 1.433   | 1.451       | 1.446       |
| PolyBenchGPU | SYR2K       | 20.258  | 20.341      | 20.364      |
| GPU-Rodinia  | hotspot3D   | 16.636  | **16.607**  | 16.651      |
| GPU-Rodinia  | backprop    | 0.717   | 0.725       | **0.714**   |
| GPU-Rodinia  | hotspot     | 0.705   | 0.726       | **0.693**   |
| GPU-Rodinia  | heartwall   | 0.695   | **0.688**   | **0.676**   |
| GPU-Rodinia  | myocyte     | 91.852  | **86.100**  | **81.910**  |

Table V compares exceptions detected. Like ILA, DFG misses the histo INF exception at `MUFU.RSQ`, even though its decision is probability-driven rather than a fixed rule. In myocyte, DFG misses a DIV0 exception at `MUFU.RCP`. For cutcp, DFG likewise detects the `MUFU.RSQ` INF exception one step downstream, at the FMUL it feeds into, rather than at its true source. For myocyte, DFG detects both DIV0 exceptions at the original `MUFU.RCP`, but locates the INF exception a few PCs earlier than FPX does—at a `MUFU.RCP` rather than the FFMA FPX reports, consistent with FPX’s flagged FFMA already showing a `+INF` operand, indicating the true source occurred earlier and went undetected until DFG caught it. Overall, DFG detects every exception in most cases, though not always at its original source.

Table VI reports wall-clock runtime across all 19 programs; entries faster than FPX are shown in bold. Reductions are modest for lightweight kernels such as LPS and cutcp, but substantial for longer-running programs: myocyte’s runtime drops from 91.9 s under FPX to 86.1 s with ILA and 81.9 s with DFG, and GRAMSCHM drops from 240.8 s to 236.7 s and 225.0 s, respectively. DFG also outperforms FPX markedly on sgemm. We suspect that gains are limited because of NVBit overhead as well as the fact that kernels might be a small portion of the total runtime. Unfortunately, we know of no way to measure kernel-only timings under NVBit. In cases where ILA or DFG runs slower than FPX, we believe these fixed costs dominate and the differences are too small to reliably attribute to the removed checks.

We note that the static analysis itself runs entirely offline, before kernel launch, and typically completes in a few milliseconds per kernel. The main exception is myocyte, whose high density of floating-point instructions makes it the most exception-check-heavy program in our suite; its analysis takes a few seconds to complete. Even so, this cost is offline and one-time, and is negligible compared to the wall-clock execution time saved by the resulting reduction in instrumented checks (Table VI).

## VII Limitations and Future Work

Both frameworks substantially reduce instrumentation overhead, but have several limitations. First, neither accounts for a very small finite `MUFU` operand producing infinity; ILA misses this in one program and DFG in two (histo and cutcp), although in cutcp the exception is still caught immediately downstream, when the result propagates into an instrumented FMUL. Extending the model to near-zero operand ranges would close this gap. Second, both use a single fixed threshold per exception type across all instruction types, even though analytical probabilities vary by orders of magnitude across opcodes (e.g., `MUFU.RCP` versus `MUFU.RSQ`/`FMUL`/`FFMA`); users can supply custom threshold values, but only one per exception type rather than per instruction class. Third, our model covers only FP32 NaN and Infinity—FP32 subnormal and all FP64 exceptions remain fully instrumented by default. Extending the equations to these cases will require substituting the corresponding bit-pattern probabilities and is left for future work. DIV0 handling is a fixed binary heuristic rather than a probability model. A hybrid approach combining ILA’s opcode-level reasoning with DFG’s data-flow propagation could potentially recover exceptions each technique misses on its own. Fourth, our exception probabilities are derived assuming operands are drawn uniformly at random over the IEEE 754 bit-pattern space and not from the actual value distributions that operands take on in real workloads; incorporating application- or domain-specific operand distributions is left for future work. Fifth, the overflow term $P(\mathrm{overflow})$ in our FADD, FMUL, and FFMA formulas is estimated empirically through sampling (Section III-E). We believe a closed-form expression for $P(\mathrm{overflow})$ from IEEE 754 bit-pattern semantics is possible in principle. We leave its derivation to future work.

## VIII Conclusion

We add a probabilistic, static layer to the GPU-FPX detector that estimates each instruction’s NaN and infinity risk from IEEE 754 bit-pattern-based probabilities and uses them to selectively instrument instructions more prone to having floating-point exceptions. We presented two analyses: Instruction Level Analysis (ILA), which scores each instruction based on its opcode alone, and Data Flow Graph (DFG) analysis, which uses the propagated distributions of operands to decide which instructions to instrument. Across the 19 programs from four benchmark suites, both approaches significantly reduce the number of instrumented instructions and overall runtime against GPU-FPX’s exhaustive instrumentation, while missing only a small number of exceptions tied to the known gaps in our probability model. This suggests that the exception risk in GPU kernels is predictable enough to make selective, probability-guided instrumentation a practical way to lower the cost of floating-point exception detection without sacrificing detection coverage.

## Acknowledgments

We thank the anonymous reviewers for their helpful feedback, which improved this paper. This material is based upon work supported by the National Science Foundation under Award No. 2446083. Any opinions, findings and conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the National Science Foundation. The authors used Anthropic’s Claude to assist with editing portions of the text and with LaTeX formatting. All AI-assisted content was reviewed, revised, and rewritten by the authors.

## References

[1] (2019) IEEE standard for floating-point arithmetic. IEEEIEEE. External Links:
[2] I. Laguna (2019) FPChecker: detecting floating-point exceptions in GPU applications. In Proceedings of the 34th IEEE/ACM International Conference on Automated Software Engineering (ASE), pp. 1126–1129. External Links:
[3] I. Laguna, X. Li, and G. Gopalakrishnan (2022) BinFPE: accurate floating-point exception detection for GPU applications. In Proceedings of the 11th ACM SIGPLAN International Workshop on the State Of the Art in Program Analysis (SOAP), pp. 1–8. External Links:
[4] O. Villa, M. Stephenson, D. Nellans, and S. W. Keckler (2019) NVBit: a dynamic binary instrumentation framework for NVIDIA GPUs. In Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture (MICRO), pp. 372–383. External Links:
[5] X. Li, I. Laguna, B. Fang, K. Swirydowicz, A. Li, and G. Gopalakrishnan (2023) Design and evaluation of GPU-FPX: a low-overhead tool for floating-point exception detection in NVIDIA GPUs. In Proceedings of the 32nd International Symposium on High-Performance Parallel and Distributed Computing (HPDC), pp. 59–71. External Links:
[6] L. de Moura and N. Bjørner (2008) Z3: an efficient SMT solver. In Proceedings of the 14th International Conference on Tools and Algorithms for the Construction and Analysis of Systems (TACAS), Lecture Notes in Computer Science, Vol. 4963, pp. 337–340. External Links:
[7] P. Dinda, A. Bernat, and C. Hetland (2020) Spying on the floating point behavior of existing, unmodified scientific applications. In Proceedings of the 29th International Symposium on High-Performance Parallel and Distributed Computing (HPDC), pp. 5–16. External Links:
[8] A. Bakhoda, G. L. Yuan, W. W. L. Fung, H. Wong, and T. M. Aamodt (2009) Analyzing CUDA workloads using a detailed GPU simulator. In Proceedings of the IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS), pp. 163–174. External Links:
[9] J. A. Stratton, C. Rodrigues, I. Sung, N. Obeid, L. Chang, N. Anssari, G. D. Liu, and W. W. Hwu (2012) Parboil: a revised benchmark suite for scientific and commercial throughput computing. Technical report Technical Report IMPACT-12-01, University of Illinois at Urbana-Champaign.
[10] S. Che, M. Boyer, J. Meng, D. Tarjan, J. W. Sheaffer, S. Lee, and K. Skadron (2009) Rodinia: a benchmark suite for heterogeneous computing. In Proceedings of the IEEE International Symposium on Workload Characterization (IISWC), pp. 44–54. External Links:
[11] S. Grauer-Gray, L. Xu, R. Searles, S. Ayalasomayajula, and J. Cavazos (2012) Auto-tuning a high-level language targeted to GPU codes. In Proceedings of Innovative Parallel Computing (InPar), pp. 1–10. External Links:
