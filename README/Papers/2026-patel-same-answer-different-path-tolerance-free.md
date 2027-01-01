# Same Answer, Different Path: Tolerance-Free, Single-Device Oracles for Silent Data Corruption on AI Accelerators

> **Paper metadata**
>
> - **Authors:** Sneh Patel, Yuvraj Sehgal, Mahsa Panahandeh, Naser Ezzati-Jivan
> - **Published:** 2026-12-20
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.32694v1`
> - **Source URL:** https://arxiv.org/abs/2612.32694v1
> - **Edition:** arxiv:2612.32694v1
> - **Ingest source:** `README/Papers/pdfs/2026-patel-same-answer-different-path-tolerance-free.pdf`
> - **PDF SHA-256:** `11b85d1ef58af0a6ee7345adfe1704d0e42372b22a273ccb54fdaa110fd46e29`
> - **HTML SHA-256:** `0f8f049a253f8778ed391115ba76e9fb153b3d20371a2a80d35a784def94cfdf`
> - **Evidence Digest:** `2d1ec7cbb744a4379ffc1a939c195169ffcbe51a746c627600cbcc5f57fe7a68`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [V-ABFT: Variance-Based Adaptive Threshold for Fault-Tolerant Matrix Multiplication in Mixed-Precision Deep Learning](./2026-gao-v-abft-variance-based-adaptive-threshold.md) — cited in references (arXiv:2602.08043)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

A GPU with a defect can return wrong numbers without any error signal, and the stress tests that fleets run before deployment miss most such devices. Screening for this silent data corruption is a testing problem whose hard part is the oracle: floating-point kernels are not exact, so a check needs a healthy peer device or a tolerance, which either raises false alarms or hides small corruptions, and re-running a test on the same device cannot see a fault that corrupts every run alike. We screen with _qualified exact transformations_: changes to a test’s input, such as permuting or duplicating rows or shifting exponents along the reduction dimension, that alter where and on which bit patterns a kernel computes but, on healthy hardware, not a single output bit. Because this depends on the library’s kernels, each transformation is admitted per operator and data type only after it has held on healthy GPUs. On A100, H100 and L40S GPUs, where the textbook error bound raised false alarms, the admitted oracles stayed silent on 12,810 held-out healthy tests and, after a soak withdrew one oracle from two (operator, data type) cells, on 865,280 fresh tests of the deployable suite. With faults injected into the machine code of library kernels, re-running caught almost none of the corrupt outputs, while the exact single-device oracles caught three in four. A frozen test suite built from them detected all 21 instruction-level fault scenarios it was run on.

###### Index Terms:

silent data corruption, test oracles, metamorphic testing, GPU, AI accelerators, test generation

## I Introduction

A training job multiplies two BF16 matrices on an NVIDIA L40S, as it does millions of times a day. One of the GPU’s 142 streaming multiprocessors (SMs) is defective: every tensor-core result it computes has bit 10 flipped. The product is wrong in 269 of its million elements, yet nothing reports an error. Running the multiplication again gives the same wrong answer, bit for bit. The standard numerical check, a bound on the rounding error computed in FP64, finds the faulty product as plausible as a correct one. But permute the rows of the first matrix, run it again on the same GPU, and permute the result back: 535 elements now differ (Fig. 1). The fault in this example was injected, but such devices are real.

Silent data corruption (SDC) of this kind leaves no exception, no ECC count and no thermal signal; it surfaces weeks later as a loss spike, a diverging run or a quietly worse model [1, 2, 3, 4]. In a study of 23 defective GPUs from a production fleet, synthetic stress tests missed more than 60% of them: faults appeared in matrix-multiplication (GEMM), attention, normalisation and reduction kernels, depended on data type and input values, and could be smaller than $10^{-3}$ [5]. In another fleet, vendor diagnostics found 2 of 8 faulty machines that online detectors caught [6]. Operators need screening tests that find such devices before they corrupt a training run.

Existing techniques do not provide the oracle such tests need. Floating-point kernels on accelerators are not exact, so a test cannot compare against a mathematical answer: reduced precision, blocked tensor-core accumulation and library heuristics produce benign differences [7, 8], and checksums and error bounds must therefore use tolerances [9, 10, 11] that are either loose enough to hide small corruptions or tight enough to raise false alarms. Bitwise comparison avoids tolerances, but production systems obtain the second execution from a healthy peer GPU (SDCHunter [5]), from recomputation inside a training job [6] or from an aligned debugging run [12], and a screening pipeline cannot assume any of these; re-running on the same device is exact but blind to faults that corrupt every run alike. Fleet test suites and GPU self-test libraries use fixed programs with known answers [13, 14, 15], which limits them to those programs, and metamorphic testing of deep-learning libraries compares outputs with tolerances to find software bugs [16, 17]. We lack an oracle that is exact, needs only the device under test, and works for any test a generator produces.

Our idea is that some changes to a test’s input alter the _path_ of a computation but not its _answer_. Permuting the rows of a GEMM operand, duplicating rows inside one launch, or flipping signs and shifting exponents reciprocally along the reduction dimension moves each output to another tile and memory address, or feeds the arithmetic other bit patterns, while every product and partial sum stays the same floating-point operation in the same order. When this holds, the two results must agree bit for bit, and any difference is evidence of a fault, without a tolerance and without a second device. Whether it holds depends on the kernels a library selects, so we do not assume it: each transformation is _qualified_, admitted per operator and data type only after it has held on healthy GPUs. We call these _qualified exact transformations_ and study four research questions:

- •

**RQ1 (Soundness).** Are the transformations bit-exact on healthy GPUs, and do the admitted oracles stay silent on held-out healthy executions?

- •

**RQ2 (Sensitivity).** Do they detect persistent instruction-level faults that re-running on the same device misses?

- •

**RQ3 (Coverage).** Which oracle detects which class of fault, and what is left for a peer device?

- •

**RQ4 (Screening).** With the oracle held fixed, does a generated, frozen test suite detect faults more often and sooner than a fixed stress test and random generation?

To answer them, we built QXScreen, a screening generator that searches operators, data types, shapes and value distributions, checks every test with the admitted oracles, and freezes a ranked suite that emits replay commands and evidence records. We qualified it on H100 and L40S GPUs and validated it on held-out runs, including A100 GPUs it was never qualified on, and on soaks of the suite totalling over 1.2 million healthy tests. We had no defective device, so we injected faults at two levels: into the machine code of library kernels with NVBit, independently of how our oracles work, and as seven classes of output-level faults drawn from published GPU studies. This paper makes four contributions:

- •

**Qualified exact transformations.** A tolerance-free, single-device oracle for SDC screening, with its exactness conditions and a qualification procedure that admits a transformation only where healthy hardware preserves it (Section III).

- •

**They are silent on held-out healthy runs.** On three GPU architectures and two PyTorch versions, the admitted oracles raised no alarm on 12,810 held-out healthy tests, while the textbook error bound failed on healthy BF16 and FP16 GEMMs; a soak of the suite exposed two (operator, data type) cells where one oracle had to be withdrawn, after which 865,280 fresh tests raised none (Section V-A).

- •

**They catch what re-running cannot.** Under persistent single-SM faults injected with NVBit, re-running flagged 24 of 1,680 corrupt outputs and the exact oracles 1,297, on a single device; across seven output-level fault classes they complement each other, and mainly faults that corrupt every path alike need a peer (Sections V-B and V-C).

- •

**A screening suite that finds faults fast.** With the oracle fixed, the frozen suite detected three times as many output-level faults as a fixed stress test on a single device and found them sooner than random generation; under NVBit it detected all 21 scenarios it was run on (Section V-D).

The transformations are elementary algebra; the contribution is to make them a trustworthy oracle for opaque production kernels, to show where they fail, and to turn them into a screening procedure. Section II gives background and related work, Section III presents the approach, Section IV the evaluation design and Section V the answers to the four questions. Section VI discusses implications for practitioners and threats to validity, and Section VII concludes with future work.

replay

row perm.

dup. rows

$0$

$200$

$400$

$600$

$0$

$0$

$0$

$0$

$535$

$269$

differing elements

exact oracles (269 of $2^{20}$ outputs corrupt)

no fault (instrumented)

SM 0 flips bit 10

no fault

faulty

$10^{0}$

$10^{1}$

$10^{2}$

0.89

0.97

healthy BF16 max 196

bound $=1$

FP64 error-bound ratio

Fig. 1: The introduction’s example: a BF16 GEMM ($1024^{3}$) on an L40S with one SM flipping bit 10 of every tensor-core result (NVBit). Re-running finds nothing, and the FP64 error-bound ratio of the faulty run (0.97) is indistinguishable from the clean one (0.89) and far below what healthy BF16 GEMMs reach (up to 196); a row permutation and duplicate rows expose the corruption on the same device.

## II Background and Related Work

**What screening needs.** Fleet operators need software-only, black-box tests that construct workload and input configurations exposing SDC quickly, reproducibly and with low false-positive risk, with oracles that treat benign numerical variation explicitly, and with an actionable output: ranked tests, replay commands and evidence. Such tests must not depend on vendor diagnostics, privileged hardware counters or undervolting, and every alarm must come with evidence that a human can audit. No public benchmark of known-defective devices exists, so we evaluate with development and held-out fault scenarios (Section IV).

Table I summarises where existing approaches obtain their oracle; the rest of this section discusses them.

TABLE I: How SDC detection approaches obtain their oracle. “Peer”: needs a second healthy device; “tol.”: needs a numerical tolerance; “offline”: usable as a screening test outside a training job.

| Approach                                         | Oracle                                         | Peer     | Tol.      | Offline             |
| ------------------------------------------------ | ---------------------------------------------- | -------- | --------- | ------------------- |
| Fleet test suites [13, 2]                        | known answers of fixed tests                   | –        | some      | yes                 |
| SDCHunter [5]                                    | bitwise replay vs. golden GPU                  | yes      | no        | after incident      |
| AEGIS [6]                                        | FP32 checksums; recompute fingerprints         | no       | checksums | no (in training)    |
| OpGuard [12]                                     | bitwise alignment of two runs                  | yes      | no        | no (debugging)      |
| ABFT [9, 18, 10, 11]                             | checksum invariants                            | no       | yes       | in-kernel           |
| GPU software test libraries [14, 15]             | precomputed signatures                         | no       | no        | yes, fixed programs |
| Metamorphic/differential DL testing [16, 19, 17] | relations or backends                          | –        | yes       | yes, for bugs       |
| **This work**                                    | qualified exact transformations, known answers | optional | no        | yes, generated      |

**SDC in production fleets.** Hyperscalers established SDC as a systemic risk for CPUs and described test frameworks that run out of production (Meta’s Fleetscanner) and opportunistically in production (Ripple) [1, 13], the “mercurial cores” that compute wrongly under specific instructions and conditions [2], and the device-level causes [20]. For AI training, studies quantify how SDC perturbs LLM training and why it is hard to see in the loss [4, 3, 21], and fleet reports count it among the causes of training interruptions [22]. For GPUs, the 2026 production studies report faults that appear throughout a device’s life, depend on the unit, operator and input values, are invisible to ECC, clocks and thermals, and are often tiny [5, 6]. These works motivate screening; their test suites rely on fixed programs whose answers are known in advance.

**Detection and diagnosis for AI accelerators.** The closest systems come from production LLM training. SDCHunter [5] characterises defective GPUs and diagnoses them by replaying the failing workload bit-for-bit against a golden peer; AEGIS [6] detects SDC online with checksums fused into kernels and with fingerprints of recomputation that training already performs; OpGuard [12] localises the first divergent operator by bitwise alignment of two executions. SDCHunter and OpGuard compare executions bit for bit, as we do, and so does AEGIS for its recomputation fingerprints. They differ in where the second execution comes from: a peer device (SDCHunter), recomputation inside a training job (AEGIS), or an aligned debugging run (OpGuard). We generate the second execution by a transformation of the input on the same device, and we admit only transformations that measurement shows to be exact, which makes the check usable as an offline screening test (Table I). Cheaper training-level signals, such as loss, gradient norms, update ratios [23] and inferred training invariants [24], need no second execution but miss small corruptions [5, 21]. At the instruction level, ITHICA [25] duplicates CPU instructions within a thread to expose defects that behave inconsistently across execution contexts, the closest analogue to our duplicate-row and permutation checks.

**Algorithm-based fault tolerance (ABFT).** Checksum schemes protect matrix multiplication [9, 18] and attention [11] against soft errors. In floating point they need a threshold; recent work narrows it with variance estimates [10] or, as in AEGIS, by computing checksums in higher precision. Our tolerance baselines show the cost of the textbook bound on healthy tensor-core hardware (Section V-A).

**Test generation for hardware defects.** SiliFuzz [26] fuzzes CPUs through instruction-set proxies and Harpocrates [27] generates constrained-random programs refined with microarchitectural simulation; for GPUs, software test libraries target permanent faults in functional units and tensor cores [14, 15]. These generators assume that each test carries a known golden answer, which restricts them to fixed programs. Our transformations provide a relation between two executions for any input in an admitted cell, so the generator can search operators, data types and value distributions freely.

**Numerical behaviour of tensor cores.** Empirical and analytical studies show that tensor cores accumulate in blocks, with rounding and normalisation behaviour that departs from the IEEE model [7, 8, 28]. This explains why the textbook bound fails on healthy BF16 and FP16 GEMMs and why exactness must be qualified per kernel rather than assumed.

**Fault injection.** NVBitFI [29] injects faults into GPU instructions without source access; gate-level studies [30] and operand-level injection into tensor-core instructions [23] provide the fault patterns we draw on. We use injection only to evaluate oracles and generators, never as part of screening.

**Oracles in software testing.** The oracle problem [31] is classically addressed by metamorphic relations [32] and by differential testing across implementations; for deep-learning libraries, differential and fuzzing approaches compare backends or check relations with tolerances to find software bugs [16, 19, 17]. We target hardware faults instead, and use only relations that hold bit for bit on the qualified implementation.

## III Approach

**1  Workload space**

operators, dtypes,

sizes, value distributions

**2  Qualification**

healthy GPUs: admit

only bit-exact cells

**3  Frozen suite**

development faults,

cost-aware set cover

**4  Screening**

base + transformed runs

on one device; bit compare

**5  Evidence**

config + seed, oracle,

diffs, replay command

Fig. 2: QXScreen at a glance. Transformations are admitted per operator, data type and oracle on healthy GPUs (2); a suite is built once on development faults (3); a screening run executes each test and its admitted transformations on the device under test and compares bits (4); every alarm carries a replayable evidence record (5).

Figure 2 shows how the parts fit together. The workload space (1) defines the tests that can be generated. Before any screening, each candidate oracle is qualified on healthy GPUs of the target model and software stack (2): it is admitted for an operator and data type only if every execution there was bit-exact. A ranked suite is then built once from development fault scenarios and frozen (3). Screening a device runs each suite test together with its admitted transformations on that device and compares the results bit for bit (4); a mismatch becomes an alarm with an evidence record that replays the test anywhere (5). The rest of this section describes the transformations (III-A), qualification (III-B), the oracle portfolio and evidence (III-C), and the workload space and generators (III-D).

### III-A _Exact transformations_

A transformation $T$ maps a test input $x$ to $T(x)$ and comes with an output map $\pi_{T}$ such that, for the computation $f$ in exact arithmetic, $f(T(x))=\pi_{T}(f(x))$. For screening we need more: that the _implementation_ $\hat{f}$ satisfies $\hat{f}(T(x))=\pi_{T}(\hat{f}(x))$ _bit for bit_. For a GEMM $C=AB$ we write $K$ for the reduction (inner) dimension. This holds whenever $T$ changes only which data an element is computed from and where it is stored, and every product and every partial sum in the reduction of each output element is the same floating-point operation in the same order. Table II lists the transformations we use.

TABLE II: Exact transformations used as oracles. “What changes” is what differs between the two executions; “breaks if” lists the conditions that remove exactness and are checked by qualification or guards.

| Transformation                                        | Why exact; what changes                                                                                                                                                                   | Breaks if                                                                                                                                   |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Permutation of rows, columns, batch, heads or queries | each output’s reduction is unchanged; its tile, thread block and memory address change                                                                                                    | reduction split depends on position (split-K tails, atomics); backward reductions over the permuted axis                                    |
| K-sign mask: $AS,\ SB$                                | $S=\mathrm{diag}(\pm 1)$: every product $a_{ik}b_{kj}$ unchanged; operand sign bits change                                                                                                | sign-dependent operand handling; signed-zero products                                                                                       |
| K-exponent shift: $AD,\ D^{-1}B$                      | $D=\mathrm{diag}(2^{e_{k}})$: products unchanged; operand exponents change                                                                                                                | under/overflow or subnormals in $AD$, $D^{-1}B$ or partial sums (guarded on inputs and outputs)                                             |
| Duplicate rows (one launch)                           | rows $i$ and $i+o$ hold the same input, odd offset $o$; they run on differently aligned rows of the same launch                                                                           | row-position-dependent kernels                                                                                                              |
| Output scaling $x\cdot 2^{k}$, sign $-x$              | IEEE rounding commutes with $2^{k}$ and sign for homogeneous ops                                                                                                                          | non-homogeneous ops; subnormals or overflow in inputs, partial sums or outputs (guarded on inputs and outputs); signed zero (canonicalised) |
| Known answer (integer inputs)                         | inputs in $\{-1,0,1\}$: with FP32 accumulation every partial sum is an integer of magnitude $\leq K<2^{24}$, hence exact, and the output is the exact sum rounded once to the output type | reduced-precision split reductions (BF16 partial sums above 256, FP16 above 2048)                                                           |

Two details matter in practice. First, comparisons canonicalise signed zero and treat a NaN in both results as equal; non-finite outputs are reported by a separate oracle. Throughout, “bit-exact” means equal bits after this canonicalisation. Without it, the sign relation fails on healthy hardware whenever $x+(-x)$ yields $+0$ in one execution and $-0$ in the other. Second, the scaling and exponent-shift transformations carry a guard that skips a test whenever any input or output would leave the normal range of its data type after scaling.

None of these identities is new as algebra. What is new for SDC screening is their use as tolerance-free oracles on opaque production kernels, the evidence that they hold, and where they do not. Permutation and duplication do not guarantee that an output is computed by a different streaming multiprocessor; they change its logical position, tile and address, and thus the lane and tile slot that computes it in a statically scheduled kernel. We therefore do not claim physical relocation; we measure which fault scenarios each transformation exposes.

### III-B _Qualification: admitting an oracle only where healthy hardware satisfies it_

Whether a library preserves reduction order under a transformation depends on the kernel it selects, which depends on the operator, data type, shape, alignment and library version. QXScreen therefore qualifies every oracle per _cell_ (operator, data type, oracle) on healthy devices before use. A cell is admitted for an exact oracle only if it produced no mismatch in any qualification execution, over all shapes (three sizes, aligned and odd reduction lengths) and value distributions of the workload space; the admitted domain is therefore the qualified space on the qualified stack, and a new shape class, stride layout or library version must be qualified before use. For the tolerance baselines, the threshold is set to twice the largest ratio observed on healthy executions. Qualification runs once per GPU model and software stack, and is repeated when the stack changes (in our evaluation, replay, permutation, output scaling and sign were qualified on H100 and L40S; the K-dimension, duplication and known-answer oracles, added later, on one H100; all were then validated without requalifying on L40S and A100); the qualified-cell list is part of the released suite. We validate it on held-out healthy executions (other seeds, other processes, other devices): with zero alarms in $n$ executions, the one-sided 95% upper bound on the false-positive rate is $3/n$. Because some breaking conditions occur only for rare value combinations, qualification should also continue in deployment as a soak of the suite on healthy devices; our soak withdrew output scaling from two cells (Section V-A).

### III-C _Oracle portfolio and evidence_

Each test runs the base computation and every admitted oracle for its operator: same-device replay, golden-peer replay when a second device is present, the transformations of Table II, the known-answer test for integer inputs, a non-finite check, and, for comparison only, two tolerance baselines restricted to GEMM: an FP64 reference with a rigorous forward-error bound $\gamma_{K}|A||B|+u|\hat{C}|$ [33], where $u$ is the unit roundoff of the output type and $\gamma_{K}=Ku_{a}/(1-Ku_{a})$ for FP32 accumulation ($u_{a}=2^{-24}$; TF32 adds the rounding of its inputs) and a row checksum in the style of algorithm-based fault tolerance (ABFT) computed in FP64. Every alarm is recorded with the test configuration and seed (which regenerate the inputs exactly), the transformation and its parameters, the number of differing elements, the software stack and the device, and a one-line replay command. Within an admitted cell, an alarm from an exact oracle needs no tolerance argument: on the qualified stack the two executions should have produced the same bits. A record from one held-out scenario (an operand fault, class F7 in Table IV; L40S) reads, abridged:

> `test: mm bf16 M=N=256 K=273 dist=band_lo (low exponent band, +seed) perm_row: 2019 of 65536 elements differ dup_rows: 1007 differ; replay: 0 differ (persistent) known-answer: n/a; FP64 bound ratio 1172 (threshold 393) stack: torch 2.14.1, CUDA 13.2, cuDNN 9.21; GPU L40S`

Because the inputs are regenerated from the configuration and seed, a record replays on any device without shipping tensors, and replaying it on a healthy device of the same model confirms that the discrepancy belongs to the suspect device.

### III-D _Workload space and generators_

The workload space spans 12 operators including two backward computations and a two-step AdamW training loop; five data types (FP32, TF32, BF16, FP16, FP64); three sizes and odd and aligned reduction lengths for GEMM; and ten value distributions (standard normal; small and large scales; log-normal; sparse; a wide exponent range; two narrow exponent bands; all-ones mantissas; and integers in $\{-1,0,1\}$), 1,830 configurations in total. We compare four generators with the oracle portfolio held fixed: G0 repeats a fixed stress test (a large BF16 GEMM on normal inputs), as a burn-in tool would; G1 samples configurations uniformly; G2 visits strata (operator $\times$ data type $\times$ distribution) round-robin in random order, cheapest size first; G3 runs a frozen ranked suite: on development fault scenarios only, a greedy cost-aware set cover selects the tests that detect the most scenarios per GPU-second, and the remaining tests follow by coverage per second; the suite is then frozen and cycled with repetition.

## IV Evaluation Design

Answering our four questions needs what we did not have: GPUs known to be defective. We therefore evaluate soundness on healthy GPUs of three architectures, where every alarm is false, and sensitivity on faults we inject at two levels, where we know which outputs are corrupt. Table III lists the evaluation population behind each answer, since the questions use different sets of tests and scenarios.

TABLE III: Evaluation populations. Each RQ is answered on its own population; numbers from different rows are not directly comparable.

| RQ  | Population                                                                                                                                                                                                                                                     |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RQ1 | healthy runs of all 1,830 configurations: development runs (H100, L40S) for qualification; 12,810 held-out tests on a second H100, L40S (two PyTorch versions) and two A100s; plus two soaks of the frozen suite (390,000 tests; 865,280 after the withdrawal) |
| RQ2 | 27 NVBit single-SM scenarios (21 L40S, 6 A100) $\times$ 112 tests, plus 2 instrumentation-only controls and 4 all-SM scenarios                                                                                                                                 |
| RQ3 | 42 held-out output-level scenarios (7 classes $\times$ 6) $\times$ 400 fixed probe tests (L40S pair)                                                                                                                                                           |
| RQ4 | a separate draw of 42 held-out output-level scenarios for the generator race (two runs); the 21 L40S NVBit scenarios for the frozen suite                                                                                                                      |

**Hardware and software.** We used two NVIDIA H100 80GB (Hopper) GPUs on two nodes of one cluster, four L40S 48GB (Ada) GPUs in pairs on two nodes of a second (plus further single-L40S jobs for the NVBit campaign and the soaks), and two A100 40GB (Ampere) GPUs on a third, all on shared academic clusters, with PyTorch 2.14.1 (CUDA 13.2, cuDNN 9.21) and, on L40S, PyTorch 2.11.0 as a second stack. Deterministic mode is on in warn-only form, so kernels without a deterministic implementation run and are caught by qualification (`use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, cuDNN deterministic, benchmarking off); library defaults are otherwise kept, including reduced-precision reductions for FP16 and BF16. Sizes are 256, 1,024 and 4,096 for GEMM dimensions (with a reduction length offset by 17 for unaligned shapes); attention uses batch 4, 8 heads, head dimension 64 and sequence lengths 256–2,048; the training fragment is a two-layer MLP with GELU and two AdamW steps.

**Instruction-level faults (RQ2, RQ4).** We had no device known to be defective, so all detection results use injected faults. With NVBit 1.8.1 [34], a binary-instrumentation framework that rewrites the machine code of every kernel at load time, including those of cuBLAS and cuDNN, as NVBitFI does [29], we inserted after every matching instruction a call that, only when the instruction executes on one chosen SM, XORs a single bit into its destination register; a band variant flips the bit only when the register holds a value whose binary exponent lies in a range. The fault is persistent: it applies to every execution, original, replayed or transformed. Each base output is compared with an uninstrumented run of the same test on the same GPU, which defines which outputs are corrupt and stands in for a healthy peer. The scenarios were defined in three batches before their detection results were inspected (later batches widened coverage; none replaced a miss): tensor-core MMA (HMMA) and the main CUDA-core floating-point instructions (FFMA, FADD, FMUL); SMs 0–40, which every test’s grid occupies; bits 2–25 across mantissa and exponent; and exponent bands around our input ranges. Every scenario we ran is reported except one targeting half-precision HFMA2, which matched no instruction in our workloads. Two controls instrument every HMMA or FFMA instruction but target a non-existent SM, and four further scenarios corrupt a matching instruction on every SM, a fault we expected no transformation to relocate.

**Output-level faults (RQ3, RQ4).** Our harness also injects seven literature-informed classes of persistent or intermittent faults at operator outputs or inputs (Table IV). Each scenario fixes a site, a trigger, a corruption rule and a temporal process before any oracle runs and applies identically to every execution on the faulty device; the corruption rule follows the outcome mix of a gate-level GPU study [30] (nullification 51%, bit flips 48%, non-finite values 1%; our injector places 5% of the flips in the exponent and the rest in low-order mantissa bits). Development scenarios (8 per class for F1, F2, F3, F5, F6) are used only to build the suite; held-out scenarios (6 per class, all seven classes) are drawn with another seed; F4 and F7 have no development scenarios, so they are unseen during construction; the oracle study (RQ3) and the generator race (RQ4) each draw their own 42. For every probe we record activation (the fault altered a value), manifestation (the output differs from a healthy execution) and detection per oracle.

TABLE IV: Output-level fault classes (harness injector).

| Class           | Site and trigger                                                                                                                                                  |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| F1 location     | fixed output positions of three tensor-core operators (rows $\equiv r_{0}\bmod R$, columns $\equiv c_{0}\bmod 32$, with $r_{0}$, $c_{0}$, $R$ drawn per scenario) |
| F2 value band   | outputs whose exponent lies in a narrow band, for two data types [5]                                                                                              |
| F3 operator     | as F1 or F2, for one non-GEMM operator                                                                                                                            |
| F4 backward     | only backward computations (unseen in construction)                                                                                                               |
| F5 intermittent | as F1, active in 10% or 2% of executions                                                                                                                          |
| F6 common mode  | every output of two operators scaled by $1+2^{-j}$; preserves every transformation                                                                                |
| F7 operand      | fixed locations of an input operand, before the arithmetic (unseen in construction)                                                                               |

**Metrics and budget.** We report the false-alarm rate of each admitted oracle on healthy executions (the non-finite check included); detection per scenario (detected if any test raises an admitted alarm) and per corrupt output; time to first detection (TTFD) as wall-clock seconds on the GPU node, including all oracle executions and Python overhead, right-censored at a 5 s budget per scenario; suite size; overhead relative to the base execution; and reproducibility (whether repeated runs reproduce verdicts). Proportions carry Wilson 95% intervals. Table V gives the budget.

TABLE V: Budget (wall clock on the GPU node).

| Step                                                                                   | Cost                                      |
| -------------------------------------------------------------------------------------- | ----------------------------------------- |
| Qualification, one pass over 1,830 configurations                                      | 15 s (H100); 140 s (L40S pair, with peer) |
| Suite construction: 4,073 probe executions in total over 40 dev. scenarios + set cover | minutes (L40S pair) + $<$1 s (CPU)        |
| One pass of the frozen 208-test suite, all single-device oracles                       | $\approx$1.2 s (est., L40S pair)          |
| Eight-test core, one pass                                                              | $\approx$24 ms (est., L40S pair)          |
| NVBit scenario, 112 tests (vs. uninstrumented $<$1 min)                                | 3–5 min                                   |
| Whole study (all clusters, 1-hour jobs)                                                | $\approx$26 GPU-hours allocated           |

## V Results

### V-A _RQ1: Are the transformations sound on healthy hardware?_

mm

2700

1500

5400

2700

2700

2218

4457

2700

270

bmm

2700

1500

5400

2700

2700

2231

4448

2700

270

linear bwd

1350

750

1350

2226

1350

conv2d

1350

750

fp16

fp16

2214

1350

sdpa

810

450

2430

810

1080

810

sdpa bwd

all

all

all

all

all

softmax

1080

600

1080

1080

rmsnorm

1080

600

1080

1080

layernorm

1080

600

1080

1080

gelu

1080

600

1080

1080

rowsum

1080

600

1080

1080

1811

1080

train step

1350

750

replay

peer

permute

dup. rows

K-sign

K-shift

$2^{k}$ scale

sign

known ans.

bit-exact (# checks)

mismatch on a healthy GPU (dtype)

Fig. 3: Bit-exactness on healthy GPUs (A100, H100 and L40S; PyTorch 2.14.1 and 2.11.0): all 99,847 checks of the replay, peer, transformation and known-answer oracles in the runs with the final oracle set (two development passes on the first H100 and seven held-out passes; bound, checksum and non-finite checks not shown). Blue: no mismatching bit in any execution (cell = number of checks). Orange: some executions mismatched (data types listed). Attention backward is not replay-stable, so every oracle built on it fails; convolution in FP16 is not batch-permutation- or row-duplication-exact on H100 only.

**Exact transformations hold almost everywhere they apply.** Figure 3 shows every replay, peer, transformation and known-answer check of the runs with the final oracle set. For GEMM, batched GEMM, linear backward, attention forward, softmax, the two normalisations, GELU and reductions, every transformation and every known-answer test was bit-exact, in every data type, on all three GPU models and both PyTorch versions, in every qualification and held-out run (the soak below later found two value-range exceptions for output scaling). Two exceptions stand out, and both are informative. Attention backward is not even replay-stable: PyTorch’s fused backward kernel mismatched under plain replay in 59–67% of H100 executions, although deterministic mode was on, so every oracle built on it is disqualified. Convolution in FP16 mismatched under batch permutation on H100 (104 of 324 first-round executions, 33 of 120 with the final oracle set) and under row duplication, but never on L40S, a kernel-selection effect that only per-stack qualification can reveal.

**Known answers held, and signed zero needed care.** The exactness argument for known-answer tests (Table II) assumes FP32 partial sums, which library defaults do not guarantee for BF16 and FP16; all 540 known-answer executions nevertheless matched the exact answer, so this oracle, too, is admitted by measurement rather than by the argument alone. Before we canonicalised zeros, the sign relation failed whenever a reduction cancelled to $+0$ in one execution and $-0$ in the other. The range guards of the scaling oracles skipped about a fifth of candidate tests, mostly FP16 tests with wide or large inputs.

**Textbook tolerance bounds raise false alarms.** The rigorous FP64 forward-error bound, which assumes FP32 accumulation, held for FP32, TF32 and FP64 but not for BF16 and FP16: on H100 it was exceeded in 144 of 1,776 BF16 and 131 of 1,253 FP16 GEMMs, by up to $48\times$ and $1{,}986\times$, and on L40S BF16 GEMMs reached $196\times$. This is what block-wise tensor-core accumulation and reduced-precision reductions predict [8, 7]. A tolerance oracle that stays silent on healthy runs must therefore sit hundreds to thousands of times above the bound, which is why such oracles must be loose; at their qualified thresholds they detected only 19 and 17 of the 42 output-level scenarios, all in GEMM-family tests (Section V-C).

**The admitted oracles stay silent on held-out runs.** We qualified on the development runs (the first H100, L40S with PyTorch 2.14.1; the K-dimension, duplication and known-answer oracles on the H100 only). On held-out runs with new seeds, on a second H100 whose earlier runs used a previous oracle set and were not used for admission, on L40S with both PyTorch versions, and on two A100s of an architecture never used in qualification, the admitted oracles raised no alarm in 12,810 tests and 86,739 admitted checks, including the non-finite check (95% upper bound $2.3\times 10^{-4}$ per test, treating tests as independent). Besides attention backward and FP16 convolution, qualification disqualified the non-finite check for FP16 GEMM, batched GEMM, convolution, linear backward and the training step, whose healthy outputs overflow, and the FP64 bound and checksum for FP16 GEMM and batched GEMM. The oracles transferred to A100 unchanged; there too, only attention backward was unstable, and the FP64 bound again failed for BF16 and FP16.

**A soak of the deployable suite found one rare gap.** To measure the suite itself, we ran the frozen 208-test suite 1,875 times with fresh seeds on a healthy L40S (390,000 tests). Replay, permutation, duplication, the K-dimension transformations, the sign relation and known-answer tests stayed silent, but output scaling ($x\cdot 2^{k}$) raised 12 alarms in two cells: ten on an FP16 GEMM with all-ones-mantissa inputs scaled down by $2^{3}$, which returned 57.25 instead of 57.28125 in one element, and two on BF16 attention with wide inputs scaled up. Each reproduced bit for bit on a second L40S, so they belong to the software stack, not to a device. We attribute them to intermediate values of the reduced-precision computation leaving the range in which scaling commutes with rounding, a condition Table II lists but our guards, which see only inputs and outputs, cannot check; we did not instrument the kernels to confirm this. We withdrew output scaling from the two cells and validated the resulting policy on fresh data: 865,280 further tests with new seeds on two L40S GPUs raised no alarm (95% upper bound $3.5\times 10^{-6}$ per test, or 0.07% per suite pass). The withdrawal leaves Fig. 4 and the generator race unchanged and lowers the exact single-device total of Fig. 5 from 39 to 38. The episode shows that qualification must continue in deployment and sample extreme values, and that confirming an alarm on a healthy device before draining rejects such cases.

**Answer to RQ1.** On healthy GPUs the transformations are exact almost everywhere, while textbook tolerance bounds are not safe. The exceptions are specific to kernels, GPU models and value ranges, so measurement, not algebra, must decide which oracle to trust, and it must continue in deployment.

### V-B _RQ2: Do they catch faults that re-running misses?_

$0$

$20$

$40$

$60$

$80$

$100$

L40S tensor core, one SM (12; 529)

L40S CUDA core, one SM (9; 735)

A100 tensor core, one SM (4; 222)

A100 CUDA core, one SM (2; 194)

L40S tensor core, all SMs (3; 176)

L40S CUDA core, all SMs (1; 95)

$92.2$

$65$

$91.4$

$66$

$89.8$

$36.8$

$0$

$1.5$

$0$

$6.7$

$0$

$0$

corrupt outputs detected (%)

exact oracles (single device)

same-device replay

Fig. 4: Instruction-level faults injected with NVBit: share of corrupt outputs detected by the single-device exact oracles and by same-device replay, grouped by GPU, instruction type (tensor-core HMMA; CUDA-core FFMA, FADD, FMUL) and fault site (one SM or every SM). In parentheses: scenarios; corrupt outputs. Per-scenario results are in the artifact.

Fig. 4 summarises the 27 single-SM scenarios and the four all-SM scenarios (Section IV); unlike the output-level classes, these faults are injected into the machine code that cuBLAS, cuDNN and PyTorch actually execute, independently of how our oracles work.

**Replay misses persistent instruction-level faults.** Across the 27 single-SM scenarios, 1,680 test outputs were corrupt, and same-device replay flagged only 24 of them. The fault corrupts every execution, and on these GPUs the assignment of thread blocks to SMs apparently repeated between back-to-back runs, so the faulty SM corrupted the same elements twice.

**Exact transformations catch most of them without a peer.** The single-device exact oracles flagged 1,297 of the corrupt outputs (77%) and detected every scenario. For tensor-core faults they flagged 92% of corrupt outputs, for CUDA-core faults 65% (Fig. 4). Permutation and duplicate rows did most of the work, consistent with the transformed computation landing on other lanes or SMs, although we did not observe placement. Output scaling added the exponent-bit and band-triggered faults, and the K-dimension transformations caught some CUDA-core faults that no other oracle did. The misses concentrate in CUDA-core scenarios in batched GEMM, convolution, linear backward and reductions, where a corrupted value stays with the same element under every transformation; only a comparison with a healthy peer would reveal them, the instruction-level counterpart of the common-mode class. The oracles also raised 58 alarms on tests whose own output happened to be clean, presumably because the transformed run landed on the faulty SM; for screening, these are correct verdicts about the device.

**Instrumentation alone raises no alarm.** With the tool attached to every HMMA (32,704 static sites) or FFMA (106,033) instruction but targeting a non-existent SM (we ran no such control for FADD and FMUL), all 224 tests produced outputs bit-identical to the clean run and no oracle fired, so the alarms above come from the injected faults, not from instrumentation.

**Faults on every SM are still mostly caught.** We expected a fault on every SM to defeat the transformations, since moving work no longer avoids it. In four such scenarios, replay again flagged none of the 271 corrupt outputs, but the exact oracles flagged 193 (71%) and every scenario. For tensor-core faults the corruption still sits in fixed register slots of each MMA tile, and permutation moves different data into those slots; for the band-triggered CUDA-core fault, the K-dimension and output scaling shifts moved values out of the band. The 78 misses were again cases where a corrupted value stays with the same element under every transformation.

**Answer to RQ2.** Under persistent single-SM faults that replay cannot see, qualified exact transformations detect most corrupt outputs on a single device; faults that corrupt the same values wherever they are computed need a peer or a reference.

### V-C _RQ3: Which oracle catches which fault?_

F1 location

0

6

4

4

4

4

3

5

F2 value band

0

6

0

6

2

5

5

6

F3 operator

0

6

3

2

0

0

0

5

F4 backward^†

0

6

0

6

0

0

0

6

F5 intermittent

6

6

6

6

0

3

2

6

F6 common mode

0

6

0

0

5

5

5

5

F7 operand^†

0

6

6

2

2

2

2

6

total (of 42)

**6**

**42**

**19**

**26**

**13**

**19**

**17**

**39**

replay

peer

perm./dup.

scale/sign

known ans.

FP64 bound

checksum

all exact, 1 device

Fig. 5: Held-out output-level fault scenarios (6 per class) detected by each admitted oracle on at least one of 400 probe tests (L40S pair). FP64 bound and checksum apply only to GEMM-family tests; scale/sign includes the K-sign and K-shift transformations; the last column is the union of the single-device exact oracles. ^†Class unseen during suite construction.

Fig. 5 holds the workload fixed (400 probe tests of sizes 256 and 1,024, all operators and data types) and asks which oracle detects which held-out scenario. Persistent faults activated in 80–100% of the applicable probes and changed the output in 87–100% of activations; the intermittent class manifested in a single execution in 10% of probes.

**Under output-level faults, same-device replay sees only intermittent faults.** Replay detected all six F5 scenarios and none of the 36 scenarios that corrupt every execution identically: a fault that corrupts both executions identically is invisible to it. This is the gap that SDCHunter closes with a golden peer [5], and peer comparison indeed detected all 42 scenarios here.

**Without a peer, the transformations cover complementary classes.** Permutation and duplication detect location-dependent faults (F1, F3) and the operand mechanism (F7, 6 of 6, unseen during construction); they cannot see value-band faults, because the same values are corrupted wherever they are computed. Output scaling and the sign relation catch exactly those (F2, 6 of 6), because shifting exponents moves values out of the corrupted band; they also caught backward-only faults through the gradient input of linear backward. The common-mode class, which every transformation preserves by construction, was caught only by known-answer tests (5 of 6), the tolerance baselines, or the peer. Together the single-device exact oracles detected 39 of 42 scenarios (95% CI 0.81–0.98; 38 after the soak withdrawal of Section V-A) with no tolerance, against 6 of 42 (0.07–0.28) for replay; the tolerance baselines, which apply only to GEMM-family tests, detected 19 (FP64 bound) and 17 (checksum) at their qualified thresholds. The K-sign and K-shift transformations contributed no detection beyond the other oracles under these output-level scenarios; they matter under instruction-level faults (Section V-B).

**Answer to RQ3.** No oracle covers every class; exact transformations plus known-answer tests approach peer coverage on a single device, and the three residual misses (one F1, one F3, one F6 scenario; four after the soak withdrawal) and the common-mode class in general are the reason to schedule peer or reference checks independently of alarms.

### V-D _RQ4: Does the frozen suite screen better?_

$10^{-3}$

$10^{-2}$

$10^{-1}$

$10^{0}$

$0$

$0.2$

$0.4$

$0.6$

$0.8$

$1$

wall-clock s per scenario

share detected

single device

$10^{-3}$

$10^{-2}$

$10^{-1}$

$10^{0}$

wall-clock s per scenario

with golden peer

G0 fixed stress

G1 random

G2 stratified

G3 frozen suite

Fig. 6: Share of the 42 held-out scenarios detected within a given wall-clock time (all oracles of the portfolio, including the GEMM tolerance baselines; L40S pair; undetected scenarios censored at 5 s). Detected scenarios, single device / with peer: G0 12/15, G1 36/42, G2 36/42, G3 36/42; median time to first detection 31.0/21.8 ms (G1), 34.2/13.8 ms (G2), 9.8/9.0 ms (G3).

Figure 6 holds the oracle portfolio fixed and varies the generator, on its 42 held-out scenarios, each with a budget of 5 s of wall-clock time on the GPU node.

**A fixed stress test misses most faults.** G0, which repeats a large BF16 GEMM, detected 12 of 42 scenarios on one device and 15 with a peer, all within one operator and data type; it cannot reach faults in other operators, data types or value ranges. This mirrors the production finding that generic stress tests miss most defective GPUs [5, 6].

**Diversity finds every fault with a peer; ranking finds them sooner.** Random (G1) and stratified (G2) generation detected all 42 scenarios with a peer and 36 on a single device. The frozen suite (G3) matched both totals and was the fastest: its median time to first detection was about 9–10 ms, against 22–31 ms for G1 and 14–34 ms for G2, and it detected about half of the scenarios within 10 ms, against at most a fifth for G1 (Fig. 6). The suite was built on development scenarios only. Eight of its tests already detected all 33 development scenarios that a single-device oracle could detect; the frozen list holds 208 tests and is cycled with repetition, so that intermittent faults get repeated chances. On the two classes unseen during construction it detected every scenario with a peer, and every F7 scenario on a single device. The single-device misses fall in two classes, operator-specific faults (4 of 6 detected) and backward-only faults (2 of 6), because few tests expose them without a peer: for backward-only faults, only some linear-backward tests do (Section V-C), and no generator reached them within the 5-second budget in four of six scenarios.

**Cost.** The oracles are cheap relative to a test’s own execution (median 0.34 ms on the H100): each exact transformation costs between $0.8\times$ and $1.3\times$ a base execution, replay $0.5\times$, the FP64 bound and checksum on GEMMs $1.9\times$ ($4.5\times$ on L40S, whose FP64 throughput is low), and, on the L40S pair, a peer comparison $1.7\times$, including the copy. A full portfolio pass over one test thus costs a few base executions. Building the suite cost one oracle-matrix run over the 40 development scenarios (400 probe tests each; in total, the 4,073 probe executions whose fault trigger applied were run; minutes on one L40S pair) and a greedy set cover that runs in under a second on a CPU. A second single-device run on another L40S reproduced every single-device detection total and the order of the medians (G3 10.5, G1 26.2, G2 34.9 ms). The suite’s false-alarm rate is measured directly by the soak in Section V-A.

**The frozen suite under instruction-level faults.** The suite is the unit we propose to deploy, so we also ran it, unchanged, under the 21 L40S NVBit scenarios, counting only alarms from single-device exact oracles (no peer, no tolerance baseline; the clean reference run only labels which outputs were corrupt and never counts as a detection). The eight-test core, built on output-level development faults, detected 14 of the 21; it missed seven tensor-core scenarios in which only one of its eight tests was corrupt, so the core alone is too narrow for instruction-level faults. The full 208-test suite detected all 21; in suite order, its first alarm came at the third test in the median scenario and by the 52nd test at the latest, that is, within a fraction of one pass (estimated at 1.2 s). We therefore recommend the full suite for deployment and the core only as a quick pre-check.

**Reproducibility.** Every test is a configuration string and a seed from which the inputs are regenerated on the device, so an alarm replays without shipping tensors. Repetition reproduced every verdict we checked: the repeated generator race reproduced each single-device detection total exactly; the qualification runs gave the same exact or non-exact verdict per cell on every repetition; and the soak alarms (Section V-A) reproduced bit for bit on a different L40S, which is what identified them as a property of the software stack rather than of a device.

**Answer to RQ4.** With the oracle fixed, breadth of the workload space decides detection and a suite ranked on development faults decides speed; under instruction-level faults the full frozen suite, not its core, is needed.

## VI Discussion

### VI-A _Implications for practitioners_

**Screen with exact relations, not tolerances.** A tolerance that is safe on healthy BF16 and FP16 GEMMs (two to three orders of magnitude above the textbook bound: $393\times$ for BF16, $3{,}972\times$ for FP16) is too wide to see the small corruptions that production studies report. Transformations that are exact on the qualified stack need no threshold, and an alarm from one needs no tolerance argument, though it should be confirmed on a healthy device, as the soak’s alarms show.

**Qualify per stack, and keep qualifying.** Exactness is a property of the kernels a library selects, not of the algebra. Qualification is cheap (one pass over 1,830 configurations took 15 s on an H100 and 140 s on an L40S pair) and mechanical, so it belongs in CI for every change of driver, CUDA, cuBLAS/cuDNN or framework; a cell that loses exactness is withdrawn rather than given a tolerance. Because rare value combinations can still break an admitted relation, a soak of the suite on healthy devices should run alongside screening.

**Run the full suite on each device, and a peer when one is free.** The full frozen suite takes an estimated second per pass and found every instruction-level scenario we ran it on; because SDCs appear throughout a device’s life [5], it should run at burn-in and periodically. Where a second device of the same model is free, the same tests run paired, which closes the common-mode gap; known-answer tests and peer checks must be scheduled as independent anchors, not only after a transformation fires.

**Confirm before draining.** Every alarm carries a configuration, a seed and a replay command. Replaying it on a healthy device of the same model separates a device fault from a property of the stack, as it did for the soak’s alarms.

### VI-B _Threats to validity_

**Construct validity.** We had no defective device, so every detection result comes from injected faults. Both fault models are synthetic: the output-level classes are literature-informed rather than calibrated, and the output-location class (F1) favours position-changing transformations by construction, which is why we report it separately and include classes unfavourable to position-changing transformations (F2) or to all transformations (F6) and a second mechanism (F7). The NVBit campaign is independent of our oracle design but selected, not sampled: one bit, one instruction class and, for its headline numbers, one SM per scenario. Real defects may corrupt several bits, depend on voltage, temperature and age, and appear rarely; for rare intermittent faults the number of repetitions, not the oracle, limits detection.

**Internal validity.** We do not observe which SM computes an element; the NVBit results are consistent with transformations moving work onto other lanes or SMs, but placement depends on the scheduler. Timing is wall clock on shared nodes with Python overhead; we repeated the race once and compare generators only within the same harness.

**External validity.** We measured three NVIDIA architectures, one CUDA and two PyTorch versions, and the shapes and data types listed above; other vendors, FP8 with block scaling, fused epilogues and other library versions must be qualified before use. Attention backward had no admitted oracle at all (not even replay or peer comparison is stable there) and the training step only replay and peer, which is why backward-only faults are the class most dependent on a peer and why attention backward needs a deterministic kernel before it can be screened.

**Conclusion validity.** Scenario counts per class are small (6–8); we report Wilson intervals, and the false-alarm bound assumes independent tests, which deterministic kernels only approximate.

## VII Conclusion and Future Work

Screening accelerators for silent data corruption needs oracles that are both tolerance-free and available on a single device. Input transformations that leave every output bit unchanged on healthy hardware provide such oracles for most tensor operators, provided each is admitted per operator, data type and software stack by measurement rather than by algebra. On A100, H100 and L40S GPUs they held everywhere except in a few kernel- and range-specific cells, which qualification and a 390,000-test soak exposed, and raised no alarm on 12,810 held-out healthy tests and, after the withdrawal, on 865,280 further soak tests. Under persistent instruction-level faults that same-device replay almost never saw, they flagged 77% of corrupt outputs without a peer, and with known-answer tests they detected 39 of 42 output-level fault scenarios (38 after the soak withdrawal), where replay detected 6. A frozen suite ranked on development faults turned this portfolio into a fast screen; under instruction-level faults its full 208-test form, not its eight-test core, is the one to deploy. The open question is physical: whether the faults of real defective devices behave like the ones we injected, which only defective devices from the field can answer; the generator, the NVBit injector and the qualified suite are released so that fleet operators can run that test.

Three directions follow. First, the transformations should be run on devices that are known to be defective; fleet operators who drain GPUs for SDC hold exactly the population that can confirm or refute our injected-fault results. Second, the oracle should extend to the kernels we could not admit: attention backward needs a deterministic kernel, and FP8 with block scaling and fused epilogues need their own exactness conditions. Third, ranking the suite on real failures instead of development scenarios, and spreading it across a fleet’s idle cycles, would turn screening into continuous monitoring.

## Data Availability

The generator, injector, raw results and analysis scripts are available at `https://anonymous.4open.science/r/sdc-qet-artifact-D11F`.

## Use of Generative AI

AI assistants helped write code, run experiments and polish text; the authors take full responsibility for the content.

## References

[1] H. D. Dixit, S. Pendharkar, M. Beadon, C. Mason, T. Chakravarthy, B. Muthiah, and S. Sankar (2021) Silent data corruptions at scale. Note: arXiv:2102.11245 External Links:
[2] P. H. Hochschild, P. Turner, J. C. Mogul, R. Govindaraju, P. Ranganathan, D. E. Culler, and A. Vahdat (2021) Cores that don’t count. In Proceedings of the Workshop on Hot Topics in Operating Systems (HotOS ’21), pp. 9–16. External Links:
[3] Y. He, M. Hutton, S. Chan, R. De Gruijl, R. Govindaraju, N. Patil, and Y. Li (2023) Understanding and mitigating hardware failures in deep learning training systems. In Proceedings of the 50th Annual International Symposium on Computer Architecture (ISCA ’23), pp. 1–16. External Links:
[4] J. J. Ma, H. Pei, L. Lausen, and G. Karypis (2025) Understanding silent data corruption in LLM training. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 20372–20394. External Links:
[5] W. Zheng, W. Wang, Y. Zhang, M. Han, B. Xu, J. Gu, X. Wei, H. Chen, Z. Song, G. Liu, Y. Nie, Z. Nan, Z. Zheng, H. Yu, S. Wang, Z. Zhou, H. Zhu, W. Xiao, and X. Liu (2026) SDCs in the wild: characterizing and diagnosing SDC-defective GPUs in production LLM training. In 20th USENIX Symposium on Operating Systems Design and Implementation (OSDI ’26), Seattle, WA, pp. 1349–1367. External Links:
[6] K. Lei, L. Zheng, X. Li, H. Chen, Y. Zhang, G. Liu, Z. Song, Z. Ma, Z. Xue, M. Yu, S. Wang, W. Xiao, H. Lin, Y. Jin, J. Zhai, B. Liu, and X. Liu (2026) Safeguarding LLM training at scale: online SDC detection and insights from 35 million GPU hours. In 20th USENIX Symposium on Operating Systems Design and Implementation (OSDI ’26), Seattle, WA, pp. 1369–1384. External Links:
[7] M. Fasi, N. J. Higham, M. Mikaitis, and S. Pranesh (2021) Numerical behavior of NVIDIA tensor cores. PeerJ Computer Science 7, pp. e330. External Links:
[8] P. Blanchard, N. J. Higham, F. Lopez, T. Mary, and S. Pranesh (2020) Mixed precision block fused multiply-add: error analysis and application to GPU tensor cores. SIAM Journal on Scientific Computing 42 (3), pp. C124–C141. External Links:
[9] K. Huang and J. A. Abraham (1984) Algorithm-based fault tolerance for matrix operations. IEEE Transactions on Computers C-33 (6), pp. 518–528. External Links:
[10] Y. Gao, Q. Hua, and Z. Chen (2026) V-ABFT: variance-based adaptive threshold for fault-tolerant matrix multiplication in mixed-precision deep learning. Note: arXiv:2602.08043 External Links:
[11] Y. Liang, X. Li, J. Ren, A. Li, B. Fang, and J. Chen (2025) ATTNChecker: highly-optimized fault tolerant attention for large language model training. In Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP ’25), pp. 252–266. External Links:
[12] Z. Zhou, Y. Zhao, H. Zhu, W. Wang, Z. Bai, Y. Zhang, S. Wang, H. Lin, and P. Huang (2026) OpGuard: bitwise alignment for precise and general debugging of production LLM training. In 20th USENIX Symposium on Operating Systems Design and Implementation (OSDI ’26), Seattle, WA, pp. 1385–1406. External Links:
[13] H. D. Dixit, L. Boyle, G. Vunnam, S. Pendharkar, M. Beadon, and S. Sankar (2022) Detecting silent data corruptions in the wild. Note: arXiv:2203.08989 External Links:
[14] J. Guerrero-Balaguera, J. E. Rodriguez Condia, and M. Sonza Reorda (2022) A new method to generate software test libraries for in-field GPU testing resorting to high-level languages. In 2022 IEEE 40th VLSI Test Symposium (VTS), pp. 1–7. External Links:
[15] R. Limas Sierra, J. Guerrero-Balaguera, J. E. Rodriguez Condia, and M. Sonza Reorda (2025) A structured method to generate self-test libraries for tensor cores. Electronics 14 (11), pp. 2148. External Links:
[16] H. V. Pham, T. Lutellier, W. Qi, and L. Tan (2019) CRADLE: cross-backend validation to detect and localize bugs in deep learning libraries. In 2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE), pp. 1027–1038. External Links:
[17] J. Liu, J. Lin, F. Ruffy, C. Tan, J. Li, A. Panda, and L. Zhang (2023) NNSmith: generating diverse and valid test cases for deep learning compilers. In Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS ’23), pp. 530–543. External Links:
[18] S. Wu, Y. Zhai, J. Liu, J. Huang, Z. Jian, B. M. Wong, and Z. Chen (2023) Anatomy of high-performance GEMM with online fault tolerance on GPUs. In Proceedings of the 37th International Conference on Supercomputing (ICS ’23), pp. 360–372. External Links:
[19] A. Wei, Y. Deng, C. Yang, and L. Zhang (2022) Free lunch for testing: fuzzing deep-learning libraries from open source. In Proceedings of the 44th International Conference on Software Engineering (ICSE ’22), pp. 995–1007. External Links:
[20] G. Papadimitriou, D. Gizopoulos, H. D. Dixit, and S. Sankar (2023) Silent data corruptions: the stealthy saboteurs of digital integrity. In 2023 IEEE 29th International Symposium on On-Line Testing and Robust System Design (IOLTS), pp. 1–7. External Links:
[21] A. Tyagi, S. Hukerikar, N. Saxena, Y. Huang, P. Shirvani, C. Tung, and Y. Zhu (2026) LLM-PRISM: characterizing silent data corruption from permanent GPU faults in LLM training. Note: arXiv:2604.10390 External Links:
[22] A. Grattafiori et al. (2024) The Llama 3 herd of models. Note: arXiv:2407.21783 External Links:
[23] A. Altenbernd, P. Wiesner, and O. Kao (2026) Exploring silent data corruption as a reliability challenge in LLM training. In 2026 IEEE 26th International Symposium on Cluster, Cloud and Internet Computing (CCGrid), pp. 157–166. External Links:
[24] Y. Jiang, Z. Zhou, B. Xu, B. Liu, R. Xu, and P. Huang (2025) Training with confidence: catching silent errors in deep learning training with automated proactive checks. In 19th USENIX Symposium on Operating Systems Design and Implementation (OSDI ’25), Boston, MA, pp. 313–329. External Links:
[25] I. Vavelidou, S. S. Banerjee, E. X. Liu, M. Fuller, S. Mitra, and C. Trippel (2026) ITHICA: intra-thread instruction checking approach for defect-induced silent data corruptions. In Proceedings of the 59th IEEE/ACM International Symposium on Microarchitecture (MICRO), Note: To appear; arXiv:2605.15638
[26] K. Serebryany, M. Lifantsev, K. Shtoyk, D. Kwan, and P. Hochschild (2021) SiliFuzz: fuzzing CPUs by proxy. Note: arXiv:2110.11519 External Links:
[27] N. Karystinos, O. Chatzopoulos, G. Fragkoulis, G. Papadimitriou, D. Gizopoulos, and S. Gurumurthi (2024) Harpocrates: breaking the silence of CPU faults through hardware-in-the-loop program generation. In 2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA), pp. 516–531. External Links:
[28] X. Li, A. Li, B. Fang, K. Swirydowicz, I. Laguna, and G. Gopalakrishnan (2024) FTTN: feature-targeted testing for numerical properties of NVIDIA & AMD matrix accelerators. In 2024 IEEE 24th International Symposium on Cluster, Cloud and Internet Computing (CCGrid), pp. 39–46. External Links:
[29] T. Tsai, S. K. S. Hari, M. Sullivan, O. Villa, and S. W. Keckler (2021) NVBitFI: dynamic fault injection for GPUs. In 2021 51st Annual IEEE/IFIP International Conference on Dependable Systems and Networks (DSN), pp. 284–291. External Links:
[30] C. Tung, Y. Huang, N. Saxena, P. Shirvani, S. Hukerikar, T. Jain, A. Tyagi, and S. Gongalore (2026) The anatomy of silent data corruption: GPU error pattern study and modeling guidance. In 2026 56th Annual IEEE/IFIP International Conference on Dependable Systems and Networks – Supplemental Volume (DSN-S), pp. 15–21. External Links:
[31] E. T. Barr, M. Harman, P. McMinn, M. Shahbaz, and S. Yoo (2015) The oracle problem in software testing: a survey. IEEE Transactions on Software Engineering 41 (5), pp. 507–525. External Links:
[32] T. Y. Chen, F. Kuo, H. Liu, P. Poon, D. Towey, T. H. Tse, and Z. Q. Zhou (2018) Metamorphic testing: a review of challenges and opportunities. ACM Computing Surveys 51 (1), pp. 4:1–4:27. External Links:
[33] N. J. Higham (2002) Accuracy and stability of numerical algorithms. 2nd edition, Society for Industrial and Applied Mathematics (SIAM), Philadelphia, PA. External Links:
[34] O. Villa, M. Stephenson, D. Nellans, and S. W. Keckler (2019) NVBit: a dynamic binary instrumentation framework for NVIDIA GPUs. In Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture (MICRO-52), pp. 372–383. External Links:
