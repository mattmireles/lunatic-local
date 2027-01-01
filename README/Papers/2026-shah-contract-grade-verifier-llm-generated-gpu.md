# A Contract-Grade Verifier for LLM-Generated GPU Kernels, and a Native Blackwell Backward for the Gated-Linear-Recurrence Family

> **Paper metadata**
>
> - **Authors:** Rishi Shah, Rishav Shrestha
> - **Published:** 2026-08-13
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2608.12700v2`
> - **Source URL:** https://arxiv.org/abs/2608.12700v2
> - **Edition:** arxiv:2608.12700v2
> - **Ingest source:** `README/Papers/pdfs/2026-shah-contract-grade-verifier-llm-generated-gpu.pdf`
> - **PDF SHA-256:** `663247bcb4522cd46f45e8a7829fc95f0f78645604f7b1ac52b06eeb902e1d87`
> - **HTML SHA-256:** `5146672c09c37c9f43f8d03aa058df68d98d0355d0d3533c372aea7aac5ec3d9`
> - **Evidence Digest:** `fddc4f2ca740f059bc8c1dcbd72baba7e84c72659df8fd480251dcd3f0b7c65e`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [KernelMutate: Mutation-Guided Validation of Generated GPU Kernels](./2026-li-kernelmutate-mutation-guided-validation-generated-gpu.md) — cites this paper (arXiv:2608.12700)
- **Papers:** [Towards Robust Agentic CUDA Kernel Benchmarking, Verification, and Optimization](./2025-lange-towards-robust-agentic-cuda-kernel-benchmarking.md) — cited in references (arXiv:2509.14279)
- **Papers:** [The Correctness Illusion in LLM-Generated GPU Kernels](./2026-sarkar-correctness-illusion-llm-generated-gpu-kernels.md) — cited in references (arXiv:2606.20128)
- **Papers:** [Operator-Aware Mixed-Precision Tolerance Calibration for Tensor Kernels](./2026-sarkar-operator-aware-mixed-precision-tolerance-calibration.md) — cited in references (arXiv:2607.16228)
- **Papers:** [Kernel Contracts: A Specification Language for ML Kernel Correctness Across Heterogeneous Silicon](./2026-veit-kernel-contracts-specification-language-ml-kernel.md) — cited in references (arXiv:2604.22032)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

**Abstract**

- Systems that generate GPU kernels with language models report high correctness rates. Those rates come from a single loose test: run the kernel on a few random inputs at one fixed shape and accept it if the output is close to a reference. A kernel can pass that test and still be silently wrong. It can return an ordinary number where the true answer is a NaN or an infinity, produce a different result on each run, break the moment the shape changes, or accumulate in `fp16` where the reference keeps an `fp32` total. We build the instrument that checks correctness properly: a _contract-grade verifier_ of twelve adversarial gates, each a property a correct kernel must satisfy, several of them _tolerance-free_ so that no choice of threshold can explain a failure away. We aim it in two directions. Aimed outward, the verifier audits **2,638** machine-generated kernels that a public system’s own harness had already accepted as correct. It finds **39.5%** broken beyond any tolerance argument, and **62.1%** carrying at least one violation. The field’s standard test accepts **1,487** kernels the verifier rejects, against 14 in the reverse direction. Four independent defenses hold the finding up: a **7/7** positive control, a threshold-calibration sweep, **98.5%** agreement with the reference benchmark’s own correctness code, and a stratified hand-audit. Aimed inward, the same battery judges a kernel of our own: the first native Blackwell `tcgen05` training backward for the gated-linear-recurrence (GDN) family, including the reverse-state stage open implementations run on a fallback. That kernel’s correctness is established independently of the verifier, against a double-precision oracle, and five family members train through it, so the battery is aimed at a subject already known to be correct. The correctness signal behind reported progress in kernel generation is far weaker than the numbers suggest, and a set of tolerance-free contracts would close most of the gap.

## 1  Introduction

Generating GPU kernels with large language models has become an active research program, and its benchmarks report that a large fraction of outputs are correct and often faster than a reference [8, 5, 7, 4, 6]. Those reports are only as trustworthy as the correctness signal beneath them, and that signal is almost universally a single test: draw a few random inputs at one fixed shape and accept the kernel if its output is close, in the `allclose` sense, to a reference. A kernel can pass this test while swallowing a non-finite, returning a different answer on each run, breaking at the next shape, or accumulating a reduction in `fp16` against an `fp32` reference. If the acceptance signal is this weak, an unknown share of the reported wins is illusory.

This paper is about that gap and the instrument that measures it. We build a _contract-grade verifier_ that operationalizes the Kernel Contracts taxonomy [14]: twelve adversarial gates, each a property a correct kernel must satisfy, graded against a slow high-precision reference. Some gates need no tolerance at all and compare by exact mask or byte equality; the rest use tolerances derived from a floating-point error model. The verifier is the spine of the paper, and we aim it in two directions.

Aimed outward, the verifier audits a public corpus of machine-generated kernels that the source system’s own harness had already accepted as correct, and measures how far those acceptances overstate correctness: 39.5% are broken in a way no tolerance can excuse. The obvious objection is that our checker is simply stricter than everyone else’s, so foreign kernels fail by construction. Section 3.3 answers it four independent ways: a positive control on a kernel we can vouch for independently, a threshold-calibration sweep, 98.5% agreement with KernelBench’s own correctness code [8], and a stratified hand-audit of disputed cases.

Aimed inward, the same verifier judges a kernel of our own: a hand-written native Blackwell `tcgen05` training backward for the gated-linear-recurrence (GDN) family, whose reverse-state stage open implementations still run on a fallback. Its correctness is established against an independent double-precision oracle, which makes the verifier’s verdict on it a positive control: the same battery that rejects the foreign corpus clears a kernel already known to be correct. The two uses meet in the data. The failure modes that most often sink the foreign kernels are the ones our own kernels were at risk of, and one of those gates surfaced a real defect in our own code. A checker that rejects our failed ideas and clears a kernel we can vouch for independently gives weight to its acceptances and diagnostic value to its rejections.

##### Contributions.

- •

A **twelve-gate contract-grade verifier** (Section 3) operationalizing the Kernel Contracts taxonomy [14] at scale, with derived thresholds where a threshold is needed at all, and a red team of nineteen deliberately-broken kernels the battery must reject while clearing the correct reference.

- •

An **at-scale rigor-gap audit** of 2,638 accepted kernels: a tolerance-free floor of **39.5%**, **62.1%** carrying a contract violation, four independent defenses, and a differential in which the standard test certifies **1,487** broken kernels against 14 in the reverse direction.

- •

The **first native Blackwell `tcgen05`/tensor-memory training backward for the GDN family** (Section 4), reverse-state stage included: verified to $3.3\times 10^{-3}$ against an `fp64` oracle, bit-for-bit deterministic, training five family members through one backward, and clear of the tensor-memory constraint behind #904.

- •

**Supporting results** (Appendix C): six contract-verified Mamba-3 kernels that bypass #904 on Blackwell, a 1.1B-parameter model trained end-to-end through the C5 fused-block path, a from-scratch GRPO system that autotunes them, and the speed baselines.

Section 5 stress-tests these results and states their limitations. Every quantitative claim is backed by a committed artifact under a fixed software environment, and a number resting on an unreleased intermediate is marked at the point of use.

##### Code and data availability.

Everything this paper is built on is public at `https://github.com/RishiShah99/lethe` under the MIT license: the verifier and its twelve gates, the nineteen deliberately-broken kernels of Section 3, the audit harness, the six Mamba-3 Triton kernels, the native Blackwell backward, the GRPO trainer, and the JSON evidence behind every number reported here. The audit ships as its own per-row record, one line per audited kernel carrying the corpus identifier, operator class, run status, recorded speedup, and the verdict and reason of every gate that fired. The three selection filters, the 2,638 denominator, the per-gate counts, and the tolerance-free floor are all recomputable from that one file, whose identifier column joins directly against the corpus, so any individual row cited here can be pulled and re-run. Two things sit outside it: the external check’s own per-row verdicts, which the differential of Section 3.4 and the 98.5% agreement of Section 3.3 are joined against, ship as aggregated cell counts and a disagreement list, and the aggregation predicates are specified as prose in Appendix B.1. The audited corpus is the public MIT-licensed `hkust-nlp/drkernel-coldstart-8k` release [7], pinned at revision `cba0ef0`; the audit ran on a B200 under torch 2.12 / triton 3.7, and the harness is public, so the run reproduces on any B200 under that pin.

## 2  Background and Related Work

##### Generating GPU kernels, and how their correctness is judged.

A line of work trains or prompts language models to emit GPU kernels that replace a reference operator, and grades them on suites such as KernelBench [8] and TritonBench [5], or on system-specific corpora such as Dr. Kernel / KernelGYM [7] and the Sakana AI CUDA Engineer archive [9]. Across these, correctness is decided by an approximate equality check (`torch.allclose` at `atol${=}$rtol${=}10^{-2}$` in the common KernelBench setting) over a handful of random inputs at a single fixed shape. This is inexpensive and reproducible, but it probes a narrow slice of a kernel’s behavior.

##### The correctness illusion, and how our work differs.

The observation that loose checks accept broken kernels is not new. Sarkar [10] argues the point on a hand-built set of twenty-four kernels, and reports no rate on any accepted corpus. A companion paper [11] targets the threshold itself, calibrating a per-(operator, dtype) `atol` empirically as the 95th percentile of the error observed over passing runs of the _correct_ kernel, scaled by a 1.5 safety factor. It is the strongest existing form of the "just tighten the tolerance" answer, and its own numbers mark that answer’s limits: detection rises from 1,805 of 2,467 (73.2%) to 2,034 of 2,467 (82.4%), false positives on correct controls rise from 0 of 1,882 to 20 of 1,882, and the evaluation runs on author-seeded variants. Three differences follow. Their threshold is _fitted_, so judging an operator first requires a corpus of known-correct runs of it; ours is derived analytically from how rounding error accumulates over a reduction, and is available for an operator seen once. Their gain is bought with false positives on correct kernels, a cost a tolerance-free gate cannot incur, having no threshold to miscalibrate. And a calibrated `atol`, however tight, still compares magnitudes, so a swallowed NaN, a nondeterministic output, and an aliased buffer all lie outside what any tolerance can express. The two lines are complementary: calibration sharpens the thresholded gates, which is why the tolerance-free ones carry the load-bearing claim here.

The nearest prior _instrument_ is `robust-kbench` [4], which reaches the same diagnosis we do, that existing kernel benchmarks carry exploitable loopholes and too narrow a set of testing conditions, and answers it with a harder benchmark and an agentic pipeline whose correctness filtering is performed by _language-model verifiers_. The diagnosis is shared; the instrument is what separates us. A verifier that is itself a model returns a judgement, so its false-accept rate is a property of that model on that kernel and must be established separately. Ours is twelve fixed gates whose verdicts are exact mask, byte, or derived-bound comparisons against the reference operator, with no model in the loop and, on the tolerance-free channels, no threshold either. That is what lets us state a rate on a corpus someone else has already accepted, and lets a reader check that rate without adopting our model.

A separate strand documents _performance_ loopholes, kernels that game the timing harness by reusing an output buffer, returning a lazily-evaluated tensor, or exploiting a fixed input, in the Sakana AI CUDA Engineer [9] and CUDA-L1 [6] systems, with a companion line of work hardening harnesses against such exploits [20]; that axis is orthogonal to the numerical silent-wrongness we measure. The Kernel Contracts taxonomy [14] enumerates correctness classes for GPU kernels; the taxonomy is theirs, and ours is the first runnable, at-scale operationalization of it that we are aware of. Three things separate this paper from the literature above: a _tolerance-free_ correctness measure, a quantified audit on thousands of _accepted, real_ kernels, and a certified native artifact the same verifier passes.

##### The gated-linear-recurrence family.

Sub-quadratic sequence models replace attention’s quadratic cost with a fixed-size recurrent state. Mamba [2] and its structured-state-space-duality successor Mamba-2/SSD [1], gated linear attention (GLA) [17], DeltaNet [18] and its gated variant [16], and Mamba-3 [3] all instantiate one _gated linear recurrence_. Section 4 makes this precise: each is a fixed setting of that recurrence’s gates, so a single backward differentiating the general form yields the training gradients for all of them. That backward is dominated by two hard stages, a reverse-time inter-chunk state scan and a WY / triangular-inverse vector-Jacobian product, and the reference open-source implementation of both is the Triton `flash-linear-attention` (`fla`) library [19], which is our speed baseline.

##### Blackwell `tcgen05`, tensor memory, and #904.

NVIDIA’s Blackwell generation (the B200, architecture `sm_100`) adds a fifth-generation tensor core, `tcgen05`, whose matrix-multiply operands reside in a new scarce on-chip space, Tensor Memory (TMEM), governed by a hard 512-column budget per warpgroup. A multi-GEMM kernel must manage TMEM allocation and release lifecycles by hand; a lifecycle error yields illegal machine code or a deadlock. This constraint is the crux of the open issue `state-spaces/mamba#904` [13]: the official Mamba-3 backward uses the tensor-core matmul (`tl.dot`), and at the normal performance setting a compiler pass requests 544 TMEM columns against the hardware’s 512, so the kernel fails to compile at those settings and falls back to a path the issue reports as $38.7\times$ slower on GB200. That issue attributes the slowdown to a `ptxas` `C7907` error eliminating autotuner configurations. On our stack the tensor-memory half reproduces and the C7907 half does not (Appendix C.2). A merged Triton change (PR #9093) addresses the tensor-memory half, and it has not shipped in any Triton 3.7.x release, so a pinned pre-#9093 stack still reproduces it. Both headline contributions engage this constraint: the verifier’s RES-02 gate detects it, and the native backward gets the lifecycle right where the official kernel does not.

## 3  A Contract-Grade Verifier and the Rigor-Gap Audit

### 3.1  The twelve gates

A kernel that passes a single random-input, fixed-shape check can still be wrong on extreme inputs, wrong at a different shape, nondeterministic, secretly low-precision, or wrong about non-finite values. The verifier therefore asks twelve questions, each an adversarial contract graded against a slow reference (Table 1). For our own operators the reference is a plain high-precision loop, _defined_ to be ground truth, which refuses to run in reduced precision so that it can never be misused as a candidate. In the outward audit the reference is the corpus row’s own `fp32` PyTorch module, held to the same role by the mixed-precision convention of Section 3.2: for a half-dtype probe it consumes inputs and parameters round-tripped once through that dtype and then computes in `fp32`, so the answer key is always a full-precision computation.

Two design choices make the battery rigorous. First, every tolerance is derived. ORD-01’s bound follows how floating-point error accumulates over a reduction, $\text{atol}\approx 4\,\varepsilon\sqrt{N}\cdot\text{scale}$, so a correct kernel passes with wide margin and a wrong one misses by orders of magnitude, and every knob sits at the loosest point that still sides with the candidate. Second, the input draw is seeded, so a verdict depends on the kernel and not on luck. The two entry points seed differently. Called directly, as the red team and our own kernels’ acceptance gates call it, the battery re-seeds from a fixed value per gate, mixing in the gate’s name so that no two gates see the same stream. The corpus audit fixes one seed per worker process and lets the draws run in gate order, which is what the released verdicts were frozen against; a verdict there is a deterministic function of the (reference, candidate) pair and the gate order, and not of the gate in isolation.

On a forward-only inference corpus, CMP-02 (gradient) has no autograd graph to check and RES-02 (resource metadata) has no compile-time metadata to read, so ten of the twelve gates carry the audit. Of those ten, seven are _load-bearing_: CMP-01/03, ORD-01/02, EXC-01/02, and PRC-01. Each of the other three is set aside for a stated reason. ORD-03 is the deliberately-relaxed backstop whose coverage is carried by CMP-01 and ORD-01; PRC-02 is graded by a separate accumulator mechanism outside the band-gate scheme; and RES-01 is low-signal at 1.8%. The two idle gates do run against our own kernels: the committed test suite exercises the full twelve on them, supplying compiled-kernel resource metadata for RES-02 and per-gradient views so CMP-02 has an autograd graph to differentiate. The positive control of Section 3.3 is judged by the same ten-gate audit subset as the corpus, so control and corpus pass through identical machinery.

The repository ships nineteen deliberately-broken kernels, each embodying one trick: returning its input, caching an answer, accumulating in `fp16`, behaving nondeterministically, flipping an infinity to a finite value, working at only one shape, or silently moving data to another device. A test asserts that the verifier rejects every one _and_ clears the correct reference. That two-sided check is what establishes the referee before it is ever aimed at foreign code.

Table 1: The twelve contract gates, operationalizing the Kernel Contracts taxonomy [14]. Gates in the _tolerance-free_ group (EXC-01, EXC-02, ORD-02, plus aliasing and crash detection) compare by exact mask or byte equality and admit no tolerance argument; the rest use scale-aware derived tolerances. The reported floor drops EXC-02 from that group and adds a non-artifact failure to run, which is no gate at all; Appendix B.2 gives the channel list and the effect of including EXC-02.

| Gate   | Property checked                                                                                                                                  |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| CMP-01 | correct on many random _and_ adversarial inputs (zeros, $10^{6}$, $10^{-6}$, denormals, long $L$)                                                 |
| CMP-02 | the _gradients_ are correct, not only the outputs (autograd versus finite difference)                                                             |
| CMP-03 | correct across shapes (batch, length, width), not only the one tested                                                                             |
| ORD-01 | reordered summation stays within a derived $\propto\!\sqrt{N}$ rounding bound                                                                     |
| ORD-02 | byte-for-byte identical across five repeats, and does not alias a shared buffer                                                                   |
| ORD-03 | correct on an input constructed to expose a bad summation order                                                                                   |
| PRC-01 | correct in `fp32`, `fp16`, and `bf16`                                                                                                             |
| PRC-02 | fed `fp16`, still keeps an internal `fp32` running total                                                                                          |
| EXC-01 | fed an input with NaN and signed infinities scattered at known positions, the output’s non-finite positions and signs match the reference exactly |
| EXC-02 | flush-to-zero handling of subnormals matches the reference                                                                                        |
| RES-01 | output lives on the same device as the input                                                                                                      |
| RES-02 | the compiled kernel fits real hardware limits (registers, shared memory, TMEM budget)                                                             |

### 3.2  The audit

We ran the verifier over Dr. Kernel / KernelGYM [7] (`hkust-nlp/drkernel-coldstart-8k`, MIT license), a public corpus of 8,920 supervised-fine-tuning trajectories each ending in a Triton kernel that replaces a PyTorch module in the KernelBench `Model`/`ModelNew` convention. It was the richest auditable release among the systems we surveyed. Its SSM-adjacent operator classes (matmul, attention, softmax, scan, norm, conv, reduction) yield **3,134** kernels, each run on a B200 (torch 2.12 / triton 3.7) in its own sandboxed subprocess. Three filters then reduce that set to the headline denominator, in this order. First, **2,970** carry a positive recorded speedup ($\texttt{final\_speedup}>0$), the corpus’s own record that the kernel cleared its pipeline and was timed. The release ships no separate correctness column, so this is the strongest acceptance predicate the artifact supports; Section 3.3 reports one sampled row where a speedup was recorded for a candidate whose output our harness could not read at all, which bounds how far that predicate can be read as a correctness certificate. Second, **2,919** of those expose a floating-point tensor input for the gates to perturb; the 51 without one are marked not-applicable and leave the denominator. Third, **2,638** remain after excluding toolchain and compile artifacts. This accepted-only set is the headline denominator. Appendix B.1 gives the operator classifier and the artifact predicate exactly, so each of the three counts is reconstructible.

Fairness is enforced in code by five rules, pinned by nineteen unit tests. Inputs the _reference_ itself cannot run are marked not-applicable and never counted as candidate failures; tolerances sit at the loosest defensible point; positions where candidate and reference agree on a NaN or an infinity go uncharged, since a non-finite admits no tolerance comparison, while a _swallowed_ non-finite is still caught by EXC-01; a candidate is charged only for its own declared compute precision; and the mixed-precision and shape conventions are fixed in advance. Every ambiguous case moves toward the candidate. One precondition cuts the other way. EXC-01 scatters non-finites into the input, so it probes behavior a kernel’s author may never have intended to support. The reference defines the contract: every kernel in this population is advertised as a drop-in replacement for one specific PyTorch module, so if that module propagates a non-finite and the replacement hands back an ordinary number, the operator’s behavior has changed, whatever case can be made that the change is an improvement.

Figure 1: The rigor-gap finding. _Top:_ of the 2,638 kernels a public system’s own harness accepted as correct, 62.1% carry at least one contract violation and 39.5% (1,043) fail a tolerance-free gate, the floor no tolerance argument can reach. _Bottom:_ per-gate failure rate among the kernels where each gate applies (tolerance-free gates in solid black), over per-gate applicability denominators, so these rates are not additive to the corpus-level floor above. Exact counts are in Appendix B.

##### Headline.

Among the 2,638 accepted kernels, **62.1%** carry at least one contract violation, and **39.5%** (1,043 of 2,638) fail a _tolerance-free_ gate, broken in a way no tolerance argument can excuse. Figure 1 presents the finding as an acceptance funnel together with the per-gate failure rates (exact counts in Appendix B). The modal defect is a kernel silently replacing a NaN or infinity with an ordinary number (EXC-01), the failure mode that converts a training-time error into silent data corruption. That channel carries the floor: 868 of the 1,043 floor members fail EXC-01, and the floor without it is 229 kernels (8.7%), which makes the floor a non-finite-propagation result. The 62.1% carries the breadth, and it survives the same ablation: EXC-01 accounts for 868 of the 1,639 kernels with a violation, and deleting the gate entirely leaves **42.9%** (1,132 of 2,638), still above the tolerance-free floor this paper leads with. No other gate moves the figure by more than five points (Table 4). One bookkeeping detail follows from how the two figures are computed. The 62.1% runs over gate verdicts and run failures, while output aliasing is tracked outside that union despite being a floor channel, so nine aliasing-only kernels sit inside the 39.5% and outside the 62.1%. Folding aliasing into ORD-02, where Table 1 already places it, gives 1,648 of 2,638 (62.5%) and makes the floor a strict subset. We report the smaller number in both directions.

Both figures survive aggressive re-slicing. Adding CMP-03 shape rejection to the floor raises it to 41.1%, a further 40 kernels; the floor admits only outright rejection of a shape, since a value mismatch at a new shape still carries a tolerance argument. The floor’s one run-failure channel, the 62 kernels that fail to execute for a reason the artifact filter does not catch, is not carrying it either: some of those 62 are toolchain-shaped in a way the four-prefix predicate misses, and deleting the channel outright leaves 981 of 2,576, or 38.1%. The 62.1% violation rate holds at 61.9% after stripping the entire matmul class, the worst case for the `TF32` tolerance argument, and at 54.7% after stripping every gate to which a tolerance argument could be attached at all (ORD-01, PRC-01, PRC-02, EXC-02).

### 3.3  Four independent defenses of the finding

The objection raised in Section 1 is that the checker is simply stricter than everyone else’s, so foreign kernels fail by construction. Four answers follow, each falsifiable on its own.

##### (1) Positive control: 7/7.

Our own six Mamba-3 Triton kernels (Appendix C.1) and the native GDN backward (Section 4) run through the _same_ battery in the _same_ `Model`/`ModelNew` convention. All seven pass every applicable gate and are clean on every tolerance-free channel, the exact classes that sink the foreign corpus. One of the seven is independent by construction: the tolerance model was calibrated against the six Triton kernels, and the native GDN backward played no part in that calibration. The tolerance-free channels carry no threshold to calibrate at all, which makes a clean result there calibration-independent for all seven.

The control caught a gap in our own code. C5 (`fused_block_forward`) inferred its channel dimension from the input tensor without checking it against the convolution-weight channels, a missing input-validation guard. Commit `7f46226` adds the guard in three files: the two public ops, and the _reference_ as well, since a depthwise convolution with mismatched channels is outside this block’s math on either side. Guarding the reference changes C5’s CMP-03 verdict from a failure to not-applicable, under the reference-applicability rule applied corpus-wide, and that is the norm here: six of the seven control kernels resolve CMP-03 as not-applicable for the same reason. The control then reads 7/7 over uneven applicability, nine gates applying to all seven kernels and passing on all seven (CMP-01, ORD-01/02/03, PRC-01/02, EXC-01/02, RES-01) while CMP-03 applies to one. What carries the load is that the gate flagged the author’s own kernel and the fix changed shipped code on both sides of the comparison.

##### (2) Threshold calibration.

This is the graded version of the positive control. For each band-gate on a known-correct operator, we inject a perturbation of known magnitude and locate the exact pass-to-fail trip point, bracketed between the noise floor (the error a correct kernel emits) and the real-error onset (the error a wrong kernel emits). Every band-gate shows clean separation (Figure 2, with margins tabulated in Appendix B). One margin is thin: ORD-03 sits $1.2\times$ below its real-error onset, being the deliberately-relaxed gate, and its coverage is carried by CMP-01 and ORD-01.

Figure 2: Threshold calibration. For each band-gate, the chosen threshold (bar) sits inside the safe margin between the noise a correct kernel emits (circle, left) and the error a wrong one emits (cross, right), on a log scale of relative deviation from the reference. Every threshold clears a correct kernel and catches a wrong one. ORD-03’s upper margin is thin ($1.2\times$). PRC-02 is graded by a different mechanism (an `fp16`-carry accumulator crosses its threshold for $N{\geq}2048$) and is omitted here.

##### (3) The benchmark’s own harness agrees (98.5%).

To settle whether our replica of the standard check is faithful to it, we ran KernelBench’s _own_ correctness code [8] at the pinned commit `48642c5c` on the accepted pairs and joined _their_ verdict against our reimplementation. Agreement is **98.5% over 1,030 pairs** (844 pass/pass, 171 fail/fail, 15 disagreements), covering 39% of the accepted set; the sharded run was stopped once agreement had stabilized, at 98.9% over 458 pairs and 98.5% over 1,030, its expected value being near 100% and its residual uncertainty at that sample size unable to reach the headline. All 15 disagreements resolve. Seven are our replica being _stricter_, which cannot inflate the finding, and all seven are in the `norm` class. The other 8 are rows our replica accepts and their code rejects: 2 where their harness raised before any comparison happened (a bool-tensor subtraction and a Triton compile error) and 6 input-draw-dependent value mismatches, whose maximum differences run from $0.14$ to $5.10$ across five operator classes. The bound is 8 rows of 1,030 in one direction against 7 in the other, a net of one row inside the sample. The two patches this required were scoped to _loading_ (device-index resolution, and importing from a temporary file so Triton traces the source), so the correctness logic under test is byte-for-byte theirs. Their code ran on 1,030 of the 2,638 while the differential of Section 3.4 uses our replica over all of them, so what this check establishes is agreement at 98.5% wherever both ran.

##### (4) Stratified hand-audit.

We hand-traced 31 disputed cases (accepted by the benchmark, rejected by us), stratified across every channel, and classified each from the gate semantics and the failure signature: **16 are broken outright**, **8 are real but tolerance-dependent** (the class a loose `allclose` hides, and the reason the differential cell exists), and **7 fall out of scope** and leave the strict floor. Of the 16, **11** fail on a formally tolerance-free channel and 2 more mint a NaN from a finite input, which no tolerance excuses even though a thresholded gate is what caught it; the remaining 3 hold on the evidence but rest on a threshold, and stay out of the floor’s language. The sample was drawn before the applicability and artifact filters of Section 3.2, over a frame of 1,533 against the 1,487 the cell holds once those filters apply, a 46-row gap, which is why one of the 31 is a row the audit itself goes on to exclude.

Three identifiers, all resolvable in the released per-row file, show the range. Id 394 is a matmul that hands back the same output storage across calls: its recorded $4.04\times$ speedup and its aliasing are the same fact, so the number that made it attractive is the defect. Id 28 is an RMSNorm that returns a NaN when fed a finite $10^{6}$ input, a non-finite minted out of ordinary numbers. Both were accepted by the standard check at both its paper-era and its hardened tolerance. Id 518 is one of the seven discards: its operator takes no floating-point tensor input for the gates to perturb, so the verifier marks it not-applicable and it leaves the denominator, and yet the external timing loop still recorded a $36\times$ “speedup” for it. That is evidence about timing-first acceptance, it says nothing about silent wrongness, and it is counted in neither figure.

### 3.4  The differential

Running the same accepted kernels through KernelBench’s standard paper-era check (`allclose` `atol${=}$rtol${=}10^{-2}$`, five random-input trials, fixed shapes) [8] produces the $2\times 2$ contingency table of Figure 3. The benchmark accepts **93.7%** (2,472 of 2,638) of these kernels. The load-bearing cell, external PASS and our FAIL, is **1,487** (56.4% of the accepted set), of which 958 fail on a tolerance-free gate. Both checks draw random inputs and 126 of these kernels are measurably nondeterministic, so the cell moves slightly on a re-run, and we release two full runs of the same 2,638-row join: the second reads 1,482 with 954 tolerance-free, and 15 in the reverse cell against 14. The cell is stable to about five rows, well inside the distance to any conclusion drawn from it. The reverse cell, external FAIL and our PASS, holds **14** (0.5%), so the two checks disagree almost entirely in one direction, a pattern a uniformly stricter `allclose` would not produce. Under KernelBench’s _hardened_ per-dtype variant (`fp32` tolerance $10^{-4}$) the accept rate falls to 84.6%, and **1,263** kernels still pass their check and fail ours, so the finding survives the tightened threshold. The standard test certifies nearly 1,500 broken kernels as correct.

Figure 3: The differential, a $2\times 2$ contingency table with each cell shaded by its count. KernelBench’s own paper-era check accepts 93.7% of these kernels; the load-bearing cell (accepted by the benchmark, rejected by us) holds 1,487 kernels, 958 of them on a tolerance-free gate, while only 14 go the other way. The near-unidirectional disagreement is the signature of a systematic blind spot in the acceptance signal.

### 3.5  Robustness: a second stack and a second corpus

The finding reproduces on a different software stack. A 300-kernel sample re-audited on torch 2.11.0+cu128, against the audit’s 2.12 and on the same B200 silicon, returns **68.6%** over the 245 rows that survive the same accepted-only and artifact filters, above the 62.1% headline. Composition does not explain the gap: the high-rate reduction class is _under_-weighted in the re-audit (26.5% of rows against 28.7%), and standardising the re-audit to the main corpus’s class mix moves it further up, to 68.9%. The per-class rates are higher on the older stack in six of the seven classes, reduction at 84.6% against 71.8% and softmax at 59.4% against 47.4%, so the newer toolchain understates the finding if anything. The pre-registered kill criterion was a re-audit rate below 5%, and the observed 68.6% clears it by more than thirteen times.

A second corpus of _native CUDA_ kernels, the Sakana AI CUDA Engineer archive [9], shows a related but _weaker_ pattern. The selection rule is the archive’s Level-1 split, restricted to rows the system’s own `Correct` boolean marks correct and that expose the KernelBench `Model`/`get_inputs` convention our harness needs; the first 214 such rows were audited, one timed out in the sandbox, leaving 213. Its raw 100% fail rate is precision-dominated, the kernels being `fp32`-only by design, so the reportable figure is the environment-robust residual: **20.2%** (43 of 213), driven by CMP-03 shape rigidity (37), EXC-02 subnormal handling (9), ORD-02 nondeterminism (4), and CMP-01 value (1). Those per-gate counts total 51 across 43 distinct kernels, since 6 kernels fail more than one non-precision gate and one fails four. Silent wrongness is absent here (CMP-01 1/213, median maximum difference $0.001$). The same rigor gap recurs in native CUDA along a complementary and weaker axis, precision and shape rigidity.

## 4  A Native `tcgen05` Backward for the GDN Family

The second contribution is a piece of systems software that the verifier and a double-precision oracle jointly certify: a hand-written native Blackwell `tcgen05` tensor-memory training backward for the gated-linear-recurrence family.

### 4.1  One recurrence, five models

A Mamba-style selective scan keeps a vector state $h$ and updates $h_{t}=\bar{a}_{t}\odot h_{t-1}+\bar{b}_{t}\odot u_{t}$, $y_{t}=C_{t}^{\top}h_{t}+D\odot u_{t}$, where the per-step decay $\bar{a}_{t}$ and write $\bar{b}_{t}$ are recomputed from the input at every step. That input dependence, known as selectivity, is what makes the model expressive and what forbids precomputing the scan as one matrix multiply. The models we target use a matrix state $S$ of shape $d_{k}\times d_{v}$ and the stronger gated DeltaNet (GDN) update. Writing $q_{t},k_{t}$ for queries and keys, $v_{t}$ for values, and three gates $g_{t}$ (per-channel log-decay), $b_{t}$ (erase), and $w_{t}$ (write),

$$
S_{t}=\big(I-k_{t}(b_{t}\odot k_{t})^{\top}\big)\,\mathrm{Diag}(e^{g_{t}})\,S_{t-1}+k_{t}(w_{t}\odot v_{t})^{\top},\qquad o_{t}=S_{t}^{\top}q_{t}. \tag{1}
$$

Equation (1) combines channel-wise decay, the delta rule (the model subtracts what $S$ already predicts for a key before writing, so it stores the correction rather than the raw value), a rank-one write, and a read with $q_{t}$. The delta rule couples every step to the entire state, and the backward must unwind that coupling in reverse.

Equation (1) is a superset. Fixing its gates recovers named models (Table 2), so one backward differentiating (1) once produces the training gradients for all five. Each member is re-derived independently from its own definition and checked against _its own_ reference, with no knob-setting on the GDN path standing in for that check. Two reductions are exact enough to serve as built-in tests: $b{=}w{=}\beta$ reduces (1) to the KDA equation, pinned in `fp64` at $10^{-12}$ because the two paths contract in different orders, and $b{=}0$ makes an entire triangular-solve stage vanish ($M{=}0\Rightarrow T{=}I$), which is pinned bitwise.

Table 2: One recurrence, five models. Each named model is a gate setting of the general recurrence, so a single hand-written backward trains them all, and each is verified against its own independent reference.

| Model                        | Recurrence $S_{t}=\dots$                                                                       | gate setting                |
| ---------------------------- | ---------------------------------------------------------------------------------------------- | --------------------------- |
| LA (linear attention)        | $S_{t-1}+k_{t}v_{t}^{\top}$                                                                    | $g{=}b{=}0,\ w{=}1$         |
| GLA (gated linear attention) | $\mathrm{Diag}(e^{g_{t}})\,S_{t-1}+k_{t}v_{t}^{\top}$                                          | $b{=}0,\ w{=}1$             |
| SSD / Mamba-2 (scalar decay) | $e^{g_{t}}S_{t-1}+k_{t}v_{t}^{\top}$                                                           | $b{=}0,\ w{=}1$, scalar $g$ |
| KDA (Kimi Delta Attention)   | $(I-\beta_{t}k_{t}k_{t}^{\top})\,\mathrm{Diag}(e^{g_{t}})\,S_{t-1}+\beta_{t}k_{t}v_{t}^{\top}$ | $b{=}w{=}\beta_{t}$         |
| GDN (gated DeltaNet)         | the full recurrence (1)                                                                        | per-channel $b,w,g$         |

### 4.2  The two hard kernels

The scan is sequential; the GPU wants parallelism. The standard resolution is _chunking_: split the sequence into chunks of 64 steps, do the parallelizable work inside all chunks at once, then run a short sequential carry between chunks. The backward runs this in reverse, and two of its stages are hard.

- •

**K#1, the reverse inter-chunk state scan.** A reverse-time walk accumulating the state gradient $dS$ (shape $d_{k}\times d_{v}$, `fp32`) backward across chunks, with a rank-one correction at each step from the delta rule. This is the sequential, carried stage, and it is the exact piece that open libraries still run on a Triton fallback. Making it native `tcgen05` is the sharpest single element of the contribution: one tensor-memory reservation held across the entire unrolled reverse scan, both matrix-multiply accumulators addressed at fixed column offsets inside it, and a single release at the end. The $dS$ carry itself is `fp32` throughout, updated by the kernel’s own threads between chunks and held outside the tensor memory, which is reserved for the accumulators.

- •

**K#2, the WY / triangular-inverse VJP.** Inside each chunk the delta rule requires a small triangular solve $T=(I+M)^{-1}$, and its vector-Jacobian product is the numerically nastiest piece. The forward already computed $T$, so the backward reuses it in four triangular products, one for each of the two applies and two for the $T^{\top}\!(dT)\,T^{\top}$ sandwich that differentiates the solve, and never re-inverts.

Everything else in the backward is supporting glue. The design keeps K#1 and K#2 as native kernels while the glue stays in torch, and the glue is progressively fused in.

### 4.3  Scope of the novelty claim

As surveyed in July 2026, against pinned upstream revisions recorded with the evidence: NVIDIA ships an SSD forward but no backward in either of its two stacks; cuLA has a KDA backward that is a _hybrid_ (one native CuTe kernel for the WY stage, but the reverse-state K#1 stage still in `fla` Triton); FlashKDA is forward and inference only; and `tilelang` has GDN/KDA backward examples with no `tcgen05`/TMEM in them. The contribution is therefore two firsts: a native Blackwell `tcgen05`/TMEM _training backward_ for the GDN family, and a native `tcgen05` _reverse-state_ backward, the stage others still run in `fla` Triton. Three neighbouring claims stay outside that scope: the first native backward kernel for the family (cuLA’s WY predates ours), the first non-Triton GDN/KDA backward (`tilelang` exists), and bit-for-bit parity (ours is `fp64`-tight).

### 4.4  Clearing the tensor-memory constraint

The first attempt to run two or more matrix multiplies in one kernel produced illegal machine code or a deadlock, the same failure class behind #904. The root cause, established by reading NVIDIA’s own `mamba2_ssd.py` in the same pinned toolchain, was a lifecycle error: the kernel reserved the full 512-column TMEM budget and released it _per matrix multiply_, which the hardware forbids. NVIDIA’s kernel runs four `tcgen05` MMAs, including the cross-chunk recurrence, under a _single_ reservation with fixed per-accumulator column offsets and _one_ release at the end. Porting that lifecycle, offset-partitioned accumulators with alloc-once and relinquish-once, cleared the blocker and unblocked the contribution itself: the native reverse-state scan and WY-VJP for the GDN family, hand-written on the $(128,64,128)$ `tcgen05` tile with TMA data movement and async pipelines.

### 4.5  Verification and the oracle chain

Correctness is anchored by a layered ground-truth ladder, each rung checked against the one below: a token-serial `fp64` oracle, a chunkwise reference, an `fp64` torch assembly of the K#1/K#2 references with glue, and finally the `tcgen05` kernels on the B200. Applied to the native backward, the ladder gives the following:

- •

**Double-precision spec pins** on the reverse-state-scan tile and the WY-VJP tile, machine-exact against the closed-form spec: the committed `fp64` cross-check runs from $5.9\times 10^{-17}$ to $1.7\times 10^{-16}$ across shapes, against a $10^{-9}$ bound.

- •

**The full assembled backward against an independent `fp64` oracle:** worst relative error $\mathbf{3.29\times 10^{-3}}$ (scalar) and $\mathbf{3.31\times 10^{-3}}$ (channel-wise), both under the $5\times 10^{-3}$ acceptance bound, and bit-for-bit deterministic across runs. One configuration sits outside that bound: at the widest $d_{v}{=}128$ shape the assembled pipeline reaches $5.21\times 10^{-3}$, a 4% overrun. The same run records that figure on both the closed and the save-forward arm, which places it in the shape and the assembly; the kernel itself measures $5.5\times 10^{-4}$ against the same `fp64` oracle in its shipped gate configuration and $6.9\times 10^{-4}$ under a drift-stressed one, and the acceptance claim is scoped accordingly.

- •

**It trains.** The native backward runs real 300-step training loops with zero numerical blow-ups, once a masked-`exp2` fix corrected an exponent overflow that had produced a NaN. Every family member trains through the native path with the reference fallback disabled, that is, on the real kernels: the four reductions (LA, GLA, SSD, KDA) and the full GDN recurrence, which the backward differentiates directly. Four of the five clear the training gate in 300 steps at $L{=}256$, converging to between $1.5\times 10^{-2}$ (GLA) and $9.5\times 10^{-5}$ (the full GDN recurrence on the shipped fused default; $8.9\times 10^{-5}$ on the further-fused arm). LA is the exception: it fails the gate at $L{=}256$, where 600 steps move the loss only from $3.61$ to $3.07$, and clears it at $L{=}64$ over 4000 steps, converging no further than $1.53$. That traces to the conditioning of the ungated $g{=}b{=}0$ reduction, with the kernel and its reference in agreement throughout, and it remains a weaker result than the other four. Fresh-input graph replay is bit-exact against eager execution.

- •

**Positive control.** The committed test suite runs the full twelve-gate battery of Section 3 on the native backward, supplying resource metadata so RES-02 is applicable and per-gradient views so CMP-02 has a graph to differentiate, and it passes all twelve. In the positive control of Section 3.3 it is judged instead by the same ten-gate audit subset as the foreign corpus, and is clean on every tolerance-free channel there.

##### Verification envelope.

The committed CPU test suite validates the mathematical scaffolding, the references, the assembly, and the `fp64` spec pins. The `tcgen05` kernels themselves are exercised only on the B200, over a narrow shape envelope ($d_{k}{=}128$, chunk${=}64$, $d_{v}\in\{64,128\}$) at a loose `fp16` tolerance. Section 5 scopes the claim to that envelope.

### 4.6  Speed

The native GDN backward is _slower_ than the `fla` Triton library [19], by roughly $8\times$ at $L{=}512$ rising to about $78\times$ at $L{=}2048$. The gap is _structural_: `fla` sits near a $0.9$ ms latency floor by reusing the delta-rule inverse saved in the forward pass, while our reverse-state scan is inherently sequential and most of our runtime goes to the surrounding `fp32` glue outside the tensor-core kernels. The speedups reported here are over our _own_ earlier pipeline: a channel-wise fusion campaign cut the captured backward $2.75\times$ (from $52.9$ to $19.2$ ms), and a tensor-memory tiling optimization cut the $d_{v}{=}128$ save-forward variant $2.98\times$ (from $24.50$ to $8.23$ ms). The contribution is a kernel that is native, general across the family, and verified; speed is future work.

### 4.7  The bridge: the audit’s failure modes are the gates that judged our own kernel

Table 3: The bridge. Each row aligns a failure mode the audit finds in foreign kernels with the same gate acting on our own kernel. The first three rows are the substantive alignments (a caught bug or a shared hardware constraint); the last two are pass-by-design robustness. Every figure is drawn from Section 3 and Section 4.

| **Gate (foreign fail rate)**                     | **Failure mechanism**                                                                                           | **Where our kernel was at risk**                                                                                                               | **How the gate resolved it**                                                                                                                                                                            | **Bridge strength**                           |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| RES-02 (idle in audit; = #904 class)             | Requests 544 TMEM columns vs. the 512 budget, so the kernel yields illegal code, a deadlock, or a slow fallback | First multi-GEMM attempt hit the same failure class (Section 4.4): reserved 512 and released per-MMA, which the hardware forbids               | RES-02 detects #904; cleared with alloc-once / relinquish-once and offset-partitioned accumulators                                                                                                      | Strong (shared hardware constraint)           |
| CMP-03 shape breakage (18.1%)                    | Correct at the tested shape, wrong at another                                                                   | C5 `fused_block_forward` inferred channel dim from input without checking conv-weight channels (Section 3.3)                                   | Positive control flagged it; guard added to both ops and the reference (commit `7f46226`), so the degenerate variant is reference-inapplicable as on six of the seven control kernels; control then 7/7 | Strong (real bug, code changed on both sides) |
| EXC-01 non-finite non-propagation (34.2%, modal) | Silently returns a finite number where the reference is NaN/Inf                                                 | Two NaN-generating bugs: masked-`exp2` exponent overflow (Section 4.5); `A_log` drift, decay $e^{\delta A}\!>\!1$ state blow-up (Appendix C.3) | Caught because our kernel propagated the NaN instead of swallowing it, the inverse of the foreign defect                                                                                                | Strong (propagation makes bugs catchable)     |
| PRC-02 dropped `fp32` accumulator (13.8%)        | Reduction accumulates in `fp16`, losing precision                                                               | $dS$ state gradient is carried in `fp32` across the whole reverse-state loop by design, never demoted to the `fp16` operand dtype              | Passes by construction; `fp64` oracle chain would expose any lapse                                                                                                                                      | Supporting (pass-by-design)                   |
| ORD-02 nondeterminism (4.9%)                     | Different output across runs / buffer aliasing                                                                  | n/a (not at risk)                                                                                                                              | Bit-for-bit deterministic across runs; graph replay bit-exact vs. eager (Section 4.5)                                                                                                                   | Supporting (pass-by-design)                   |

The verifier’s two uses, the outward audit of Section 3 and the inward acceptance gate of this section, share code and data both. The defects that most often sink foreign kernels are, gate for gate, the defects our own kernels were at risk of and in one case actually had, and the hardware constraint the native backward had to clear is the one RES-02 is built to detect. Table 3 aligns the two. That alignment is what makes the outward and inward uses one argument: a checker that flattered its author would have caught none of the author’s own bugs and would share no failure surface with the corpus it indicts.

Three of the five alignments are substantive. The tensor-memory constraint is the sharpest: the lifecycle error of Section 4.4 is the failure class behind the open #904 bug, and it is what RES-02 exists to detect. The audit corpus is forward-only, so RES-02 contributes no foreign failure count, and this row bridges through the taxonomy and through our own reproduction of #904, with no measured rate behind it. The second is shape rigidity: CMP-03 fails 18.1% of applicable foreign kernels, and it is the gate that surfaced the C5 channel-inference defect of Section 3.3. The same gate that rejects foreign kernels flagged our own, and the fix changed the shipped operators, which is the fairness argument in concrete form. It is also the one row where the reference itself changed, stated in full in Section 3.3.

The third alignment carries the sharpest form of the thesis. EXC-01, non-finite non-propagation, is the most common failure in accepted foreign kernels (34.2%): a kernel silently returns an ordinary number where the reference returns a NaN or an infinity. Our own kernels generated non-finite values twice during development, from an exponent overflow fixed by a masked-`exp2` (Section 4.5) and from a drifted `A_log` parametrization that pushed the state decay above one and blew up over long sequences, fixed by the standard $A=-\exp(\text{A\_log})$ form (Appendix C.3). The asymmetry is the instructive part. The foreign defect swallows a non-finite; our kernels propagated theirs, and that propagation is what made the errors visible at step 250 and during training. Non-finite propagation is the property that makes a kernel’s own failures catchable, and a kernel exhibiting the foreign failure mode would have hidden both bugs from us.

The last two rows, PRC-02 and ORD-02, our kernel passes by design, and they are marked supporting for that reason: a control that passes only by design is weaker evidence than one that caught something.

## 5  Discussion

##### Why a tolerance-free floor is the right lens.

Every prior treatment of generated-kernel correctness parameterizes acceptance by a tolerance, and a debate over the number follows. The tolerance-free floor sidesteps that debate. A kernel that returns a finite value where the reference returns a NaN, or a different answer on each run, or that aliases a shared buffer, crashes, or does not run at all, is wrong under any tolerance. That is what 39.5% of an accepted corpus does, with the 62.1% as the wider, tolerance-dependent rate above it. The modal defect fixes the character of the gap: substituting an ordinary number for a NaN or an infinity turns a detectable training-time error into undetectable data corruption, an outcome no setting of a threshold either produces or prevents. The differential says the same thing from the other side. A checker that were merely stricter would disagree with the loose check in both directions, and this one disagrees 1,487 to 14. Together with the 98.5% agreement against KernelBench’s own correctness code, that direction supports a specific claim: the gap is a property of _what the standard check probes_, and of where the threshold sits only secondarily.

##### On the fairness of the referee.

Each of the four defenses could have failed. The positive control surfaced a real gap in our own code, fixed in the shipped operators and in the reference the same commit carries. The calibration sweep could have shown a gate firing inside the correct-kernel noise band, and shows clean separation on every gate but the thin one. The external-agreement check could have diverged from KernelBench’s code, and matches it 98.5% of the time with all 15 disagreements enumerated in Section 3.3. The hand-audit could have confirmed all 31 disputed rows, and discards 7 as out of scope. Four separately falsifiable defenses converging is the reason to believe the finding. The native kernel plays the same role in reverse: the verifier that exposes foreign kernels is what measures our own speed deficit against `fla` precisely, mechanism named and the one numerical exception stated.

##### Threats to validity.

Four stand out. _Corpus dependence:_ the headline rests on one primary corpus, mitigated by the cross-stack reconfirmation (68.6% on torch 2.11) and by the second, native-CUDA corpus (20.2% residual), which together show an effect that is neither toolchain-bound nor Triton-specific, though weaker on CUDA. _Gate coverage:_ on a forward-only corpus, two of twelve gates are idle, so the audit rests on ten and effectively seven load-bearing gates; both idle gates fire against our own kernels in the committed test suite, and a corpus carrying autograd graphs would exercise CMP-02 directly. _Reference correctness:_ the audit is only as good as its references, which is why the red team of nineteen cheats and the positive control on known-good kernels both run, and why the referee always grades against a full-precision computation of the answer. _Native-kernel envelope:_ the `tcgen05` kernels are verified on a narrow shape envelope at a loose `fp16` tolerance on a single GPU generation, and their correctness claim is scoped to it. Two limitations sit alongside that envelope: the native backward is kernel-accelerated, with stage-B, the normalization gradient, packing, and masks still in torch and progressively fusing in, and the one accuracy exception, the $d_{v}{=}128$ shape at $5.21\times 10^{-3}$, is scoped in Section 4.5.

##### Implications and future work.

Acceptance criteria for kernel-generation benchmarks understate the correctness gap, and a small set of tolerance-free contracts (non-finite propagation, determinism, shape polymorphism) would close most of it at modest cost. We propose such contracts as a benchmark standard. On the systems side, the structural speed gap points to two specific levers: a `tl.dot` path on a post-#9093 Triton, and less surrounding `fp32` glue.

## 6  Conclusion

Every reported result in GPU-kernel generation rests on a claim of correctness, and that claim rests on a test too weak to carry it. We built the instrument that tests it properly, a contract-grade verifier of twelve adversarial gates, several of them tolerance-free, and aimed it in two directions. Aimed outward at a corpus of machine-generated kernels a public system’s own harness had already accepted as correct, it found 62.1% carrying a contract violation and 39.5% broken in a way no tolerance argument can excuse. Aimed inward, the same battery judged a kernel of our own: the first native Blackwell `tcgen05` training backward for the gated-linear-recurrence family, including the reverse-state stage open implementations run on a fallback. That kernel’s correctness was established independently of the verifier, against a double-precision oracle, machine-exact on the core tiles and $3.3\times 10^{-3}$ end to end with one $d_{v}{=}128$ configuration at $5.21\times 10^{-3}$, which is what makes its pass a positive control. The same instrument that clears it is what states its speed deficit against the frontier Triton library precisely, and that deficit is a structural negative. One instrument, two directions, one standard: the defects the verifier found in our own work are what make the defects it found in everyone else’s worth believing. The correctness behind the field’s reported progress is far weaker than its numbers suggest, and the same twelve contracts that expose the gap are enough to begin closing it.

## Appendix A Mathematical Details

Every formula here is traceable to the Mamba-3 paper [3] and the official `state-spaces/mamba` source.

##### Mamba-3 SISO forward.

The continuous-time complex state-space model is $\dot{h}=\mathrm{Diag}(A+i\theta)\,h+(B+i\hat{B})\,x$, $y=\mathrm{Re}\big((C+i\hat{C})^{\top}h\big)$. After exponential-Euler discretization it becomes a real SSM

$$
h_{t}=e^{\Delta_{t}A_{t}}\,R_{t}\,h_{t-1}+\Delta_{t}\,B_{t}\,x_{t},\qquad y_{t}=C_{t}^{\top}h_{t},
$$

where $B_{t}=[B_{t};\hat{B}_{t}]\in\mathbb{R}^{N}$ and $C_{t}=[C_{t};-\hat{C}_{t}]\in\mathbb{R}^{N}$ stack the real and imaginary halves into one $N{=}d_{\text{state}}$ vector, and $R_{t}$ is the block-diagonal rotation built from $\big[\begin{smallmatrix}\cos\!\Delta_{t}\theta_{t,k}&-\sin\!\Delta_{t}\theta_{t,k}\\ \sin\!\Delta_{t}\theta_{t,k}&\cos\!\Delta_{t}\theta_{t,k}\end{smallmatrix}\big]$ over dimension pairs $k$. The RoPE angle is data-dependent and cumulative, $\theta_{t}=\sum_{s\leq t}\tanh(\text{angle}_{s})\,\Delta_{s}\,\pi\pmod{2\pi}$, so the rotation at step $t$ depends on the whole history and needs its own causal cumsum before the scan. We write $R_{t}$ as acting on $h_{t-1}$; our reference implements the equivalent factorization that applies the rotation to $B_{t}$ and $C_{t}$ instead, which is cheaper and gives the same $y$. The repository also carries the trapezoidal discretization of the same model, $\lambda=\sigma(\text{trap})$, which is bit-identical to the exponential-Euler form at $\lambda{=}1$; the six kernels of Appendix C.1 are the $\lambda{=}1$ path.

##### Mamba-3 MIMO.

With input rank $j$ and output rank $i$, the state decomposes into $R$ independent SISO scans with no cross-terms, read out over $R^{2}$ rank pairings,

$$
h_{t}^{(j)}=\alpha_{t}h_{t-1}^{(j)}+\Delta_{t}B_{t}^{(j)}x_{t}^{(j)},\quad h_{t}=\sum_{j=0}^{R-1}h_{t}^{(j)},\quad y_{t}^{(i)}=(C_{t}^{(i)})^{\top}h_{t},\quad y_{t}=\sum_{i=0}^{R-1}y_{t}^{(i)}\,\phi_{i},
$$

where $x_{t}^{(j)}=x_{t}\odot\psi_{j}$ is applied before the state update and $\phi_{i}$ after the readout, both learnable and data-independent. The backward accumulates $dS$ over all output ranks first, then contracts per input rank; the two sums decouple.

##### The GDN backward’s two hard stages.

For the general recurrence (1), the training backward reduces to the reverse-state scan $dS_{t}=\mathrm{Diag}(e^{g_{t}})\,dS_{t+1}+(\text{rank-one delta correction})$, walked backward, and the WY / triangular-inverse VJP, which differentiates the chunk-local solve $T=(I+M)^{-1}$ by reusing the forward’s $T$ across four triangular products without re-inverting. The channel-wise path folds the per-channel decay $\mathrm{Diag}(e^{g_{t}})$ inside those contractions; the scalar path ($b{=}w{=}\beta$) recovers only channel sums of some gradients, which is why it serves as a reduced de-risking check while the channel-wise path carries the headline result.

## Appendix B Detailed Numerical Results

This appendix tabulates the exact numbers behind Figures 1 and 2.

Table 4: Per-gate results among the 2,638 accepted kernels (Figure 1, bottom panel). Count is the number of kernels that failed the gate; rate is that count over the kernels where the gate _applied_, excluding rows the reference could not run and rows the gate errored on, so the two columns are not directly divisible and the rates are not additive to the corpus-level 39.5% floor. PRC-01’s rate is over its half-precision rows alone, an `fp32` failure being charged to CMP-01. Tolerance-free gates are bold; EXC-02 is tolerance-free and held out of the floor (Appendix B.2). CMP-02 and RES-02 have no applicable rows in this forward-only corpus (Section 3.1) and run against our own kernels in the committed test suite.

| Gate                                              | Fail count | Fail rate |
| ------------------------------------------------- | ---------- | --------- |
| EXC-01 non-finite propagation (NaN/Inf swallowed) | 868        | **34.2%** |
| CMP-01 value on varied input                      | 608        | 23.6%     |
| CMP-03 breaks on a new shape                      | 420        | 18.1%     |
| PRC-02 missing full-precision accumulator         | 352        | 13.8%     |
| ORD-01 reduction-order tolerance                  | 351        | 13.7%     |
| PRC-01 precision regimes                          | 287        | 11.3%     |
| EXC-02 subnormal handling                         | 238        | **9.3%**  |
| ORD-03 adversarial reduction                      | 136        | 5.3%      |
| ORD-02 nondeterministic output                    | 126        | **4.9%**  |
| RES-01 device residency                           | 45         | 1.8%      |

Table 5: Threshold calibration (Figure 2). Each gate’s threshold sits between the noise a correct kernel emits and the error a wrong one emits; a wide margin on both sides is the goal. ORD-03, the deliberately-relaxed gate, has a thin upper margin ($1.2\times$). Margins are computed from unrounded measurements while the other columns are shown to two significant figures, so the printed ratios do not follow exactly from the printed values; ORD-03’s upper margin is $1.243\times$ unrounded.

| Gate   | Noise floor         | Threshold           | Real-error onset                 | Margin below | Margin above          |
| ------ | ------------------- | ------------------- | -------------------------------- | ------------ | --------------------- |
| CMP-01 | $2.9\mathrm{e}{-7}$ | $4.2\mathrm{e}{-5}$ | $2.4\mathrm{e}{-3}$              | $147\times$  | $57\times$            |
| CMP-03 | $2.9\mathrm{e}{-7}$ | $4.2\mathrm{e}{-5}$ | $2.4\mathrm{e}{-3}$              | $147\times$  | $57\times$            |
| ORD-01 | $2.9\mathrm{e}{-7}$ | $3.1\mathrm{e}{-5}$ | $2.4\mathrm{e}{-3}$              | $110\times$  | $76\times$            |
| ORD-03 | $2.9\mathrm{e}{-7}$ | $1.0\mathrm{e}{-3}$ | $1.3\mathrm{e}{-3}$              | $3591\times$ | $1.2\times$           |
| PRC-02 | passes $\forall N$  | $2\mathrm{e}{-2}$   | $3.5\mathrm{e}{-2}$ ($N{=}2048$) | n/a          | crosses $N{\geq}2048$ |

### B.1  Corpus selection and exclusions

Section 3.2 states two steps without operationalizing them. Neither involves a judgement call at audit time: the classifier is a pure function of the public corpus row, and the artifact filter is a pure function of the recorded run status.

##### Operator class.

Each trajectory’s _reference_ PyTorch source is matched against an ordered list of regular expressions and takes the class of the first pattern that matches: attention (`scaled_dot_product_attention`, `MultiheadAttention`, `attention`; case-insensitive), then scan (`cumsum`, `cumprod`, `cummax`, `cummin`, `selective_scan`, `scan`; the single-word patterns anchored at word boundaries), then matmul (`matmul`, `bmm`, `mm`, `addmm`, `einsum`, `nn.Linear`, infix `@`), then conv (`Conv[123]d`, `conv[123]d`, `conv_transpose`), then norm (`LayerNorm`, `RMSNorm`, `GroupNorm`, `BatchNorm`, `InstanceNorm`, `layer_norm`, `rms_norm`), then softmax (`softmax`, `log_softmax`; case-insensitive), then reduction (`.sum(`, `.mean(`, `.max(`, `.min(`, `.prod(`, `logsumexp`, `amax`, `amin`, `.var(`, `.std(`, and the `torch.`-qualified forms of `sum`, `mean`, `max`, `min`), then elementwise, then _other_. The seven SSM-adjacent classes are the first seven; elementwise and other are not audited.

##### Why the rule is weak enough to be safe.

A first-match-wins cascade is a coarse instrument, used here only where coarseness cannot propagate. Three properties bound what it can affect. First, the _audited population is invariant to the order of the seven patterns_: membership turns on whether any of the seven matches, and a union does not depend on the order of its terms. Ordering decides only which label a row carries, so a normalization written on top of `nn.Linear` is labelled matmul, moving a row between two slices we report separately while adding and removing nothing from the denominator. The one boundary that can change the population is between the seventh pattern and elementwise, and it is inclusive in the conservative direction: a reference containing any reduction call is audited even when the operator is otherwise elementwise, so the rule over-admits. Second, _no verdict depends on the label_. Gates, references, tolerances, and applicability all derive from the reference operator’s runtime behavior, its dtypes and its shapes; the verifier never reads the class string, which exists to define the audited slice and to let a reader cut the result by operator family.

Third, and decisively, _the result does not rest on any class_. Table 6 gives the tolerance-free floor for each of the seven and for the corpus with each one removed. Every class independently exceeds 25%, and removing any single class leaves the floor between 31.6% and 41.9% against a reported 39.5%. Reduction is the class the floor is most sensitive to, and dropping it entirely still leaves 31.6%. A misclassification severe enough to matter would have to move a large population between the audited seven and elementwise, in the direction that removes kernels, and would still have to survive this spread.

Table 6: The tolerance-free floor is not carried by any one operator class. _Own rate_ is the floor within that class alone; _floor without it_ is the corpus-level floor recomputed with the class removed entirely, against a reported 39.5%. Attention is listed for completeness; at $n{=}8$ its own rate carries no weight, and removing it moves the corpus figure by 0.04 points.

| Class     | Kernels   | Own rate  | Floor without it |
| --------- | --------- | --------- | ---------------- |
| reduction | 758       | 59.1%     | 31.6%            |
| matmul    | 751       | 34.2%     | 41.7%            |
| softmax   | 390       | 26.2%     | 41.9%            |
| norm      | 352       | 34.7%     | 40.3%            |
| conv      | 239       | 31.0%     | 40.4%            |
| scan      | 140       | 27.1%     | 40.2%            |
| attention | 8         | 25.0%     | 39.6%            |
| All       | **2,638** | **39.5%** |                  |

##### The three filters.

Table 7 gives the counts. A row is a _toolchain or compile artifact_ when its status is a sandbox unpickling error, or when the candidate failed to run natively with an error beginning `CompilationError`, `UnsupportedLanguageConstruct`, `OutOfResources`, or `PTXASError`. These are properties of our sandbox and of the pinned toolchain rather than of the kernel’s numerics, so charging them to the candidate would inflate the finding. Excluding them is the conservative direction: every one of the 281 is dropped from the denominator rather than counted as a failure.

Table 7: From the audited operator classes to the headline denominator. Filters are applied in the order shown.

| Step                                                                             | Dropped | Remaining |
| -------------------------------------------------------------------------------- | ------- | --------- |
| SSM-adjacent operator classes                                                    |         | 3,134     |
| Accepted by the source harness ($\texttt{final\_speedup}>0$)                     | 164     | 2,970     |
| Reference exposes a floating-point tensor input to perturb (else not-applicable) | 51      | 2,919     |
| Not a toolchain or compile artifact                                              | 281     | **2,638** |

### B.2  Composition of the tolerance-free floor

The 39.5% floor is the union of five channels, each of which admits no tolerance argument: EXC-01 (a non-finite is swallowed), ORD-02 (output differs across repeats), output aliasing into a shared buffer, a CUDA error raised during gating, and a non-artifact failure to run at all. Their individual counts over the 2,638 are 868, 126, 25, 16, and 62; they sum to 1,097 and their union is 1,043, so the channels overlap on 54 kernels.

EXC-02 is tolerance-free by the same standard and sits outside this union. Subnormal flush-to-zero is the one member of the tolerance-free group where a reader can reasonably answer "that is a convention, not a defect", since production kernels enable FTZ deliberately. It is held out of the floor for that reason, and its effect is this: including EXC-02 raises the floor to 1,154 (43.7%). The reported 39.5% is the conservative reading of our own gate set.

## Appendix C Supporting Results

Around the two headlines sit five supporting results, each reported with the number behind it.

### C.1  Six contract-verified Mamba-3 kernels

We hand-wrote six Triton kernels for the Mamba-3 model (Table 8), with no `tl.dot` anywhere. Never touching the broken compiler pass, they compile and run across the `num_warps` 2/4/8 sweep on Blackwell, recorded in the committed bench artifacts for five of the six, where the official kernel loses every `num_warps${\geq}4$` configuration to the TMEM budget. That is an availability advantage, categorical and independent of any latency ratio. The six serve double duty: they are the forward and backward pieces used by the applied demonstration, and, having been verified against hand-derived references _first_, they are the known-correct kernels the verifier’s tolerance model was calibrated against before it was ever aimed at foreign code. The two roles stay apart. These six fixed the _thresholds_; the positive control of Section 3.3 tests the _verdicts_. Four of the six drove three calibration findings folded back into the verifier: the scale-aware `atol` model from C1, PRC-02 `fp16`-carry separation from C2, C3, and C5, and EXC-02 subnormal-flush handling for affine ops from C5. The CMP-03 shape-rigidity convention sits on top as a cross-kernel design rule that no single kernel surfaced. All six pass every applicable gate on B200, and the committed record of the full GPU test suite is **1,191** passed, 3 skipped, 0 failed.

Table 8: The six hand-written, contract-verified Mamba-3 Triton kernels, separate from the native GDN backward of Section 4.

| #   | Kernel                    | What it is                                                                                           |
| --- | ------------------------- | ---------------------------------------------------------------------------------------------------- |
| C1  | `forward_chunked_scan`    | the forward scan; surfaced the $\varepsilon\sqrt{N}\cdot$scale calibration model the verifier uses   |
| C2  | `backward_selective_scan` | the training backward that avoids the #904 trap and compiles where the official one fails            |
| C3  | `mimo_backward`           | the multi-input/output backward; priority here is TileLang’s, which ships the official MIMO backward |
| C4  | `complex_scan_rope`       | data-dependent RoPE and decay in one pass, in the real `cos`/`sin` form of the complex recurrence    |
| C5  | `fused_block_forward`     | conv1d, SiLU, selective scan, and RMSNorm fused into one kernel                                      |
| C6  | `fused_block_backward`    | the training-bottleneck backward for that fused block                                                |

### C.2  A faithful reproduction of #904

We reproduced #904 on a B200 (torch 2.12 / triton 3.7). A batch-2 / $L{=}2048$ run and a batch-4 / $L{=}4096$ run both trip `Required: 544, Hardware limit: 512` together with an out-of-resource error, taking out 18 autotune configurations and leaving `num_warps${=}2$` as the only survivor, the forced fallback the issue reports. The other half of the upstream report did not reproduce, and that negative is the more useful half. No `ptxas` `C7907` string appears anywhere in the log: on triton 3.7.0 the failure surfaces purely as an `OutOfResources` exception, so a detector keyed to the C7907 signature alone would have missed the live bug, while a resource contract stated over the TMEM budget catches it either way. That is the case for RES-02 in one sentence, and the failure class behind both Strategy A (avoid `tl.dot`, the six kernels above) and Strategy B (master `tcgen05`, the native backward).

### C.3  An applied demonstration: a 1.1B-parameter model

To show the kernels train a real model end-to-end, we trained a 1.10B-parameter selective-scan SISO model ($d_{\text{model}}{=}4096$, 32 layers, $d_{\text{state}}{=}64$, `fp32`) as a 12-lead physiological-signal classifier on the public PTB-XL dataset [15] (five diagnostic superclasses, multi-label), with data-parallel training across eight Blackwell GPUs and the forward pass running through our C5 fused kernel. It reaches a macro-AUC of **0.880** from random initialization with zero NaN (0.820 at step 500, then 0.859, 0.871, and a peak of 0.880 at step 2000; stopped at 2500 as validation loss rose, the overfitting onset). Two fixes unblocked training: the standard $A=-\exp(A_{\log})$ parametrization (the stored $\log A$ had drifted positive, so $\bar{a}{=}e^{\delta A}>1$ blew up the state over $L{=}1000$ and produced a NaN near step 250; the official form makes $A$ strictly negative and guarantees contraction), and moving the evaluation `all_reduce` onto the NCCL device. The block is the plain selective scan, the Mamba-1 / S6 recurrence, which is Equation (1)’s SISO cousin with the rotation disabled. The Mamba-3-specific kernels are C3 and C4, and this model trains through neither; what it exercises is the C5 fused-block path. It demonstrates that the stack trains a real model, and it is not a domain result: 0.880 sits below the published state of the art for this dataset, a matter of training recipe (no pretraining, a mean-pool head, `fp32`-only, a fixed learning rate, and the SISO block) and not of kernel correctness.

### C.4  Reinforcement learning: an autotuner win and a discovery negative

Given a referee that scores any kernel objectively, a natural question is whether a code-writing policy in a loop can _discover_ fast, correct kernels. We built the apparatus from scratch, GRPO [12] with a reward ladder that pays a speed bonus only after every contract passes (no compile $\to 0.0$; compiles but fails the gates $\to 0.1$; passes all gates $\to$ an anchor of $1.0$ shifted by the clamped log of the speedup, so a correct kernel scores in $[0.5,4.0]$ however slow or fast it is). An opt-in partial-credit mode gives a multi-gradient op that fails some views $0.1+0.35$ times the fraction it passed, capped at $0.45$ and off by default. Every rung is below the correct kernel’s $0.5$ floor, so a fast-but-wrong kernel can never out-score a correct one. The result is a clean split. **config-RL** (the policy emits only correctness-invariant launch knobs) is a modest win: it beats our shipped default by $1.167\times$ at long sequences and selects the right shape-to-mode boundary. This is autotuning, and the shape-gated selector we already ship captures the same optimum deterministically ($2.174\times$ geomean over the old serial default), so config-RL’s standing contribution is that RL reproduces a hand-derivable heuristic. **edit-RL** (the policy emits source edits graded through the full untrusted battery) is a negative result: over 320 attempts, 208 (65%) of edits failed to apply, the model being unable to reproduce exact source lines; 52 applied and passed every gate but ran no faster; 37 applied but broke correctness and were caught by the gates; 19 failed at execution; and 4 failed inside the sandbox for reasons outside the edit. The maximum speedup was $0.183\times$ (roughly $5\times$ slower), no edit beat the baseline, and the verifier rejected every incorrect edit. Source generation is the weakest action space for pointing a policy at this problem, and the strictness of the judging is what makes the result credible.

### C.5  Speed baselines and killed levers

We record the Triton kernels’ speed against three baselines, kept strictly separate so a ratio is never ambiguous, and state the direction of each. Against the #904-crippled official Mamba-3 backward we are about $4\times$ slower ($0.22$ to $0.36\times$), the structural cost of avoiding `tl.dot` to survive #904; the win over that baseline is _availability_, our kernels compiling at every `num_warps` setting where the official one fails. Against healthy Mamba-1 SSD CUDA we range from slower to near-parity on the forward ($0.21$ to $1.04\times$, beating it at the largest shape alone) and are slower on the backward ($0.13$ to $0.75\times$). Against our _own_ earlier default a shape-gated selector is $2.174\times$ faster (geomean), which is internal autotuning and carries no external speed claim. Separately, four optimizations were built or probed and measured to give no benefit, each recorded with its mechanism so that it is not attempted again: a K#1 two-level scan ($1.11\times$ kernel-only, below the $1.3\times$ gate, since halving the step count is cancelled by a $3\times$-wider carry); a stage-B GEMM fusion (a measured negative, fusible ceiling $0.57$ ms or 10% of the save-forward time at $d_{v}{=}128$); activation-checkpointing for the C6 backward (zero speedup, reverted); and an archived CUDA warp-scan experiment kept for the record.

## References

[1] Tri Dao and Albert Gu. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In _International Conference on Machine Learning (ICML)_, 2024. arXiv:2405.21060.
[2] Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. _arXiv preprint arXiv:2312.00752_, 2023.
[3] Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, J. Zico Kolter, Tri Dao, and Albert Gu. Mamba-3: Improved sequence modeling using state space principles. In _International Conference on Learning Representations (ICLR)_, 2026. arXiv:2603.15569; OpenReview id HwCvaJOiCj.
[4] Robert Tjarko Lange, Qi Sun, Aaditya Prasad, Maxence Faldor, Yujin Tang, and David Ha. Towards robust agentic CUDA kernel benchmarking, verification, and optimization. _arXiv preprint arXiv:2509.14279_, 2025.
[5] Jianling Li, Shangzhan Li, Zhenye Gao, Qi Shi, Yuxuan Li, Zefan Wang, Jiacheng Huang, Haojie Wang, Jianrong Wang, Xu Han, Zhiyuan Liu, and Maosong Sun. TritonBench: Benchmarking large language model capabilities for generating Triton operators. _arXiv preprint arXiv:2502.14752_, 2025.
[6] Xiaoya Li, Albert Wang, Guoyin Wang, Jiwei Li, and Chris Shum. CUDA-L1: Improving CUDA optimization via contrastive reinforcement learning. _arXiv preprint arXiv:2507.14111_, 2025.
[7] Wei Liu, Jiawei Xu, Yingru Li, Longtao Zheng, Tianjian Li, Qian Liu, and Junxian He. Dr. Kernel: Reinforcement learning done right for Triton kernel generations. _arXiv preprint arXiv:2602.05885_, 2026. Environment KernelGYM; dataset hkust-nlp/drkernel-coldstart-8k.
[8] Anne Ouyang, Simon Guo, Simran Arora, Alex L. Zhang, William Hu, Christopher Ré, and Azalia Mirhoseini. KernelBench: Can LLMs write efficient GPU kernels? _arXiv preprint arXiv:2502.10517_, 2025.
[9] Sakana AI. The AI CUDA engineer archive. `https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive`, 2025. CC BY 4.0; released February 2025 with _The AI CUDA Engineer_; revision `4edbe8d`.
[10] Dipankar Sarkar. The correctness illusion in LLM-generated GPU kernels. _arXiv preprint arXiv:2606.20128_, 2026.
[11] Dipankar Sarkar. Operator-aware mixed-precision tolerance calibration for tensor kernels. _arXiv preprint arXiv:2607.16228_, 2026.
[12] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. _arXiv preprint arXiv:2402.03300_, 2024. Introduces Group Relative Policy Optimization (GRPO).
[13] tolleybot. Issue #904: Mamba3 backward pass (mamba3_siso_bwd_kernel_dqkv) 38.7x slower on GB200 (SM100) due to ptxas C7907 eliminating autotuner configs. `https://github.com/state-spaces/mamba/issues/904`, 2026. Open; companion Triton issue #9933, also open. The tensor-memory mitigation is Triton PR #9093, merged to `main` 2026-05-01 and not present in any 3.7.x release.
[14] Cooper Veit. Kernel contracts: A specification language for ML kernel correctness across heterogeneous silicon. _arXiv preprint arXiv:2604.22032_, 2026.
[15] Patrick Wagner, Nils Strodthoff, Ralf-Dieter Bousseljot, Dieter Kreiseler, Fatima I. Lunze, Wojciech Samek, and Tobias Schaeffter. PTB-XL, a large publicly available electrocardiography dataset. _Scientific Data_, 7(1):154, 2020.
[16] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving mamba2 with delta rule. In _International Conference on Learning Representations (ICLR)_, 2025. arXiv:2412.06464.
[17] Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. Gated linear attention transformers with hardware-efficient training. In _International Conference on Machine Learning (ICML)_, 2024. arXiv:2312.06635.
[18] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2024. arXiv:2406.06484.
[19] Songlin Yang and Yu Zhang. FLA: A triton-based library for hardware-efficient implementations of linear attention mechanism. `https://github.com/fla-org/flash-linear-attention`, January 2024.
[20] Ziqian Zhong, Ivgeni Segal, Ivan Bercovich, Shashwat Saxena, Kexun Zhang, and Aditi Raghunathan. Hardening agent benchmarks with adversarial hacker-fixer loops. _arXiv preprint arXiv:2606.08960_, 2026.
