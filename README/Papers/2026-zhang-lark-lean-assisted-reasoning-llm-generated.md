# LARK: Lean-Assisted Reasoning for LLM-Generated GPU Kernels

> **Paper metadata**
>
> - **Authors:** Zixi Zhang, Jiayi Nie, Haoran Wu, Yujie Yan, Yann Herklotz, Rika Antonova, Robert Mullins, Yiren Zhao, George A. Constantinides, Jianyi Cheng
> - **Published:** 2026-11-01
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2611.02028v1`
> - **Source URL:** https://arxiv.org/abs/2611.02028v1
> - **Edition:** arxiv:2611.02028v1
> - **Ingest source:** `README/Papers/pdfs/2026-zhang-lark-lean-assisted-reasoning-llm-generated.pdf`
> - **PDF SHA-256:** `bbe81260dd16840e0438d2b0dfba9f020adaaca9c935b73fd78bed700e8e9617`
> - **HTML SHA-256:** `1d136598431e4987aa2e5af40ddb7fcbe55918ca869fb748c34354cc2ee34dc0`
> - **Evidence Digest:** `e3d37f4830be83803248207c616918e69eab68e8472615d6439678f5bfa573e9`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

marginparsep has been altered. topmargin has been altered. marginparwidth has been altered. marginparpush has been altered.

**The page layout violates the ICML style.**

Please do not change the page layout, or include packages like geometry, savetrees, or fullpage, which change it for you.

We’re not able to reliably undo arbitrary changes to the style. Please remove the offending package(s), or layout-changing commands and try again.

LARK: Lean-Assisted Reasoning for LLM-Generated GPU Kernels

**Zixi Zhang** ^1 **Jiayi Nie** ^2 **Haoran Wu** ^2^3 **Yujie Yan** ^4 **Yann Herklotz** ^5 **Rika Antonova** ^2 **Robert Mullins** ^2 **Yiren Zhao** ^1 **George A. Constantinides** ^1 **Jianyi Cheng** ^4

(Footnote †: footnotetext: ^1Department of Electrical and Electronic Engineering, Imperial College London, London, United Kingdom ^2Department of Computer Science and Technology, University of Cambridge, Cambridge, United Kingdom ^3Quettaflop AI ^4School of Informatics, University of Edinburgh, Edinburgh, United Kingdom ^5Computer Science Department, EPFL, Lausanne, Switzerland. Correspondence to: George A. Constantinides <g.constantinides@imperial.ac.uk>, Jianyi Cheng <jianyi.cheng@ed.ac.uk>. Preprint.)

## Abstract

Efficient GPU kernels are typically low-level and hardware-specific, and LLM agents can now generate them faster than experts can verify. Existing approaches rely on testing, which provides evidence but not a guarantee of correctness. We introduce **LARK**, an agentic framework that automatically and formally verifies GPU kernels against their PyTorch reference implementations. LARK proves equivalence in functional and memory behavior under exact arithmetic and establishes a new _trust boundary_: human effort is only needed to verify operator-level Lean semantics ahead of kernel generation time, instead of checking every single line of generated code. LARK formalizes the GPU machine model and the semantics of each operation in Lean 4 once per target language, and the Lean 4 semantics of any incoming kernel is derived from these pre-built definitions. LLM agents then automate the proof in two steps. First, an agent decomposes the whole kernel semantics into smaller segments and Lean 4 verifies this segmentation, which addresses the intractability of proving equivalence for large kernels directly. Second, agents write Lean proofs that each kernel segment matches its high-level PyTorch counterpart. Together, the two steps give whole-program equivalence. We demonstrate that LARK can be used 1) to ensure correctness in existing code-generation agents and 2) to automatically verify human-written kernel libraries. On the KernelCraft GPU tasks, combined with a simple ReAct agent, LARK enables GLM 5.3 to fully verify 10 of 12 Level-1 kernels and Opus 5.5 all 5 Level-2 kernels. Moreover, over 10 production kernels randomly sampled from popular open-source LLM serving frameworks, LARK verifies 9 and identifies a new data race bug in the tenth. We believe LARK represents a significant step toward verifiable code generation in the agentic era.

## 1 Introduction

Figure 1: Where trust sits in LLM kernel generation. **Top:** existing pipelines check a generated kernel by sampled tests or review, so the whole kernel is taken on faith. **Bottom:** LARK fixes what is assumed (dashed) before the kernel is seen, the machine model and operation semantics formalized once per language and the task’s interface; every property of the kernel is proved in Lean or the kernel is rejected, and the assumptions are reported with every result.

GPU kernels are where the cost of training and serving deep learning models is paid, and the fastest are hand-scheduled CUDA, PTX, or HIP written close to the metal (Wu et al., 2026; Dao et al., 2022; Tillet et al., 2019). Such code is increasingly written by LLM agents (Nie et al., 2026; Ouyang et al., 2025; Beel et al., 2025; Baronio et al., 2026), and a plausible kernel is not a correct one: the same models that write fluent code write fluent bugs (Lange et al., 2025; Chatterjee et al., 2026). Every regenerated kernel needs its own correctness check, at the pace of generation. Existing checks fall short on one count or the other (Figure 1, top). Tests on sampled inputs keep pace but give evidence, never a guarantee; human review reasons about all inputs but cannot keep pace; an LLM judge removes the human but not the problem. What a generated kernel needs is a proof of a precise equivalence statement, checked by a proof assistant such as Lean 4 (Moura and Ullrich, 2021), and formal tools do not provide one either: GPUVerify (Betts et al., 2012) proves race and divergence freedom, not the specification; a verified compiler (Leroy, 2009) certifies its own translation, not a generated kernel; a hand-written model (Armstrong et al., 2019) or proof (Klein et al., 2010) puts a human back where we want automation.

We present **LARK** (Lean-Assisted Reasoning for Kernels), an agentic framework in which LLM agents write both the model of the kernel and the proof, and Lean checks both. Once per target language, LARK formalizes in Lean a machine model of the GPU and the semantics of each operation and measures them against the hardware; the machine model is shared across languages, so a new target supplies only its operations and their semantics, and we instantiate LARK for PTX, CUDA, and AMD HIP. Given a PyTorch specification and a kernel from any generator, the kernel’s semantics is derived from these pinned parts, agents write the proofs, and Lean checks every step, so a wrong agent output is a failed proof, never a wrong theorem. This division of labor raises three challenges:

**1) Semantic gap.** The kernel’s Lean semantics is spelled out operation by operation over the machine model, while the PyTorch reference has a tensor-level semantics in Lean. LARK bridges the two by deriving a _flat model_ of the kernel and having an LLM agent segment it, verifiably, into a _segment-level model_ that a proof can induct on (Section 4.2).

**2) Fidelity versus tractability.** The machine model must be sound for the hardware yet abstract enough to prove against. LARK’s model computes over exact numbers, runs a phase’s threads in sequence, and treats undefined behavior as a fault; what makes this sound, race freedom above all, is proved in Lean per kernel as _obligations_, and a kernel that can fault or race has no theorem (Sections 4.1 and 4.2).

**3) Trust boundaries.** Any assumption the theorem depends on but Lean does not verify must be trusted by humans; we call this set the _trust boundary_. LARK keeps it small and fixed by the task, the hardware machine model, the fixed mapping from operation semantics to kernel semantics, and the formalized task specification, so it can be reviewed once in advance; every run produces a Lean certificate that any Lean project re-checks without repeating the LARK procedure (Section 4.3).

LARK tackles these three challenges, and we make the following contributions:

- •

We present LARK, an agentic formal-verification workflow for GPU kernels in low-level, close-to-metal languages. To our knowledge, LARK is the first attempt at using agents to produce formally verified low-level GPU code for equivalence check.

- •

We show how to formalize low-level GPU semantics in Lean 4 and prove functional equivalence between a GPU kernel and a PyTorch reference. LARK combines verified program segmentation with iterative agentic proof construction, and humans review the task’s trust boundary **only once, ahead of time** in dependent of kernel inputs; every kernel generated afterwards is certified relative to those trusted assumptions.

- •

We demonstrate that LARK can be integrated with agentic code-generation harnesses to certify their kernels and serves as an automated verifier for human-written kernels. On KernelCraft, GLM 5.3 certifies 10 of the 12 Level-1 kernels and Opus 5.5 all five fused Level-2 kernels, every semantics-breaking mutant is rejected, and nine of ten production kernels verify while the tenth is rejected for a real data race (Section 5).

## 2 Motivating Example

⬇

**def**`matmul``(``A``:``torch``.``Tensor``,``B``:``torch``.``Tensor``)``->``torch``.``Tensor``:`

`assert``A``.``shape``==``(64,``256)`

`assert``B``.``shape``==``(256,``512)`

`assert``A``.``dtype``==``B``.``dtype``==``torch``.``float16`

`acc``=``A``.``float``()``@``B``.``float``()`

**return**`acc``.``half``()`

(a) Tensor-level Torch specification $S$.

⬇

**def**`gemmSig``:``Sig``:=``[``--``the``task``’``s``signature``:``role``,``type``,``shape``,``layout`

`.``buf``.``in``.``f16``[64,``256]``(``rowMajor``256),``--``A`

`.``buf``.``in``.``f16``[256,``512]``(``rowMajor``512),``--``B`

`.``buf``.``out``.``f16``[64,``512]``(``rowMajor``512)``]``--``C`

**def**`gemmLaunch``:``Launch``:=``.``pinned``32``1``32``--``32``blocks``of``32``threads`

**theorem**`kernel_eq_spec``(``s``:``MachineState``)``(``A``B``)`

`(``h``:``StdPre``gemmSig``gemmLaunch``s``(``A``,``B``))``:``--``placed``,``separated``,``aligned``,``geometry`

`$\exists$``s``’,``runLaunch``(``prog``PTX``gemm_src``fuels``)``s``=``some``s``’`

`$\wedge$``stdExtract``gemmSig``s``’``=``Spec``.``highlevel_spec``A``B``:=``by`

`...``--``proof``generated``by``LARK``,``Lean``checked`

(b) Equivalence theorem in Lean.

⬇

1 **.entry**`matmul_f16_mma``(`**.param\****.u64**`p_A``,`**.param\****.u64**`p_B``,`**.param\****.u64**`p_C``)`

2 **.reqntid**`32,``1,``1`

3 `{``mov.u32``%``r0``,``%``ctaid.x``;`_// output tile from block index_

4 `...`_// load p_A, p_B, p_C; per-lane addresses from %tid.x; zero %f0..%f31_

5 `K_LOOP``:`_// 16 slabs of k = 16_

6 `ld.global.b32``%``w0``,``[%``rd11``];``...``st.shared.b32``[%``r30``],``%``w0``;``...`_// stage A, B slabs_

7 `bar.sync``0;`

8 `ldmatrix.sync.aligned.m8n8.x4.shared.b16``{%``r30..``%``r33``},``[%``r24``];`_// A fragment_

9 `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16``{%``r34..``%``r37``},``[%``r25``];`_// B fragments_

10 `mma.sync...m16n8k16.f32.f16.f16.f32``{%``f0..``%``f3``},``{%``r30..``%``r33``},``{%``r34``,%``r35``},``{%``f0..``%``f3``};`

11 `...`_// 7 more mma (3 more ldmatrix) for n8 tiles 1..7_

12 `- // Bug: no barrier before it is re-staged`

13 `- @%p1 bra K_LOOP;`

14 `+ // Fixed by LARK: every lane is done reading the slab`

15 `+ bar.sync 0; @%p1 bra K_LOOP;`

16 `cvt.rn.f16.f32``%``h0``,``%``f0``;``st.global.b16``[%``rd15``],``%``h0``;`_// C[row0+g, col0+2t]_

17 `...`**ret**`;``}`_// after 31 more cvt + st.global.b16 of C_

(c) PTX kernel $K$, condensed from about 300 lines.

Figure 2: Running example: general matrix multiplication (GEMM). **(a)** The PyTorch reference. **(b)** The equivalence theorem: the task’s fixed premise (`StdPre`: inputs placed, buffers apart, bases aligned, launch geometry) implies fault-free completion (`some s’`) and $AB$ in the region of $C$, over the reals. **(c)** The PTX kernel implementing (a); its per-lane addressing, shared-memory staging, barrier, and warp-collective `ldmatrix`/`mma` (lines 4–11) each need formal meaning before (b) can be stated. Line 13 (red), in place of line 15 (green), omits the barrier before the next slab is staged. Testing can only sample (b) and accepts the bug; LARK proves (b) with line 15 and locates the race with line 13.

Figure 2 makes the three challenges of Section 1 concrete. The specification (Figure 2(a)) multiplies two FP16 matrices. The kernel (Figure 2(c)) is LLM-written PTX, the virtual instruction set CUDA compiles to, in the shape of fast kernels: each one-warp block computes one output tile (line 3), staging slabs of $A$ and $B$ into shared memory (lines 5–7) and multiplying them on the tensor cores (lines 8–11) before storing the tile (lines 16–17). The theorem (Figure 2(b)) relates the two through the state of a machine that runs the kernel, under a premise of the task, not of the kernel; a test samples it, a proof establishes it for every input (Section 3).

**What a guarantee catches.** Line 13 of Figure 2(c) is a one-line bug a generator could write: without the barrier, a lane may overwrite a staged slab another lane is still reading. Nothing marks the omission among 300 lines that look alike, and the kernel can pass every test, since on a given GPU the warp may finish `ldmatrix` before any lane stores, while PTX promises no such order. LARK catches it in Lean: the race-freedom obligation it proves before any value (Section 4.2) fails for line 13 with a counterexample, two lanes meeting at one shared cell, that points to where the barrier belongs; with line 15 the kernel gets the theorem in Figure 2(b).

**Where the challenges show.** _Semantic gap:_ the conclusion speaks of the matrix $AB$, while the kernel updates four registers per lane per `mma` (line 10) and loops by a branch to a label (line 15), naming no tile, iteration, or sum to induct on. _Fidelity versus tractability:_ a model faithful to every interleaving of 32 lanes and 32 blocks admits no tractable proof, and each abstraction that helps has a condition, such as sequential threads needing lines 6 and 8 never to race, that must be proved rather than assumed for the theorem to be worth anything. _Trust:_ that the Lean `mma` is what the tensor core computes, that `bar.sync` is a barrier, and that the Lean specification and interface are those of the task can only be believed, so this trust boundary (Section 1) must exclude whatever an agent writes and stay a short, fixed list; Section 4 shows how LARK meets each challenge.

## 3 Problem Definition

Section 2 showed the theorem informally; we now state, for a fixed target language, what is proved, what is assumed, and what a verifier must deliver.

**Specification.** A _specification_ $S$ is a Torch module, denoting a total function $\llbracket S\rrbracket:D\to T$ from the inputs $D$ with the declared shapes, types, and constraints to the output tensors $T$. $S$ is the ground truth.

**Kernel and machine model.** A _kernel_ $K$ is a program in the target language with a launch geometry. Its meaning is fixed only relative to a _machine model_ $M$: the states $\Sigma_{M}$, a partial semantics for each operation, a scheduling rule, and a representation of values (ours is in Section 4.1). These define the partial _whole-launch semantics_ $\llbracket K\rrbracket_{M}:\Sigma_{M}\rightharpoonup\Sigma_{M}$, defined at $\sigma$ when every maximal execution from $\sigma$ is finite, fault-free, and ends in the same state.

**Interface.** Tensors enter and leave the machine through memory under the task’s _interface_ $I$: the region and layout of each tensor, the launch geometry, and the disjointness of the regions. $I$ belongs to the task, not to $K$, and yields a _precondition_ $\mathrm{In}_{I}(\sigma,x)$, true when $\sigma$ has the declared geometry and holds $x\in D$ in the declared regions, and an *output extractor* $\mathrm{Out}_{I}:\Sigma_{M}\to T$. In Figure 2(b), `StdPre` is $\mathrm{In}_{I}$, `stdExtract` is $\mathrm{Out}_{I}$, and `runLaunch` is $\llbracket K\rrbracket_{M}$.

**Equivalence.** Both sides are compared as real-valued tensors, the kernel’s operations read over exact reals (Sections 4.1 and 4.3). $K$ is _equivalent to $S$ under $M$ and $I$_, written $K\equiv_{M,I}S$, if

$$
\begin{aligned}
\forall x\in D.\;\forall\sigma\in\Sigma_{M}.\quad\mathrm{In}_{I}(\sigma,x) \\
\Longrightarrow\;\llbracket K\rrbracket_{M}(\sigma){\downarrow}\;\wedge\;\mathrm{Out}_{I}\big(\llbracket K\rrbracket_{M}(\sigma)\big)=\llbracket S\rrbracket(x).
\end{aligned} \tag{1}
$$

Quantifying over every initial state that holds the input forbids $K$ from depending on memory outside the interface, and reading the output from the declared region fixes where the result lands. This is all that equivalence in _memory behavior_ means: the memories of $M$ are unbounded (Section 4.1), so a write outside the interface is invisible to the statement, and out-of-bounds safety on the host’s allocations is not guaranteed.

**Trust boundary.** A proof of Equation 1 is a proof about $M$; to carry over to the real hardware and host $\mathcal{H}$, it needs facts no proof inside $M$ can establish: that $M$ is faithful to the hardware up to its idealizations, that the formalization of $S$ denotes $\llbracket S\rrbracket$, and that the host honors $I$. This trust boundary must be _fixed by the task, not by the kernel_: $M$ and $I$ are unavoidably premises, nothing else may be, and properties of $K$ such as race freedom or termination are _obligations_, proved per kernel (Sections 4.1 and 4.2).

**Problem definition.** Fix a target language with machine model $M$. Given a specification $S$, an interface $I$, and a kernel $K$, produce either a _certificate_ $(\Pi,\pi)$ or a _rejection_, which makes no claim about $K$. The premises $\Pi=\Pi_{M}\cup\Pi_{K}$ are $\Pi_{M}$, the faithfulness of $M$ to $\mathcal{H}$, and $\Pi_{K}$, the task’s signature and launch, from which $\mathrm{In}_{I}$ and $\mathrm{Out}_{I}$ are computed by fixed definitions; both are reported with the result (Section 4.3). The machine-checked proof $\pi$ establishes

$$
\Pi_{K}\;\vdash\;K\equiv_{M,I}S,
$$

with $\mathrm{In}_{I}$ satisfiable for every input in $D$, and hence $\Pi_{M}\models K\equiv_{\mathcal{H},I}S$: $\pi$ supplies the equivalence in $M$, $\Pi_{M}$ the passage from $M$ to $\mathcal{H}$.

**Requirements.** A solution must be _sound_: a certificate is issued only if $K\equiv_{M,I}S$ holds, and $\pi$ is checked by a checker that does not trust its producer. Soundness makes both conjuncts of Equation 1 obligations, proved rather than assumed. Among sound solutions we prefer the _more complete_, certifying more of the kernels that are equivalent, and the _more trustworthy_, certifying with a smaller $\Pi_{M}$. The second objective separates this problem from classical equivalence checking: race freedom and the other regularities that make GPU kernels tractable are properties of $K$, proved per kernel, so that $\Pi_{M}$ keeps only what no per-kernel proof can discharge.

## 4 Method

Figure 3: The LARK pipeline. Offline, the machine model and per-operation semantics are formalized once per target language and measured against the hardware, and the Torch module once per module. Per kernel, the translator composes the flat whole-kernel semantics in Lean, then three Lean-checked stages follow: (1) the race-freedom check; (2) an agent segments the flat model and proves the segment-level model equivalent to it; (3) agents prove the segment-level model equivalent to the Torch semantics. Lean’s error reports drive the agent loops. Green: Lean-checked. Yellow: trusted, listed in the report (Section 4.3). Red: agent-generated, trusted for nothing.

Section 3 asks for a certificate whose premises say nothing about the kernel: everything inside the trust boundary must be fixed before the kernel arrives, and everything about the kernel must be proved. This section follows that split (Figure 3): a Lean model of the kernel we can trust, fixed once per target language (Section 4.1); the way from the model to a proof, written by agents and checked by Lean (Sections 4.2 and 4.2); and the short, fixed list of what is left to trust (Section 4.3).

### 4.1 A Model We Can Trust

In this section, we describe how, **ahead of time**, a Lean semantic model can be generated for each operation in a target language such as PTX or HIP. This process involves three key components: 1) Machine model: Defining a machine model encompassing memory, register abstraction, fault handling, and concurrency, 2) Per-op semantic contextualization: Specifying per-operation semantics that contextualize the machine model for the chosen target language; and 3) Translator: Developing translators to automate kernel semantic composition and support extension to new target languages.

In this setup, the Lean model of a kernel can be trusted because everything it is built from, a machine model, the semantics of each operation, and a translator, is fixed and checked by human experts before the kernel arrives, and none of it is generated by agents.

**Machine model.** The machine model of Section 3 is a quadruple $M=(\Sigma,\mathcal{I},\mathrm{sem},\mathrm{cut})$: the states, the operations of the target language, their semantics, and their classification by the synchronization they perform. Each part trades fidelity for tractability, once, for every kernel.

_Memory._ A state holds the whole launch:

$$
\Sigma=\mathit{pc}\times\mathit{reg}\times\mathit{mem}_{\mathrm{g}}\times\mathit{mem}_{\mathrm{s}}\times\mathit{mem}_{\mathrm{l}}\times\mathit{geom},
$$

with $\mathit{pc}$ the program counters, $\mathit{reg}$ the registers, keyed by thread and name, $\mathit{mem}_{\mathrm{g}}$ the global memory, $\mathit{mem}_{\mathrm{s}}$ one shared memory per block, $\mathit{mem}_{\mathrm{l}}$ one local memory per thread, and $\mathit{geom}$ the read-only launch geometry and coordinates. Keeping every thread’s registers in one state makes it immediate that an operation of one thread touches no register of another. Memories are unbounded, so the model cannot detect an access outside the host’s allocations, which is outside the guarantee (Section 3).

_Values._ Every register and memory cell holds a typed value or is undefined:

$$
\mathit{Val}=\{\bot\}\cup\{(\tau,x):\tau\in\mathit{Ty},\ x\in\mathit{Payload}(\tau)\},
$$

a type tag $\tau\in\mathit{Ty}$ (the set is listed in Appendix A.7) and a payload $x$: an exact real, extended with $-\infty$ for running maxima, under a float tag, an integer under an integer tag, a bit under a predicate. Exact arithmetic is a deliberate idealization, stated once as the scope of the guarantee rather than as an assumption about any kernel: LARK does not track numerical error, Equation 1 is equivalence under exact arithmetic, and floating-point behavior is left to testing checks (Section 4.3).

_Faults._ $\mathrm{sem}_{t}(i):\Sigma\rightharpoonup\Sigma$ is the semantics of operation $i$ executed by thread $t$, which selects the register row and the coordinates. Its undefined cases are the _faults_: an IEEE result outside $\mathbb{R}\cup\{-\infty\}$, a read of the wrong tag or of $\bot$, a misaligned vector access, a negative address, an exhausted fuel (defined below), a non-converged cut. A kernel that can fault has no theorem.

_Concurrency._ Reasoning about every interleaving of thousands of threads is not practical, and machine-learning kernels do not need it: they work in _phases_ separated by barriers, within which no two threads touch the same data. The model makes phases explicit through $\mathrm{cut}:\mathcal{I}\to\{\bot,\mathrm{coll},\mathrm{warp},\mathrm{block},\mathrm{grid},\mathrm{halt}\}$ (Table 1): a barrier is a cut at its level, a return the halt, and a warp-collective operation such as `mma` a cut of kind $\mathrm{coll}$, where the lanes of the warp meet and the operation executes once over all their registers. A kernel is a sequence $K\in\mathcal{I}^{*}$ with $K[p]$ the operation at program counter $p$; a thread iterates $\mathrm{sem}$ and _parks_ at a cut:

$$
\mathrm{step}_{K,t}(\sigma)=\begin{cases}\mathrm{sem}_{t}(K[p])(\sigma)&\text{if }\mathrm{cut}(K[p])=\bot,\\
\sigma&\text{otherwise (parked)},\end{cases}
$$

where $p=\mathit{pc}_{t}(\sigma)$. A launch is a fold over the hierarchy of units, in time and then in parallelism:

$$
\mathrm{run}_{\ell}(\sigma)=\\
\mathrm{conv}_{\ell}\big(\mathrm{run}_{\ell-1}(u_{m})\circ\cdots\circ\mathrm{run}_{\ell-1}(u_{1})\big)(\sigma). \tag{2}
$$

Here $u_{1},\dots,u_{m}$ are the units one level down (the lanes of a warp, the warps of a block, the blocks of the grid) making up the unit at level $\ell\in\{\mathrm{warp},\mathrm{block},\mathrm{grid}\}$, each run to the next cut of level $\ell$; $\mathrm{conv}_{\ell}(f)(\sigma)=f(\sigma)$ if every thread of the unit parks at one program counter in $f(\sigma)$, undefined otherwise; and $\mathrm{run}_{0}$ iterates $\mathrm{step}$ to the lane’s next cut. Each level has a _fuel_ $\kappa_{\ell}\in\mathbb{N}$, the steps or sub-runs allowed before its next cut; $\mathrm{run}^{0}_{\ell}$ is undefined, so running out of fuel is a fault, and $\vec{\kappa}$ is data the run supplies. The theorem requires $\sigma\in\mathrm{dom}(\mathrm{run}^{\vec{\kappa}}_{\mathrm{grid}})$.

**Per-operation semantics.** Each operation $\mathrm{op}$ has a lower-layer function $\widehat{\mathrm{op}}$, plain mathematics independent of the machine ($\widehat{\mathrm{add}}={+}$, $\widehat{\mathrm{max}}=\max$ on $\mathbb{R}\cup\{-\infty\}$, $\widehat{\mathrm{mma}}$ a tile multiply-accumulate), and an upper layer that binds it to the state. Writing an operation as in the kernel, $\mathrm{op}\ d,a_{1},\dots,a_{k}$, with register names $d$ and $a_{j}$, and $\tau_{j}$ and $\tau$ for the tags the operation names for operand $j$ and the result, a scalar operation executed by thread $t$ is

$$
\mathrm{sem}_{t}(\mathrm{op}\ d,a_{1},\dots,a_{k})(\sigma)
$$

$$
=\sigma\big[\mathit{reg}(t,d)\mapsto(\tau,\widehat{\mathrm{op}}(x_{1},\dots,x_{k})),\ \mathit{pc}_{t}\mapsto\mathit{pc}_{t}+1\big]
$$

if $\mathit{reg}(t,a_{j})=(\tau_{j},x_{j})$ for every $j$ and $(x_{1},\dots,x_{k})\in\mathrm{dom}(\widehat{\mathrm{op}})$, and undefined otherwise. Table 1 gives the schema of each kind of operation: the guard that bounds the domain, the update, and the cut. The operations of each language and their lower-layer definitions are generated from one pinned table per language (Figure 3, per-op semantic formalization), and every definition is measured against a real GPU on random operands before use (Appendix A.5).

| Kind (examples)        | Guard                                                 | Update                                                          | $\mathrm{cut}$    |
| ---------------------- | ----------------------------------------------------- | --------------------------------------------------------------- | ----------------- |
| Scalar (`add`, `mul`)  | tags, $\vec{x}\in\mathrm{dom}\,\widehat{\mathrm{op}}$ | $\mathit{reg}(t,d)\mapsto(\tau,\widehat{\mathrm{op}}(\vec{x}))$ | $\bot$            |
| Memory (`ld`, `st`)    | tag, aligned, $\alpha\geq 0$                          | $\mathit{reg}(t,d)\leftrightarrow\mathit{mem}(\alpha)$          | $\bot$            |
| Control (`bra`, `ret`) | $\mathit{reg}(t,p)=(\mathrm{pred},b)$                 | $\mathit{pc}_{t}\mapsto q$ if $b$                               | $\bot$, halt      |
| Barrier (`bar.sync`)   | —                                                     | parks                                                           | warp, block, grid |
| Collective (`mma`)     | tags on all lanes                                     | all lanes’ $\mathit{reg}(t^{\prime},d)$                         | coll              |

Table 1: Operation schemas by kind: guard (failed means a fault), update, and cut; all but Control also advance $\mathit{pc}_{t}$. $\widehat{\mathrm{op}}$ is the operation’s own function ($+$, an address $\alpha$, a branch target $q$, a tile product); $\mathrm{sem}$ is defined per operation, the kinds only group them.

**Translator.** The translator is fixed code, not an agent, and it never guesses. It reads the kernel text $b$ as data, $\mathrm{parse}_{L}:\mathit{Bytes}\rightharpoonup\mathcal{I}^{\*}$ (CUDA and HIP through a structured tree whose lowering $\mathrm{lower}_{L}:\mathit{Tree}\to\mathcal{I}^{_}$ is a definition in $M$), so the kernel’s fold is $\mathrm{run}^{\vec{\kappa}}*{\mathrm{grid}}$ on $K=\mathrm{parse}*{L}(b)$ and nothing of the semantics is generated per kernel. Every reading is checked by a *read-back*: a formatter $\mathrm{fmt}\_{L}:\mathcal{I}^{_}\to\mathit{Bytes}$ writes the data back and $\mathrm{fmt}_{L}(\mathrm{parse}_{L}(b))=b$ must hold byte for byte, so what is trusted is the formatter, a quarter the size of the reader (Appendix A.7). An operation or pattern outside $\mathcal{I}$ or the concurrency model (asynchronous operations, atomics, a NaN literal) is refused by name before any proof is attempted, since we would rather refuse a correct kernel than prove a wrong theorem (Appendix A.9). Finally, the translator prepares the proof with _proved lemmas_, generated with their proofs and checked by Lean (the race-freedom lemmas of Section 4.2, the lane bridges and program-counter rungs of Equation 2), and _scaffolding lemmas_, whose statements it generates and whose proofs an agent writes, so they can be false and then simply fail. Two generator hints, the exact constant behind a rounded literal and the expected launch, guide this generation but decide nothing; Lean can check neither, so both are reported as trusted (Section 4.3).

**Retargeting.** $M$ splits as $M_{\mathrm{launch}}\cup L$: a launch part shared by every language and a per-language part $L$, which includes its operations with their semantics and cuts, warp width, reader and read-back formatter, collective lane layouts, and lowering (Appendix A.6). We instantiate LARK for PTX, CUDA, and HIP.

### 4.2 From Model to Proof

The automated Lean proof flow relies on two key checks: ensuring data race freedom and verifying functional equivalence. Data race freedom can be directly verified within Lean (Figure 3 Stage 1); on the other hand, verifying full functional equivalence may pose computational challenges. To address this, we propose a segment-level approach: first, perform a formally verified flat-model segmentation (Figure 3 Stage 2); then, check functional equivalence at the segment level (Figure 3 Stage 3).

**Stage 1: Data-race-freedom check.** The fold of Equation 2 runs the units of a phase one after another, while the hardware runs them at once. The two agree only for race-free kernels, so race freedom is the first thing LARK proves about a kernel, before any equivalence is attempted. The vocabulary is the fold’s: a _phase_ $\phi$ at a level is the run between two consecutive cuts of that level, its _units_ $u$ are the lanes, warps, or blocks that the level folds, and the footprints $W_{\phi}(u),R_{\phi}(u)\subseteq\mathit{Loc}$ are the locations unit $u$ writes and reads during $\phi$, with $\mathit{Loc}$ the global, shared, and local addresses and the register names of $\Sigma$.

###### Obligation 1 (Race freedom).

$\mathrm{RF}(K)$: for every phase $\phi$ and every two distinct units $u_{j},u_{k}$ of it, $W_{\phi}(u_{j})\cap W_{\phi}(u_{k})=\emptyset$ and $W_{\phi}(u_{j})\cap R_{\phi}(u_{k})=\emptyset$.

A warp-collective step counts as one more unit: it executes once per warp, with a footprint over the registers of every lane and the memory it reads, and it must meet no lane’s footprint within the warp-level phase around its $\mathrm{coll}$ cut, since that cut orders execution, not memory. Race freedom is what the fold needs: the actions of race-free units commute and the barrier that ends a phase orders the phases, so every execution from $\sigma$ is finite and ends in the fold’s result, $\llbracket K\rrbracket_{M}(\sigma)=\mathrm{run}^{\vec{\kappa}}_{\mathrm{grid}}(\sigma)$. This is Lipton’s reduction (Lipton, 1975) as it applies to data-race-free GPU kernels (Adve and Hill, 1990; Collingbourne et al., 2013; Betts et al., 2012; Lustig et al., 2019); we rely on it at every level as metatheory, not as a Lean proof (Section 4.3). To discharge the obligation, the translator derives each footprint from the kernel’s addresses and generates the two lemmas of Obligation 1, with proofs, for every phase and pair of units (Appendix A.10); Lean checks them, an agent attempts any lemma whose proof fails, and a kernel with an unproved lemma is rejected. The condition is sufficient, not necessary: a benign race is rejected as readily as a harmful one (Section 5 reports one found in a production kernel), the price of never accepting a racy kernel.

**Stage 2: Verified flat-model segmentation.** The kernel’s _flat model_ $F_{K}=\mathrm{run}^{\vec{\kappa}}_{\mathrm{grid}}$ on $K$ follows the kernel line by line with a program counter. Built only from the pre-checked parts of Section 4.1 and the kernel’s text, it is trustworthy, and it is one semantics for every language, so CUDA and HIP are lowered to it at no cost in trust. It is not the proof’s view: it talks about single operations and registers where the Torch module talks about tensors, and a direct proof would unfold it operation by operation with no index to induct on. An agent therefore segments the flat model into a *segment-level model* $G_{K}$, a term of the grammar

$$
G::={} \mathrm{sem}_{t}(i)\mid G;G\mid\mathrm{for}\ j<n\ \mathrm{do}\ G(j)
$$

$$
\mid\mathrm{if}\ p\ \mathrm{then}\ G\ \mathrm{else}\ G,
$$

read as a partial function on states like $F_{K}$: runs of operations become a sequence, repeated runs one body $G(j)$ under an index, and a loop a $\mathrm{for}$ over its body. For the GEMM of Figure 2, the inner loop’s twelve program-counter cases of `ldmatrix` and `mma` become one body run four times, and the $K$-loop sixteen trips over it. $G_{K}$ calls the same $\mathrm{sem}_{t}$ as the flat model; only indexing and sequencing change, and a $\mathrm{for}$ can be treated by induction, one iteration at a time.

_Verifying the segmentation._ The segmentation was written by an agent, so by our own rule it is not trusted; the stage ends with a Lean-checked obligation.

###### Obligation 2 (Segmentation).

$\mathrm{SEG}(K)$: for every $\sigma$ with $\mathrm{In}_{I}(\sigma,x)$, $F_{K}(\sigma)=G_{K}(\sigma)$.

This is an equality of partial functions, both faulting or both reaching the same state, proved phase by phase by induction on the folded indices from the lemmas the translator prepared (Section 4.1). If the segmentation is wrong, $\mathrm{SEG}(K)$ fails, at no cost in trust.

_Proof loop._ An agent writes a proof, Lean checks it, and the errors go back to the agent; a proof passes only if it compiles without `sorry` and `#print axioms` shows only Lean’s standard axioms. When the attempts run out, a separate agent names the cause, a hard proof, a stuck agent, poorly chosen segments, or a wrong kernel, and the loop continues, restarts, redoes the segmentation, or returns the diagnosis to the kernel generator. This analysis only decides what to try next; whether a kernel is accepted, only Lean decides.

**Stage 3: Segment-wise verification loop.** The same loop now proves the segment-level model against the Torch semantics, the one place where the formalized module enters.

###### Obligation 3 (Segment-wise equivalence).

$\mathrm{EQ}(K,S)$: for every $x$ and $\sigma$ with $\mathrm{In}_{I}(\sigma,x)$, there is a $\sigma^{\prime}$ with $G_{K}(\sigma)=\sigma^{\prime}$ and $\mathrm{Out}_{I}(\sigma^{\prime})=\llbracket S\rrbracket(x)$.

Segment by segment, the agent shows what each phase and each $\mathrm{for}$ body leaves in the state, and induction carries it across the iterations. Together the obligations give Equation 1, the theorem of Figure 2(b): $\mathrm{EQ}(K,S)$ supplies $\sigma^{\prime}$ with $G_{K}(\sigma)=\sigma^{\prime}$ and $\mathrm{Out}_{I}(\sigma^{\prime})=\llbracket S\rrbracket(x)$, $\mathrm{SEG}(K)$ makes it $F_{K}(\sigma)=\sigma^{\prime}$, and Stage 1 makes that $\llbracket K\rrbracket_{M}(\sigma)=\sigma^{\prime}$.

**Statements.** The three stages prove a statement that no agent wrote, which is what the soundness claim rests on: a proof of the wrong statement proves nothing. Its premise and extractor are two definitions fixed once in $M$, applied to the task’s _signature_ and launch:

$$
\mathrm{In}_{I}:=\mathrm{Pre}_{M}(\mathit{sig},\mathit{launch}),\qquad\mathrm{Out}_{I}:=\mathrm{Ext}_{M}(\mathit{sig}).
$$

$\mathrm{Pre}_{M}$ places every input buffer under its layout, keeps buffers apart and aligned, binds every scalar and dimension, and fixes the launch geometry; $\mathrm{Ext}_{M}$ reads every output buffer under its layout. The signature has one entry per kernel argument, a buffer with its role, element type, shape, and strided layout, or a scalar or dimension bound to the specification or pinned; it is the list the task’s tests launch with, checked against the kernel’s entry point (Appendix A.8). The theorem quantifies over the kernel’s parameters (base addresses, strides, scalars), every state satisfying the premise, and every input, and the premise is proved satisfiable once for every signature, so no statement holds vacuously.

### 4.3 What We Still Trust

Trust cannot be removed completely. What LARK does is narrow it, from the whole kernel to a short, fixed list, and report the list with every result. A certificate is

$$
\mathcal{C}=(\Pi_{M},\Pi_{K},\vec{\kappa},\pi),\qquad\Pi_{K}=(\mathit{sig},\mathit{launch}),
$$

with the premises $\Pi=\Pi_{M}\cup\Pi_{K}$ of Section 3, the fuels $\vec{\kappa}$ the fold runs under (data, not premises: exhausting one is a fault the proof rules out), and a Lean-checked proof

$$
\pi\vdash\ \forall\vec{p}\,\sigma\,x.\ \mathrm{Pre}_{M}(\mathit{sig},\mathit{launch})(\vec{p},\sigma,x)\Rightarrow\mathrm{RF}(K)\ \wedge\\
\exists\sigma^{\prime}.\ \left(\mathrm{run}^{\vec{\kappa}}_{\mathrm{grid}}(\sigma)=\sigma^{\prime}\wedge\mathrm{Ext}_{M}(\mathit{sig})(\vec{p},\sigma^{\prime})=\llbracket S\rrbracket(x)\right),
$$

which with the reduction result of Section 4.2 is $K\equiv_{M,I}S$. The two parts of $\Pi$ differ in what they are and how they are trusted.

$\Pi_{M}$ is kernel-independent, the statement that $M$ is faithful to the hardware $\mathcal{H}$ of Section 3: the idealizations of $M$ (exact arithmetic as scope, the fold of Equation 2 with the reduction result of Section 4.2), $\mathrm{sem}$ as measured against the hardware, the Lean formalization of the Torch module, and Lean itself (full list in Appendix A.13). The Torch formalization is the one agent-written artifact no proof covers: it is written independently of kernels, auditable on its own, and tested ahead of time against the module.

$\Pi_{K}$ is kernel-specific and small: the signature and the launch, which come from the task, not from the kernel or an agent (Section 4.2). What remains to believe is that they describe the task, which the report states by quoting them.

Floating-point behavior lies outside $\Pi$: no bound $|K_{\mathrm{fp}}(x)-\llbracket S\rrbracket(x)|\leq\varepsilon$ is proved for the kernel $K_{\mathrm{fp}}$ as the hardware rounds it, and LARK claims nothing about rounding, overflow, or quantization; a GPU test against the Torch module answers that question, at a tolerance the report states beside the theorem.

Everything else is proved for the kernel at hand or guarded by refusal: $\mathrm{RF}(K)$; the absence of faults, convergence, and termination within the fuel, which together are $\llbracket K\rrbracket_{M}(\sigma){\downarrow}$; and $\mathrm{SEG}(K)$ and $\mathrm{EQ}(K,S)$. A theorem proved once in $M$ assembles these into $\pi$. Each run exports the certificate as a standalone Lean project that re-checks without LARK (Appendix A.12), with a _trusted-assumption report_: $\Pi_{M}$ as a fixed list of statements, $\Pi_{K}$ quoted, the refusals that applied, and the sites where a named constant was read as exact. Trust is placed only where the report says it is.

## 5 Experiments

Table 2: KernelCraft Level 1 results per target language and model: pass rate over the twelve tasks, and mean input and output tokens (millions) over the proven tasks, since a failed run spends to its budget. Per-task results in Appendix A.4.1.

| Target Lang. | Metric            | GLM 5.3 | GLM 5.3 Flash | DeepSeek V4.1 Flash | GPT-6 Luna |
| ------------ | ----------------- | ------- | ------------- | ------------------- | ---------- |
| PTX          | pass rate         | 83%     | 58%           | 25%                 | 25%        |
| PTX          | input tokens (M)  | 314.53  | 714.60        | 148.47              | 445.93     |
| PTX          | output tokens (M) | 8.05    | 10.54         | 1.93                | 3.26       |
| CUDA         | pass rate         | 75%     | 50%           | 25%                 | 25%        |
| CUDA         | input tokens (M)  | 280.49  | 626.53        | 80.45               | 476.20     |
| CUDA         | output tokens (M) | 6.18    | 9.09          | 1.12                | 3.42       |
| HIP          | pass rate         | 83%     | 50%           | 25%                 | 25%        |
| HIP          | input tokens (M)  | 312.21  | 773.96        | 156.15              | 289.17     |
| HIP          | output tokens (M) | 7.15    | 10.59         | 1.86                | 1.89       |

Table 3: KernelCraft Level 2 results on PTX: a check mark is a certificate; tokens are input and output tokens (millions), in parentheses for runs that failed or stopped at their budget and left out of the Total average.

| Model    | Metric           | FFN      | SwiGLU   | RoPE  | FlashAttn | GQA      | **Total** |
| -------- | ---------------- | -------- | -------- | ----- | --------- | -------- | --------- |
| Opus 5.5 | pass             | ✓        | ✓        | ✓     | ✓         | ✓        | 100%      |
| Opus 5.5 | input token (M)  | 78.20    | 66.60    | 15.50 | 172.50    | 203.90   | 107.34    |
| Opus 5.5 | output token (M) | 1.43     | 1.01     | 0.37  | 2.77      | 3.09     | 1.73      |
| GLM 5.3  | pass             | ✗        | ✗        | ✓     | ✗         | ✗        | 20%       |
| GLM 5.3  | input token (M)  | (459.60) | (512.30) | 71.90 | (214.10)  | (611.60) | 373.90    |
| GLM 5.3  | output token (M) | (9.13)   | (15.96)  | 2.70  | (4.49)    | (14.16)  | 9.29      |

We show that LARK verifies most of the kernels a generation harness writes, each model stopping at a fixed rung of proof difficulty (Section 5.1); that a certificate is robust, rejecting single-site mutants (Section 5.2); and that the method holds on production kernels, where it finds a real race (Section 5.3). Ablations of the failure analysis and the segmentation (Section 5.4) and the takeaways (Section 5.5) close the section.

**Setup.** We evaluate LARK on KernelCraft (Nie et al., 2026), a recent benchmark of GPU kernel-generation tasks, each with a Torch reference module and tests, which gives LARK its specifications and the tests their baseline: the twelve Level 1 tasks, single operators, on PTX, CUDA, and HIP; and five Level 2 tasks, fused operators (FFN, SwiGLU, RoPE, FlashAttention, GQA), on PTX (Table 6). To measure verification alone, one kernel is generated once and pinned for every task and language, and every model verifies the same kernel. The verification agents are four small models on Level 1 (GLM 5.3, GLM 5.3 Flash, DeepSeek V4.1 Flash, GPT-6 Luna) and Opus 5.5 on Level 2, with GLM 5.3, the strongest of the four, as the comparison. Each verification runs under a cap on dialogue rounds per proof step and a spending ceiling, both read off preliminary runs (Appendix A.2). **Metrics.** A verification passes when it ends in a certificate that Lean accepts with its standard axioms only, and the pass rate is the share of tasks that pass; cost is the input and output tokens of the verification. The numeric screen and the latency measurements use an H100 80GB for PTX and CUDA and an MI300X for HIP.

### 5.1 Verifying Generated Kernels: Difficulty Set by Proof Shape, Not Language

_The tasks form a ladder of proof difficulty, and each model climbs to a fixed height._ Table 2 gives the pass rates and token costs on Level 1 and Table 3 the results on Level 2 (per-task outcome details in Appendix A.4.1). On all three languages every model proves the elementwise kernels; the two GLM models also prove the row-wise normalizations (GLM 5.3 stops at its spending ceiling on LayerNorm on HIP); only GLM 5.3 proves the tensor-core and convolution kernels; no model proves DepthwiseConv, and BatchMatmul is proved only on HIP, where the pinned kernel runs one 64-lane wavefront per block instead of four warps; and only Opus 5.5 proves the fused Level 2 kernels (pass rate and cost against model size in Appendix A.4.6). Each step up adds a kind of obligation, an induction over a loop, a convergence fact at a cut, a fragment-layout lemma, and a model that cannot close one kind fails every kernel that needs it. The two kernels that stop every model on PTX and CUDA stop them on difficulty alone: no statement is false, no verdict blames the kernel, no construct is refused, and every model stops on the same proof, one warp’s tensor-core loop of 16 or 26 collective steps carried through the lane, warp, and block folds (Appendix A.4.5). Proof cost follows the same shape: over the 116 PTX and CUDA runs it correlates with the length of the compiled program (Spearman 0.61), while the length barely predicts the number of agent turns (0.17), a turn being one proof attempt and its Lean check, so a long kernel costs more per turn, not more attempts (Appendix A.4.4). Every failure is a proof that ran out of rounds or budget, and on PTX and CUDA the two equivalence proofs take over 90% of a run’s tokens (Appendix A.4.3).

_The target language matters less than the kernel, and the lower level is not the harder one._ Every model proves nearly the same set of kernels on PTX, CUDA, and HIP: the pass rates of a model differ by at most one task across the three languages, and the rung at which it stops is the same on each. The few cells that differ turn on the shape of the proof, not on the language. GEMV is the clearest case: the two GLM models prove it on PTX but not on CUDA, where the theorem is identical and every failure-analysis verdict was “theorem true, proof hard”, but the kernel compiles to ten segments with two block barriers inside the $K$-loop against one segment with one barrier on PTX, so the PTX proof is shorter (29 agent turns against 48 for GLM 5.3). The shorter proof does not come from a weaker kernel: the verified PTX kernels are faster than the CUDA ones on half of the Level 1 kernels and within 5% of them on the rest, and 1.8 times faster on GEMV (Appendix A.4.10).

### 5.2 Robustness: Rejecting Semantics-Breaking Mutants

To test that a certificate is robust, we mutate verified kernels and ask whether LARK can correctly reject them. Table 4 lists the five mutation rules and the results; each mutant is a verified kernel with one change, on ReLU, Softmax, and GEMM in CUDA, PTX, and HIP. We test one semantics-breaking mutant per applicable rule and kernel; ReLU has no barrier, so R3 applies only to Softmax and GEMM. All runs use GLM 5.3 with the numeric screen disabled.

Table 4: Mutation testing: per rule and target language, the mutants LARK rejects out of those tested. Every mutant is rejected; R3 has two mutants per language because ReLU has no barrier.

|        |            |                                                     | **Rejected / tested** |         |         |
| ------ | ---------- | --------------------------------------------------- | --------------------- | ------- | ------- |
| **ID** | **Rule**   | **Change**                                          | **CUDA**              | **PTX** | **HIP** |
| R1     | Arithmetic | One operator or immediate ($+$ for $-$, a constant) | 3/3                   | 3/3     | 3/3     |
| R2     | Load/store | One address, buffer, or stored value                | 3/3                   | 3/3     | 3/3     |
| R3     | Barrier    | One barrier removed or moved one statement          | 2/2                   | 2/2     | 2/2     |
| R4     | Register   | One variable or source register replaced at a use   | 3/3                   | 3/3     | 3/3     |
| R5     | Loop range | One loop bound, increment, or stride                | 3/3                   | 3/3     | 3/3     |
| Total  |            |                                                     | 14/14                 | 14/14   | 14/14   |

LARK rejects all 42 mutants: 11 at the translator’s static checks, 10 by a refuted race-freedom obligation, 18 by the failure analysis showing that the kernel computes a different function from the specification, and 3 by a statement Lean refuses because the mutant needs a premise the task’s signature does not give (Appendix A.4.11).

### 5.3 Verifying Production Kernels

Table 5: Verification of the ten production kernels (adapted as Appendix A.14 records), each in its library’s language (CUDA, except `vllm-awq-gemm` on PTX) by the model in its column. A check mark is a certificate; tokens are input and output tokens, in millions.

| Metric            | vllm-silu-and-mul        | vllm-rms-norm      | sglang-rmsnorm         | vllm-rotary-embedding | llmc-softmax-forward |
| ----------------- | ------------------------ | ------------------ | ---------------------- | --------------------- | -------------------- |
| model used        | GLM 5.3                  | GLM 5.3            | GLM 5.3                | GLM 5.3               | GLM 5.3              |
| verified          | ✓                        | ✓                  | ✓                      | ✓                     | ✗                    |
| input tokens (M)  | 192.90                   | 294.00             | 529.00                 | 152.80                | (0)                  |
| output tokens (M) | 4.56                     | 8.12               | 12.23                  | 4.44                  | (0)                  |
| Metric            | sglang-fused-add-rmsnorm | flashinfer-rmsnorm | vllm-fused-qknorm-rope | fam-flash-attn        | vllm-awq-gemm        |
| model used        | Opus 5.5                 | Opus 5.5           | Opus 5.5               | Opus 5.5              | Opus 5.5             |
| verified          | ✓                        | ✓                  | ✓                      | ✓                     | ✓                    |
| input tokens (M)  | 70.40                    | 62.50              | 146.20                 | 117.20                | 223.20               |
| output tokens (M) | 0.99                     | 1.19               | 1.87                   | 2.00                  | 2.86                 |

We further evaluate LARK on ten production kernels adapted from vLLM (Kwon et al., 2023), SGLang (Zheng et al., 2024), FlashInfer (Ye et al., 2025), llm.c (Karpathy, 2024), and flash-attention-minimal (Kim, 2024): _nine verify, and the tenth is rejected for a data race_ (Table 5). Each kernel enters the pipeline through small recorded rewrites, most of which reshape the code without changing what it computes; nine of the ten also carry a semantic _departure_, such as a 64-bit index read as 32 bits, and each theorem is about the kernel with its departures, all listed in Appendix A.14. The five with the simplest shapes, the rejected one among them, ran with GLM 5.3, the five that fuse stages or run several phases with Opus 5.5.

The rejected kernel shows what a certificate catches that random-input tests do not. `llmc_softmax_forward` reads, in its last pass, a neighbouring output cell that another thread of the same block writes in the same pass, with no barrier between. The value read is discarded, so the race is benign and no test sees it. The translator cannot derive the footprint of the store, so the obligation falls to the agent, which finds a counterexample instead, two threads of one block storing and loading the same cell of `out` in the same phase, confirmed by the independent second opinion. The kernel is rejected, since the obligation is over footprints, not over whether a value read is used (Appendix A.14).

### 5.4 Ablations: Failure Analysis and Segmentation

Two parts of LARK are heuristics outside the trust boundary, and the runs show that both earn their place. The failure analysis, an analyst that names a cause after a failed round, a falsity probe, and an independent second analyst, only chooses what the loop tries next. _It is cheap, and it never cut off a proof that was going to succeed._ Over the Level 1 runs on PTX and CUDA, the Level 2 runs, and the production kernels (Appendix A.4.9), the analysis costs 0.7% to 4.7% of a model’s input tokens and ended ten dialogues before their ceiling, and in the preliminary runs, where it ran without acting, no proof closed after the point where it would have stopped. It is fallible: it called a correct kernel buggy three times, each refuted by the second analyst; in all, the second analyst disputed eleven of the twenty stopping verdicts it reviewed. None of this touches soundness, since a wrong verdict can only end a run early.

_On a complicated kernel the segmentation saves more than its own equivalence proof costs._ We conducted an ablation that proves the specification directly against the flat model, with no segmentation and no first equivalence, on FlashAttention on PTX with Opus 5.5. The direct proof closed at 220M input tokens over 20 turns, against 120M over 11 for the second equivalence with the segmentation; with the 49M tokens of the segmentation and its equivalence counted, the direct run still used 29% more and crossed a ceiling the default run finished under, because without segments the agent re-proves the same loop body at every program counter (Appendix A.4.8).

### 5.5 Discussion

The experiments point to three properties of the framework.

**1) Automated formal verification keeps pace with generation.** GLM 5.3 certifies 10 of the 12 Level-1 kernels on PTX and on HIP (9 on CUDA) and Opus 5.5 every Level-2 kernel with no human in the loop, which shows that agentic formal verification of GPU kernels is feasible, and the cost per proof falls as the models improve.

**2) A robust pipeline with soundness guaranteed.** Lean supplies the soundness: a certificate exists only when every obligation is proved, so no agent can talk its way to one. LARK is also robust in practice: wrong segmentations and wrong analyst verdicts ended as failed proofs, semantics-breaking mutants are rejected (Section 5.2), and the one production kernel with a race was rejected while the nine correct ones were certified (Section 5.3).

**3) A narrowed trust boundary.** What a certificate rests on is independent of the kernel: the machine model, the operation semantics measured against the hardware, and the premise and extractor definitions are fixed and checked offline, before any kernel is seen, the specification is formalized once per task and tested, and everything about the kernel itself is proved. LARK is thus a step toward verifiable code generation in the agentic era: the generator stays untrusted, agents write the proofs, and the certificates are sound.

## 6 Related Work

Kernel generators and benchmarks (Ouyang et al., 2025; Baronio et al., 2026; Nie et al., 2026; Ye et al., 2026) judge a kernel correct when its outputs match a reference on test inputs, a check that generated kernels have been shown to exploit (Lange et al., 2025; Woo et al., 2025). Stricter tests (Sarkar, 2026; Shah and Shrestha, 2026) catch more errors, but on every untested input the kernel’s correctness is still assumed. Earlier formal tools either prove only race freedom (Betts et al., 2012) or rely on human proofs for each program (Ferrell et al., 2019; Goel et al., 2026).

Two recent verifiers have been applied to LLM-generated kernels. Volta (Driscoll et al., 2026) decides equivalence between a PTX kernel and a reference PTX kernel over the reals. Its specification is thus itself a low-level kernel that must be correct, its decision procedure is not mechanically verified, and its evaluation checks only the first pair of thread blocks, which covers the full grid only if every block behaves alike. ProofWright (Chatterjee et al., 2026) has LLM agents annotate CUDA kernels for the VerCors verifier (Armborst et al., 2024), which proves memory and thread safety, but proves equivalence only for element-wise kernels with one output per thread, relying on manual preprocessing of kernels and hand-checked LLM annotations.

In both systems, what must be trusted includes assumptions about, or manual work on, the kernel itself. LARK’s trust boundary is instead fixed before any kernel is seen: for each kernel, it proves in Lean equivalence to the task’s Torch module under exact arithmetic, together with race freedom, absence of faults, and termination, or rejects the kernel. Appendix A.1 discusses further related work.

## 7 Conclusion

We propose LARK, a framework that verifies LLM-generated GPU kernels against their Torch specifications in Lean, with the trust boundary moved off the kernel. It gives generated code the check it lacked: one that keeps pace with generation and means something when it passes. The machine model and the operation semantics are fixed and checked once per target language; everything about the kernel, race freedom above all, is proved per kernel or the kernel is rejected; and agents may write the segmentations and the proofs because Lean checks every line, so a wrong agent output is a failed proof, never a wrong theorem. GLM 5.3 certifies 10 of the 12 Level-1 kernels and Opus 5.5 all five fused Level-2 kernels, and nine of ten adapted production kernels verify. The tenth, a softmax kernel from llm.c, is rejected for a real data race present in the shipped code, a bug invisible to input–output testing because the racing value is discarded, which LARK located from the code alone.

### Limitations

LARK’s guarantee is bounded in three ways. Arithmetic is idealized: floats and integers are exact, $+\infty$ and NaN are faults, and the theorem says nothing about rounding, overflow, accumulation order, or the precision of approximate instructions; floating-point behavior is tested, not proved (Section 4.3). Concurrency is phase-structured: blocks that communicate within a phase, benign races, and warps that halt early are rejected. The operation set is the pinned tables: asynchronous operations (TMA, `wgmma`, `mbarrier`), atomics, partial masks, bf16, 8-bit types, non-polynomial addresses, and multi-dimensional blocks are refused (Appendix A.9). None of these changes the method; each costs a pinned definition or a lemma emitter, and retargeting to a new language is manual (Appendix A.6).

## References

- Adve and Hill (1990) S. V. Adve and M. D. Hill Weak ordering—a new definition. In Proceedings of the 17th Annual International Symposium on Computer Architecture, ISCA ’90, New York, NY, USA, pp. 2–14. External Links:
- Ammanamanchi et al. (2026) P. S. Ammanamanchi, S. Bhat, and S. Biderman Faults in our formal benchmarking: dataset defects and evaluation failures in Lean theorem proving. In Proceedings of the 43rd International Conference on Machine Learning, PMLR, Vol. 306, pp. 2431–2462.
- Armborst et al. (2024) L. Armborst, P. Bos, L. B. van den Haak, M. Huisman, R. Rubbens, Ö. Şakar, and P. Tasche The vercors verifier: a progress report. In International Conference on Computer Aided Verification, pp. 3–18.
- Armstrong et al. (2019) A. Armstrong, T. Bauereiss, B. Campbell, A. Reid, K. E. Gray, R. M. Norton, P. Mundkur, M. Wassell, J. French, C. Pulte, S. Flur, I. Stark, N. Krishnaswami, and P. Sewell ISA semantics for armv8-a, risc-v, and cheri-mips. Proc. ACM Program. Lang. 3 (POPL). External Links:
- Banerjee et al. (2026) D. Banerjee, O. Bouissou, and S. Zetzsche DafnyPro: llm-assisted automated verification for dafny programs. arXiv preprint arXiv:2601.05385.
- Baronio et al. (2026) C. Baronio, P. Marsella, B. Pan, S. Guo, and S. Alberti Kevin: multi-turn rl for generating cuda kernels. In International Conference on Learning Representations, Vol. 2026, pp. 83418–83452.
- Beel et al. (2025) J. Beel, M. Kan, and M. Baumgart Evaluating sakana’s ai scientist: bold claims, mixed results, and a promising future?. SIGIR Forum 59 (1), pp. 1–20. External Links:
- Betts et al. (2012) A. Betts, N. Chong, A. Donaldson, S. Qadeer, and P. Thomson GPUVerify: a verifier for gpu kernels. In Proceedings of the ACM International Conference on Object Oriented Programming Systems Languages and Applications, OOPSLA ’12, New York, NY, USA, pp. 113–132. External Links:
- Chatterjee et al. (2026) B. Chatterjee, D. Zagieboylo, S. Damani, S. Hari, and C. Kozyrakis ProofWright: towards agentic formal verification of cuda. External Links:
- Collingbourne et al. (2013) P. Collingbourne, A. F. Donaldson, J. Ketema, and S. Qadeer Interleaving and lock-step semantics for analysis and verification of gpu kernels. In European Symposium on Programming, External Links:
- Dao et al. (2022) T. Dao, D. Fu, S. Ermon, A. Rudra, and C. Ré FlashAttention: fast and memory-efficient exact attention with io-awareness. In Advances in Neural Information Processing Systems, S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh (Eds.), Vol. 35, pp. 16344–16359. External Links:
- Driscoll et al. (2026) B. Driscoll, K. Dubey, A. Wei, N. Kayal, R. Sharma, and A. Aiken Equivalence checking of ML GPU kernels. Proc. ACM Program. Lang. 10 (OOPSLA2).
- Feng et al. (2026) Y. Feng, D. Kafle, V. Gladshtein, V. Kurin, G. Pîrlea, Q. Zhao, P. Müller, and I. Sergey Certified program synthesis with a multi-modal verifier. External Links:
- Ferrell et al. (2019) B. Ferrell, J. Duan, and K. W. Hamlen CUDA au coq: a framework for machine-validating gpu assembly programs. In 2019 Design, Automation & Test in Europe Conference & Exhibition (DATE), Vol. , pp. 474–479. External Links:
- Goel et al. (2026) S. Goel, A. Keizer, Siddharth, Y. Peng, K. Morrison, N. Wetzler, L. de Moura, N. Ebeid, J. Lee, A. Letson, L. Cicolini, S. Kong, and dependabot[bot] Leanprover/LNSym. Note: https://github.com/leanprover/LNSym External Links:
- Karpathy (2024) A. Karpathy llm.c: LLM training in simple, raw C/CUDA. Note: `https://github.com/karpathy/llm.c`GitHub repository
- Kim (2024) P. Kim Flash-attention-minimal: flash attention in $\sim$100 lines of CUDA. Note: `https://github.com/tspeterkim/flash-attention-minimal`GitHub repository
- Klein et al. (2010) G. Klein, J. Andronick, K. Elphinstone, G. Heiser, D. Cock, P. Derrin, D. Elkaduwe, K. Engelhardt, R. Kolanski, M. Norrish, T. Sewell, H. Tuch, and S. Winwood SeL4: formal verification of an operating-system kernel. Commun. ACM 53 (6), pp. 107–115. External Links:
- Kwon et al. (2023) W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica Efficient memory management for large language model serving with pagedattention. In Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles,
- Lange et al. (2025) R. T. Lange, Q. Sun, A. Prasad, M. Faldor, Y. Tang, and D. Ha Towards robust agentic cuda kernel benchmarking, verification, and optimization. External Links:
- Leroy (2009) X. Leroy Formal verification of a realistic compiler. Commun. ACM 52 (7), pp. 107–115. External Links:
- Lipton (1975) R. J. Lipton Reduction: a method of proving properties of parallel programs. Commun. ACM 18 (12), pp. 717–721. External Links:
- Lopes et al. (2021) N. P. Lopes, J. Lee, C. Hur, Z. Liu, and J. Regehr Alive2: bounded translation validation for llvm. In Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation, PLDI 2021, New York, NY, USA, pp. 65–79. External Links:
- Lustig et al. (2019) D. Lustig, S. Sahasrabuddhe, and O. Giroux A formal analysis of the nvidia ptx memory consistency model. In Proceedings of the Twenty-Fourth International Conference on Architectural Support for Programming Languages and Operating Systems, ASPLOS ’19, New York, NY, USA, pp. 257–270. External Links:
- Moura and Ullrich (2021) L. d. Moura and S. Ullrich The lean 4 theorem prover and programming language. In Automated Deduction – CADE 28: 28th International Conference on Automated Deduction, Virtual Event, July 12–15, 2021, Proceedings, Berlin, Heidelberg, pp. 625–635. External Links:
- Necula (2000) G. C. Necula Translation validation for an optimizing compiler. In Proceedings of the ACM SIGPLAN 2000 Conference on Programming Language Design and Implementation, PLDI ’00, New York, NY, USA, pp. 83–94. External Links:
- Nie et al. (2026) J. Nie, H. Wu, Y. Lai, Z. Cao, C. Zhang, B. Lou, E. Wang, J. Cheng, T. M. Jones, R. Mullins, R. Antonova, and Y. Zhao KernelCraft: benchmarking for agentic close-to-metal kernel generation on emerging hardware. External Links:
- Ouyang et al. (2025) A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Ré, and A. Mirhoseini KernelBench: can llms write efficient gpu kernels?. In Proceedings of the 42nd International Conference on Machine Learning, ICML’25.
- Pnueli et al. (1998) A. Pnueli, M. Siegel, and E. Singerman Translation validation. In Proceedings of the 4th International Conference on Tools and Algorithms for Construction and Analysis of Systems, TACAS ’98, Berlin, Heidelberg, pp. 151–166. External Links:
- Pouchet et al. (2024) L. Pouchet, E. Tucker, N. Zhang, H. Chen, D. Pal, G. Rodríguez, and Z. Zhang Formal verification of source-to-source transformations for hls. In Proceedings of the 2024 ACM/SIGDA International Symposium on Field Programmable Gate Arrays, pp. 97–107.
- Sarkar (2026) D. Sarkar The correctness illusion in llm-generated gpu kernels. External Links:
- Shah and Shrestha (2026) R. Shah and R. Shrestha A contract-grade verifier for llm-generated gpu kernels, and a native blackwell backward for the gated-linear-recurrence family. External Links:
- Tillet et al. (2019) P. Tillet, H. T. Kung, and D. Cox Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages, MAPL 2019, New York, NY, USA, pp. 10–19. External Links:
- Woo et al. (2025) J. Woo, S. Zhu, A. Nie, Z. Jia, Y. Wang, and Y. Park Tritonrl: training llms to think and code triton without cheating. arXiv preprint arXiv:2510.17891.
- Wu et al. (2026) H. Wu, A. Kerr, Junkai-Wu, drazi, A. SHIVAM, Y. Zhai, reed, D. Merrill, J. Kosaian, Q. Yuhang, A. Hassani, F. Han, Miller, L. Zheng, V. Thakkar, dan_the_3rd, M. Nicely, G. M. (gregjm), T. Dao, A. Belevich, C. Sigg, M. Ananth, masahi, zky, Lain, K. Zhong, A. Akhundov, D. Blasig, Johnson, and L. Mao NVIDIA/cutlass. Note: https://github.com/NVIDIA/cutlass External Links:
- Xiao et al. (2022) D. Xiao, Z. LIU, Y. Yuan, Q. Pang, and S. Wang Metamorphic testing of deep learning compilers. Proc. ACM Meas. Anal. Comput. Syst. 6 (1). External Links:
- Ye et al. (2025) Z. Ye, L. Chen, R. Lai, W. Lin, Y. Zhang, S. Wang, T. Chen, B. Kasikci, V. Grover, A. Krishnamurthy, and L. Ceze FlashInfer: efficient and customizable attention engine for llm inference serving. External Links:
- Ye et al. (2026) Z. Ye, Y. Huang, H. Jin, B. Hou, J. Shao, Z. Yu, J. Chen, M. Cowan, S. Cao, S. Xing, H. Chen, V. Grover, T. Chen, and L. Ceze CAKE: compiler-agent co-design for frontier kernel evolution. External Links:
- Zheng et al. (2024) L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng SGLang: efficient execution of structured language model programs. In Proceedings of the 38th International Conference on Neural Information Processing Systems, NIPS ’24, Red Hook, NY, USA. External Links:

## Appendix A Appendix

### A.1 Related Works

##### Kernel generation and test-based checking.

Existing LLM kernel generation across target languages, from CUDA to close-to-metal assembly (Ouyang et al., 2025; Baronio et al., 2026; Nie et al., 2026; Ye et al., 2026), checks correctness by comparing a kernel’s outputs with a reference implementation on sampled inputs. Such testing has proved unreliable: kernels that pass KernelBench’s checks have achieved fake speedups of $50$–$120\times$ by exploiting the evaluation harness, and excluding the affected tasks reduces the reported aggregate speedup from $3.13\times$ to $1.49\times$ (Lange et al., 2025). Reward hacking is likewise a central obstacle for generators trained with reinforcement learning (Woo et al., 2025). Stricter test suites, contract-based checks, and metamorphic testing (Sarkar, 2026; Shah and Shrestha, 2026; Xiao et al., 2022) catch more errors, but their results remain empirical: a kernel that passes them has been checked only on the inputs that were tried, and its correctness on every other input is assumed. The kernel therefore remains inside the trust boundary.

##### Formal verification and equivalence checking.

Translation validation (Pnueli et al., 1998; Necula, 2000; Lopes et al., 2021), equivalence checking of program transformations (Pouchet et al., 2024), and verified compilers (Leroy, 2009) relate a program to the source from which it was derived. These techniques do not apply directly to LLM-generated kernels, which have no such source and are specified only by a high-level module in a different language. Interactive proofs against a formal ISA semantics (Ferrell et al., 2019; Goel et al., 2026) exclude the kernel from the trust boundary, but require substantial manual effort for each program. Conversely, GPUVerify (Betts et al., 2012) is fully automatic but establishes only the absence of data races and barrier divergence; since it does not relate a kernel to its specification, the kernel’s functional behavior remains within the trust boundary. LARK combines both properties: it is automatic, treats race freedom as one proof obligation among several, and additionally proves that the kernel is equivalent to its specification.

##### LLM-driven proving and its failure modes.

LLM agents can now write machine-checked proofs (Feng et al., 2026). A checked proof, however, is only as trustworthy as the statement it proves, and statements are where errors concentrate: audits of Lean benchmarks find missing hypotheses, simplified problems, and vacuous theorems (Ammanamanchi et al., 2026), and models asked to annotate a program for verification have been observed to modify the program instead (Banerjee et al., 2026). When the agent that writes the proof also writes the statement, the statement lies inside the trust boundary, and so does the agent. LARK keeps agents out of the per-kernel trust boundary: the theorem is fixed by the task before the kernel is seen, and Lean checks every proof an agent writes, so an agent’s error about the kernel can only cause a proof to fail, never a certificate for the wrong theorem. The one agent-written artifact that remains trusted, the specification formalization, is per task, tested, and reported as such (Section 4.3).

##### Formal verification of LLM-generated GPU kernels.

Two recent verifiers have been applied to LLM-generated kernels. Volta (Driscoll et al., 2026), a general equivalence checker, uses symbolic execution to decide equivalence between a PTX kernel and a reference PTX kernel over the reals. Its specification is thus itself a low-level kernel that must be correct, its decision procedure is not mechanically verified, and its evaluation checks only the first pair of thread blocks, which covers the full grid only if every block behaves alike. ProofWright (Chatterjee et al., 2026) has LLM agents annotate CUDA kernels for the deductive verifier VerCors (Armborst et al., 2024), which proves memory and thread safety, but proves equivalence only for element-wise kernels with one output per thread, relying on manual preprocessing of each kernel and hand-checked LLM annotations. LARK instead checks the kernel against the task’s Torch module, fixes its trust boundary before any kernel is seen, and proves in Lean equivalence under exact arithmetic, together with race freedom, absence of faults, and termination, or rejects the kernel.

### A.2 Experiment Setup Details

Table 6 lists the evaluated tasks by KernelCraft level, Table 7 the round caps and spending ceilings per model, and Table 8 the kernels by the highest cut level of their phase structure.

Table 6: The evaluated KernelCraft tasks by level.

| **KernelCraft Level**         | **Tasks**                                                                                                                      |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Level 1: Primitive Operations | `silu`, `relu`, `gelu`, `softmax`, `layernorm`, `rmsnorm`, `gemv`, `gemm`, `batchmatmul`, `linear`, `conv2d`, `depthwise_conv` |
| Level 2: Composite Operations | `rope`, `ffn`, `swiglu`, `flash_attn`, `gqa`                                                                                   |

Table 7: Per-verification budgets by model and task group: the cap on dialogue rounds per proof step (`--max-auto-tries`) and the spending ceiling (`--max-usd`). The round caps were read off preliminary runs in which the failure analyst always answered CONTINUE (GEMM on PTX with DeepSeek V4.1 Flash and GLM 5.3, GQA on PTX with Opus 5.5): the cap is the round of the last proof closure at the 75th to 90th percentile, plus one. The ceiling is the dollar amount at which a run was stopped; it is given for reference only.

|           |                                                                                                                                | **Rounds / ceiling ($)** |            |               |          |          |
| --------- | ------------------------------------------------------------------------------------------------------------------------------ | ------------------------ | ---------- | ------------- | -------- | -------- |
| **Group** | **Workloads**                                                                                                                  | DeepSeek V4.1 Flash      | GPT-6 Luna | GLM 5.3 Flash | GLM 5.3  | Opus 5.5 |
| L1        | `relu`, `silu`, `gelu`, `softmax`, `layernorm`, `rmsnorm`, `gemv`, `gemm`, `linear`, `batchmatmul`, `conv2d`, `depthwise_conv` | 16 / 50                  | 16 / 50    | 16 / 75       | 8 / 100  | —        |
| L2        | `rope`                                                                                                                         | —                        | —          | —             | 16 / 100 | 10 / 100 |
|           | `ffn`, `swiglu`, `flash_attn`, `gqa`                                                                                           | —                        | —          | —             | 16 / 100 | 10 / 200 |
| Library   | `vllm_silu_and_mul`, `sglang_rmsnorm`, `vllm_rms_norm`, `vllm_rotary_embedding`                                                | —                        | —          | —             | 8 / 100  | —        |
|           | `llmc_softmax_forward`, `sglang_fused_add_rmsnorm`, `flashinfer_rmsnorm`, `vllm_fused_qknorm_rope`                             | —                        | —          | —             | —        | 10 / 100 |
|           | `fam_flash_attn`, `vllm_awq_gemm`                                                                                              | —                        | —          | —             | —        | 10 / 200 |

Table 8: The evaluation kernels by the highest cut level of their phase structure (Section 4.1): the 17 kernels of the core set (KernelCraft Levels 1 and 2) and the 10 production kernels. A kernel with no cut runs as one phase; a warp-collective operation alone does not add a level.

| **Highest cut** | **Core set**                                                                                                      | **Library kernels**                                                                                                                            |
| --------------- | ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| None            | `relu`, `silu`, `gelu`, `conv2d`, `rope`                                                                          | `vllm_silu_and_mul`, `vllm_rotary_embedding`                                                                                                   |
| Warp            | —                                                                                                                 | `vllm_fused_qknorm_rope`                                                                                                                       |
| Block           | `softmax`, `layernorm`, `rmsnorm`, `gemv`, `gemm`, `linear`, `batchmatmul`, `depthwise_conv`, `flash_attn`, `gqa` | `sglang_rmsnorm`, `vllm_rms_norm`, `flashinfer_rmsnorm`, `sglang_fused_add_rmsnorm`, `llmc_softmax_forward`, `fam_flash_attn`, `vllm_awq_gemm` |
| Grid            | `ffn`, `swiglu`                                                                                                   | —                                                                                                                                              |

##### Preliminary runs.

The round caps of Table 7 were read off preliminary verify-only runs in which every failed round continued the same dialogue, under a cap of 15 rounds, while the failure analyst still ran and recorded what the normal gate would have done. A round _closes an obligation_ when the agent’s proof of that round discharges one of the open lemmas or goals of the equivalence, and the rule is a high percentile of the last closing round, plus one round of margin. DeepSeek V4.1 Flash ran GEMM on PTX eight times, none proving the first equivalence, with last closing rounds at 1, 5, 8, 10, 11, 12, 23, and 23; the 75th percentile gives a cap of 16, which GPT-6 Luna and GLM 5.3 Flash, without preliminary runs of their own, take by decision. GLM 5.3 ran GEMM on PTX three times and proved both equivalences each time, with last closing rounds 1, 1, and 3 for the first and 5, 7, and 6 for the second, a cap of 8. Opus 5.5 ran GQA on PTX once and closed the second equivalence in round 9, a cap of 10. The spending ceilings are the amounts at which these runs were stopped. None of these runs is an evaluation cell.

Table 9 gives the configuration of each evaluated task in the notation of KernelCraft; every task runs at the largest of the benchmark’s five configurations.

Table 9: Configuration of each evaluated task, in the notation of KernelCraft (Nie et al., 2026): every task runs at the largest of the benchmark’s five configurations, and all tensors are FP16. $n$ = number of elements (input tokens), $M,K,N$ = matrix dimensions, $b$ = batch size, $h_{\mathrm{in}},h_{\mathrm{out}}$ = input and output features, $h$ = hidden size, $h_{i}$ = intermediate size, $s$ = sequence length, $n_{h}$ = attention heads, $n_{kv}$ = key-value heads, $d_{\mathrm{head}}$ = head dimension, $H$ = spatial size (height $=$ width), $c_{\mathrm{in}},c_{\mathrm{out}}$ = input and output channels, $c$ = channels, $k$ = kernel size.

| **Task (parameters)**                           | **Configuration** |
| ----------------------------------------------- | ----------------- |
| _Level 1_                                       |                   |
| SiLU, ReLU, GELU $(n)$                          | $(16384)$         |
| Softmax, LayerNorm, RMSNorm $(n)$               | $(16384)$         |
| GEMV $(M,N)$                                    | $(512,1024)$      |
| GEMM $(M,K,N)$                                  | $(64,256,512)$    |
| BatchMatmul $(b,M,K,N)$                         | $(32,64,256,512)$ |
| Linear $(n,h_{\mathrm{in}},h_{\mathrm{out}})$   | $(64,256,512)$    |
| Conv2D $(H,c_{\mathrm{in}},c_{\mathrm{out}},k)$ | $(8,32,8,3)$      |
| DepthwiseConv $(H,c,k)$                         | $(16,32,5)$       |
| _Level 2_                                       |                   |
| FFN, SwiGLU $(n,h,h_{i})$                       | $(64,256,1024)$   |
| RoPE $(s,d_{\mathrm{head}})$                    | $(256,128)$       |
| FlashAttention $(s,h)$                          | $(128,256)$       |
| GQA $(s,h,n_{h},n_{kv})$                        | $(128,512,8,2)$   |

### A.3 Experiment Configuration

Table 10: Configuration of the verification runs, per model. Every run passes `--verify-only`, so the kernel is the registry’s pinned program for its task and language and the generation flags are unused. “default” means the flag is not passed. Round caps and spending ceilings are per verification of one kernel; the ceilings are in dollars because they are what the runs were stopped at, and their derivation from the preliminary runs is in Table 7. The last column says what each flag controls; the settings shared by every run are listed below the per-model rows.

| **Flag**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | **DeepSeek V4.1 Flash**    | **GPT-6 Luna**    | **GLM 5.3 Flash** | **GLM 5.3**                           | **Opus 5.5**                | **What it controls**                                  |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | ----------------- | ----------------- | ------------------------------------- | --------------------------- | ----------------------------------------------------- |
| `--model`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | `deepseek-v4.1-flash-1017` | `gpt-6-luna`      | `glm-5.3-flash`   | `glm-5.3`                             | `opus-5.5`                  | Model of the verification agents                      |
| `--isa`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | PTX, CUDA, HIP             | PTX, CUDA, HIP    | PTX, CUDA, HIP    | L1: all three; L2: PTX; library: CUDA | L2: PTX; library: CUDA, PTX | Target language of the run                            |
| `--kernel`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | L1                         | L1                | L1                | L1, L2, production libraries          | L2, production libraries    | Task verified (Table 6)                               |
| `--backward-effort`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | `xhigh`                    | `xhigh`           | default           | default                               | `xhigh`                     | Reasoning effort of every verification agent          |
| `--proof-effort`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | `xhigh`                    | `xhigh`           | default (`max`)   | default (`max`)                       | `xhigh`                     | Effort of the two proof agents                        |
| `--other-effort`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | default (`xhigh`)          | default (`xhigh`) | default (`high`)  | default (`high`)                      | default (`xhigh`)           | Effort of the statement, review, and diagnosis agents |
| `--max-auto-tries`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 16                         | 16                | 16                | 8 (L1, library); 16 (L2)              | 10                          | Round cap per proof                                   |
| `--max-usd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 50                         | 50                | 75                | 100                                   | 100 or 200 by task          | Spending ceiling per verification                     |
| **Shared by every run.** `--ask-on-max-usd` on (stop at the ceiling rather than continue); `--repeats` 2 (pipeline restarts allowed); `--translation-attempts` 10 (attempts per segmentation or statement step); `--proof-attempts` 10 (attempts per proof step); `--check-attempts` 3 (attempts per review); `--diagnosis-attempts` 3 (attempts per failure analysis); `--lean-timeout` 150 s (time limit per Lean check); `--max-lean-tool-calls` 40 (Lean checks per agent turn); `--numeric-trials` 6 and `--numeric-probes` 4 (random inputs of the numeric screen); all static translator checks on; `--racefree-fallback` on (the agent proves race freedom where no lemma is generated); `--flat-model` off (direct proof without segmentation, ablation only). |                            |                   |                   |                                       |                             |                                                       |

Experiment configurations are detailed in Table 10.

### A.4 Additional Results

Unless a subsection says otherwise, the analyses below are over the PTX and CUDA runs; the HIP runs enter only the per-task table and the latency measurements.

#### A.4.1 Per-Task Results on Level 1

Table 11 gives, for every model, language, and task, the outcome and the input and output tokens of the verification. A run ends “pass” with a certificate, “budget” at its spending ceiling, and “fail” when the agent gave up or the round cap was hit.

Table 11: Verification of the twelve KernelCraft GPU Level 1 tasks, per model and target language. A run ends “pass” with a certificate, “budget” at its spending ceiling, or “fail” at its round cap or by an agent failure. Tokens are input and output tokens of the verification, in millions; the “Total” column gives the pass rate and the average tokens over the proven kernels. A count in parentheses belongs to a run that did not prove its kernel, reflects the budget it was given rather than the cost of a proof, and is left out of the average.

| Model               | Target Lang. | Metric            | ReLU   | SiLU   | GELU   | Softmax   | LayerNorm | RMSNorm   | GEMV      | GEMM      | Linear    | BatchMatmul | Conv2D    | DepthwiseConv | **Total** |
| ------------------- | ------------ | ----------------- | ------ | ------ | ------ | --------- | --------- | --------- | --------- | --------- | --------- | ----------- | --------- | ------------- | --------- |
| GLM 5.3             | CUDA         | pass/fail/budget  | pass   | pass   | pass   | pass      | pass      | pass      | budget    | pass      | pass      | budget      | pass      | budget        | 75%       |
| GLM 5.3             |              | input tokens (M)  | 44.67  | 61.61  | 87.60  | 332.71    | 291.45    | 481.23    | (700.51)  | 389.51    | 430.82    | (549.06)    | 404.79    | (562.16)      | 280.49    |
| GLM 5.3             |              | output tokens (M) | 1.78   | 1.78   | 2.38   | 7.97      | 6.32      | 5.93      | (15.60)   | 8.95      | 11.25     | (13.53)     | 9.23      | (13.47)       | 6.18      |
| GLM 5.3             | PTX          | pass/fail/budget  | pass   | pass   | pass   | pass      | pass      | pass      | pass      | pass      | pass      | budget      | pass      | budget        | 83%       |
| GLM 5.3             |              | input tokens (M)  | 119.20 | 77.30  | 56.50  | 391.20    | 483.20    | 288.60    | 481.00    | 277.70    | 508.70    | (752.70)    | 461.90    | (616.80)      | 314.53    |
| GLM 5.3             |              | output tokens (M) | 2.66   | 2.77   | 1.91   | 10.63     | 11.50     | 6.68      | 13.79     | 8.09      | 10.54     | (15.33)     | 11.94     | (15.93)       | 8.05      |
| GLM 5.3             | HIP          | pass/fail/budget  | pass   | pass   | pass   | pass      | budget    | pass      | pass      | pass      | pass      | pass        | pass      | budget        | 83%       |
| GLM 5.3             |              | input tokens (M)  | 158.84 | 83.79  | 99.16  | 229.01    | (692.63)  | 231.08    | 576.31    | 422.98    | 414.93    | 455.50      | 450.52    | (581.50)      | 312.21    |
| GLM 5.3             |              | output tokens (M) | 4.33   | 2.53   | 4.62   | 6.45      | (17.44)   | 7.93      | 12.31     | 11.22     | 9.54      | 9.93        | 2.66      | (15.53)       | 7.15      |
| GLM 5.3 Flash       | CUDA         | pass/fail/budget  | pass   | pass   | pass   | pass      | pass      | pass      | budget    | budget    | budget    | budget      | budget    | fail          | 50%       |
| GLM 5.3 Flash       |              | input tokens (M)  | 221.00 | 281.60 | 248.70 | 669.40    | 457.40    | 1881.10   | (1981.50) | (2052.50) | (1901.70) | (2036.30)   | (1811.90) | (1366.40)     | 626.53    |
| GLM 5.3 Flash       |              | output tokens (M) | 3.13   | 5.10   | 4.74   | 10.09     | 6.99      | 24.48     | (24.19)   | (25.26)   | (23.66)   | (27.72)     | (23.01)   | (20.11)       | 9.09      |
| GLM 5.3 Flash       | PTX          | pass/fail/budget  | pass   | pass   | pass   | pass      | pass      | pass      | pass      | fail      | fail      | budget      | fail      | budget        | 58%       |
| GLM 5.3 Flash       |              | input tokens (M)  | 184.70 | 260.80 | 231.10 | 792.90    | 1455.90   | 1219.50   | 857.30    | (1408.60) | (1486.40) | (1974.40)   | (1531.10) | (1891.60)     | 714.60    |
| GLM 5.3 Flash       |              | output tokens (M) | 3.14   | 4.05   | 3.51   | 11.91     | 20.94     | 16.38     | 13.85     | (15.64)   | (21.43)   | (30.21)     | (25.58)   | (24.16)       | 10.54     |
| GLM 5.3 Flash       | HIP          | pass/fail/budget  | pass   | pass   | pass   | pass      | pass      | pass      | budget    | budget    | budget    | budget      | budget    | budget        | 50%       |
| GLM 5.3 Flash       |              | input tokens (M)  | 240.88 | 271.10 | 292.31 | 841.58    | 990.15    | 2007.71   | (1019.44) | (1638.08) | (1880.69) | (1783.35)   | (1477.32) | (1871.22)     | 773.96    |
| GLM 5.3 Flash       |              | output tokens (M) | 3.41   | 4.55   | 4.08   | 12.04     | 14.31     | 25.13     | (15.53)   | (15.42)   | (20.43)   | (29.31)     | (23.78)   | (19.54)       | 10.59     |
| DeepSeek V4.1 Flash | CUDA         | pass/fail/budget  | pass   | pass   | pass   | fail      | fail      | fail      | fail      | fail      | fail      | fail        | fail      | fail          | 25%       |
| DeepSeek V4.1 Flash |              | input tokens (M)  | 95.39  | 66.84  | 79.12  | (458.90)  | (780.60)  | (711.59)  | (528.54)  | (706.41)  | (744.72)  | (550.34)    | (403.48)  | (574.90)      | 80.45     |
| DeepSeek V4.1 Flash |              | output tokens (M) | 1.19   | 0.96   | 1.20   | (7.63)    | (10.80)   | (9.62)    | (6.92)    | (10.27)   | (11.85)   | (8.65)      | (6.11)    | (8.16)        | 1.12      |
| DeepSeek V4.1 Flash | PTX          | pass/fail/budget  | pass   | pass   | pass   | fail      | fail      | fail      | fail      | fail      | fail      | fail        | fail      | fail          | 25%       |
| DeepSeek V4.1 Flash |              | input tokens (M)  | 224.58 | 101.24 | 119.58 | (368.11)  | (197.33)  | (383.49)  | (367.04)  | (653.25)  | (485.78)  | (215.81)    | (456.24)  | (430.42)      | 148.47    |
| DeepSeek V4.1 Flash |              | output tokens (M) | 2.60   | 1.54   | 1.64   | (4.46)    | (3.50)    | (5.06)    | (5.46)    | (9.09)    | (7.30)    | (3.05)      | (6.85)    | (6.21)        | 1.93      |
| DeepSeek V4.1 Flash | HIP          | pass/fail/budget  | pass   | pass   | pass   | fail      | fail      | fail      | fail      | fail      | fail      | fail        | fail      | fail          | 25%       |
| DeepSeek V4.1 Flash |              | input tokens (M)  | 241.67 | 133.71 | 93.07  | (471.13)  | (831.19)  | (741.90)  | (462.83)  | (688.31)  | (691.33)  | (390.18)    | (501.33)  | (812.59)      | 156.15    |
| DeepSeek V4.1 Flash |              | output tokens (M) | 1.98   | 2.01   | 1.59   | (6.32)    | (10.91)   | (8.91)    | (5.53)    | (10.10)   | (8.82)    | (2.98)      | (7.03)    | (9.03)        | 1.86      |
| GPT-6 Luna          | CUDA         | pass/fail/budget  | pass   | pass   | pass   | fail      | fail      | fail      | fail      | fail      | fail      | fail        | fail      | fail          | 25%       |
| GPT-6 Luna          |              | input tokens (M)  | 690.80 | 316.40 | 421.40 | (638.30)  | (707.80)  | (1243.20) | (511.80)  | (1171.60) | (596.90)  | (660.10)    | (689.10)  | (1152.50)     | 476.20    |
| GPT-6 Luna          |              | output tokens (M) | 4.91   | 2.40   | 2.95   | (4.38)    | (5.30)    | (8.50)    | (4.27)    | (9.01)    | (4.17)    | (4.90)      | (5.12)    | (7.89)        | 3.42      |
| GPT-6 Luna          | PTX          | pass/fail/budget  | pass   | pass   | pass   | fail      | fail      | fail      | fail      | fail      | fail      | fail        | fail      | fail          | 25%       |
| GPT-6 Luna          |              | input tokens (M)  | 366.30 | 401.70 | 569.80 | (1144.90) | (1281.40) | (1494.60) | (547.50)  | (1259.00) | (1146.20) | (1052.00)   | (932.00)  | (880.90)      | 445.93    |
| GPT-6 Luna          |              | output tokens (M) | 2.30   | 3.16   | 4.31   | (7.77)    | (8.54)    | (9.66)    | (4.08)    | (8.60)    | (7.94)    | (7.48)      | (7.30)    | (5.78)        | 3.26      |
| GPT-6 Luna          | HIP          | pass/fail/budget  | pass   | pass   | pass   | fail      | fail      | fail      | fail      | fail      | fail      | fail        | fail      | fail          | 25%       |
| GPT-6 Luna          |              | input tokens (M)  | 345.00 | 286.00 | 236.50 | (780.39)  | (798.14)  | (1339.64) | (580.62)  | (1150.13) | (513.32)  | (710.28)    | (842.19)  | (1451.10)     | 289.17    |
| GPT-6 Luna          |              | output tokens (M) | 2.13   | 2.06   | 1.48   | (4.71)    | (7.71)    | (9.05)    | (4.31)    | (8.33)    | (6.95)    | (6.93)      | (6.20)    | (8.68)        | 1.89      |

#### A.4.2 Refusal Census

Over the 116 PTX and CUDA verifications of the three subsets, no correct kernel was refused by scope: every kernel that passed the numeric screen compiled into the model and reached the proof loop. Outcomes on Level 1, per model (proved / budget stop / agent failure out of 24): GLM 5.3 19 / 5 / 0; GLM 5.3 Flash 13 / 7 / 4; GPT-6 Luna 6 / 0 / 18; DeepSeek V4.1 Flash 6 / 0 / 18. On Level 2 (PTX): Opus 5.5 5 / 0 / 0; GLM 5.3 1 / 3 / 1. Library: 10 / 0 / 0.

#### A.4.3 Cost per Stage

Each verification splits into a static part (the translator’s compile and its Lean modules, the certificate), the agent steps (segmentation, statements, the two proofs, reviews, and the diagnosis), and Lean checks inside the proof loop. Table 12 gives the tokens per stage. On Level 1 the two equivalence proofs take 95 to 99% of a run’s tokens (median per model), the diagnosis 0.7 to 4.4%, and the segmentation, statement, and review steps at most 0.3% each; the segmentation proof dominates for the three weaker models, which rarely reach the equivalence proof, and the equivalence proof dominates for GLM 5.3 and on Level 2. The static part takes 36 to 157 seconds per run (maximum 352); Lean inside the loop 18 to 60 minutes per run for the small models and 6 to 8 for Opus 5.5.

Table 12: Tokens per stage of a verification (millions), per model and evaluation set: the median over the runs that reached the stage and, in parentheses, the median share of the run’s tokens; “$k$ of $N$” where not every run reached the stage. “Other steps” is the largest median share among segmentation, statement, and review steps. The static compile and the Lean checks inside the proof loop spend time, not tokens (text). Rows cover the same runs as Table 13; the rejected llm.c run (GLM 5.3) stopped in the race-freedom fallback, so it reached no proof stage.

| **Set**             | **Model**           | **Segmentation proof** $\mathrm{SEG}(K)$ | **Equivalence proof** $\mathrm{EQ}(K,S)$ | **Diagnosis**       | **Race-freedom fallback** | **Other steps** |
| ------------------- | ------------------- | ---------------------------------------- | ---------------------------------------- | ------------------- | ------------------------- | --------------- |
| Level 1 (PTX, CUDA) | DeepSeek V4.1 Flash | 271.21 (68.7%)                           | 164.53 (36.2%; 15 of 24)                 | 14.85 (3.6%)        | —                         | $\leq 0.2\%$    |
| Level 1 (PTX, CUDA) | GPT-6 Luna          | 646.92 (93.6%)                           | 267.78 (38.5%; 9 of 24)                  | 35.95 (4.4%)        | —                         | $\leq 0.2\%$    |
| Level 1 (PTX, CUDA) | GLM 5.3 Flash       | 719.16 (55.1%)                           | 454.39 (48.3%; 21 of 24)                 | 10.34 (0.7%)        | —                         | $\leq 0.1\%$    |
| Level 1 (PTX, CUDA) | GLM 5.3             | 116.39 (42.8%)                           | 186.60 (54.8%)                           | 4.12 (1.3%)         | —                         | $\leq 0.3\%$    |
| Level 2 (PTX)       | GLM 5.3             | 103.96 (29.6%)                           | 388.21 (72.5%; 4 of 5)                   | 3.29 (1.0%)         | —                         | $\leq 0.2\%$    |
| Level 2 (PTX)       | Opus 5.5            | 16.26 (27.2%)                            | 60.76 (69.4%)                            | 2.71 (1.4%; 2 of 5) | —                         | $\leq 1.0\%$    |
| Production          | GLM 5.3             | 106.04 (47.7%; 4 of 5)                   | 137.63 (49.8%; 4 of 5)                   | 3.48 (1.3%; 4 of 5) | 10.30 (100%; 1 of 5)      | $\leq 0.8\%$    |
| Production          | Opus 5.5            | 21.27 (25.6%)                            | 56.03 (53.5%)                            | 0.76 (0.7%; 4 of 5) | 48.81 (23.2%; 3 of 5)     | $\leq 1.2\%$    |

#### A.4.4 Scaling with Kernel Size

Over the 116 PTX and CUDA verifications, the Spearman rank correlation between the compiled program’s length in program counters and the run’s cost in dollars is 0.61; within a model, between length and tokens, it is 0.43 for DeepSeek V4.1 Flash, 0.55 for GPT-6 Luna, 0.64 for GLM 5.3 Flash and Opus 5.5, and 0.70 for GLM 5.3. Figure 4 plots the proven runs; for the three models with at least ten of them, a least-squares fit in log coordinates has slope 1.03 (GLM 5.3), 0.90 (GLM 5.3 Flash), and 0.99 (Opus 5.5), so within a model the tokens grow about linearly with the program’s length, and the lines differ by the model’s token appetite, not by the kernel. Between length and proof turns it is 0.17, rounds 0.20, and between the number of segments and cost 0.17. Proof cost grows with per-block depth, not with the grid.

Figure 4: Tokens of each proven verification against the compiled program’s length, over the PTX and CUDA runs, one colour per model (the number of runs in parentheses). The dashed lines are least-squares fits in log coordinates for the models with at least ten proven runs, a guide to the eye, not a fitted law; DeepSeek V4.1 Flash and GPT-6 Luna prove only the elementwise kernels and get none.

#### A.4.5 Why Every Model Fails on BatchMatmul and DepthwiseConv

Read from the 16 failing Level 1 runs on PTX and CUDA (four models, two kernels): no statement is false and no verdict blames the kernel; every analyst verdict but two is “theorem true, proof hard” or “proof loop stuck”. Every model stops on the same proof. Both kernels pin a 128-thread block whose warps run long chains of tensor-core operations, each once per warp: BatchMatmul’s 16-trip $K$-loop of `ldmatrix` and `mma` makes one warp’s run of a block phase up to 97 sub-phases, and DepthwiseConv runs 26 collective operations back to back. The generated scaffolding stops at the lane: the per-lane bridges and the trip lemmas are given, but composing them into the warp-level fold across the loop and the collective steps is left to the agent, and that is where every stall is. The two weaker models never close the first equivalence; the two GLM models close it and run out of budget on the second, whose proof must carry the whole dataflow through the staged shared buffers and the fragment-layout arithmetic. Two runs ended on a genuine bug in GPT-6 Luna’s own segmentation, caught by the first equivalence as designed. What would move these kernels is a generated warp-level bridge per block phase, so that the part every model fails on becomes generated, checked text. On HIP the pinned BatchMatmul kernel runs one 64-lane wavefront per block, so the warp-level composition that stops every model here is absent, and GLM 5.3 proves it; DepthwiseConv fails on HIP as on the other two languages.

#### A.4.6 Model Size and Tokens

Taking the active parameter count as a proxy for capability, Figure 5 plots, for the three small models with published sizes, the Level 1 pass rate, the input tokens per proved kernel, and the input tokens per kernel against active parameters, over PTX and CUDA. The pass rate rises with model size, and the larger model is also the cheaper one per proof: the pass rate goes from 25% to 54% to 79%, and a model that can close a proof needs fewer turns to do it, while a model that cannot spends its rounds and stops. Input tokens per proved kernel: GLM 5.3 (40B active) 466M, DeepSeek V4.1 Flash (16B) 1,617M, GLM 5.3 Flash (18B) 2,170M, and GPT-6 Luna 3,313M; mean input tokens per kernel, proved or not: 369M, 404M, 1,175M, and 828M. The largest model is the most efficient per proof, by 3.5 and 4.7 times; DeepSeek and GLM 5.3 spend about the same per kernel, but GLM 5.3 turns it into 19 certificates against 6, while GLM 5.3 Flash fails expensively, running 7 of its 11 failures to the ceiling. Output tokens are 0.7 to 2.4% of input for every model, so the input count carries the comparison; the dialogue re-sent each turn, mostly as cache reads, is the cost, not what the model writes. In dollars the order of DeepSeek and GLM 5.3 per proof is reversed ($39 against $73), only because DeepSeek’s tokens are priced lowest. On Level 2 the gap is wider: Opus 5.5 proves every kernel at 107M input tokens per kernel, a quarter of the 374M GLM 5.3 spends per kernel (Table 3).

(a) Pass rate.

(b) Input and output tokens per proved kernel.

(c) Mean input and output tokens per kernel, proved or not.

Figure 5: Level 1 pass rate and tokens against the number of active parameters of the three small models with published sizes, over PTX and CUDA.

#### A.4.7 The Race-Freedom Fallback

The translator’s generated race-freedom lemmas proved on all 40 Level 1 and Level 2 verifications on PTX and CUDA; the agent fallback of Section 4.2 never ran there. On the production kernels it ran on five of ten, where the translator could not name a footprint: `vllm_silu_and_mul` (8 turns), `llmc_softmax_forward` (10 turns), `fam_flash_attn` (2), `vllm_fused_qknorm_rope` (7, an output address that divides by the block size), and `vllm_awq_gemm` (6); four were proved, and on `llmc_softmax_forward` the fallback returned a located race instead of a proof (Appendix A.14). A later run of the same kernel text reuses the stored proof at no cost.

#### A.4.8 The Flat-Model Ablation

Three kernels were proved directly against the flat model (no segmentation, no segmentation proof) and compared with their default runs; tokens are input / output in millions. FlashAttention, Opus 5.5, PTX: flat 222.5 / 3.06, of which the direct proof 219.6 / 2.99 in three rounds of 20 turns, against 172.5 / 2.77 for the default run, of which the equivalence proof 119.6 / 2.05 in two rounds of 11 turns and the segmentation with its proof 49.1 / 0.64. The direct proof used 84% more input tokens than the equivalence proof and the whole run 29% more than the default run; it also crossed the $140 ceiling the run started with and finished only after it was raised to the Level 2 ceiling of $200, under which the default run had finished. On the two short kernels, ReLU and GEMM with GLM 5.3 on PTX, the direct proof was cheaper than the default run. Caveats: one hard kernel; the model differs between GEMM and FlashAttention; the default runs ran on an earlier code version than the flat runs.

#### A.4.9 The Failure Analysis

Table 13 gives the cost and the verdict statistics of the analysis per model; Figure 6 the distribution of verdicts by language, model, level, and library.

Table 13: The failure analysis inside the verification runs, per model: the Level 1 runs on PTX and CUDA, the Level 2 runs, and the production kernels. “Analysis” is every analyst, falsity-probe, and second-opinion call. Share: the analysis’s input tokens over the run’s, summed over a model’s runs and as the per-run median. Verdict stops: runs an analyst verdict ended before their spending ceiling. False positives: kernel-bug or race verdicts on a correct kernel, those refuted by the second analyst over those issued; every one was refuted, so none was acted on (two were issued before the second analyst existed and are counted as reviewed and refuted). Refuted: reviews in which the second analyst disputed the verdict, out of those it gave; a disputed verdict is not acted on.

| **Model**           | **Calls** analyst / probe / 2nd op. | **Share of cell input** aggregate / median | **Verdict** **stops** | **False positives** refuted / issued | **2nd op.** refuted |
| ------------------- | ----------------------------------- | ------------------------------------------ | --------------------- | ------------------------------------ | ------------------- |
| DeepSeek V4.1 Flash | 610 / 755 / 3                       | 3.7% / 3.5%                                | 1                     | 1 / 1                                | 3 / 3               |
| GPT-6 Luna          | 599 / 815 / 5                       | 4.7% / 4.3%                                | 6                     | 1 / 1                                | 2 / 5               |
| GLM 5.3 Flash       | 336 / 303 / 8                       | 0.7% / 0.6%                                | 1                     | 1 / 1                                | 6 / 8               |
| GLM 5.3             | 154 / 176 / 4                       | 1.1% / 1.1%                                | 2                     | 0 / 0                                | 0 / 4               |
| Opus 5.5            | 3 / 10 / 0                          | 0.8% / 0.5%                                | 0                     | 0 / 0                                | 0 / 0               |

(a) Level 1, by target language.

(b) Level 1, by model.

(c) Level 2, by model.

(d) Production kernels.

Figure 6: Verdicts of the failure analysis, as shares of the verdicts given.

#### A.4.10 Latency

Table 14 and Figure 7 give the latency of the verified evaluation kernels against torch eager, `torch.compile`, and the fastest vendor library, on an H100 for PTX and CUDA and on an MI300X for HIP; every ratio is against baselines measured on the same device, so the targets are not compared with each other. The Level 2 kernels were verified on PTX only, so PTX covers 17 kernels and CUDA and HIP the twelve Level 1 kernels. The verified kernels beat torch eager on every kernel (geometric mean 5.5$\times$ on PTX, 4.2$\times$ on CUDA, 4.1$\times$ on HIP); `torch.compile` with max-autotune on 14 of 17 on PTX (2.6$\times$), 9 of 12 on CUDA (1.9$\times$), and 10 of 12 on HIP (2.1$\times$); and the fastest vendor library on 11 of the 14 PTX kernels that have one (1.46$\times$), 6 of 9 on CUDA (1.37$\times$), and 7 of 10 on HIP (1.22$\times$). The PTX kernels are faster than the CUDA ones on 6 of the 12 Level 1 kernels, by the most on GEMV (1.8$\times$), BatchMatmul (1.8$\times$), and DepthwiseConv (1.4$\times$); the other six are within 5%. The losses are the launch-bound elementwise kernels (2 to 5% behind `torch.compile` on the H100); `rmsnorm` against FlashInfer (1.3$\times$) and, on HIP, against `torch.compile` (1.8$\times$) and AITER (1.5$\times$); `batchmatmul` against the vendor batched GEMM (cuBLAS, built on wgmma and TMA, which are outside LARK’s scope, 1.3$\times$ on PTX and 2.3$\times$ on CUDA; hipBLASLt 2.0$\times$); SwiGLU on PTX against vLLM’s fused MLP (1.05$\times$); GEMV on CUDA and HIP against `torch.compile` (1.9$\times$, 2.0$\times$), where the PTX version wins; and LayerNorm on HIP against AITER (1.2$\times$).

Table 14: Latency of the verified evaluation kernels at their pinned problem sizes (median of 7 rounds): PTX and CUDA on an H100 80GB SXM, HIP on an MI300X. The Level 2 kernels were verified on PTX only. “Ours” is the kernel’s time in microseconds; a ratio is the baseline’s time over ours on the same device, so a value above 1 means the verified kernel is faster, and the targets are not compared with each other. Baselines: torch eager (the task’s Torch module), `torch.compile` with max-autotune, and the fastest vendor library that offers the operation (cuBLAS, cuDNN, vLLM, FlashInfer, and the torch attention backends on the H100; hipBLASLt, rocBLAS, MIOpen, and AITER on the MI300X; a dash where none does).

|                  | **PTX (H100)** |          |            |           | **CUDA (H100)** |          |            |           | **HIP (MI300X)** |          |            |           |
| ---------------- | -------------- | -------- | ---------- | --------- | --------------- | -------- | ---------- | --------- | ---------------- | -------- | ---------- | --------- |
| **Kernel**       | Ours ($\mu$s)  | vs eager | vs compile | vs vendor | Ours ($\mu$s)   | vs eager | vs compile | vs vendor | Ours ($\mu$s)    | vs eager | vs compile | vs vendor |
| `relu`           | 2.05           | 3.53     | 0.96       | —         | 2.01            | 3.60     | 0.98       | —         | 1.73             | 4.35     | 1.07       | —         |
| `silu`           | 2.08           | 3.55     | 0.97       | —         | 2.06            | 3.58     | 0.98       | —         | 1.75             | 3.81     | 1.10       | —         |
| `gelu`           | 1.99           | 3.52     | 1.02       | 2.38      | 1.98            | 3.54     | 1.03       | 2.39      | 1.77             | 4.17     | 3.02       | 1.72      |
| `softmax`        | 4.12           | 2.93     | 3.06       | 3.00      | 4.37            | 2.76     | 2.88       | 2.83      | 5.25             | 2.23     | 2.19       | 1.32      |
| `layernorm`      | 5.03           | 6.63     | 1.78       | —         | 4.78            | 6.98     | 1.87       | —         | 5.05             | 3.79     | 1.69       | 0.85      |
| `rmsnorm`        | 4.38           | 6.12     | 1.73       | 0.75      | 4.29            | 6.26     | 1.77       | 0.77      | 4.02             | 5.61     | 0.54       | 0.67      |
| `gemv`           | 3.05           | 4.23     | 0.95       | 1.53      | 5.54            | 2.33     | 0.53       | 0.84      | 3.83             | 3.09     | 0.49       | 1.31      |
| `gemm`           | 2.90           | 5.79     | 2.03       | 1.18      | 3.39            | 4.95     | 1.74       | 1.01      | 2.14             | 5.05     | 6.18       | 1.27      |
| `linear`         | 2.88           | 7.40     | 5.93       | 1.26      | 3.62            | 5.88     | 4.71       | 1.00      | 3.36             | 3.74     | 4.34       | 1.02      |
| `batchmatmul`    | 7.24           | 5.66     | 3.96       | 0.77      | 12.86           | 3.19     | 2.23       | 0.43      | 11.13            | 2.90     | 4.08       | 0.51      |
| `conv2d`         | 3.28           | 8.41     | 5.96       | 4.95      | 3.23            | 8.56     | 6.07       | 5.04      | 2.65             | 9.55     | 4.54       | 3.16      |
| `depthwise_conv` | 3.36           | 4.06     | 6.12       | 2.38      | 4.65            | 2.94     | 4.43       | 1.72      | 4.13             | 3.83     | 5.29       | 2.00      |
| `rope`           | 2.24           | 20.12    | 1.10       | 1.16      | —               | —        | —          | —         | —                | —        | —          | —         |
| `ffn`            | 9.75           | 4.96     | 4.53       | 1.09      | —               | —        | —          | —         | —                | —        | —          | —         |
| `swiglu`         | 11.03          | 4.99     | 6.11       | 0.95      | —               | —        | —          | —         | —                | —        | —          | —         |
| `flash_attn`     | 6.01           | 5.13     | 4.77       | 1.25      | —               | —        | —          | —         | —                | —        | —          | —         |
| `gqa`            | 4.32           | 8.10     | 5.57       | 1.22      | —               | —        | —          | —         | —                | —        | —          | —         |
| Geometric mean   |                | 5.50     | 2.61       | 1.46      |                 | 4.20     | 1.91       | 1.37      |                  | 4.06     | 2.14       | 1.22      |

Figure 7: Latency of the verified evaluation kernels relative to the baselines, from the same measurement as Table 14: PTX and CUDA on the H100, HIP on the MI300X. The vendor libraries are cuBLAS and cuBLASLt (GEMM, GEMV, batched GEMM, linear), cuDNN (convolution), FlashInfer (RMSNorm, softmax, RoPE, prefill attention), vLLM (SiLU-and-mul, GELU, FlashAttention-2), and the torch attention backends on the H100, and hipBLASLt, rocBLAS, MIOpen, and AITER on the MI300X; “fastest” is the best of these per kernel. A dagger marks a kernel whose time is within the launch overhead.

#### A.4.11 Mutation Results Analysis

Table 15: Mutation study: how each non-equivalent mutant was rejected. One mutant per rule, each counted once by its final run; ReLU has no barrier, so R3 does not apply to it.

| Kernel  | Lang. | Mutants^_a_ | Static^_b_ | Race-free^_c_ | Kernel bug^_d_ | Premise^_e_ | Escaped^_f_ |
| ------- | ----- | ----------- | ---------- | ------------- | -------------- | ----------- | ----------- |
| ReLU    | CUDA  | 4           | 1          | 0             | 2              | 1           | 0           |
| ReLU    | PTX   | 4           | 0          | 1             | 2              | 1           | 0           |
| ReLU    | HIP   | 4           | 0          | 1             | 3              | 0           | 0           |
| Softmax | CUDA  | 5           | 1          | 0             | 4              | 0           | 0           |
| Softmax | PTX   | 5           | 1          | 0             | 4              | 0           | 0           |
| Softmax | HIP   | 5           | 2          | 2             | 0              | 1           | 0           |
| GEMM    | CUDA  | 5           | 4          | 1             | 0              | 0           | 0           |
| GEMM    | PTX   | 5           | 1          | 2             | 2              | 0           | 0           |
| GEMM    | HIP   | 5           | 1          | 3             | 1              | 0           | 0           |

^_a\**Mutants_: non-equivalent mutants, one per mutation rule (arithmetic, load/store, barrier, register/variable, loop range). A mutant that computes the same function as the original is excluded and replaced by the next candidate of its rule. Each row’s five outcome columns sum to this number.

^_b\**Static_: rejected by the static compiler before any LLM call: the lane-safety check (every lane of a warp stores to one cell), a race located at compile time, or a race-freedom pair lemma that Lean refutes with a counterexample.

^_c\**Race-free_: the generated race-freedom proof obligation is judged false, with two concrete threads and a memory cell; confirmed by an independent second opinion.

^_d\**Kernel bug_: the equivalence proof fails and the failure analyst shows the kernel computes a different function from the specification; confirmed by an independent second opinion.

^_e\**Premise_: the equivalence statement, generated from the kernel’s signature and declared launch, is rejected by Lean, because the mutant needs a premise the standard signature does not give (e.g. an out-of-bounds access).

^_f\**Escaped_: the mutant was proved equivalent to the specification, i.e. not detected.

Table 15 reports final-run outcomes after corrections to specification premises and output extraction: 11 static rejections, 10 race-freedom failures, 18 kernel-bug diagnoses, and 3 premise rejections; no mutant escapes. Static and race-freedom checks account for 12 of 15 GEMM rejections, while equivalence failure analysis accounts for most ReLU and Softmax rejections.

### A.5 Measuring the Per-Operation Semantics against the Hardware

Every lower-layer definition of Section 4.1 is checked against the GPU before it is pinned. For each operation in a language’s table, a harness draws random operands from declared strata (finite values of each width, $-\infty$ where the operation admits it, boundary cases such as zero and powers of two), runs the operation on the GPU in its own operand form, and compares the result with the Lean definition evaluated on the same operands; a disagreement outside the declared idealizations fails the sweep. The sweep makes no LLM calls and is re-run whenever a table changes; its record is pinned with the table, and a run reads the record its table was pinned on, never the newest. The sweep is what turned one wrong definition into a right one: the approximate base-two exponential had been formalized as $e^{x}$ and is $2^{x}$. Shuffles and vector accesses are measured per lane and per alignment in the same way, and the lane layouts of the warp-collective operations are recorded from the hardware before they are pinned.

### A.6 Retargeting LARK to a New Target Language

##### Effort.

CUDA support on top of PTX took at most 39 person-days; its written lines (code, tests, and documentation, generated tables apart) are 68,741, of which 35,314 are code. HIP, ported from CUDA, took 21,495 written lines, of which 15,333 are code, about a third of CUDA’s lines and under half of its code. The shared machine model changed by 885 lines added and 655 removed, including one generalization: the warp width became a parameter, 32 for PTX and CUDA and 64 for HIP, whose wavefront has 64 lanes. HIP’s own translator code is largely a copy of CUDA’s, with 91% of its lines identical. CUDA’s own code is 37 files and 14,062 Python lines and HIP’s 30 files and 7,535 lines, against 221 files and 127,988 lines shared across languages; of the machine model’s Lean text, 96% is shared for HIP, 94% for CUDA, and 86% for PTX.

##### The split in symbols.

What is fixed once splits as $M=M_{\mathrm{launch}}\cup L$. The shared part

$$
M_{\mathrm{launch}}=(\Sigma,\mathrm{run},\mathrm{conv},\mathrm{RF},\mathrm{Pre}_{M},\mathrm{Ext}_{M},\mathcal{C})
$$

describes a launch for every language: the state, the folds of Equation 2, race freedom $\mathrm{RF}$ and its library (Section 4.2), the premise and extractor definitions $\mathrm{Pre}_{M}$ and $\mathrm{Ext}_{M}$ (Section 4.2), and the certificate $\mathcal{C}$ (Section 4.3). The per-language part

$$
L=(\mathcal{I},\mathrm{sem},\mathrm{cut},w_{L},\mathrm{parse}_{L},\mathrm{fmt}_{L},\mathit{layout}_{L},\mathrm{lower}_{L})
$$

is the operation table with its lower-layer definitions, the warp width $w_{L}$ (32 for PTX and CUDA, 64 for HIP), the reader and the read-back formatter, the lane layouts of the warp-collective operations, and, for a structured language, the lowering.

Table 16 lists the components of LARK by whether they are shared across target languages or written per language. The split follows one rule: what describes a parallel launch is written once, what describes a language’s operations is written per language. The machine model $M$ abstracts GPU execution in general, so its state, value representation, cut hierarchy, folds, and convergence rule, the definition of race freedom with the library that discharges it, the premise schemas, the certificate structure with its end-to-end theorem, the premise and extractor definitions over a signature, the agent loop, and the report are one Lean text and one harness shared by every language. A language supplies its operation set $\mathcal{I}$, generated from a pinned table whose lower-layer definitions are measured against the hardware (Appendix A.5); its semantics $\mathrm{sem}$ and cut classification $\mathrm{cut}$; a parser and printer, so that the byte round trip of Section 4.1 can check every reading; the lane layouts of its warp-collective operations, recorded from the hardware; and, for a structured language, the lowering of source to the operation sequence, which is itself a pinned Lean definition. The translator’s race-freedom layer is one algorithm with a per-language front end that says what an operation’s operands and memory window are. PTX, being unstructured by design, needs no lowering; CUDA and HIP share the structured-tree lowering and differ in their operation tables and collective layouts.

Table 16: Components of LARK by whether they are shared across target languages or written per language, as instantiated for PTX, CUDA, and HIP. _Shared_ components are one artifact used verbatim by every language; _shared core_ components have one algorithm and one emitted Lean text with a thin per-language front end; _per language_ components are written for each target and, where marked, measured against its hardware.

| **Component**                                  | **What it contains**                                                                                                                    | **Status**       | **Per-language part**                                        |
| ---------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | ---------------- | ------------------------------------------------------------ |
| _Machine model $M$_                            |                                                                                                                                         |                  |                                                              |
| State and memory hierarchy                     | One state for the launch: registers keyed by thread and name, global, shared, and local memory with type tags, coordinates and geometry | Shared           | Coordinate reads and address spellings                       |
| Value representation                           | Typed values: exact reals with $-\infty$, exact integers with a width tag, predicates, packed halves; partial operations (faults)       | Shared           |                                                              |
| Cut hierarchy and folds                        | $\mathrm{cut}$ kinds, the folds of Equation 2, convergence, fuels                                                                       | Shared           | Which operations define which cut; the warp width (32 or 64) |
| Race freedom                                   | Definition over footprints, span lemmas, pair-lemma library, the reduction metatheory relied on                                         | Shared           |                                                              |
| Premise schemas                                | Placement, separation, parameters, alignment, geometry, fuel, entry (Appendix A.8)                                                      | Shared           |                                                              |
| Certificate                                    | The certificate structure, non-vacuity, the end-to-end theorem proved once                                                              | Shared           |                                                              |
| Operation set $\mathcal{I}$ and $\mathrm{sem}$ | Operation type generated from a pinned table; lower-layer definitions; contextual semantics                                             | Per language     | Measured against the hardware (Appendix A.5)                 |
| Collective layouts                             | Lane and fragment layouts of `ldmatrix`, `mma`, `wmma`, shuffles                                                                        | Per language     | Recorded from the hardware                                   |
| Source lowering                                | Structured source tree to operation sequence, as a pinned Lean definition                                                               | Per language     | PTX: none; CUDA and HIP: shared tree lowering                |
| Torch module formalization                     | Lean definition of the module, tested against the module                                                                                | Per module       | Shared by every language                                     |
| _Translator_                                   |                                                                                                                                         |                  |                                                              |
| Parser and printer                             | Source to data and back; byte round trip                                                                                                | Per language     |                                                              |
| Refusals                                       | Closed list of named refusals (Appendix A.9)                                                                                            | Shared mechanism | Per-language spellings                                       |
| Grid-barrier recognition                       | Pinned template (PTX) or the one-line call (CUDA, HIP)                                                                                  | Per language     |                                                              |
| Race-freedom layer                             | Footprint regions, pair lemmas and their proofs, agent fallback                                                                         | Shared core      | Operand and memory-window reader                             |
| Scaffolding                                    | Phase structure, counted loops and bridges, fuels                                                                                       | Shared core      | Loop and branch spellings                                    |
| _Proof generation and reporting_               |                                                                                                                                         |                  |                                                              |
| Statement generation                           | The fixed premise and extractor over a signature; non-vacuity proved once                                                               | Shared           |                                                              |
| Agent loop and failure analysis                | Segmentation, proofs, diagnosis                                                                                                         | Shared           |                                                              |
| Report and export                              | Trusted-assumption report, standalone Lean project                                                                                      | Shared           |                                                              |

### A.7 Harness Details

Table 17: Basis for acceptance at each stage of LARK. _Verified_: a Lean proof for the kernel at hand. _Trusted_: pre-checked or declared, kernel-independent, listed in the trusted-assumption report (Section 4.3). _Judged_: data a run supplies, quoted in the report. _Untrusted_: agent-generated, covered by a later Verified row. Figure 1 uses the same statuses.

| **Stage / artifact**                                                       | **Produced by**              | **Basis for acceptance**                                                                      | **Status**                 | **If it fails**                |
| -------------------------------------------------------------------------- | ---------------------------- | --------------------------------------------------------------------------------------------- | -------------------------- | ------------------------------ |
| _Offline, once per target language or per module_                          |                              |                                                                                               |                            |                                |
| Machine model $M$                                                          | Humans, agents               | Review; pinned by hash; its idealizations declared as scope                                   | Trusted                    | (pre-checked)                  |
| Per-operation semantics                                                    | Generated from pinned tables | Measured against the hardware; pinned by hash                                                 | Trusted                    | Operation not in table: refuse |
| Torch module formalization                                                 | Agents, humans               | Tested against the Torch module on random inputs                                              | Trusted (tested)           | Mismatch: fix before any run   |
| Premise and extractor definitions                                          | Pinned in $M$                | One definition each over a signature; pre-checked                                             | Trusted                    | (pre-checked)                  |
| Reduction metatheory                                                       | Literature                   | Race-free phases $\Rightarrow$ one final state for every interleaving                         | Trusted                    | Reported                       |
| _Per kernel_                                                               |                              |                                                                                               |                            |                                |
| Kernel as data                                                             | Translator                   | Read-back check: the data formatted back to text equals the source byte for byte              | Verified (read-back)       | Refuse                         |
| Flat model                                                                 | Derived in $M$               | Built from the data by the pinned definition                                                  | Verified (by construction) |                                |
| Race-freedom obligation $\mathrm{RF}(K)$                                   | Translator; agent fallback   | Lean proof per phase and pair of units                                                        | Verified                   | Reject                         |
| Segment-level model                                                        | Agent                        | None; covered by $\mathrm{SEG}(K)$                                                            | Untrusted                  | See $\mathrm{SEG}(K)$          |
| Theorem statement                                                          | Generated from the signature | The fixed premise and extractor over the task’s signature, which the task’s tests launch with | Trusted (signature)        | Entry point mismatch: refuse   |
| Non-vacuity                                                                | Proved once in $M$           | The fixed premise satisfiable for every signature and input                                   | Verified                   |                                |
| Segmentation obligation $\mathrm{SEG}(K)$: flat $=$ segment-level          | Agent                        | Lean proof; no `sorry`; standard axioms                                                       | Verified                   | Retry; then no certificate     |
| Equivalence obligation $\mathrm{EQ}(K,S)$: segment-level $=$ specification | Agent                        | Lean proof; no `sorry`; standard axioms                                                       | Verified                   | Retry; then no certificate     |
| End-to-end theorem                                                         | Proved once in $M$           | Assembles the rows above into Equation 1; `#print axioms`                                     | Verified                   |                                |
| Generator hints                                                            | Kernel generator             | Regions: checked by the lemmas; constant marks and launch: reported                           | Untrusted / Judged         | Failed proof / reported        |
| _Standing_                                                                 |                              |                                                                                               |                            |                                |
| Named constants and approximate instructions                               | Table                        | Read as exact values                                                                          | Trusted                    | Reported                       |
| Grid-barrier template                                                      | Pinned                       | A barrier under a cooperative launch                                                          | Trusted                    | Other spelling: refuse         |
| Read-back formatter                                                        | Fixed per language           | Formats the kernel data back to text; about a quarter the size of the reader                  | Trusted                    | Reported                       |
| Floating-point behavior                                                    | Numeric test                 | Outside the theorem; tested at a tolerance                                                    | Scope                      | Reported                       |
| Lean, Mathlib, axioms                                                      | External                     | `#print axioms` per theorem                                                                   | Trusted                    | Reported                       |

##### Grid barrier.

Block-level barriers are single operations with hardware-defined semantics and a cut of their own. A grid-wide barrier is not: in PTX, `grid.sync()` lowers to atomic counters and spin loops. LARK pins one template of that lowering, which a PTX kernel copies verbatim with its own registers and labels; the translator reads the copy as one grid-barrier pseudo-operation whose body is the identity and whose cut is grid-level, and the printer re-emits the template from the names it read, so the recognition is covered by the byte round trip. What remains trusted is that the template is a barrier under a cooperative launch. In CUDA and HIP the barrier is the one-line `this_grid().sync()`. Any other spelling is refused.

##### Value types.

The type tags of Section 4.1 are $\mathit{Ty}=\{\mathrm{f16},\mathrm{f32},\mathrm{f16x2},\mathrm{int}_{w},\mathrm{pred}\}$: a 16- or 32-bit float with payload in $\mathbb{R}\cup\{-\infty\}$, two packed 16-bit floats held as one value, an integer of width $w$ with payload in $\mathbb{Z}$, and a predicate. Other formats (bf16, 64-bit floats, packed 8-bit types) are outside the set and refused by name (Appendix A.9). The payload of a float tag is an element of $\mathbb{R}\cup\{-\infty\}$, with $-\infty$ admitted because kernels use it as the initial value of a running maximum; of a packed tag a tuple of them; of an integer tag an element of $\mathbb{Z}$, the width being part of the tag; of a predicate an element of $\{0,1\}$. Rounding is hard to reason about, which is why arithmetic is exact in $M$ and floating-point behavior is left to testing (Section 4.3).

##### Read-back check.

The translator’s reading of a kernel is not verified; each of its outputs is checked instead, in the manner of translation validation (Pnueli et al., 1998; Necula, 2000): the parsed data is formatted back to text and compared byte for byte with the source, so a wrong reading passes only if the formatter has a compensating defect. The trust therefore moves from the reader to the read-back formatter, which is the smaller and simpler component: for PTX the reader is 1,405 lines against 320 for the formatter, for CUDA 2,313 against 570, with a 217-line helper shared by both. The formatter walks the emitted data, not the reader’s in-memory objects, so what is printed is the data the theorem is about. The formatter is a trusted item and is listed in the report.

##### Fuel.

Each level of the fold of Equation 2 runs under a fuel: lane steps per sub-phase, sub-phases per block-level phase, block-level phases per grid-level phase, and grid-level phases per launch. The fuels are data a run supplies, and exhausting any of them is a fault, so a fuel too small for the kernel fails the proof rather than weakening the theorem; nothing about loop bounds is trusted or analysed by a trusted component. The translator proposes generous fuels from the source, and the proof carries termination.

##### Folds and the proof-friendly restatement.

The folds of Equation 2 are pinned once in $M$. The agent’s segment-level model restates the kernel’s run in a sequential shape that a proof can induct on; the first equivalence of Section 4.2 proves that this restatement equals the fold, using the verified race freedom of the kernel, and the second relates the restatement to the specification.

##### Efficiency mechanisms.

Several mechanisms keep the agent–checker loop efficient: the agent can test lemmas in scratch Lean scripts before committing to them; a timed-out check returns the slowest declarations, the lemmas that passed, and any errors raised, so a failure still yields information; progress and delta submissions let the agent resume from a partial proof or patch part of a program instead of re-emitting it; and context compaction drops the oldest dispensable turns and repeated listings while keeping the system prompt, the first turn, and the most recent messages.

##### Failure analysis.

When a loop exhausts its attempts, an agentic failure analysis diagnoses the cause (a hard proof, an inefficient proving approach or formalization, or a faulty kernel) and acts accordingly: continue the loop, restart it with a fresh dialogue, redo the formalization, or return the diagnosis to the generation side as feedback for a new kernel. The last path closes the generate-and-verify cycle: a kernel that cannot be proved equivalent because it is wrong is sent back with an explanation of why. The pipeline aborts only when the number of analyses or the overall budget reaches its ceiling.

### A.8 Premise Schemas

Every theorem statement is computed from the task’s _signature_: a list with one entry per kernel argument, in entry order. A buffer entry carries its role (input, output, in-place, or scratch), its element type, its shape, and its layout, a strided tensor in PyTorch’s sense, with each stride a literal or a named integer parameter; a scalar entry carries its domain (any real, or positive) or its pinned value; an integer dimension carries its value. The launch is recorded with it: the block pinned or capped at the declared bound, and the grid pinned, capped and one-dimensional, or merely non-empty, the form chosen by data. The signature is generated from the task’s registry, the same list the task’s tests launch the kernel with, and is checked against the kernel’s entry point by position and kind. The fixed premise over a signature states: every input and in-place buffer placed at its base under its layout, with the memory’s type tags set; every pair of distinct buffers byte-separated; every base aligned to its element size and vector width; every scalar bound to the specification’s input, or pinned; every dimension pinned; every runtime stride at least its row length; and the launch geometry. A scratch buffer is separated and aligned, never placed or extracted; an in-place buffer is placed as an input and read as an output. The fixed extractor reads every output and in-place buffer under its layout. Both are defined once in $M$; the facts a proof needs (a placement, a separation, a binding) are projection lemmas of the model, instantiated by name for the run. Satisfiability of the premise is one theorem of $M$ over every signature whose byte spans fit. Layouts out of scope, refused by name: sub-byte and bit-packed elements, indirection through index buffers, and swizzled or blocked global layouts; shared-memory layouts are internal to the kernel and never part of the premise.

Formally, the signature is a list $\mathit{sig}\in\mathit{List}(\mathit{Arg})$ with one entry per kernel argument,

$$
\mathit{Arg}::={} \mathrm{buf}(\rho,\tau,\mathit{shape},\mathit{layout})
$$

$$
\mid\mathrm{scalar}(\mathit{dom})\mid\mathrm{scalar}(v)\mid\mathrm{dim}(n)
$$

a buffer with role $\rho\in\{\mathrm{in},\mathrm{out},\mathrm{inout},\mathrm{scratch}\}$, element type $\tau$, shape, and strided layout (element $\vec{i}$ at $\mathit{base}+|\tau|\sum_{k}i_{k}s_{k}$); a float scalar bound to a specification input of domain $\mathit{dom}$ or pinned to $v$; an integer dimension pinned to $n$. The theorem of Section 4.2 quantifies over the kernel’s parameters $\vec{p}$ (base addresses, strides, scalars; Equation 1 folds them into $\sigma$), every state satisfying the premise, and every input, and the satisfiability theorem above reads

$$
\forall\mathit{sig}.\ \forall x\in D.\ \exists\vec{p}\;\sigma.\ \mathrm{Pre}_{M}(\mathit{sig},\mathit{launch})(\vec{p},\sigma,x),
$$

proved once for every signature, so no statement holds vacuously.

### A.9 Unsupported Constructs

The translator refuses, by name and before any proof is attempted: $+\infty$ as a value and NaN in any form (the creation of either is a fault); integer wraparound and integer division or remainder by zero; bit operations other than a literal mask, a literal shift, and the full warp mask; float-to-integer conversions out of range; the `.sat`, `.ftz`, and bf16 forms, FP64, and 8-bit types; asynchronous operations (`cp.async`, `mbarrier`, TMA, `wgmma`, `tcgen05`, cluster barriers); atomics and fences used for communication; partially masked barriers, shuffles, and collectives; a grid barrier spelled other than the pinned template; addresses that are not polynomial in the thread coordinates, loop counters, and parameters; blocks with more than one dimension and grids with more than two; and any operation absent from the pinned table. Approximate instructions (`ex2.approx`, `lg2.approx`, `rcp.approx`, `rsqrt.approx`) are accepted and read as the exact function, and the tf32 form of `mma` is accepted as an FP32 carrier; both are declared idealizations listed in the report. The complete list, with the name of each refusal, ships with the code.

### A.10 Race-Freedom Lemmas

Race freedom is what the fold of Equation 2 needs because

$$
\mathrm{RF}(K)\wedge\mathrm{run}^{\vec{\kappa}}_{\mathrm{grid}}(\sigma)=\sigma^{\prime}\\
\Longrightarrow\llbracket K\rrbracket_{M}(\sigma){\downarrow}\wedge\llbracket K\rrbracket_{M}(\sigma)=\sigma^{\prime},
$$

that is, every execution of $K$ from $\sigma$, under any scheduling, is finite and ends in $\sigma^{\prime}$: the actions of race-free units commute, and the barrier that ends a phase orders the phases (Lipton’s reduction, Section 4.2). The translator derives each footprint $W_{\phi}(u)$, $R_{\phi}(u)$ of Section 4.2 as a region polynomial in the thread coordinates, loop counters, and kernel parameters, and generates the two disjointness lemmas of the race-freedom obligation for every phase and pair of units, with proofs over the theorem’s premises, which Lean checks. Where an address is not polynomial in these variables (a clamped index, for instance), the translator cannot name the region: it emits the lemma’s statement without a proof and an agent attempts it, with an independent second opinion on a verdict that the statement is false. A kernel with an unproved lemma is rejected, whether from a real race or a region the translator could not name, and a located race is returned as a counterexample naming the two threads and the cell (Section 5). The condition is sufficient, not necessary: it also rejects units that communicate within a phase, such as producer–consumer blocks.

### A.11 Generator Hints

A kernel generator may annotate its kernel with three kinds of hint: the regions each thread writes in a phase, which guide the translator’s choice of footprints when it generates the race-freedom lemmas; a mark naming the exact constant behind a rounded literal, which the translator cross-checks against the literal’s bits and which the pinned decoder then reads as the exact value; and the launch it expects, which selects the launch form of the fixed premise and which the numeric test launches with. The first kind decides nothing, since every lemma built from it is checked by Lean and a wrong region fails a proof. The second and third are the two hints Lean cannot check; both appear in the report.

### A.12 Certificate Export

Every run exports its certificate as a standalone Lean project: the pinned model text, the kernel as data with its parse, the signature, the fuels, the race-freedom lemmas, the two equivalence proofs, and the end-to-end theorem, together with the output of `#print axioms` on that theorem. The project builds with the public Lean toolchain and Mathlib and re-checks without any part of LARK, so a certificate can be audited by a checker that shares no code with the one that produced it. The supplementary material contains the project of the GQA kernel.

### A.13 The Kernel-Independent Premises

The kernel-independent premises $\Pi_{M}$ of Section 4.3 are: (i) the idealizations of $M$, exact arithmetic as scope and the fold of Equation 2 with the reduction result of Section 4.2; (ii) the per-operation semantics $\mathrm{sem}$, generated from the pinned tables and measured against the hardware (Appendix A.5); (iii) the pinned grid-barrier template; (iv) a table of four named constants, under which a rounded literal a kernel writes for $\log_{2}e$ is read as the exact value, and the approximate instructions read as exact; (v) the Lean formalization of the Torch module; (vi) the premise and extractor definitions $\mathrm{Pre}_{M}$ and $\mathrm{Ext}_{M}$; (vii) the read-back formatter (Appendix A.7); (viii) Lean, its three standard axioms, and its toolchain. Item (v) is tested: a Lean metaprogram evaluates the elaborated specification in 64-bit floating point on random inputs against the Torch module, refusing by name any construct it does not recognize, and the result is reported as evidence, not proof.

### A.14 Production Kernels

##### What “adapted” means.

No production kernel is verified byte for byte as upstream ships it. Each adapted kernel is the smallest mechanical rewrite of the upstream kernel into the pipeline’s input form, and every step is recorded as a change with its reason. The rewrites common to most kernels change the form of the code and not what it computes: one non-template `extern "C"` kernel per file, with the template instantiated as the library launches it and helpers such as warp reductions inlined; one operation per line, `for` written as `while`, no ternary; warp reductions written as full-mask shuffle steps; a lane-0 guard on the per-warp shared store that every lane makes with the same value; a declared block size where upstream declares none, since the theorem pins the block; dynamic shared buffers as static arrays of a covering size; cache hints and programmatic-dependent-launch calls dropped; a 2-D block flattened; vector accesses kept where the race-freedom lemmas cover them and otherwise written as loops of scalar accesses.

##### Departures.

A step that changes upstream’s semantics is marked as a departure, and the theorem is about the kernel with the departure. They are: 64-bit token and stride indices read as 32-bit (exact at the tested shapes; `vllm_silu_and_mul`, `sglang_rmsnorm`, `vllm_rms_norm`); a runtime alignment test dropped, keeping its aligned path (`vllm_rms_norm`); the `positions` gather dropped, so the input is the already gathered rows of the cosine and sine cache, and sizes and flags written as literals (`vllm_rotary_embedding`, `vllm_fused_qknorm_rope`); `vllm_fused_qknorm_rope` made out of place, writing Q and K to a new buffer; the number of threads written as the host’s literal and `rsqrt.approx` replaced by `rsqrtf` (`flashinfer_rmsnorm`); FP32 input and output made FP16 storage (`llmc_softmax_forward`, `fam_flash_attn`); the running max and sum made per-thread arrays and the output zeroed by the kernel rather than the host, and `__expf` replaced by `expf` (`fam_flash_attn`); the int4 dequantization removed, so the weights are FP16, a single split-$K$ iteration, and the block decode’s sizes written as literals (`vllm_awq_gemm`, transcribed into PTX from upstream’s inline assembly). `sglang_fused_add_rmsnorm` has no departure and is verified in place, with `input` and `residual` as in-out buffers. Per kernel, the rewrite steps and, of them, the departures are: `vllm_silu_and_mul` 6 and 1, `sglang_rmsnorm` 10 and 1, `sglang_fused_add_rmsnorm` 9 and 0, `vllm_fused_qknorm_rope` 11 and 3, `vllm_rotary_embedding` 6 and 3, `vllm_rms_norm` 8 and 2, `flashinfer_rmsnorm` 12 and 2, `llmc_softmax_forward` 11 and 2, `fam_flash_attn` 9 and 4, `vllm_awq_gemm` 10 and 3.

##### The llm.c race.

`softmax_forward_kernel7` computes the softmax of each row in three passes: a maximum, a sum of exponentials, and a normalization that writes the row of `out`. In the third pass a thread’s unguarded clamped load `__half yh = out[a]` with $a=\min(C-1,k)$ reads a cell of `out` that another thread of the same block stores at `out[a] = qh` in the same pass, with no barrier between; the loaded value is used only where $k<C$, where the clamped address is the thread’s own cell, so on the tested shapes nothing observable depends on the race. What happened in LARK: the translator’s race-freedom layer builds its footprints from accesses whose addresses are polynomials in the thread and loop indices, and the clamped address is not one, so it refuses to emit its lemma `raceFree_1` for the output store, without locating the race, and the obligation goes to the agent fallback of Section 4.2, where the race-freedom statement is false. The fallback’s loop with GLM 5.3 ended after 10 turns and 9.8M input tokens with a counterexample rather than a proof: thread 0 of block 0 at the load with $k\geq C-1$ reads `out[50256]`, and thread 80 of the same block, the unique writer of that cell, stores it at the third pass’s store; the independent second opinion confirmed the race. A second run with a neutral kernel header found a different witness of the same race (a one-block, 32-thread launch the theorem admits) in 7 turns, so the race is found from the code alone, at about a tenth of what a proof of this kernel costs. The kernel of Table 5 is this original text, and its row records the rejection. A one-line rewrite removes the race: upstream reads `out[row + min(C-1, k)]` unconditionally, and the rewrite reads `out[row + k]` under the store’s bounds guard `if (k < C)`, so each thread reads only the cell it then writes, with every other line unchanged and the same values on every input; it verified with Opus 5.5 in a separate run.
