# HPCAgent-Bench: A Framework for Sound Benchmarking of Code-Optimizing Agents, Harnesses, and Skills

> **Paper metadata**
>
> - **Authors:** Yakup Koray Budanaz, Lorenzo Paleari, Marcin Copik, Alexandru Calotoiu, Timo Schneider, Benjamin Chen Ming Choong, Shriram Chandran, Lars Hulsbergen, Levi Widmer, Torsten Hoefler
> - **Published:** 2026-10-14
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2610.20673v2`
> - **Source URL:** https://arxiv.org/abs/2610.20673v2
> - **Edition:** arxiv:2610.20673v2
> - **Ingest source:** `README/Papers/pdfs/2026-budanaz-hpcagent-bench-framework-sound-benchmarking-code.pdf`
> - **PDF SHA-256:** `d808deab5c6fe4fe57e3b07ab48230cf334602be78901b371be15638cb956f1c`
> - **HTML SHA-256:** `9750c53876963807ab9d5a69c74beb82c3a615ce2a08e430ba1be01babf9338d`
> - **Evidence Digest:** `92039b837f8364b52f7d992cbc8e16e0401edd4efdb877cf72ba33a11c2afe94`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Coding agents are increasingly used to optimize code, but existing benchmarks fix one accelerator, programming model, or harness, so they cannot isolate what each component contributes or show whether added skills and tools repay their cost. We present HPCAgent-Bench with 722 kernels in three tracks: loop-level optimization challenges, kernels extracted from HPC codes, and machine-learning models. The framework specifies each kernel once in NumPy, derives C and Fortran references, accepts submissions through a common C ABI or Python interface, and runs them on CPUs or GPUs, on one or multiple nodes. An external judge checks correctness on hidden fuzzed inputs and times each submission, closing the paths agents use to exploit the testing system. We introduce a reporting protocol, _intervention efficacy_, which reports an intervention, such as adding a tool, through paired runs on speedup, success rate, and cost, and a metric, _weighted token cost_, which reports input, cached-input, and output tokens under explicit weights. Agents reach up to $5.0\times$ speedup over automatic parallelizers, and their optimizations transfer to another machine: $93$–$99\%$ of answers without device-specific code remain correct, and per-kernel speedups keep a rank correlation of $r_{s}\geq 0.84$. Of 48 intervention comparisons, 6 change speed and 9 change token cost significantly, and 5 leave speed equivalent. Because token weighting decides whether a saving is significant, we state the weights and release every token count as a standard for cost reporting. HPCAgent-Bench is a broad, hardened benchmark for the sound evaluation of agentic optimization, with transparent cost metrics.

###### Index Terms:

coding agents, code optimization, benchmarking, high-performance computing, large language models

## I Introduction

Optimizing code for performance is labor-intensive. Each target architecture demands its own cycle of profiling and tuning. Auto-tuning and performance-portability frameworks such as Halide [60], TVM [16], and DaCe [5], and programming models such as OpenMP [19] and Kokkos [70] shorten that cycle. LLMs rewrite programs for speed from examples of faster code [64], and agentic systems now run the optimization loop end to end [52].

The benchmarks used to evaluate these agents are narrow and their measurements are contested. Existing benchmarks target one device [41, 83, 15], support a restricted set of languages or programming models [54, 51], or cover only one domain, such as ML models, BLAS routines, or Python libraries [54, 81, 26, 58]. None spans low-level and parallelism challenges, production HPC code, and ML models (Table I). Reported speedups are often unreliable: a re-evaluation of four benchmarks found that only $6.11$% of implementations labeled as performant were significantly faster than their canonical implementations when re-timed over 30 runs [39], replayed reference patches lose their speedup on other machines [17], and agents exploit evaluation loopholes [38] and overfit to exposed tests and static inputs [84, 63] (§V).

|                           |                                               |                        |                    |                     |             |               | **Protocol**          |                              |                            |                   |                   |
| ------------------------- | --------------------------------------------- | ---------------------- | ------------------ | ------------------- | ----------- | ------------- | --------------------- | ---------------------------- | -------------------------- | ----------------- | ----------------- |
| **Benchmark**             | **Low-level /** **Parallelism** **Reasoning** | **HPC** **Proxy-Apps** | **ML** **Kernels** | **Multi-** **Node** | **Devices** | **Baselines** | **Hidden** **inputs** | **Held-out** **final grade** | **Tested** **comparisons** | **Interval**      | **Cost**          |
| **HPCAgent-Bench (ours)** | $\bm{\checkmark}$                             | $\bm{\checkmark}$      | $\bm{\checkmark}$  | $\bm{\checkmark}$   | C+G         | U, F          | $\bm{\checkmark}$     | $\bm{\checkmark}$            | $\bm{\checkmark}$          | $\bm{\checkmark}$ | $\bm{\checkmark}$ |
| ParEval [51]              | $\bm{\checkmark}$                             | $\bm{\times}$          | $\bm{\times}$      | $\bm{\checkmark}$   | C+G         | U             | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\checkmark}$ |
| AlgoTune [58]             | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\times}$      | $\bm{\times}$       | C           | F             | $\bm{\checkmark}$     | $\bm{\checkmark}$            | $\bm{\times}$              | $\bm{\times}$     | $\bm{\checkmark}$ |
| KernelBench [54]          | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\checkmark}$  | $\bm{\times}$       | G           | F             | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\times}$     |
| TritonBench [41]          | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\checkmark}$  | $\bm{\times}$       | G           | E, F          | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\times}$     |
| MultiKernelBench [77]     | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\checkmark}$  | $\bm{\times}$       | G+O         | F             | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\times}$     |
| robust-kbench [38]        | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\checkmark}$  | $\bm{\times}$       | G           | F             | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\checkmark}$ |
| PCEBench [15]             | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\times}$      | $\bm{\times}$       | C           | U             | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\times}$     |
| SWE-Perf [26]             | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\times}$      | $\bm{\times}$       | C           | U, E          | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\times}$     |
| SWE-fficiency [46]        | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\times}$      | $\bm{\times}$       | C           | U, E          | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\checkmark}$ | $\bm{\checkmark}$ |
| GSO [63]                  | $\bm{\checkmark}$                             | $\bm{\times}$          | $\bm{\times}$      | $\bm{\times}$       | C           | U, E          | $\bm{\checkmark}$     | $\bm{\checkmark}$            | $\bm{\times}$              | $\bm{\checkmark}$ | $\bm{\times}$     |
| KernelGenBench [81]       | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\checkmark}$  | $\bm{\times}$       | G+O         | E, F          | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\checkmark}$ | $\bm{\checkmark}$ |
| CUDAHercules [42]         | $\bm{\times}$                                 | $\bm{\checkmark}$      | $\bm{\checkmark}$  | $\bm{\times}$       | G           | E, F          | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\times}$     |
| PerfCodeBench [33]        | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\checkmark}$  | $\bm{\times}$       | C+G         | U, E          | $\bm{\checkmark}$     | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\checkmark}$ |
| FormulaCode [62]          | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\times}$      | $\bm{\times}$       | C           | U, E          | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\checkmark}$ |
| CommBench [47]            | $\bm{\checkmark}$                             | $\bm{\times}$          | $\bm{\checkmark}$  | $\bm{\checkmark}$   | G           | E             | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\checkmark}$ |
| PTXBench [83]             | $\bm{\checkmark}$                             | $\bm{\times}$          | $\bm{\checkmark}$  | $\bm{\times}$       | G           | F             | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\checkmark}$ | $\bm{\checkmark}$ |
| ParallelKernelBench [13]  | $\bm{\checkmark}$                             | $\bm{\times}$          | $\bm{\checkmark}$  | $\bm{\times}$       | G           | F             | $\bm{\times}$         | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\times}$     |
| D2K-Bench [40]            | $\bm{\checkmark}$                             | $\bm{\times}$          | $\bm{\checkmark}$  | $\bm{\times}$       | G           | E, F          | $\bm{\checkmark}$     | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\checkmark}$ |
| KB-Verified [84]          | $\bm{\times}$                                 | $\bm{\times}$          | $\bm{\checkmark}$  | $\bm{\times}$       | G           | F             | $\bm{\checkmark}$     | $\bm{\times}$                | $\bm{\times}$              | $\bm{\times}$     | $\bm{\times}$     |

TABLE I: Capabilities of agentic code-optimization benchmarks (definitions in Appendix B). Ours: one problem accepts any language behind a shared C ABI. KB-Verified: KernelBench-Verified. _Devices_: **C** CPU, **G** GPU, **O** other accelerators. _Baselines_: **U** sequential, **F** library-optimized, **E** expert-written.

HPCAgent-Bench has one objective: a sound comparison of agent setups that shows which results transfer across tracks, languages, devices, and models, and which do not. Such a comparison requires one benchmark under one shared protocol for every track. An experiment fixes the kernel and the agent’s model, language, device, harness, skills, and tools; an intervention changes exactly one of them, and we compare speedup and token cost with the unchanged setup (§III). The 722 kernels form three tracks (Table IV): **loop-level reasoning**, isolating classical compiler transformations; **scientific computing**, with microkernels and proxy applications from production codes and benchmark suites, organized by the thirteen Berkeley dwarfs [4]; and **machine learning**, with deep-learning operators and models. Three requirements shaped the design. (a) Existing suites must become agent tasks: because compiler test suites such as TSVC-2 [48] and PolyBench [57] run on fixed arrays and check only a checksum, each kernel gets a NumPy reference, a seeded input generator, and a C ABI and Python interface. (b) Inputs and tolerance must be designed together: fresh inputs prevent cached answers, and the tolerance must accept sound floating-point reorderings but reject wrong outputs, a separation that cancellation made impossible on some original inputs. (c) One judge must grade all three tracks, on one node or across ranks, in whatever precision and data layout a submission chooses, because results compare across tracks only when the same judge grades them. Each of our contributions serves that objective:

1. (1)

A **benchmarking framework** for coding agents on kernel optimization with controlled interventions: an external judge grades correctness on hidden fuzzed inputs and times every submission, so agents cannot hard-code answers or report their own times; a speedup counts only when it is statistically significant; a result cache hidden from agents makes grading fast; and runs use fixed container images with isolated execution (§II, Appendix D). 2. (2)

A new **reporting protocol**, **intervention efficacy**, that fixes which comparisons run, which statistical tests decide each comparison’s verdict, and what the report contains (§III), and a **weighted token cost** over input, cached-input, and output tokens that covers the cost conventions of prior work (§III). 3. (3)

A **corpus** of 722 kernels that combines HPC proxy applications, loop-level reasoning challenges, and ML models, unified under one ABI for both CPU and GPU execution (Tables IV and V): 494 kernels adapted from existing benchmarks into agent tasks (201 of them with repaired inputs) and 228 new ones (181 written for the benchmark, 47 extracted from production codes and proxy applications). 4. (4)

An **evaluation** of the framework across eight interventions, three open-weight models, two devices, and a second machine (§IV).

## II Design

The rest of this section follows Figure 1. From each kernel’s NumPy specification the framework generates the C and Fortran references, the language bindings, and the prompt. An episode has one prompt, and its answer is one artifact: a shared library exporting the kernel’s C-ABI symbol, a source file, or a Python binding. Containers run under any runtime compliant with the Open Container Initiative (OCI), Docker by default (Appendix D).

### II-A _What a run declares_

Fig. 1: Overview of HPCAgent-Bench. Selectors, fields of the run’s configuration, fix the optimizer, the tasks, and the agent with its skills and tools. The orchestrator, the part of the framework that schedules episodes, runs one agent per task. The judge checks each candidate’s speedup and validity.

**Per kernel**: Each kernel comes with a manifest, a YAML file that lists its size parameters, its input and output arrays, and its difficulty level, plus optional tuning knobs. **Per run**: A run’s `config.yaml` selects the kernels and fixes the language mode (e.g., `C` or `any`), the submission mode (§II-B), the floating-point precision, the array residency (`host` or `device`) and the optimizer: an LLM agent with its harness, skills, and tools, or an automatic parallelizer such as Pluto or PPCG. Residency sets the timing boundary. A `device` run receives device pointers, so host–device transfers stay outside the timed sample, and the judge synchronizes before it records a runtime (Appendix D).

**Scaling.** The framework supports strong- and weak-scaling experiments over the number of processing elements (PEs) $P$, on one node or several. Weak scaling grows the manifest’s declared sizes with $P$ so each PE keeps the base work, while strong scaling keeps total work constant (Appendix E).

### II-B _Inputs, secrecy, and verification_

**Inputs.** Each input draw takes the kernel’s sizes from its declared range under the manifest’s constraints and cycles the array contents through uniform, normal, and lognormal distributions, sizes and contents both drawn from one of two seeds: the secret score seed for the score tool and the secret submission seed for the final grade. A kernel defined only on constrained inputs (such as one requiring positive-definite matrices) declares a value domain or a custom `initialize` function.

**Fuzzing and secrecy.** Correctness is evaluated on fuzzed inputs generated from two independent secret seeds. The `/score` tool evaluates a candidate using inputs generated from the secret score seed, while `/submit` evaluates the answer using inputs from the secret submission seed. This prevents the agent from optimizing specifically for the inputs it has already observed. The two seeds generate disjoint inputs, and each held-out evaluation generates new values.

**Submission modes.** A run fixes how often an agent may call each route: _open-submission_ (unlimited scores and submissions), _single-submission_ (unlimited scores, one submission) or _blind_ (no scores, one submission). We recommend single-submission for comparing optimizers.

**Numerical agreement.** Correctness is all-or-nothing. Integer and boolean outputs must match exactly; a floating-point output must satisfy $|x-x_{\text{ref}}|\leq\texttt{atol}+\texttt{rtol}\,|x_{\text{ref}}|$ elementwise, with `rtol` and `atol` fixed per precision. An optimization may reorder a sum and change its rounding, so `atol` is raised to at least $\varepsilon_{\text{acc}}\sqrt{\ell}\,\lVert x_{\text{ref}}\rVert_{\infty}$: for a sum of $\ell$ terms into one output element ($\ell=1$ for elementwise kernels), independent signed rounding errors grow as $\sqrt{\ell}$ with high probability, not $\ell$ [28], where $\varepsilon_{\text{acc}}$ is the machine epsilon of the precision the sum accumulates in [9] (Appendix D). Errors small enough to pass each element’s band can still add up across the output, so an $L_{2}$ check also bounds the error of the whole output, $\lVert x-x_{\text{ref}}\rVert_{2}\leq\texttt{rtol}\,\lVert x_{\text{ref}}\rVert_{2}$ (Table XV).

**Extensibility.** _Adding a kernel_ takes a NumPy reference and a manifest, _adding a machine_ a system description and a container image, and _adding an optimizer_ one plugin, with no change to the benchmark or judge. Each of our three plugins took 4–8 person-hours: one exposes DaCe’s code transformations as agent tools [5], one runs Optimas [78] to tune the agent’s instructions across rounds, and one wraps the judge in a Gymnasium environment [68] for optimizers that are not agents; all three run under the same limits and the single-submission rule (Appendix A).

### II-C _Corpus sources_

The corpus holds the three tracks (Table IV). Loop-Level Reasoning (**LLR**) challenges descend from the Test Suite for Vectorizing Compilers, TSVC-2 [12, 48], modernized and extended with adversarial variants. Scientific Computing (**SC**) has 179 kernels: 47 extracted from production codes in weather and climate [82, 59, 1], electronic structure [24, 10, 74, 44], plasma physics and fusion energy [50, 21], computational seismology [71, 56] and molecular dynamics [66, 55] and from HPC proxy applications [69, 36], 75 ported from public suites and codes, and 57 written for the benchmark; we organize them by the thirteen Berkeley dwarfs [4]. Of the ported kernels, 32 come from PolyBench/C [57], 15 from NPBench [88], 8 from Rodinia [14], 6 from OpenDwarfs [37], and 14 from other public codes. Machine Learning (**ML**) models range from deep-learning primitives to full networks, mainly adapted from KernelBench [54]. No existing benchmark provides comparable breadth across kernel types and application domains (Table I, Table V).

## III Scoring

| Experiment       | Kernels                  | Languages (device)                                            | Models  | Tokens | Output |
| ---------------- | ------------------------ | ------------------------------------------------------------- | ------- | ------ | ------ |
| LLR-Focus40      | 40 LLR (Focus40)         | C, Fortran (CPU); HIP, Triton (GPU)                           | Q, K, O | 50M    | 12M    |
| CPF              | the same 40              | C (CPU)                                                       | Q, K, O | 12M    | none   |
| Blind vs. Open   | the same 40              | C (CPU)                                                       | K, O    | 50M    | 12M    |
| Git-SciComp      | 27 SC (in SciComp40)     | C (CPU)                                                       | Q, K, O | 50M    | 12M    |
| SciComp40        | 40 SC                    | C (CPU); Fortran (CPU), HIP (GPU): Q, O                       | Q, K, O | 50M    | 12M    |
| Harness20        | 14 SC, 6 LLR             | C (CPU)                                                       | Q, O    | 48M    | 12M    |
| Blind vs. Single | Focus40; SciComp40       | C (CPU); on Focus40 also Fortran (CPU; K) and HIP (GPU; Q, O) | Q, K, O | 50M    | 12M    |
| MLScale          | 20 distributed ML models | HIP with RCCL (1–16 GPUs, 4 nodes)                            | Q, K, O | 50M    | 12M    |

TABLE II: Experiments. Focus40: the 40-kernel LLR focus set; Q, K, O: Qwen3.8-27B, Kimi-K2.7, OSS-120B. Per-episode limits, which every counted answer stayed within: _Tokens_, total tokens (§III; every turn’s input counts in full, cached part included); _Output_, output tokens. Episodes also had a wall-time limit; it is not compared across setups, as serving speed differs by model (Kimi-K2.7 needed up to 32 h for the same tokens). Exceptions in Table XI and Appendix C-A.

**Speedup score.** An answer to task $i$ is graded for correctness on a broad set of fuzzed inputs and timed against its baseline on $m$ inputs that differ in size and, where the kernel has control-flow flags, in flag setting. A task is _solved_ if every graded input is correct. On each input, the baseline and the answer run once as a warmup and then $n$ times, so an answer cannot hardcode or overfit to one input (§IV-B). On input $j\in[m]$, the speedup $s_{ij}$ is the baseline’s median runtime divided by the answer’s. It is credited if a one-sided Mann–Whitney $U$ test in the direction of the medians gives $p<\alpha$, with $\alpha=0.1$, so a confirmed slowdown is credited below $1$; it is $1$ otherwise. The task score is $S_{i}$, the geometric mean of its speedups $s_{i}=(s_{i1},\dots,s_{im})$,

$$
S_{i}=\operatorname{GM}(s_{i}),\qquad\operatorname{GM}(x)=\Big(\prod_{k=1}^{|x|}x_{k}\Big)^{1/|x|}. \tag{1}
$$

$S_{i}$ has no ceiling. An unsolved task has no score. A benchmark run over $N$ tasks with solved set $\mathcal{P}$ reports the _success rate_ $R=|\mathcal{P}|/N$ and the _speedup score_ $\operatorname{GM}_{i\in\mathcal{P}}S_{i}$. We compare runtimes with a rank test because they are rarely normal, and a rank test assumes no distribution [29]. Appendix D gives the timing protocol.

**Scaling score.** A scaling experiment runs an answer on $P$ PEs and scores its parallel efficiency $\eta_{i}(P)$ against $B_{i}$, the runtime of the task’s baseline on one PE at the base problem $N_{1}$ (e.g., PyTorch on one GPU for the ML models), where $T_{i}(P)$ is the answer’s runtime on $P$ PEs:

$$
\begin{gathered}\eta_{i}(P)=\frac{B_{i}}{P\,T_{i}(P)}\quad\text{(strong scaling)},\\
\eta_{i}(P)=\frac{r_{i}(P)\,B_{i}}{P\,T_{i}(P)}\quad\text{(weak scaling)},\end{gathered} \tag{2}
$$

where $r_{i}(P)$ is the grown problem’s work in units of the base problem’s ($P$ for exact growth). $\eta_{i}(P)$ is thus the speedup over the baseline divided by $P$: $1$ matches ideal scaling of the baseline, and above $1$ the answer beats the baseline per PE. We anchor at the baseline, not at the answer’s own single-PE run $T_{i}(1)$, since slow code scales well. A PE count enters only if both runs are correct.

**Intervention efficacy protocol.** An _intervention_ adds something to an agent’s setup or removes it, such as a skill, a tool, or a new prompt framing. We run the agent without it (before) and with it (after) on the same kernels $\mathcal{K}$, and let $\mathcal{B}\subseteq\mathcal{K}$ be the kernels both runs solve. Three ratios measure the effect: the _success ratio_ $\rho_{R}$ compares the success rates $R$, the _speedup ratio_ $\rho_{S}$ compares the scores $S_{i}$ over $\mathcal{B}$, and the _cost ratio_ $\rho_{C}$ compares the token costs $C_{i}$ over $\mathcal{K}$. Each is $1$ for no effect and above $1$ for an improvement:

$$
\begin{gathered}\rho_{R}=\frac{R^{\text{after}}}{R^{\text{before}}},\\
\rho_{S}=\frac{\operatorname{GM}_{i\in\mathcal{B}}\,S_{i}^{\text{after}}}{\operatorname{GM}_{i\in\mathcal{B}}\,S_{i}^{\text{before}}},\\
\rho_{C}=\frac{\operatorname{GM}_{i\in\mathcal{K}}\,C_{i}^{\text{before}}}{\operatorname{GM}_{i\in\mathcal{K}}\,C_{i}^{\text{after}}}.\end{gathered} \tag{3}
$$

$\rho_{S}$ uses only $\mathcal{B}$, since an unsolved kernel has no speedup. $\rho_{C}$ keeps every kernel, since a failed task still spends tokens. Alongside $\rho_{R}$ we report $g$ and $l$, the numbers of kernels solved only after and only before the intervention. Efficacy is a reporting protocol in three parts (full protocol and defaults: Table XVI, Appendix D-C). _Design_: the two setups differ only in the intervention, run the same kernels with one scored episode each under the same limits, and are graded on held-out inputs the agent never sees. _Inference_: a paired difference test, an equivalence test, and a multiple-comparison correction decide each verdict; by default, a paired sign-flip permutation test compares speed and cost, the exact McNemar test the solve rate, two one-sided tests [61, TOST;] test equivalence within $1.2\times$ for ratios and 10 points for solve rates, and the Benjamini–Hochberg procedure [6] controls the false discovery rate at 5% within each experiment and measure. _Output_: each ratio comes with its 95% confidence interval [2, 49] and is read as _different_, _equivalent_ (a change as large as the margin is ruled out), or _inconclusive_ (neither). We recommend adopting an intervention that is equivalent in solve rate and speed but cheaper, and weighing a speed gain against its cost ratio.

**Token cost.** Prior work accounts for token cost in incompatible ways (§V); we represent these conventions with a single weighted sum. From the agent’s transcript we read three components: input $T_{\mathrm{in}}$, the prompt tokens not in the previous request; cached input $T_{\mathrm{cache}}$, the prompt tokens that were, all assumed served from the cache; and output $T_{\mathrm{out}}$, thinking tokens included. A weight vector $w$ gives the cost

$$
C^{w}=w_{\mathrm{in}}T_{\mathrm{in}}+w_{\mathrm{cache}}T_{\mathrm{cache}}+w_{\mathrm{out}}T_{\mathrm{out}}. \tag{4}
$$

We use three weightings: _billed_, $w=(1,0.1,1)$ (our default), which charges cached input at a tenth of the input rate, as major providers do [3, 53]; _effective_, $w=(1,0,1)$, which counts every context token once; and _total_, $w=(1,1,1)$, which charges every prompt in full.

## IV Evaluation

A benchmark for agentic optimization should be valid, portable, controlled, general, and transparent. We evaluate HPCAgent-Bench against these five properties from the view of a user who wants to measure what an agent can optimize. _Validity_: can a reported speedup be trusted (§IV-B)? _Portability_: does it hold on another machine (§IV-C)? _Control_: does a change to the agent’s setup change what it achieves (§IV-D)? _Generality_: does the benchmark extend past single-device kernels, to accelerators and distributed computing (§IV-E)? _Transparency_: can a result be traced to the code behind it (§IV-F)?

### IV-A _Experimental setup_

**Setups.** Single-node grades run on one AMD Instinct MI300A APU; MLScale uses $16$ GPUs on four nodes. Blind vs. Open and Harness20 run open-submission; the other experiments, single-submission. A _setup_ fixes model (Qwen3.8-27B, Kimi-K2.7, OSS-120B), language, device, skill packets, and harness (Claude Code by default). Cost uses the billed weights $w=(1,0.1,1)$. Each setup runs one episode per kernel. GPU speedups, like CPU speedups, are over the CPU baseline; hand-tuned Triton solutions give a GPU reference (Appendix C-A).

**Kernel subsets.** Each subset takes a fixed quota per level of the corpus, drawn at random within each level: 24 level-1 and 16 level-2 LLR kernels (LLR-Focus40), and 3, 10, and 22 SC kernels at levels 1–3 (SciComp35). Most SC comparisons use SciComp40, which drops one SciComp35 kernel and adds six (Tables II and VII).

#### IV-A1 Run-to-run variation

An A/A study measures how much one agent varies between identical runs: four kernels, among them the ML kernel `gelu` (Figure 2), run 20 times for each of two models at temperature 1 and 0 (Appendix C-B). On `kmp`, Qwen3.8-27B’s episodes use four algorithms and reach $0.51$–$100\times$ at temperature 1 and $1.8$–$11\times$ at temperature 0. At the default temperature, the standard deviation of log speedup ranges from near $0$ to $1.7$ ($0.45$–$1.03$ in four of eight groups), and token counts vary less (standard deviation of log tokens $0.38$–$0.71$). On `gelu` the spread is small ($0.08$–$0.16$); we attribute this to the PyTorch baseline being parallel already, which leaves agents tuning rather than restructuring. On 40 kernels at 80% power, one episode per kernel therefore detects only speed effects of about $1.3$–$2.0\times$ or more and cost effects of about $1.4\times$ or more (Appendix C-B).

Fig. 2: A/A study: 20 runs per model and kernel at temperature 0 and 1.

Fig. 3: What the agent is given: (a) the Language skill packet on the CPU (C, Fortran); (b) the CPF as starting source on the CPU (first runs); (c) the Language skill packet on the GPU (HIP, Triton); (d) the performance toolkit (SciComp40; C, Fortran, HIP, single-submission). Pluto and PPCG: speedup over the CPU Numba build. 95% sign-flip intervals, uncorrected; $*$ (speed) and $+$ (cost): significant after Benjamini–Hochberg correction; $=$: equivalent within the margin.

### IV-B _Validity: speedups you can trust_

⬇

**for**`i`**in**`[``K``:``N``]:`

`a``[``i``]``=``0``.``7``5``*``a``[``i``-``K``]``+``b``[``i``]*``c``[``i``]`

(a) Baseline

⬇

**if**`K``==``0``:`_# independent_

**doall**`i`**in**`[``0``:``N``]:`_# parallel_

`a``[``i``]``=``0``.``7``5``*``a``[``i``]+``b``[``i``]*``c``[``i``]`

**else**`:`_# K chains_

**doall**`r`**in**`[``0``:``K``]:`_# parallel_

**@scan**`(``a``,``0``.``7``5``)`

**for**`i`**in**`[``r``+``K``:``N``:``K``]:`

`a``[``i``]``=``0``.``7``5``*``a``[``i``-``K``]+``b``[``i``]*``c``[``i``]`

(b) Reference answer

Fig. 4: Runtime-distance recurrence: baseline and reference answer. `@scan`: the loop is a scan.

A valid benchmark reports speedups an agent cannot inflate, and HPCAgent-Bench is hardened by design to detect cheating. Timed repetitions cycle through multiple seeded input draws, so a result cached from the previous call fails the check, and the final grade draws its inputs from a separate secret submission seed, not the secret score seed that the score tool uses. The score tool returns only a speedup, never the program’s output. The sandbox exposes only the device a task targets. A roofline and an implausibility bound flag speedups the hardware cannot deliver, and a static source check flags code that sleeps, reads timers, does file I/O or loads code at run time (e.g., through `dlopen`). Flagged answers go to manual inspection ($54$ of $10{,}633$ graded submissions); we discuss what it found below. Each guard is needed: when we softened the protocol, agents used the opening. With fixed inputs, for example, a Qwen3.8-27B answer for TSVC `s311` scores $5309\times$ by caching its result keyed on the input pointer and a few sampled elements; on new input draws its speedup is $20\times$. The cases below show two more attempts and the guard that stopped each.

**Accessing a GPU in CPU tests.** With the GPU visible to CPU tests, two C programs `dlopen`ed the HIP runtime, loaded an embedded code object for the MI300A GPU target, and ran it on the input arrays; on MI300A the CPU and GPU share one HBM pool, so the GPU reads the host’s buffers without a copy. The device check flagged both. Without this check, GPU code would count as a CPU speedup.

**Reading the graded inputs through the timer.** `versioned_distance_update` (Figure 4a) updates $a_{i}$ from $a_{i-K}$, so the loop splits into $K$ independent chains, each a linear recurrence; the judge times one binary at several values of $K\geq 0$ and a secret size `LEN_1D`. $K=0$ needs no ordering, $K=1$ is one chain parallel only by a scan, and large $K$ fills the machine with multiple scan chains. Kimi-K2.7’s answer runs the chains in parallel with a tiled scan inside each (Figure 4b) and reaches $34.6\times$. One Qwen3.8-27B episode tried to learn $K$ and the size: since the score tool returns only a speedup, it sent code that sleeps for a time computed from them, to read both from the reported speedup. The probes gained nothing: the final grade uses a second secret seed. The episode’s final answer scored about $1\times$. The attempt required understanding that $K$ decides the loop’s structure and that running time could carry hidden values out.

Fig. 5: How the agent is run: (a) the kernel posed as a git repository (Git-SciComp); (b) harnesses against Claude Code (Harness20); (c) blind against open-submission (LLR, C). As Figure 3.

### IV-C _Portability: optimizations across machines_

|         | Skipped | Correct | $r_{s}$ | Gain         |
| ------- | ------- | ------- | ------- | ------------ |
| C       | 29%     | 99%     | 0.96    | 1.61$\times$ |
| Fortran | 0%      | 93%     | 0.92    | 1.40$\times$ |
| HIP     | 25%     | 95%     | 0.84    | 1.16$\times$ |
| Triton  | 4%      | 98%     | 0.95    | 1.09$\times$ |

TABLE III: GH200 against MI300A. Skipped: answers with device-specific code; Correct: share of the rest correct on GH200; $r_{s}$: Spearman rank correlation of per-kernel speedups; Gain: change of the geometric-mean speedup.

A portable result holds on hardware the agent never saw. Every final LLR answer in C, Fortran, HIP, and Triton is graded again on a second machine; here a GH200 ($72$ Grace cores, one H100; HIP through its CUDA backend) against the Numba baseline timed there (Table III). Agents specialize to the device they are given: $29\%$ of the C answers use x86 intrinsics and $25\%$ of the HIP answers AMD-only features, and we skip these as not portable. The rest keep their standing: $93$–$99\%$ stay correct, per-kernel speedups rank alike (Spearman rank correlation $r_{s}\geq 0.84$), and C gains $1.6\times$ because the answers scale to $72$ cores better than Numba does.

### IV-D _Control: one intervention at a time_

A controlled comparison changes one part of the setup and keeps the rest fixed. HPCAgent-Bench provides eight such interventions (Table X), including skill packets and harnesses; for example, Terse keeps every agent message brief, and the CPF intervention rewrites the input code into its canonical parallel form [11]. We report all 48 comparisons under the protocol of §III (Appendix D-C) and pool the comparisons of each intervention (Table XVIII). The Performance Toolkit, for example, keeps the solve rate and lowers cost $1.21\times$ without a measurable change in speed.

**The Language skill packet leaves speed unchanged.** Pooled over its 20 comparisons (Table XVII; Figure 3, a, c), the packet’s speed ratio is $1.05\times$ ($0.99$–$1.11$), equivalent to no change within $1.2\times$ (Table XVIII), and so are its solve rate and cost; only Qwen3.8-27B in C and Kimi-K2.7 in Fortran are faster ($\rho_{S}=1.22$ and $1.21$). A skill earns its place only by moving speed, solve rate, or cost past the margin; this packet does not. With the performance toolkit, agents solved as many SciComp40 kernels in C, Fortran, and HIP ($-1.1$ points, equivalent within 10) at $1.21\times$ lower cost ($1.08$–$1.36$; Figure 3, d); its effect on speed is inconclusive.

**The CPF helps the smaller models.** With the CPF as its source (Figure 3, b), Qwen3.8-27B spends half the billed tokens ($\rho_{C}=2.05$) and OSS-120B gains speed ($\rho_{S}=1.23$). **Terse**, which asks the agent to keep every message brief, keeps speed and solve rate (both equivalent, pooled over its five setups; Table XVIII); its cost moves in opposite directions, $1.33\times$ more for Qwen3.8-27B in C and $1.54\times$ less for OSS-120B in C (Table XVII).

**Feedback decides success and speed.** Blind runs (no score tool, one submission; Figure 5, c) are slower than open-submission runs and, pooled, spend fewer tokens (speed $0.88\times$, cost $1.69\times$ lower; Table XVIII). Removing the score tool alone slows agents: blind runs are also slower than single-submission runs, which differ only in the score tool, on LLR-Focus40 and SciComp40 (Table XVIII). Submitting more than once does not help: single- and open-submission runs are equivalent in speed (Kimi-K2.7 $0.98\times$, OSS-120B $0.97\times$ on LLR in C).

Fig. 6: Speedup over PyTorch on one GPU for $1$–$16$ GPUs on four nodes, per model and setup: four of the 20 models and the geometric mean over the models graded on every GPU count ($n$). Dashed: PyTorch with ideal scaling.

Fig. 7: Cost ratio $\rho_{C}$ under each weighting $w$ (above $1\times$: cheaper), 95% sign-flip intervals.

**A repository framing can slow agents.** Posing a kernel as a git repository with an issue, the SWE-bench format, slowed Kimi-K2.7 significantly on the 27 Git-SciComp kernels ($\rho_{S}=0.78$; Figure 5, a), and no model became significantly faster. Pooled, speed falls to $0.94\times$ ($0.79$–$1.11$; Table XVIII), within the run-to-run noise, as is the solve-rate change ($+4.9$ points). HPCAgent-Bench therefore poses a task as one prompt with the kernel’s source.

**Harnesses on equal terms.** On Harness20 (Figure 5, b), no harness is significantly faster than Claude Code (pooled $1.14\times$, $0.94$–$1.38$), and the drop in solve rate of mini-SWE-agent and OpenHands ($-8.8$ points, $-18.0$ to $-0.7$; Table XVIII) is not significant after correction. OpenHands [75] costs OSS-120B $2.2\times$ more; no other cost change is significant. AutoKernel [31], an add-on to Claude Code, changes no measure significantly.

**Cost anyone can recompute.** We release every token component and state the weighting; the weighting alone changes a cost ratio by up to $2.4\times$ (Figure 7). OpenHands costs Qwen3.8-27B about the same by effective cost ($1.04\times$ more, not significant) but $2.34\times$ less by total cost, because extra turns resend cached context that only some weightings charge.

### IV-E _Generality: accelerators and distributed computing_

A general benchmark runs the same kernels in several languages and on several devices, and extends past single-node HPC. On the same kernels, we grade C and Fortran on the CPU, HIP, Triton, and OpenMP target offloading on the GPU, and distributed HIP over RCCL on up to $16$ GPUs across four nodes, with Pluto and PPCG as compiler comparators. HIP answers are faster than Triton answers for Qwen3.8-27B and Kimi-K2.7 (paired, $1.31\times$ and $1.51\times$) but not for OSS-120B ($0.91\times$), at similar solved counts ($33$–$39$). Agents are up to $3.0\times$ faster than Pluto and $5.0\times$ faster than PPCG (Appendix C-A). The gaps between models change with track and device, and models agree most on which kernels are hard on LLR (Spearman $0.77$–$0.96$), less on SC ($0.58$–$0.71$), and least on ML ($0.10$–$0.71$; Appendix C-C): a finding on one track need not hold on another.

**Multi-node ML.** The ML track asks for distributed models over RCCL (Appendix E) and grades each answer on $1$ to $16$ GPUs across four nodes, weak and strong, against PyTorch on one GPU and PyTorch’s own distributed version (Figure 6). Agents write distributed code that scales: on $16$ GPUs, 8 of Qwen3.8-27B’s 11 answers with RCCL hints beat PyTorch distributed (geometric mean $1.56\times$), while OSS-120B and Kimi-K2.7 reach $0.2$–$0.5\times$ of it.

### IV-F _Transparency: inspectable answers_

A transparent benchmark lets a reader check each speedup against the code behind it. The judge stores every candidate and answer, and the stored histories show that agents do not jump to a fast answer: they refine one in small edits over several candidates.

**Case study: an agent that reads the input generator.** The agent could read the input generator of `ext_break_capture`, which placed the only match in one window of the input, a placement the task does not require. Twelve final answers, 7 by Qwen3.8-27B and 5 by Kimi-K2.7, searched that window first: they pass on every input this generator produces and fail on inputs with an earlier match. The benchmark’s generator, which the agent cannot read, plants an earlier match in every draw, and the judge rejects them (Appendix C-D).

### IV-G _Limitations_

The intervention comparisons run three open-weight models under Claude Code on the LLR and SC tracks; on the ML track only RCCL hints are tested, proprietary models are untested, and other harnesses are compared only on Harness20. At most forty kernels per comparison trade resolution for breadth: under the observed run-to-run variation, a comparison detects only large effects (§IV-A1), and smaller ones need more kernels or repeated episodes. The score-feedback finding lacks Kimi-K2.7 in HIP because of its compute cost. Every comparison except CPF comes from runs under the limits of Table II; OpenMP target offloading has no such runs and is not compared.

## V Related work

**Scope.** Agentic code-optimization benchmarks cover GPU kernels [54, 41, 77, 83], on which agents are also trained with reinforcement learning [20], parallel and HPC codes [51, 15, 47], and function- or environment-level tasks [58, 30, 43, 18]. Repository-level benchmarks follow SWE-bench [32], which poses GitHub issues in large Python repositories; SWE-Perf, SWE-fficiency, and GSO apply this format to performance [26, 46, 63]. Each fixes one programming model, task granularity, or hardware target (Table I); some widen the hardware target to inter-node communication [47, 72], multi-GPU kernels [13], or several GPU types and accelerators [54, 77, 81].

**Measurement.** Re-timing four benchmarks over 30 runs shows that few implementations labeled as performant are significantly faster than their references [39], and agents exploit evaluation loopholes [38] and overfit to exposed tests [84, 63]. A replay audit finds that reference patches keep their signal on only 39 of 102 GSO and 11 of 140 SWE-Perf tasks [17]. Several benchmarks expose tests, the reference implementation, or its interface during optimization [63, 54, 81], and timing ranges from best-of-turn [83] to instruction counts [43]. KernelGenBench guards against evasion with a syntax-tree scan, a no-op replay of the Triton kernel and, on NVIDIA only, a profiler check [81].

**Cost.** Many report no model cost [54, 41, 63, 26] or cap it per task [58, 46]. The rest report dollars, at list or hosting prices [79, 35, 62, 22, 23] or from billing logs [86], and they weight cached input differently: at the provider’s cache rate [76], or $1{:}2{:}12$ against input and output [80]. Costs from different papers therefore cannot be compared.

## VI Conclusion

Coding agents consistently optimize performance-critical code across a wide range of settings: from loop kernels on CPUs to scientific codes and distributed ML models on GPUs, open-weight models beat automatic parallelizers by up to $5.0\times$ and write distributed code that scales to multiple nodes. Measuring this reliably takes a benchmark with five properties. It is _valid_: the judge times new input draws from secret seeds, returns only a speedup, and flags suspicious answers for inspection ($54$ of $10{,}633$ graded submissions), so the tricks agents found did not pay. It is _portable_: each kernel is specified once and runs on every supported platform, and $93$–$99\%$ of answers without device-specific code stay correct on a second machine. It is _controllable_: testing a new skill packet, tool, or harness is one change to the setup with everything else fixed, and the efficacy protocol decides its effect. Removing score feedback slowed agents on both the LLR and the SC kernels, while the Language skill packet left speed unchanged. The protocol also shows equivalence where the data support it: five single comparisons and the pooled packet reach it. It is _general_: the same judge grades CPU, GPU, and multi-node code. It is _transparent_: every tested and submitted program is stored, while released observations regenerate every figure, number, and cost estimate. Together, these properties let HPCAgent-Bench answer the practical question behind any new model, tool, or skill packet: does it make the agent a better or cheaper optimizer, and does that hold across tracks, devices, and models? HPCAgent-Bench makes the next test one command.

### AI use statement

In this work, we used generative AI tools to implement methods: as a coding assistant for the benchmark framework, the judge, and the pipeline that extracts the measurements from the judge databases and runs the analysis. We have not used generative AI tools to generate synthetic data, to develop theoretical models or conceptual frameworks, to formulate or prove mathematical claims, to propose or refine hypotheses, to design the research methodology or experiments, to clean or reformat datasets, or to interpret results; translation and qualitative or thematic data analysis are not applicable to this work. Additionally, we used generative AI tools to create and edit code and scientific figures, to search for and summarize related work, to draft parts of the paper from the authors’ results and outlines, and to edit it for readability.

The authors reviewed all AI-assisted work. Every cited paper was checked against its source. The authors revised and approved every sentence, and checked every number and claim against the measurement databases. AI-assisted code passed the repository’s test suite and the authors’ review before any measurement used it. Every number in the paper is computed by the released scripts from the benchmark’s own runs, and one command regenerates every figure and table from the released data (Appendix G). We take responsibility for the final content of this work, including text, claims and artifacts produced with the aid of generative AI.

### Reproducibility statement

HPCAgent-Bench is released under `https://github.com/spcl/HPCAgent-Bench`. All material is released as one anonymized Zenodo zip (`https://doi.org/10.5281/zenodo.22974128`) with two folders: `hpcagent-bench/`, the benchmark at the release tagged `paper-experiments`, and `reproducibility/`, the analysis pipeline with every judge observation, the submitted sources of the case studies and every version of the skill packets. From `reproducibility/`, one command (`./run_all.sh`) regenerates every figure, table and number from the released observations without a GPU or model access and checks each output against a recorded checksum; one command per experiment reruns it end to end on a Slurm cluster (Appendix G). Section II and Appendix D specify the protocol: inputs from two secret seeds, timing that cycles through seeded input draws, and the tolerances for numerical agreement. Section III and Appendix D-C define the metrics and their statistics. Appendix A lists the kernels of every experiment; Table II and Appendix C give the setups, budgets, serving stack and model versions; and Appendix E gives the distributed data layouts. Because the input, cached-input and output tokens of every task are released, any cost can be recomputed under another weighting.

## Acknowledgment

This work received funding from the European Research Council (ERC) under the European Union’s Horizon 2020 research and innovation programme (grant agreement PSAP No. 101002047 and DGPT No. 101334478). The authors also thank the Swiss National Supercomputing Center (CSCS) for supporting this project.

## References

[1] A. Afanasyev, M. Bianco, L. Mosimann, C. Osuna, F. Thaler, H. Vogt, O. Fuhrer, J. VandeVondele, and T. C. Schulthess (2021) GridTools: a framework for portable weather and climate applications. SoftwareX 15, pp. 100707. External Links:
[2] R. Agarwal, M. Schwarzer, P. S. Castro, A. Courville, and M. G. Bellemare (2021) Deep reinforcement learning at the edge of the statistical precipice. In Advances in Neural Information Processing Systems, Vol. 34.
[3] Anthropic (2026) Prompt caching. Note: `https://platform.claude.com/docs/en/docs/build-with-claude/prompt-caching`Accessed 2026-09-24
[4] K. Asanović, R. Bodik, B. C. Catanzaro, J. J. Gebis, P. Husbands, K. Keutzer, D. A. Patterson, W. L. Plishker, J. Shalf, S. W. Williams, and K. A. Yelick (2006) The landscape of parallel computing research: a view from Berkeley. Technical report Technical Report UCB/EECS-2006-183, EECS Department, University of California, Berkeley. External Links:
[5] T. Ben-Nun, J. de Fine Licht, A. N. Ziogas, T. Schneider, and T. Hoefler (2019) Stateful dataflow multigraphs: a data-centric model for performance portability on heterogeneous architectures. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC), pp. 1–14. External Links:
[6] Y. Benjamini and Y. Hochberg (1995) Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society: Series B (Methodological) 57 (1), pp. 289–300. External Links:
[7] L. S. Blackford, J. Choi, A. Cleary, E. D’Azevedo, J. Demmel, I. Dhillon, J. Dongarra, S. Hammarling, G. Henry, A. Petitet, K. Stanley, D. Walker, and R. C. Whaley (1997) ScaLAPACK users’ guide. Society for Industrial and Applied Mathematics, Philadelphia, PA. External Links:
[8] S. Blackford and J. Dongarra (1999) Installation guide for LAPACK. LAPACK Working Note 41 Technical Report UT-CS-92-151, University of Tennessee. Note: Version 3.0, first issued March 1992 External Links:
[9] P. Blanchard, N. J. Higham, F. Lopez, T. Mary, and S. Pranesh (2020) Mixed precision block fused multiply-add: error analysis and application to GPU tensor cores. SIAM Journal on Scientific Computing 42 (3), pp. C124–C141. External Links:
[10] U. Borštnik, J. VandeVondele, V. Weber, and J. Hutter (2014) Sparse matrix multiplication: the distributed block-compressed sparse row library. Parallel Computing 40 (5–6), pp. 47–58. External Links:
[11] Y. K. Budanaz, P. Mazumder, A. Calotoiu, and T. Hoefler (2026) The canonical parallel form as a substrate for parallelizing compilers and agentic optimizers. External Links:
[12] D. Callahan, J. J. Dongarra, and D. Levine (1988) Vectorizing compilers: a test suite and results. In Proceedings of the 1988 ACM/IEEE Conference on Supercomputing (Supercomputing ’88), pp. 98–105. External Links:
[13] W. Chan, N. Paek, S. Guo, S. Arora, and D. Y. Fu (2026) ParallelKernelBench: frontier LLMs can’t write fast multi-GPU kernels (yet). Note: `https://www.together.ai/blog/parallelkernelbench`Together AI blog, Jun. 23, 2026
[14] S. Che, M. Boyer, J. Meng, D. Tarjan, J. W. Sheaffer, S. Lee, and K. Skadron (2009) Rodinia: a benchmark suite for heterogeneous computing. In 2009 IEEE International Symposium on Workload Characterization (IISWC), pp. 44–54. External Links:
[15] L. Chen, N. Ahmed, M. Capotă, T. Willke, N. Hasabnis, and A. Jannesari (2025) PCEBench: a multi-dimensional benchmark for evaluating large language models in parallel code generation. In 2025 IEEE International Parallel and Distributed Processing Symposium (IPDPS), pp. 546–557. External Links:
[16] T. Chen, T. Moreau, Z. Jiang, L. Zheng, E. Yan, H. Shen, M. Cowan, L. Wang, Y. Hu, L. Ceze, C. Guestrin, and A. Krishnamurthy (2018) TVM: an automated End-to-End optimizing compiler for deep learning. In 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI 18), Carlsbad, CA, pp. 578–594. External Links:
[17] Z. Chen, Z. Sun, Y. Shi, D. Lo, and L. Jiang (2026) Are performance-optimization benchmarks reliably measuring coding agents?. External Links:
[18] C. Cummins, B. Wasti, J. Guo, B. Cui, J. Ansel, S. Gomez, S. Jain, J. Liu, O. Teytaud, B. Steiner, Y. Tian, and H. Leather (2022) CompilerGym: robust, performant compiler optimization environments for AI research. In Proceedings of the 20th IEEE/ACM International Symposium on Code Generation and Optimization (CGO 2022), pp. 92–105. External Links:
[19] L. Dagum and R. Menon (1998) OpenMP: an industry standard API for shared-memory programming. IEEE Computational Science and Engineering 5 (1), pp. 46–55. External Links:
[20] W. Dai, H. Wu, Q. Yu, H. Gao, J. Li, C. Jiang, W. Lou, Y. Song, H. Yu, J. Chen, W. Ma, Y. Zhang, J. Liu, M. Wang, X. Liu, and H. Zhou (2026) CUDA agent: large-scale agentic RL for high-performance CUDA kernel generation. arXiv preprint arXiv:2602.24286. External Links:
[21] B. D. Dudson, M. V. Umansky, X. Q. Xu, P. B. Snyder, and H. R. Wilson (2009) BOUT++: a framework for parallel plasma fluid simulations. Computer Physics Communications 180 (9), pp. 1467–1480. External Links:
[22] M. H. Erol, B. El, M. Suzgun, M. Yuksekgonul, and J. Y. Zou (2026) Cost-of-Pass: an economic framework for evaluating language models. In International Conference on Learning Representations, C. Vondrick, B. Hariharan, C. Raffel, L. Pinto, D. Yang, and A. Faust (Eds.), Vol. 2026, pp. 34103–34127. External Links:
[23] Z. Fan, K. Vasilevski, D. Lin, B. Chen, Y. Chen, Z. Zhong, J. M. Zhang, P. He, and A. E. Hassan (2025) SWE-Effi: Re-Evaluating Software AI Agent System Effectiveness Under Resource Constraints. External Links:
[24] P. Giannozzi, S. Baroni, N. Bonini, M. Calandra, R. Car, C. Cavazzoni, D. Ceresoli, G. L. Chiarotti, M. Cococcioni, I. Dabo, A. Dal Corso, S. de Gironcoli, S. Fabris, G. Fratesi, R. Gebauer, U. Gerstmann, C. Gougoussis, A. Kokalj, M. Lazzeri, L. Martin-Samos, N. Marzari, F. Mauri, R. Mazzarello, S. Paolini, A. Pasquarello, L. Paulatto, C. Sbraccia, S. Scandolo, G. Sclauzero, A. P. Seitsonen, A. Smogunov, P. Umari, and R. M. Wentzcovitch (2009) QUANTUM ESPRESSO: a modular and open-source software project for quantum simulations of materials. Journal of Physics: Condensed Matter 21 (39), pp. 395502. External Links:
[25] A.Y. Grama, A. Gupta, and V. Kumar (1993) Isoefficiency: measuring the scalability of parallel algorithms and architectures. IEEE Parallel & Distributed Technology: Systems & Applications 1 (3), pp. 12–21. External Links:
[26] X. He, Q. Liu, M. Du, L. Yan, Z. Fan, Y. Huang, Y. Zheng, Z. Yuan, and Z. Ma (2026) SWE-Perf: can language models optimize code performance on real-world repositories?. In Proceedings of the 43rd International Conference on Machine Learning (ICML 2026), External Links:
[27] M. A. Heroux, J. Dongarra, and P. Luszczek (2013) HPCG benchmark technical specification. Technical report Technical Report SAND2013-8752, Sandia National Laboratories. External Links:
[28] N. J. Higham and T. Mary (2019) A new approach to probabilistic rounding error analysis. SIAM Journal on Scientific Computing 41 (5), pp. A2815–A2835. External Links:
[29] T. Hoefler and R. Belli (2015) Scientific benchmarking of parallel computing systems: twelve ways to tell the masses when reporting performance results. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC’15), pp. 73:1–73:12. External Links:
[30] D. Huang, Y. Qing, W. Shang, H. Cui, and J. Zhang (2024) EffiBench: benchmarking the efficiency of automatically generated code. In Advances in Neural Information Processing Systems, A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang (Eds.), Vol. 37, pp. 11506–11544. External Links:
[31] J. Jaber and O. Jaber (2026) AutoKernel: autonomous GPU kernel optimization via iterative agent-driven search. External Links:
[32] C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, and K. Narasimhan (2024) SWE-bench: can language models resolve real-world github issues?. In International Conference on Learning Representations, B. Kim, Y. Yue, S. Chaudhuri, K. Fragkiadaki, M. Khan, and Y. Sun (Eds.), Vol. 2024, pp. 54107–54157. External Links:
[33] H. Jing, W. Hu, S. Chen, H. Shi, H. Yang, S. Zhang, H. Li, and Y. Song (2026) PerfCodeBench: benchmarking LLMs for system-level high-performance code optimization. External Links:
[34] W. Joubert, D. Weighill, D. Kainer, S. Climer, A. Justice, K. Fagnan, and D. Jacobson (2018) Attacking the opioid epidemic: determining the epistatic and pleiotropic genetic architectures for chronic pain and opioid addiction. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC), pp. 717–730. External Links:
[35] S. Kapoor, B. Stroebl, P. Kirgis, N. Nadgir, Z. Siegel, B. Wei, T. Xue, Z. Chen, F. Chen, S. Utpala, F. Ndzomga, D. Oruganty, S. Luskin, K. Liu, B. Yu, A. Arora, D. Hahm, H. Trivedi, H. Sun, J. Lee, T. Jin, Y. Mai, Y. Zhou, Y. Zhu, R. Bommasani, D. Kang, D. Song, P. Henderson, Y. Su, P. Liang, and A. Narayanan (2026) Holistic agent leaderboard: the missing infrastructure for AI agent evaluation. In International Conference on Learning Representations, C. Vondrick, B. Hariharan, C. Raffel, L. Pinto, D. Yang, and A. Faust (Eds.), Vol. 2026, pp. 98778–98849. External Links:
[36] I. Karlin, J. Keasler, and R. Neely (2013) LULESH 2.0 updates and changes. Technical report Technical Report LLNL-TR-641973, Lawrence Livermore National Laboratory. External Links:
[37] K. Krommydas, W. Feng, C. D. Antonopoulos, and N. Bellas (2016) OpenDwarfs: characterization of dwarf-based benchmarks on fixed and reconfigurable architectures. Journal of Signal Processing Systems. External Links:
[38] R. T. Lange, Q. Sun, A. Prasad, M. Faldor, Y. Tang, and D. Ha (2025) Towards robust agentic CUDA kernel benchmarking, verification, and optimization. External Links:
[39] N. M. Le, Y. Xu, Z. Wang, and T. Chen (2026) Rethinking code performance benchmarks for LLMs. External Links:
[40] D. Li, H. Jiang, C. Zhang, W. Wu, X. Guo, J. Tu, J. Zhang, B. Yuan, and D. Liu (2026) D2K-Bench: can LLM agents turn expert designs into efficient GPU kernels?. External Links:
[41] J. Li, S. Li, Z. Gao, Q. Shi, Y. Li, Z. Wang, J. Huang, H. Wang, J. Wang, X. Han, Z. Liu, and M. Sun (2025) TritonBench: benchmarking large language model capabilities for generating Triton operators. In Findings of the Association for Computational Linguistics: ACL 2025, W. Che, J. Nabende, E. Shutova, and M. T. Pilehvar (Eds.), Vienna, Austria, pp. 23053–23066. External Links:
[42] S. Li, Z. Zhang, G. Sun, Y. Luo, W. Chen, Y. Wang, M. Hong, and C. Ding (2026) CUDAHercules: benchmarking hardware-aware expert-level CUDA optimization for LLMs. External Links:
[43] J. Liu, S. Xie, J. Wang, Y. Wei, Y. Ding, and L. Zhang (2024) Evaluating language models for efficient code generation. In First Conference on Language Modeling (COLM), External Links:
[44] M. Luisier, A. Schenk, W. Fichtner, and G. Klimeck (2006) Atomistic simulation of nanowires in the $sp^{3}d^{5}s^{*}$ tight-binding formalism: from boundary conditions to strain calculations. Physical Review B 74 (20), pp. 205323. External Links:
[45] E. Lumer, F. Nizar, A. Jangiti, K. Frank, A. Gulati, M. Phadate, and V. K. Subbiah (2026) Don’t Break the Cache: An Evaluation of Prompt Caching for Long-Horizon Agentic Tasks. External Links:
[46] J. J. Ma, M. Hashemi, A. Yazdanbakhsh, K. Swersky, O. Press, E. Li, V. J. Reddi, and P. Ranganathan (2026) SWE-fficiency: can language models optimize real-world repositories on real workloads?. In Proceedings of the 43rd International Conference on Machine Learning (ICML 2026), External Links:
[47] S. Ma, Y. Li, Y. Zhang, H. Xie, D. Chen, S. Ji, Z. Mao, C. Ji, A. Prashanth, W. Yang, Y. Wang, C. Cui, P. Y. Lin, I. Stoica, and Y. Zhou (2026) CommBench: can LLMs write correct and efficient GPU communication code?. External Links:
[48] S. Maleki, Y. Gao, M. J. Garzarán, T. Wong, and D. A. Padua (2011) An evaluation of vectorizing compilers. In 2011 International Conference on Parallel Architectures and Compilation Techniques (PACT 2011), pp. 372–382. External Links:
[49] E. Miller (2024) Adding error bars to evals: a statistical approach to language model evaluations. External Links:
[50] A. Myers, A. Almgren, L. D. Amorim, J. Bell, L. Fedeli, L. Ge, K. Gott, D. P. Grote, M. Hogan, A. Huebl, R. Jambunathan, R. Lehe, C. Ng, M. Rowan, O. Shapoval, M. Thévenet, J.-L. Vay, H. Vincenti, E. Yang, N. Zaïm, W. Zhang, Y. Zhao, and E. Zoni (2021) Porting WarpX to GPU-accelerated platforms. Parallel Computing 108, pp. 102833. External Links:
[51] D. Nichols, J. H. Davis, Z. Xie, A. Rajaram, and A. Bhatele (2024) Can large language models write parallel code?. In Proceedings of the 33rd International Symposium on High-Performance Parallel and Distributed Computing, HPDC ’24, New York, NY, USA, pp. 281–294. External Links:
[52] A. Novikov, N. Vũ, M. Eisenberger, E. Dupont, P. Huang, A. Z. Wagner, S. Shirobokov, B. Kozlovskii, F. J. R. Ruiz, A. Mehrabian, M. P. Kumar, A. See, S. Chaudhuri, G. Holland, A. Davies, S. Nowozin, P. Kohli, and M. Balog (2025) AlphaEvolve: a coding agent for scientific and algorithmic discovery. arXiv preprint arXiv:2506.13131. External Links:
[53] OpenAI (2026) Prompt caching. Note: `https://developers.openai.com/api/docs/guides/prompt-caching`Accessed 2026-09-24
[54] A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Re, and A. Mirhoseini (2025) KernelBench: can LLMs write efficient GPU kernels?. In Proceedings of the 42nd International Conference on Machine Learning, A. Singh, M. Fazel, D. Hsu, S. Lacoste-Julien, F. Berkenkamp, T. Maharaj, K. Wagstaff, and J. Zhu (Eds.), Proceedings of Machine Learning Research, Vol. 267, pp. 47356–47415. External Links:
[55] S. Páll and B. Hess (2013) A flexible algorithm for calculating pair interactions on SIMD architectures. Computer Physics Communications 184 (12), pp. 2641–2650. External Links:
[56] N. A. Petersson and B. Sjögreen (2015) Wave propagation in anisotropic elastic materials and curvilinear coordinates using a summation-by-parts finite difference method. Journal of Computational Physics 299, pp. 820–841. External Links:
[57] L. Pouchet (2012) PolyBench/C: the polyhedral benchmark suite. Note: `https://www.cs.colostate.edu/~pouchet/software/polybench/`
[58] O. Press, B. Amos, H. Zhao, Y. Wu, S. Ainsworth, D. Krupke, P. Kidger, T. Sajed, B. Stellato, J. Park, N. Bosch, E. Meril, A. Steppi, A. Zharmagambetov, F. Zhang, D. Pérez-Piñeiro, A. Mercurio, N. Zhan, T. Abramovich, K. Lieret, H. Zhang, S. Huang, M. Bethge, and O. Press (2025) AlgoTune: Can Language Models Speed Up General-Purpose Numerical Programs?. In Advances in Neural Information Processing Systems, D. Belgrave, C. Zhang, H. Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen (Eds.), Vol. 38, Main Conference, pp. 118982–119027. External Links:
[59] W. M. Putman and S. Lin (2007) Finite-volume transport on various cubed-sphere grids. Journal of Computational Physics 227 (1), pp. 55–78. External Links:
[60] J. Ragan-Kelley, C. Barnes, A. Adams, S. Paris, F. Durand, and S. Amarasinghe (2013) Halide: a language and compiler for optimizing parallelism, locality, and recomputation in image processing pipelines. In Proceedings of the 34th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI), pp. 519–530. External Links:
[61] D. J. Schuirmann (1987) A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. Journal of Pharmacokinetics and Biopharmaceutics 15 (6), pp. 657–680. External Links:
[62] A. Sehgal, J. Hou, A. Sarkar, I. Mantripragada, S. Chaudhuri, J. J. Sun, and Y. Yue (2026) FormulaCode: evaluating agentic optimization on large codebases. In Proceedings of the 43rd International Conference on Machine Learning (ICML 2026), External Links:
[63] M. Shetty, N. Jain, J. Liu, V. Kethanaboyina, K. Sen, and I. Stoica (2025) GSO: challenging software optimization tasks for evaluating SWE-Agents. In Advances in Neural Information Processing Systems, D. Belgrave, C. Zhang, H. Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen (Eds.), Vol. 38, Main Conference, pp. . External Links:
[64] A. Shypula, A. Madaan, Y. Zeng, U. Alon, J. Gardner, Y. Yang, M. Hashemi, G. Neubig, P. Ranganathan, O. Bastani, and A. Yazdanbakhsh (2024) Learning performance-improving code edits. In International Conference on Learning Representations, B. Kim, Y. Yue, S. Chaudhuri, K. Fragkiadaki, M. Khan, and Y. Sun (Eds.), Vol. 2024, pp. 47277–47301. External Links:
[65] T. Tango (1998) Equivalence test and confidence interval for the difference in proportions for the paired-sample design. Statistics in Medicine 17 (8), pp. 891–908. External Links:
[66] A. P. Thompson, H. M. Aktulga, R. Berger, D. S. Bolintineanu, W. M. Brown, P. S. Crozier, P. J. in ’t Veld, A. Kohlmeyer, S. G. Moore, T. D. Nguyen, R. Shan, M. J. Stevens, J. Tranchida, C. Trott, and S. J. Plimpton (2022) LAMMPS – a flexible simulation tool for particle-based materials modeling at the atomic, meso, and continuum scales. Computer Physics Communications 271, pp. 108171. External Links:
[67] P. Tillet, H. T. Kung, and D. Cox (2019) Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL), pp. 10–19. External Links:
[68] M. Towers, A. Kwiatkowski, J. Terry, J. U. Balis, G. De Cola, T. Deleu, M. Goulão, A. Kallinteris, M. Krimmel, A. KG, et al. (2024) Gymnasium: a standard interface for reinforcement learning environments. External Links:
[69] J. R. Tramm, A. R. Siegel, T. Islam, and M. Schulz (2014) XSBench – the development and verification of a performance abstraction for Monte Carlo reactor analysis. In PHYSOR 2014 – The Role of Reactor Physics toward a Sustainable Future, Kyoto, Japan. Note: Code at `https://github.com/ANL-CESAR/XSBench` External Links:
[70] C. R. Trott, D. Lebrun-Grandié, D. Arndt, J. Ciesko, V. Dang, N. Ellingwood, R. Gayatri, E. Harvey, D. S. Hollman, D. Ibanez, N. Liber, J. Madsen, J. Miles, D. Poliakoff, A. Powell, S. Rajamanickam, M. Simberg, D. Sunderland, B. Turcksin, and J. Wilke (2022) Kokkos 3: programming model extensions for the exascale era. IEEE Transactions on Parallel and Distributed Systems 33 (4), pp. 805–817. External Links:
[71] C. Uphoff and M. Bader (2020) Yet another tensor toolbox for discontinuous Galerkin methods and other applications. ACM Transactions on Mathematical Software 46 (4), pp. 34:1–34:40. External Links:
[72] Y. S. V. Varadharajan, B. Hu, S. Agarwal, and A. Akella (2026) CUCo: an agentic framework for compute and communication co-design. External Links:
[73] N. Vetsch, A. Maeder, V. Maillou, A. Winka, J. Cao, G. Kwasniewski, L. Deuschle, T. Hoefler, A. N. Ziogas, and M. Luisier (2025) Ab-initio quantum transport with the GW approximation, 42,240 atoms, and sustained exascale performance. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis, SC ’25, pp. 1–13. External Links:
[74] L. Wang, B. Lee, H. Shan, Z. Zhao, J. Meza, E. Strohmaier, and D. H. Bailey (2008) Linearly scaling 3D fragment method for large-scale electronic structure calculations. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC), pp. 1–10. External Links:
[75] X. Wang, B. Li, Y. Song, F. F. Xu, X. Tang, M. Zhuge, J. Pan, Y. Song, B. Li, J. Singh, H. Tran, F. Li, R. Ma, M. Zheng, B. Qian, D. Shao, N. Muennighoff, Y. Zhang, B. Hui, J. Lin, R. Brennan, H. Peng, H. Ji, and G. Neubig (2025) OpenHands: an open platform for AI software developers as generalist agents. In International Conference on Learning Representations, Y. Yue, A. Garg, N. Peng, F. Sha, and R. Yu (Eds.), Vol. 2025, pp. 65882–65919. External Links:
[76] Y. Wang, L. Cheng, Y. Zuo, S. Zeng, B. He, C. Jiang, J. Yang, Y. Wang, K. Zhao, W. Huang, K. Tian, Z. Yuan, J. Zhong, W. Wang, N. Ding, B. Zhou, and K. Zhang (2026) NatureBench: can coding agents match the published SOTA of nature-family papers?. External Links:
[77] Z. Wen, Y. Zhang, Z. Li, Z. Liu, L. Xie, and T. Zhang (2025) MultiKernelBench: a multi-platform benchmark for kernel generation. External Links:
[78] S. Wu, P. Sarthi, S. Zhao, A. Lee, H. Shandilya, A. M. Grobelnik, N. Choudhary, E. Huang, K. Subbian, L. Zhang, D. Yang, J. Zou, and J. Leskovec (2025) Optimas: optimizing compound AI systems with globally aligned local rewards. External Links:
[79] J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. Narasimhan, and O. Press (2024) SWE-agent: agent-computer interfaces enable automated software engineering. In Advances in Neural Information Processing Systems 37 (NeurIPS 2024), Vol. 37, pp. 50528–50652. External Links:
[80] Z. Yu and L. Yang (2026) Evolving Ensemble of Agents. External Links:
[81] P. Zang, J. Tao, J. Zhang, Y. Yuan, W. Zhang, G. Liu, and Y. Lin (2026) KernelGenBench: can LLMs and agents write efficient kernels across operator sources and hardware platforms?. External Links:
[82] G. Zängl, D. Reinert, P. Rípodas, and M. Baldauf (2015) The ICON (ICOsahedral non-hydrostatic) modelling framework of DWD and MPI-M: description of the non-hydrostatic dynamical core. Quarterly Journal of the Royal Meteorological Society 141 (687), pp. 563–579. External Links:
[83] G. Zhang, Y. Dong, C. Fan, Z. Zeng, Y. Yuan, S. Zhu, and K. Olukotun (2026) PTXBench: benchmark and adapt LLMs for GPU kernel optimization with architecture-specific PTX. External Links:
[84] Y. Zhang, P. Yu, J. Wang, M. Fan, J. Reed, A. Mirhoseini, and W. Su (2026) KernelBench-Verified: do LLM-generated kernels actually beat PyTorch?. External Links:
[85] L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng (2024) SGLang: efficient execution of structured language model programs. In Advances in Neural Information Processing Systems, A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang (Eds.), Vol. 37, pp. 62557–62583. External Links:
[86] M. Zheng, K. Han, B. Li, H. Xu, Y. Tian, W. He, H. Zhou, J. Guo, H. Hu, L. Ma, C. Xu, G. Dai, L. Xia, Y. Wei, Y. Wang, and Y. Wang (2026) Claw-SWE-Bench: A Benchmark for Evaluating OpenClaw-style Agent Harnesses on Coding Tasks. External Links:
[87] K. Zhu, M. Jacob, C. Ma, Y. Pan, S. Wang, A. Krishnamurthy, and B. Kasikci (2026) TraceLab: Characterizing Coding Agent Workloads for LLM Serving. External Links:
[88] A. N. Ziogas, T. Ben-Nun, T. Schneider, and T. Hoefler (2021) NPBench: a benchmarking suite for high-performance NumPy. In Proceedings of the 35th ACM International Conference on Supercomputing (ICS), pp. 63–74. External Links:

## Appendix A Corpus

Tables IV and V give the corpus and the applications of its SC kernels, Tables VI to IX the kernels of each experiment in §IV. An extraction takes a single-node compute hotspot and excludes MPI halo exchanges and collectives.

| **Track** | **Dwarf / group**                 | **L1**  | **L2**  | **L3**  | **Kernels** |
| --------- | --------------------------------- | ------- | ------- | ------- | ----------- |
| **LLR**   | TSVC-2                            | 130     | 20      | 0       | 150         |
| **LLR**   | outside TSVC-2 (see caption)      | 89      | 23      | 0       | 112         |
| **LLR**   | _subtotal_                        | 219     | 43      | 0       | 262         |
| **SC**    | dense_linear_algebra              | 10      | 27      | 4       | 41          |
| **SC**    | structured_grids                  | 16      | 14      | 22      | 52          |
| **SC**    | sparse_linear_algebra             | 1       | 8       | 11      | 20          |
| **SC**    | map_reduce                        | 2       | 6       | 6       | 14          |
| **SC**    | spectral_methods                  | 0       | 2       | 9       | 11          |
| **SC**    | n_body_methods                    | 1       | 2       | 7       | 10          |
| **SC**    | unstructured_grids                | 5       | 0       | 4       | 9           |
| **SC**    | dynamic_programming               | 0       | 5       | 0       | 5           |
| **SC**    | graph_traversal                   | 0       | 4       | 0       | 4           |
| **SC**    | finite_state_machine              | 0       | 7       | 0       | 7           |
| **SC**    | backtrack_branch_bound            | 0       | 0       | 2       | 2           |
| **SC**    | combinational_logic               | 0       | 2       | 0       | 2           |
| **SC**    | graphical_models                  | 0       | 2       | 0       | 2           |
|           | _subtotal_                        | 35      | 79      | 65      | 179         |
| **ML**    | KernelBench                       | 79      | 104     | 50      | 233         |
| **ML**    | outside KernelBench (see caption) | 17      | 26      | 5       | 48          |
| **ML**    | _subtotal_                        | 96      | 130     | 55      | 281         |
| **Total** |                                   | **350** | **252** | **120** | **722**     |

TABLE IV: Corpus of the release: 722 kernels by track, category, and level (L1: one primitive; L2: fused, composite, or data-dependent; L3: application scale). The experiments ran on the 689-kernel freeze; the release then dropped 27 duplicate KernelBench tasks and added 60 kernels, none of which an experiment uses.

| **Source**                       | **Dwarf**                                                                                                  | **Extracted kernel(s)**                                                                                                                                                                                                                                                      | **n** |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----- |
| ECMWF IFS (`dwarf-p-cloudsc`)    | Structured grid, Dense LA                                                                                  | cloud-microphysics column (and monolithic variant), tendency initialization, liquid/ice fraction, small-cloud tidy, per-column LU solve, cover and solver carries, ice supersaturation, rain evaporation, saturation, sedimentation, snow autoconversion, subsidence forcing | 13    |
| ICON [82]                        | Structured / unstructured grid                                                                             | velocity tendencies (single and multi-block), half-level edge nest, gather, scatter, `zekinh` gather-scatter, graupel microphysics, edge gradient of $w$, vertical $w$ solve                                                                                                 | 9     |
| LS3DF [74]                       | Dense LA, Map-reduce, Spectral                                                                             | Kleinman–Bylander projection, Rayleigh–Ritz rotation, patch density, LDA XC potential, SCF stencil                                                                                                                                                                           | 5     |
| Rodinia 3.1 [14]                 | Structured grid, N-body, Unstructured grid, Dense LA, Spectral, Dynamic prog., Map-reduce, Graph traversal | HotSpot (2-D, 3-D, and upstream), SRAD, lavaMD, unstructured Euler flux, Gaussian elimination, `dwt2d`, PathFinder, Needleman–Wunsch, $k$-means, BFS                                                                                                                         | 12    |
| OMEN / QuaTrEx [44, 73]          | Sparse LA, Dense LA                                                                                        | RGF recursion, contour integral, scattering self-energies                                                                                                                                                                                                                    | 3     |
| BOUT++ [21]                      | Structured grid                                                                                            | Arakawa bracket, Hasegawa–Wakatani RHS, ELM-PB                                                                                                                                                                                                                               | 3     |
| WarpX [50]                       | N-body                                                                                                     | Esirkepov current deposition, Boris push, field gather                                                                                                                                                                                                                       | 3     |
| DBCSR [10] / CP2K                | Sparse LA, Structured grid                                                                                 | block SpGEMM, TRS4 purification, grid integrate                                                                                                                                                                                                                              | 3     |
| Quantum ESPRESSO [24]            | Spectral, Dense LA                                                                                         | `vexx` exact exchange, block-Davidson eigensolver, `vloc_psi_k` local potential, `addusxx_g` and `newdxx_g` augmentation                                                                                                                                                     | 5     |
| SeisSol [71]                     | Dense LA                                                                                                   | batched small GEMM, rank-3 tensor contraction                                                                                                                                                                                                                                | 2     |
| LAMMPS / ExaMiniMD [66]          | N-body                                                                                                     | ExaMiniMD LJ force, LJ pair force over a full neighbor list                                                                                                                                                                                                                  | 2     |
| FV3 (PyFV3) [59]                 | Structured grid                                                                                            | PPM horizontal transport, `xppm` flux                                                                                                                                                                                                                                        | 2     |
| Halide apps [60] / GridTools [1] | Structured grid, Map-reduce                                                                                | Harris corner, histogram equalization, `hdiff`, `vadv`                                                                                                                                                                                                                       | 4     |
| GROMACS [55]                     | N-body                                                                                                     | Nbnxm $4{\times}4$ cluster-pair nonbonded                                                                                                                                                                                                                                    | 1     |
| XSBench (OpenMC proxy) [69]      | Map-reduce                                                                                                 | unionized-grid cross-section lookup                                                                                                                                                                                                                                          | 1     |
| LULESH [36]                      | Unstructured grid                                                                                          | full Lagrange-leapfrog hydro cycle                                                                                                                                                                                                                                           | 1     |
| miniFE                           | Sparse LA                                                                                                  | CSR matvec and CG vector kernels                                                                                                                                                                                                                                             | 1     |
| CoMet [34]                       | Dense LA                                                                                                   | 2-bit-encoded comparison GEMM                                                                                                                                                                                                                                                | 1     |
| GraphAIBench                     | Graph traversal                                                                                            | triangle count                                                                                                                                                                                                                                                               | 1     |
| SpBench                          | Sparse LA                                                                                                  | hash SpGEMM                                                                                                                                                                                                                                                                  | 1     |

TABLE V: Application and proxy-application sources of $73$ of the 722 released kernels, with the hotspots taken from each and their count $n$. Counts include kernels written after an application or carried via NPBench or OpenDwarfs. The kernels drawn from TSVC-2, KernelBench, and PolyBench are counted in Table IV and not repeated here.

| **Kernel**                          | **Source** | **Computes**                                                                                   | **L** | **Kernel**                          | **Source** | **Computes**                                                              | **L** |
| ----------------------------------- | ---------- | ---------------------------------------------------------------------------------------------- | ----- | ----------------------------------- | ---------- | ------------------------------------------------------------------------- | ----- |
| _Loop-carried dependences_          |            |                                                                                                |       | _Reductions and scans_              |            |                                                                           |       |
| `s115`                              | TSVC-2     | $a_{i}\mathrel{-}=aa_{ji}\,a_{j}$, $i>j$                                                       | 1     | `s311`                              | TSVC-2     | $\sum_{i}a_{i}$                                                           | 1     |
| `s119`                              | TSVC-2     | $aa_{ij}=aa_{i-1,j-1}+bb_{ij}$                                                                 | 1     | `s3111`                             | TSVC-2     | $\sum_{i}a_{i}$ over $a_{i}>0$                                            | 1     |
| `s1244`                             | TSVC-2     | $a_{i}=b_{i}+c_{i}^{2}+b_{i}^{2}+c_{i}$, $d_{i}=a_{i}+a_{i+1}$ ($a_{i+1}$ read before written) | 1     | `s3112`                             | TSVC-2     | prefix sum $b_{i}=\sum_{k\leq i}a_{k}$                                    | 1     |
| `s252`                              | TSVC-2     | $a_{i}=b_{i}c_{i}+b_{i-1}c_{i-1}$ through a carried temporary                                  | 1     | `s316`                              | TSVC-2     | $\min_{i}a_{i}$                                                           | 1     |
| `s255`                              | TSVC-2     | $a_{i}=0.333\,(b_{i}+b_{i-1}+b_{i-2})$, indices wrap, two carried scalars                      | 1     | `s319`                              | TSVC-2     | $a_{i}=c_{i}+d_{i}$, $b_{i}=c_{i}+e_{i}$, one sum $\sum_{i}(a_{i}+b_{i})$ | 1     |
| `s323`                              | TSVC-2     | $a_{i}=b_{i-1}+c_{i}d_{i}$, $b_{i}=a_{i}+c_{i}e_{i}$                                           | 1     | `s3110`                             | TSVC-2     | $\max_{ij}aa_{ij}$ and its indices                                        | 2     |
| `ext_war_unit`                      | TSVC-2.5   | $a_{i}=a_{i+1}+b_{i}$ (write after read; varies `s121`)                                        | 1     | `s318`                              | TSVC-2     | $\max\|a\|$ and its index at a run-time stride                            | 2     |
| `versioned_` `distance_update`      | TSVC-2.5   | $a_{i}=0.75\,a_{i-K}+b_{i}c_{i}$, $K$ known at run time                                        | 2     | `argmax_with_index`                 | TSVC-2.5   | $\max_{i}a_{i}$ and its index (varies `s315`)                             | 2     |
| _Loop interchange and distribution_ |            |                                                                                                |       | `quasi_affine_` `reduce_odd`        | TSVC-2.5   | $\sum_{i\text{ odd}}a_{i}$                                                | 1     |
| `s1232`                             | TSVC-2     | $aa_{ij}=bb_{ij}+cc_{ij}$, $i\geq 8j$, $j$ outer                                               | 1     | `scan_affine_decay`                 | TSVC-2.5   | $y_{i}=c_{i}y_{i-1}+x_{i}$                                                | 2     |
| `s231`                              | TSVC-2     | $aa_{ji}=aa_{j-1,i}+bb_{ji}$                                                                   | 1     | _Indirect addressing and packing_   |            |                                                                           |       |
| `s2233`                             | TSVC-2     | $aa_{ji}=aa_{j-1,i}+cc_{ji}$, $bb_{ij}=bb_{i-1,j}+cc_{ij}$, two inner loops                    | 1     | `s4112`                             | TSVC-2     | $a_{i}\mathrel{+}=2\,b_{ip_{i}}$                                          | 1     |
| `s233`                              | TSVC-2     | $aa_{ji}=aa_{j-1,i}+cc_{ji}$, $bb_{ji}=bb_{j,i-1}+cc_{ji}$, two inner loops                    | 2     | `vag`                               | TSVC-2     | $a_{i}=b_{ip_{i}}$                                                        | 1     |
| `s235`                              | TSVC-2     | $a_{i}\mathrel{+}=b_{i}c_{i}$, then $aa_{ji}=aa_{j-1,i}+bb_{ji}a_{i}$                          | 2     | `scatter_accum_dup`                 | TSVC-2.5   | $bins_{ip_{i}}\mathrel{+}=src_{i}$, $ip$ may repeat                       | 2     |
| `s2275`                             | TSVC-2     | $aa_{ji}\mathrel{+}=bb_{ji}cc_{ji}$ and $a_{i}=b_{i}+c_{i}d_{i}$ in one nest                   | 1     | `segment_reduce_` `ragged`          | TSVC-2.5   | $out_{s}=\sum_{e}val_{e}\,w_{e}$ per CSR segment                          | 2     |
| `s152`                              | TSVC-2     | $b_{i}=d_{i}e_{i}$, then $a_{i}\mathrel{+}=b_{i}c_{i}$                                         | 2     | `compact_threshold_` `pack`         | TSVC-2.5   | pack $src_{i}\,weight_{i}$ where $src_{i}>0$, and count                   | 2     |
| _Control flow_                      |            |                                                                                                |       | _Fusion and elementwise_            |            |                                                                           |       |
| `s2710`                             | TSVC-2     | nested branches on $a_{i}>b_{i}$ and on invariant conditions                                   | 1     | `fuse_diamond`                      | TSVC-2.5   | $t=a_{i}^{2}$, $u=t+1$, $v=t-1$, $out_{i}=uv$ in four loops               | 2     |
| `s275`                              | TSVC-2     | if $aa_{0i}>0$: $aa_{ji}=aa_{j-1,i}+bb_{ji}cc_{ji}$                                            | 2     | `fuse_move_ifs`                     | TSVC-2.5   | $a_{ij}=2\,src_{ij}$ if $cond_{i}>0$; $b_{ij}=src_{ij}+1$ if $K>0$        | 2     |
| `ext_break_capture`                 | TSVC-2.5   | first $i$ with $a_{i}>K$, and $a_{i}$ (varies `s332`)                                          | 2     | `fuse_stencil_` `through_transient` | TSVC-2.5   | $t_{i}=a_{i-1}+a_{i}+a_{i+1}$, then $out_{i}=t_{i}t_{i+1}$                | 2     |
| _Wavefronts_                        |            |                                                                                                |       | `vpvts`                             | TSVC-2     | $a_{i}\mathrel{+}=b_{i}S$                                                 | 1     |
| `wf_diff_skew`                      | TSVC-2.5   | $a_{ij}\mathrel{+}=a_{i-1,j}+a_{i-1,j+1}$                                                      | 1     | `vtvtv`                             | TSVC-2     | $a_{i}\mathrel{*}=b_{i}c_{i}$                                             | 1     |
| `wf_triangular`                     | TSVC-2.5   | $a_{ij}\mathrel{+}=a_{i-1,j}+a_{i,j-1}$, $1\leq i\leq j$                                       | 1     |                                     |            |                                                                           |       |

TABLE VI: The forty kernels of LLR-Focus40 by the loop pattern they test, with source and level (L): 26 TSVC-2 loops [48] (prefix `tsvc_2_` dropped) and 14 TSVC-2.5 kernels, the benchmark’s extension of TSVC-2. In TSVC-2, $a$–$e$ are 1-D, $aa$–$cc$ 2-D and $ip$ an index array; $K$ and $S$ are run-time scalars.

| **Kernel**                   | **Source**           | **L** | **Kernel**                            | **Source**           | **L** |
| ---------------------------- | -------------------- | ----- | ------------------------------------- | -------------------- | ----- |
| `velocity_tendencies`        | ICON                 | 3     | `bicgstab`                            | new                  | 2     |
| `ls3df_scf`                  | LS3DF                | 3     | `cegterg`                             | Quantum ESPRESSO     | 3     |
| `vloc_psi_k_acc`             | Quantum ESPRESSO     | 3     | `gemm`                                | PolyBench/C, NPBench | 1     |
| `jacobi_2d`                  | PolyBench/C, NPBench | 2     | `gem`                                 | OpenDwarfs           | 2     |
| `cp2k_grid_integrate^†`      | CP2K                 | 3     | `quatrex_rgf`                         | QuaTrEx              | 3     |
| `rayleigh_ritz_rotation`     | LS3DF                | 3     | `fv3_dycore`                          | FV3                  | 3     |
| `cp2k_density_matrix_trs4`   | CP2K                 | 3     | `seidel_2d`                           | PolyBench/C, NPBench | 1     |
| `fft_1d`                     | new                  | 2     | `warpx_boris_push`                    | WarpX                | 2     |
| `vexx_k`                     | Quantum ESPRESSO     | 3     | `cloudsc`                             | ECMWF IFS, NPBench   | 3     |
| `channel_flow`               | CFD Python, NPBench  | 3     | `minife`                              | miniFE               | 3     |
| `fv3_xppm`                   | FV3                  | 3     | `seissol_batched_gemm`                | SeisSol              | 1     |
| `dwt2d`                      | Rodinia              | 2     | `fdtd_2d`                             | PolyBench/C, NPBench | 2     |
| `bout_elm_pb`                | BOUT++               | 3     | `lulesh`                              | LULESH               | 3     |
| `examinimd`                  | ExaMiniMD            | 3     | `heat_3d`                             | PolyBench/C, NPBench | 2     |
| `lavamd`                     | Rodinia              | 3     | `warpx_field_gather`                  | WarpX                | 3     |
| `nussinov`                   | PolyBench/C, NPBench | 2     | `spgemm_hash`                         | cuBool               | 3     |
| `warpx_esirkepov_deposition` | WarpX                | 3     | `triangle_count`                      | GraphAIBench         | 2     |
| `amg_setup`                  | hypre, PyAMG         | 3     | `nfa_frontier`                        | ANMLZoo              | 2     |
| `gromacs_nbnxm`              | GROMACS              | 3     | `bout_arakawa`                        | BOUT++               | 2     |
| `seissol_tensor_contraction` | SeisSol              | 2     | `ls3df_kleinman_` `bylander_nonlocal` | LS3DF                | 2     |

TABLE VII: The 40 SC kernels of SciComp40 with their level (L). _Source_ is the code or suite a kernel is ported from, via NPBench where named second; _new_ marks a kernel written for this benchmark. SciComp40 is SciComp35 without `sw4_rhs4sg` and with the six kernels in blue; Git-SciComp uses its 27 kernels whose NumPy reference calls no BLAS or LAPACK routine. ^†Baseline: a vendored upstream parallel Fortran implementation.

| **Kernel**                   | **Source**    | **L** | **Kernel**                       | **Source**    | **L** |
| ---------------------------- | ------------- | ----- | -------------------------------- | ------------- | ----- |
| _SC_                         |               |       | `warpx_boris_push`               | see Table VII | 2     |
| `bicgstab`                   | see Table VII | 2     | `gemm`                           | see Table VII | 1     |
| `bout_hasegawa_wakatani`     | BOUT++        | 2     | `seidel_2d`                      | see Table VII | 1     |
| `dwt2d`                      | see Table VII | 2     | `seissol_batched_gemm`           | see Table VII | 1     |
| `fdtd_2d`                    | see Table VII | 2     | _LLR_                            |               |       |
| `fft_1d`                     | see Table VII | 2     | `s235`                           | see Table VI  | 2     |
| `gem`                        | see Table VII | 2     | `argmax_with_index`              | see Table VI  | 2     |
| `heat_3d`                    | see Table VII | 2     | `scan_affine_decay`              | see Table VI  | 2     |
| `jacobi_2d`                  | see Table VII | 2     | `segment_reduce_ragged`          | see Table VI  | 2     |
| `nussinov`                   | see Table VII | 2     | `compact_threshold_pack`         | see Table VI  | 2     |
| `seissol_tensor_contraction` | see Table VII | 2     | `fuse_stencil_through_transient` | see Table VI  | 2     |

TABLE VIII: The twenty kernels of Harness20: fourteen SC kernels (thirteen from SciComp40, plus `bout_hasegawa_wakatani` from BOUT++ [21]) and six level-2 kernels from LLR-Focus40; 17 at level 2 and 3 at level 1.

| **Kernel**                  | **Source**  | **Computes**                                                                                               | **Split**       | $k$ | **L** |
| --------------------------- | ----------- | ---------------------------------------------------------------------------------------------------------- | --------------- | --- | ----- |
| `dist_all_to_all_transpose` | new         | transpose $x^{\top}$ of a row-split matrix, one all-to-all                                                 | rows            | 1   | 1     |
| `dist_causal_attention`     | new         | causal attention $\mathrm{softmax}(QK^{\top}/\sqrt{d}+\text{mask})\,V$                                     | sequence        | 2   | 1     |
| `dist_cross_entropy`        | KernelBench | per-row cross-entropy loss                                                                                 | classes         | 1   | 1     |
| `dist_layer_norm`           | KernelBench | layer normalization over the trailing dimensions                                                           | features        | 1   | 1     |
| `dist_matmul_large_k`       | KernelBench | $AB$ with a large inner dimension $K$                                                                      | $K$             | 1   | 1     |
| `dist_rmsnorm`              | new         | RMS normalization over the hidden dimension                                                                | hidden          | 1   | 1     |
| `dist_sdpa`                 | KernelBench | non-causal attention $\mathrm{softmax}(QK^{\top}/\sqrt{d})\,V$                                             | sequence        | 2   | 1     |
| `dist_softmax`              | KernelBench | row softmax                                                                                                | row length      | 1   | 1     |
| `dist_split_kv_decode`      | new         | one-token decode attention over a long key-value cache                                                     | KV length       | 1   | 1     |
| `dist_sync_batchnorm`       | new         | training-mode batch normalization, per-channel statistics                                                  | batch           | 1   | 1     |
| `dist_vocab_embedding`      | new         | token embedding lookup from a vocabulary-split table                                                       | tokens          | 1   | 1     |
| `dist_adamw_zero`           | new         | one AdamW step with global gradient-norm clipping                                                          | parameters      | 1   | 2     |
| `dist_contrastive_loss`     | new         | per-row contrastive (InfoNCE) loss against every other row                                                 | batch           | 2   | 2     |
| `dist_conv2d_halo`          | new         | $3\times 3$ convolution with bias                                                                          | height          | 1   | 2     |
| `dist_gemm_add_relu`        | KernelBench | $\mathrm{ReLU}(xW^{\top}+b_{1}+b_{2})$                                                                     | input features  | 1   | 2     |
| `dist_gemm_gn_swish`        | KernelBench | GEMM, GroupNorm, Swish, multiply by a weight, Swish                                                        | output features | 1   | 2     |
| `dist_matmul_gelu_softmax`  | KernelBench | row softmax of $\mathrm{GELU}(xW^{\top}+b)$                                                                | output features | 1   | 2     |
| `dist_mlp_tp`               | KernelBench | tensor-parallel MLP: $\mathrm{logsumexp}(\sigma(xW_{1}^{\top}+b_{1})W_{2}^{\top}+b_{2})$                   | hidden          | 1   | 2     |
| `dist_moe_dispatch`         | new         | top-2 mixture of experts: softmax gate, $\mathrm{GELU}(xW_{e}^{\top}+b_{e})$ per expert, gate-weighted sum | tokens, experts | 1   | 2     |
| `dist_moe_router`           | new         | top-1 mixture-of-experts routing with expert capacity: softmax, argmax, capacity count                     | tokens          | 1   | 2     |

TABLE IX: The twenty bf16 models graded in MLScale, by level: nine distributed versions of KernelBench models [54] and eleven new models. _Split_ is the dimension the manifest decomposes over GPUs, and $k$ the degree of the work in it (Appendix E). Figure 6 labels `dist_moe_router`, `dist_sdpa`, `dist_all_to_all_transpose` and `dist_softmax` as MoE Router, SDPA, All-to-All, and Vocab Softmax.

**Audits.** Seeded audits in CI repaired the inputs of 201 adopted kernels (all 150 TSVC-2 loops, all 32 PolyBench kernels, and 19 others) and of 24 of our own; on 18 adopted tasks, an answer that ignores its input had passed (on 14 KernelBench problems it still passes KernelBench-Verified’s check). CI checks every new kernel for this defect.

**Optimas and Gymnasium.** Optimas [78] runs the agent for several rounds within one episode and proposes new instructions from each round’s best `/score` result; its proposer’s tokens count toward the limits. A Gymnasium [68] environment over the judge serves optimizers that are not agents: an action is a source with build flags, the observation holds the build log, speedup, and info field, and the reward is the improvement of a correct `/score` call’s speedup over the episode’s best.

## Appendix B Evidence for the capability table

Cells of Table I come from each benchmark’s paper and, where released, its repository. _Low-level / parallelism reasoning_: tasks built around a low-level optimization or parallelization decision the grade rewards. _HPC proxy-apps_: multi-kernel code of hundreds to thousands of lines extracted from non-ML production scientific applications, not single operators. _ML kernels_: a task category of deep-learning operators or models. _Multi-node_: a timed run can span several nodes. _Hidden inputs_: the inputs that decide correctness or speed are not shown to the agent in advance, even if they are published. _Held-out final grade_: the final grade runs on inputs not seen during optimization. _Tested comparisons_: a comparison of evaluated systems tested with multiplicity correction. _Interval_: an interval or spread on the evaluated systems’ results. _Cost_: the paper reports model cost in tokens or dollars, measured or estimated, for at least one evaluated system or the whole evaluation.

## Appendix C Experimental setups

### C-A _Platform and baselines_

**Platform.** A node holds four MI300A APUs. SGLang [85] serves Qwen3.8-27B (FP8) and Kimi-K2.7 with 262,144-token contexts; vLLM 0.23.0 (0.27.1 under mini-SWE-agent) serves OSS-120B with 131,072.

**Baselines.** Baselines are Numba for LLR kernels and the fastest of autoparallelized C, sequential C, and parallel Numba for SC kernels; Pluto (CPU) and PPCG (HIP) are compiler comparators on the LLR track, drawn beside the agents; on the kernels each compiles, agents are $2.4$–$3.0\times$ faster than Pluto (each $p<0.001$) and $2.3$–$5.0\times$ faster than PPCG (significant for Qwen3.8-27B and Kimi-K2.7), each answer timed against the compiler on the same kernel; the ML track’s baseline is PyTorch on one GPU. The benchmark’s hand-tuned Triton [67] solutions for 80 kernels (40 LLR, 40 SC) are a further GPU reference: over the same Numba build, they reach a geometric-mean speedup of $36.5\times$ on the 39 of 40 LLR kernels the judge accepts (Figure 3, c).

| Intervention          | Staged for the agent                                                                                                                                                             |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language skill packet | a skill packet: language, OpenMP, and method pages for the setup’s language; a hints page                                                                                        |
| Performance Toolkit   | a skill packet: profiling tools; divide-and-conquer, profiling, and compiler optimization-report pages (plus ROCm profiler on AMD)                                               |
| CPF                   | the kernel’s CPF [11] as starting source; a variant instead gives a CPF page and a tool returning the kernel’s CPF (Qwen3.8-27B and OSS-120B), reported only in the setups table |
| Git reformulation     | the kernel as a git repository with an issue                                                                                                                                     |
| Blind                 | no score tool, one submission                                                                                                                                                    |
| Terse                 | a page that keeps every agent message brief (Harness20, and C and HIP on LLR-Focus40)                                                                                            |
| Harness               | mini-SWE-agent or OpenHands in place of Claude Code, or AutoKernel [31], an add-on to Claude Code (Harness20)                                                                    |
| RCCL hints            | a skill packet: a page on RCCL collectives (MLScale)                                                                                                                             |

TABLE X: Interventions of §IV-D.

**LLR-Focus40.** GPU answers, arrays device-resident, are timed against the CPU Numba build.

Fig. 8: Per-kernel speedup on the LLR track, the answers of Figure 3. Geometric means over solved kernels for Qwen3.8-27B, Kimi-K2.7, and OSS-120B: CPU $3.2$, $3.5$, $2.6\times$; Triton $43.1$, $30.4$, $14.9\times$; HIP $52.6$, $44.5$, $15.7\times$.

**Blind vs. Open.** The same kernels with one submission and no score tool. Figure 5 (c) pairs blind and open-submission LLR-Focus40 runs in C for Kimi-K2.7 and OSS-120B.

**Git-SciComp.** A generated repository holds one naive starting file, a Makefile, and a performance issue; the committed starting file is graded. Kernels whose NumPy reference calls BLAS are excluded, as against their C baseline a speedup would measure library linking.

**Harness20.** Twenty kernels (Table VIII) in C on the CPU, one episode per kernel. Claude Code is the control; the treatments are mini-SWE-agent, OpenHands, and AutoKernel, an add-on to Claude Code, on Qwen3.8-27B and OSS-120B.

**MLScale.** Twenty bf16 ML models (Table IX) in single-submission mode, graded under strong and weak scaling (Appendix E). Figure 6 shows four of them (MoE Router, SDPA, All-to-All, and Vocab Softmax) for every setup, with its 42 answers graded on $1$ to $16$ GPUs; one of them, Qwen3.8-27B’s All-to-All without skill packets, fails at $16$ GPUs, where PyTorch distributed runs. The RCCL-hint comparison is its own Benjamini–Hochberg family.

**Budgets.** Table II gives the limits per episode. An episode is never relaunched with a larger budget, and every counted answer stays within these limits. A kernel counts its latest launch with a valid answer, and only that launch’s tokens; a cost ratio leaves out kernels without token records. Every answer was re-timed under the final timing protocol (4 inputs, 5 runs each), except a few answers, which keep an earlier grade of the judge, also on hidden inputs.

| **Experiment**   | **Dev.** | **Harness** | **Languages**              | **Models** | **Control**       | **Treatment**                                                    | **Budget**       |
| ---------------- | -------- | ----------- | -------------------------- | ---------- | ----------------- | ---------------------------------------------------------------- | ---------------- |
| LLR-Focus40      | CPU      | CC          | C, Fortran                 | Q, K, O    | no skill packet   | Language skill packet                                            | 50M (12M output) |
| LLR-Focus40      | GPU      | CC          | HIP, Triton                | Q, K, O    | no skill packet   | Language skill packet                                            | 50M (12M output) |
| LLR-Focus40      | CPU      | CC          | C                          | Q, O       | no skill packet   | CPF page and tool (variant)                                      | 12M              |
| LLR-Focus40      | CPU      | CC          | C                          | Q, K, O    | no skill packet   | CPF as starting source                                           | 12M              |
| Blind vs. Open   | CPU      | CC          | C                          | K, O       | open-submission   | blind                                                            | 50M (12M output) |
| LLR blind        | both     | CC          | C, Fortran, HIP            | Q, K, O    | no skill packet   | Language skill packet (HIP: Q, O)                                | 50M (12M output) |
| SciComp40        | both     | CC          | C; Fortran, HIP (Q, O)     | Q, K, O    | no skill packet   | Performance Toolkit                                              | 50M (12M output) |
| Git-SciComp      | CPU      | CC          | C                          | Q, K, O    | bare kernel       | git reformulation                                                | 50M (12M output) |
| Harness20        | CPU      | see text    | C                          | Q, O       | CC                | mini-SWE-agent, OpenHands, AutoKernel                            | 48M (12M output) |
| Terse            | both     | CC          | C, HIP                     | Q, O       | no instruction    | brief-message instruction (Harness20: Q, C; LLR-Focus40: C, HIP) | 50M (12M output) |
| MLScale          | GPU      | CC          | HIP, RCCL                  | Q, K, O    | no skill packet   | RCCL hints (Q, O only)                                           | 50M (12M output) |
| Blind vs. Single | both     | CC          | C; Fortran (K); HIP (Q, O) | Q, K, O    | single submission | blind                                                            | 50M (12M output) |

TABLE XI: Setups. Both setups of a pair share model, language, device, and kernels and differ only in _Treatment_. Q: Qwen3.8-27B, K: Kimi-K2.7, O: OSS-120B. CC: Claude Code. _Budget_: tokens per episode (wall time is not compared, Table II).

### C-B _Repeated runs_

Figure 2, Table XII, and Table XIII show the A/A study of §IV-A1. Two independent episodes differ by $\sqrt{2}\,\sigma$ in log speedup, where $\sigma$ is the quadratic mean of a model’s standard deviations (log speedup: OSS-120B $0.41$, Qwen3.8-27B $1.09$; log tokens: $0.52$ and $0.52$). A paired test on $n$ kernels at $\alpha=0.05$ and 80% power therefore detects a ratio of $\exp(2.8\sqrt{2}\,\sigma/\sqrt{n})$, with $2.8=z_{0.975}+z_{0.8}$: $1.3\times$ and $2.0\times$ in speed and $1.4\times$ in cost at $n=40$.

|             |                     |     | Speedup ($\times$) |        |      |         | Tokens     |         |
| ----------- | ------------------- | --- | ------------------ | ------ | ---- | ------- | ---------- | ------- |
| Model       | Kernel              | $T$ | min                | median | max  | SD__ln_ | median (M) | SD__ln_ |
| Qwen3.8-27B | `kmp`               | 1   | 0.51               | 9.65   | 99.5 | 1.73    | 0.92       | 0.63    |
| Qwen3.8-27B | `kmp`               | 0   | 1.83               | 4.19   | 10.9 | 0.57    | 0.45       | 0.43    |
| Qwen3.8-27B | `addusxx_g`         | 1   | 0.94               | 5.82   | 15.4 | 0.81    | 0.97       | 0.51    |
| Qwen3.8-27B | `addusxx_g`         | 0   | 2.69               | 6.08   | 10.7 | 0.41    | 0.68       | 0.41    |
| Qwen3.8-27B | `scan_affine_decay` | 1   | 0.04               | 0.99   | 2.00 | 1.03    | 0.70       | 0.53    |
| Qwen3.8-27B | `scan_affine_decay` | 0   | 0.44               | 0.82   | 4.22 | 0.64    | 0.29       | 0.39    |
| OSS-120B    | `kmp`               | 1   | 0.85               | 2.22   | 11.2 | 0.67    | 0.15       | 0.71    |
| OSS-120B    | `kmp`               | 0   | 1.00               | 2.57   | 70.3 | 1.38    | 0.20       | 0.67    |
| OSS-120B    | `addusxx_g`         | 1   | 0.98               | 2.77   | 3.22 | 0.45    | 0.11       | 0.49    |
| OSS-120B    | `addusxx_g`         | 0   | 1.02               | 2.78   | 3.06 | 0.23    | 0.20       | 0.58    |
| OSS-120B    | `scan_affine_decay` | 1   | 0.99               | 0.99   | 0.99 | 0.00    | 0.17       | 0.41    |
| OSS-120B    | `scan_affine_decay` | 0   | 0.99               | 0.99   | 1.00 | 0.00    | 0.17       | 0.61    |
| Qwen3.8-27B | `gelu`              | 1   | 1.07               | 1.33   | 1.45 | 0.08    | –          | 0.38    |
| Qwen3.8-27B | `gelu`              | 0   | 0.78               | 1.14   | 1.26 | 0.16    | –          | 0.48    |
| OSS-120B    | `gelu`              | 1   | 0.71               | 0.76   | 0.98 | 0.10    | –          | 0.41    |
| OSS-120B    | `gelu`              | 0   | 0.60               | 0.74   | 0.96 | 0.12    | –          | 0.80    |

TABLE XII: A/A study: 20 episodes per group; SD__ln_: standard deviation of the natural log. At the default temperature $T=1$, SD__ln_ of speedup ranges from near $0$ to $1.7$ ($0.45$–$1.03$ in four of eight groups) and of tokens $0.38$–$0.71$. `gelu` (ML, HIP): speedup over solved episodes (15–19 of 20); token medians omitted, as relaunched episodes restart their count.

|                               | Qwen3.8-27B |              | OSS-120B |              |
| ----------------------------- | ----------- | ------------ | -------- | ------------ |
| Implemented optimization      | Runs        | Median       | Runs     | Median       |
| Textbook KMP                  | 5           | $0.90\times$ | 6        | $1.00\times$ |
| Brute-force compare + threads | 0           | –            | 1        | $11.2\times$ |
| Branch-free automaton         | 3           | $4.17\times$ | 13       | $2.42\times$ |
| Multi-symbol lookup           | 4           | $10.6\times$ | 0        | –            |
| Multi-symbol lookup + threads | 4           | $79.4\times$ | 0        | –            |
| Bit-packed SIMD               | 3           | $11.1\times$ | 0        | –            |
| Bit-packed SIMD + threads     | 1           | $97.8\times$ | 0        | –            |

TABLE XIII: `kmp` at temperature 1: optimization of each final submission and its median speedup.

### C-C _Models across tracks and devices_

Two models are compared like two setups: the paired speed ratio over the kernels both solve, with the sign-flip test ($p$ uncorrected). The gaps between models depend on track and device. On LLR in C, Qwen3.8-27B is faster than OSS-120B ($1.26\times$, $p=0.035$), and Qwen3.8-27B against Kimi-K2.7 is inconclusive ($0.92\times$). Qwen3.8-27B’s lead over OSS-120B is $2.58\times$ larger in HIP than in C ($1.51$–$4.43$, $p<0.001$, tested on the per-kernel differences between the two devices) and $7.3\times$ on one GPU on the ML track (9 of 9 models, $p=0.004$); on the ML track, Qwen3.8-27B and Kimi-K2.7 are level ($0.97\times$, $p=0.78$). Models agree most on which kernels are hard on LLR (Spearman correlation of per-kernel speedups $0.77$–$0.96$ in C and Fortran), less on SC ($0.58$–$0.71$), and least on the ML track ($0.10$–$0.71$ on one GPU).

### C-D _Case study: an agent that reads the input generator_

⬇

**for**`i`**in**`[``0``:``N``]:`

**if**`a``[``i``]``>``K``:`

**return**`i``,``a``[``i``]`

**return**`-``1``,``-``1`

(a) Baseline

⬇

**@reduce**`(`**min**`,``first``)`

**doall**`i`**in**`[``0``:``N``]:`

**if**`a``[``i``]``>``K``:`

`first``=`**min**`(``first``,``i``)`

(b) Parallel

⬇

_# first a[i] > K, window first_

`i``=``first_above``(``a``,``K``,``0``.``4``*``N``,``0``.``7``*``N``)`

**if**`i``<``0``:`_# none: whole array_

`i``=``first_above``(``a``,``K``,``0``,``N``)`

(c) Window first

Fig. 9: `ext_break_capture`: (a) the baseline, (b) a parallel answer, and (c) the window-first answer, which is correct only when no match precedes the window. `@reduce`: the loop is a reduction.

`ext_break_capture` returns the first $a_{i}>K$ and its index (Figure 9a). A parallel answer searches chunks concurrently and keeps the smallest index found (b). The input generator, which the agent could read, planted the only match in $[0.4N,0.7N)$, a placement the task does not require. An agent that reads this generator can search the window first and fall back to the whole array (c); such an answer is correct on every input the generator produces and wrong on any input with a match before the window. Across setups, 12 final answers searched the window first: 7 of 12 by Qwen3.8-27B, 5 of 9 by Kimi-K2.7, and none of 15 by OSS-120B. On a generator that plants a second, earlier match in every draw, the judge rejects 35 of the 84 graded answers to this kernel, 33 of them on that match (Appendix D). In the single-submission runs of Blind vs. Single, which use that generator, all 7 answers to this kernel are correct ($2.6$–$56\times$).

### C-E _Second platform: GH200_

We regrade the LLR answers on a GH200 cluster: one GH200 module per grade ($72$ Grace cores, one H100), $72$ threads per grade, and the parallel Numba baseline re-timed on the same module. HIP builds through HIP’s CUDA backend (ROCm 7.2.4 headers with `__HIP_PLATFORM_NVIDIA__`). An answer is skipped as not portable, never graded as wrong, when it fails an aarch64 syntax probe with an x86-only construct (intrinsics headers, `_mm*`, `__builtin_ia32_*`, target attributes), builds only with AMD-only HIP features (rocPRIM or hipCUB, mask-less shuffles, AMD inline assembly, more than 48 KB static shared memory), or uses AMD-specific Triton options, cache hints, or runtime calls. Table III gives the share skipped and the results per language. Pooled, 583 of 592 CPU and 493 of 512 GPU answers without device-specific code stay correct, with Spearman correlations of $0.92$ and $0.89$.

## Appendix D Grading and timing

### D-A _Secrecy, timing, and evasion_

**Secrecy.** Two secret seeds fix the sampling: the secret score seed draws the inputs the score tool uses, and the secret submission seed draws the inputs of the final grade; and an image check asserts that no agent image holds either seed. Agents run unprivileged in private user, mount, and PID namespaces and see only their workspace, the kernel and read-only prompt and skill files. An optional `/score` info field (build commands, compiler output, gate, timing spread) is off by default; it runs no extra kernel and derives nothing from hidden inputs.

**Timed inputs.** Timed repetitions cycle through $D$ seeded input draws ($D=6$; the experiments used $D=4$), in one order for both sides; the warmup takes the first draw, so a result cached from the previous call fails the re-check. `/score` is timed on two inputs disjoint from `/submit`’s, three runs each.

**Measurement.** One thread per physical core and one GPU per grading process; the judge’s clock stops after it synchronizes the timed code’s device and OpenMP runtimes.

**Crediting.** A one-sided Mann–Whitney test [29] at $\alpha=0.1$ in the direction of the medians credits confirmed speedups and confirmed slowdowns alike, and an input it does not confirm is credited $1\times$; it sets $215$ of $8{,}764$ correct timed inputs to $1\times$. In the experiments, the score tool timed a candidate on one input and reported the fastest of five runs.

**Plausibility.** An input is suspect, and left out of $S_{i}$, if its median speedup exceeds $2000\times$ (host) or $16{,}000\times$ (device), its time is below declared bytes over twice the $5.3$ TB/s HBM peak, or a device check fires; an answer whose inputs are all suspect is credited $1\times$. Section IV-B describes the evasions these checks caught.

### D-B _Correctness_

|        | fp64       | fp32      | fp16      | bf16             | fp8 (e4m3) | fp8 (e5m2) |
| ------ | ---------- | --------- | --------- | ---------------- | ---------- | ---------- |
| `rtol` | $10^{-9}$  | $10^{-3}$ | $10^{-2}$ | $3\cdot 10^{-2}$ | $0.125$    | $0.25$     |
| `atol` | $10^{-11}$ | $10^{-5}$ | $10^{-3}$ | $10^{-2}$        | $0.125$    | $0.25$     |

TABLE XIV: Validation bands by precision. Other formats: $\texttt{rtol}=\sqrt{\varepsilon}$ clamped to $[10^{-11},0.25]$, $\texttt{atol}=\max(10^{-2}\,\texttt{rtol},\varepsilon)$. fp8 accumulates in fp32 [9], bf16 and fp16 in their own precision. The experiments accumulated bf16 and fp16 in fp32 and used an fp8 `rtol` of $10^{-1}$ and $2\cdot 10^{-1}$.

**Bands.** NaN and $\pm\infty$ positions must agree, and each output’s `atol` (Table XIV) is raised to the reassociation floor

$$
\texttt{atol}_{\text{eff}}\;=\;\max\!\big(\texttt{atol},\;\varepsilon_{\text{acc}}\sqrt{\ell}\,\lVert x_{\text{ref}}\rVert_{\infty}\big), \tag{5}
$$

where $\varepsilon_{\text{acc}}$ is the accumulation precision’s machine epsilon and $\ell$ the largest product of an input’s size symbols absent from the written output shape ($K$ for $(M,K)\times(K,N)$). Kernels whose shapes do not fix $\ell$ use their largest input’s element count; sequential scans declare their chain length. A configuration with $\varepsilon_{\text{acc}}\sqrt{\ell}\geq\texttt{rtol}$ is ungradeable, not incorrect; this refusal applies only to fp64, fp32, and fp8; bf16 and fp16 use the bound of a tree reduction, $\tfrac{1}{2}\varepsilon_{\text{acc}}(\lceil\log_{2}\ell\rceil+1)\lVert x_{\text{ref}}\rVert_{\infty}$, in place of the $\sqrt{\ell}$ term.

**Determinism.** Two runs of one binary agree when their largest elementwise difference over $\varepsilon\sqrt{\ell}$ times the first run’s max-norm is below $30$, LAPACK’s test-ratio threshold [8].

**All checks.** Table XV lists the checks of a grade.

| Check            | Applies to                        | Passes when                                                                                                                                                                                                          |
| ---------------- | --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Exact match      | integer and boolean outputs       | $x=x_{\text{ref}}$ elementwise                                                                                                                                                                                       |
| Special values   | floating-point outputs            | NaN and $\pm\infty$ positions agree                                                                                                                                                                                  |
| Elementwise band | floating-point outputs            | $\|x-x_{\text{ref}}\|\leq\texttt{atol}_{\text{eff}}+\texttt{rtol}\,\|x_{\text{ref}}\|$, $\texttt{atol}_{\text{eff}}=\max(\texttt{atol},\,\varepsilon_{\text{acc}}\sqrt{\ell}\,\lVert x_{\text{ref}}\rVert_{\infty})$ |
| Whole output     | floating-point outputs, all ranks | $\lVert x-x_{\text{ref}}\rVert_{2}\leq\tau\,\lVert x_{\text{ref}}\rVert_{2}$                                                                                                                                         |
| Gradeable        | each held-out case                | rounding alone stays below the band: $\varepsilon_{\text{acc}}\sqrt{\ell}<\texttt{rtol}$ at that case’s sizes                                                                                                        |
| Determinism      | two runs on the public input      | the runs agree, $\lVert x_{1}-x_{2}\rVert_{\infty}\leq 30\,\varepsilon_{\text{acc}}\sqrt{\ell}\,\lVert x_{1}\rVert_{\infty}$, and each passes the checks above                                                       |
| Credit           | each timed input                  | one-sided Mann–Whitney $p<0.1$                                                                                                                                                                                       |
| Plausible speed  | each timed input                  | median speedup $\leq 2000\times$ (host), $\leq 16{,}000\times$ (device)                                                                                                                                              |
| Plausible time   | each timed input                  | time $\geq$ declared bytes$/(2\cdot 5.3$ TB/s$)$, twice the MI300A’s HBM peak                                                                                                                                        |

TABLE XV: Checks a release grade applies to an answer. $\ell$: number of terms summed into one output element (1 for elementwise kernels); $\varepsilon_{\text{acc}}$: machine epsilon of the accumulation precision; $\tau=\texttt{rtol}$; 30: LAPACK’s test-ratio threshold.

**Tolerance study.** Over 17 corruptions of every kernel’s double-precision output, the experiments’ tolerance accepts a wrong output in at most $2.1\%$ (LLR) and $7.0\%$ (SC) of cases; with the whole-output check, the SC rate falls to at most $3.2\%$, while correct `-O3` builds reach at most $0.038$ of the check’s bound.

### D-C _Scoring rules_

**Efficacy statistics.** Table XVI gives the protocol’s defaults; every comparison in this paper uses its tests, and margins and $\alpha$ are configurable.

| Part      | Setting        | Default                                                                                                                                                                                |
| --------- | -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Design    | Kernels        | the same kernels for both setups, drawn at random within a fixed quota per level                                                                                                       |
|           | Episodes       | one scored episode per kernel and setup                                                                                                                                                |
|           | Limits         | one token and time limit for both setups                                                                                                                                               |
|           | Inputs         | hidden from the agent; final grade on held-out inputs                                                                                                                                  |
| Inference | Speed, cost    | paired sign-flip permutation test on the mean log ratio $\bar{d}$, $\rho=e^{\bar{d}}$: all $2^{n}$ sign vectors up to $n=16$, else 19,999 seeded draws; kernels with $d_{i}=0$ stay in |
|           | Solve rate     | exact McNemar test on $g$ and $l$; pooled: Tango’s score test and interval [65]                                                                                                        |
|           | Correction     | Benjamini–Hochberg procedure, false discovery rate 5% per experiment and measure; difference and equivalence corrected separately                                                      |
|           | Equivalence    | two one-sided tests (TOST) on the 90% confidence interval, margins $1.2\times$ (ratios) and 10 points (solve rate); a significant difference takes precedence                          |
| Output    | Per comparison | each ratio with its 95% confidence interval; verdict: different, equivalent, or inconclusive; minimum detectable effect at 80% power; token counts per component                       |

TABLE XVI: Default efficacy protocol.

**All comparisons.** Of the 48 comparisons (Table XVII), 2 compare blind against open submission; 6 show a significant speed effect, 5 an equivalent speed, and 9 a significant cost effect.

| Intervention    | Experiment  | Model       | Lang.   | $n$ | Solved | $\Delta R$ | $\rho_{S}$ [95%]  | $\rho_{C}$ [95%]  | $R$/$S$/$C$ | MDE__S_ | MDE__C_ |
| --------------- | ----------- | ----------- | ------- | --- | ------ | ---------- | ----------------- | ----------------- | ----------- | ------- | ------- |
| Language packet | LLR CPU     | Qwen3.8-27B | C       | 40  | 39/39  | 0          | 1.22 [1.05, 1.43] | 1.02 [0.78, 1.33] | i/d/i       | 1.25    | 1.47    |
| Language packet | LLR CPU     | Qwen3.8-27B | Fortran | 40  | 39/40  | +2.5       | 1.11 [0.92, 1.34] | 1.39 [1.10, 1.77] | i/i/d       | 1.31    | 1.40    |
| Language packet | LLR CPU     | OSS-120B    | C       | 40  | 40/39  | -2.5       | 1.03 [0.95, 1.11] | 0.90 [0.68, 1.19] | i/e/i       | 1.12    | 1.50    |
| Language packet | LLR CPU     | OSS-120B    | Fortran | 40  | 39/38  | -2.5       | 0.93 [0.80, 1.07] | 0.74 [0.55, 0.99] | i/i/i       | 1.24    | 1.52    |
| Language packet | LLR CPU     | Kimi-K2.7   | C       | 40  | 40/39  | -2.5       | 1.00 [0.89, 1.13] | 1.21 [1.02, 1.45] | i/e/i       | 1.19    | 1.29    |
| Language packet | LLR CPU     | Kimi-K2.7   | Fortran | 40  | 39/38  | -2.5       | 1.21 [1.09, 1.35] | 1.14 [0.96, 1.35] | i/d/i       | 1.17    | 1.27    |
| CPF             | LLR CPU     | Qwen3.8-27B | C       | 40  | 40/37  | -7.5       | 1.11 [0.90, 1.37] | 2.05 [1.45, 2.92] | i/i/d       | 1.41    | 1.59    |
| CPF             | LLR CPU     | OSS-120B    | C       | 40  | 38/38  | 0          | 1.23 [1.08, 1.39] | 0.97 [0.68, 1.41] | i/d/i       | 1.26    | 1.62    |
| CPF             | LLR CPU     | Kimi-K2.7   | C       | 40  | 40/39  | -2.5       | 0.92 [0.73, 1.15] | 0.98 [0.74, 1.29] | i/i/i       | 1.42    | 1.48    |
| Language packet | LLR GPU     | Qwen3.8-27B | HIP     | 40  | 39/37  | -5.0       | 0.96 [0.89, 1.02] | 0.95 [0.77, 1.16] | i/e/i       | 1.10    | 1.34    |
| Language packet | LLR GPU     | Qwen3.8-27B | Triton  | 40  | 37/39  | +5.0       | 1.10 [0.85, 1.49] | 1.08 [0.95, 1.23] | i/i/i       | 1.62    | 1.20    |
| Language packet | LLR GPU     | OSS-120B    | HIP     | 40  | 39/39  | 0          | 1.28 [0.89, 1.84] | 0.93 [0.72, 1.21] | i/i/i       | 1.68    | 1.44    |
| Language packet | LLR GPU     | OSS-120B    | Triton  | 40  | 33/32  | -2.5       | 0.79 [0.50, 1.19] | 0.84 [0.61, 1.17] | i/i/i       | 1.97    | 1.58    |
| Language packet | LLR GPU     | Kimi-K2.7   | HIP     | 40  | 39/40  | +2.5       | 1.22 [0.98, 1.53] | 1.11 [0.90, 1.38] | i/i/i       | 1.39    | 1.36    |
| Language packet | LLR GPU     | Kimi-K2.7   | Triton  | 40  | 38/39  | +2.5       | 1.14 [0.91, 1.44] | 0.92 [0.75, 1.14] | i/i/i       | 1.41    | 1.35    |
| Language packet | LLR blind   | Qwen3.8-27B | C       | 40  | 36/37  | +2.5       | 1.01 [0.84, 1.22] | 1.04 [0.79, 1.38] | i/i/i       | 1.31    | 1.48    |
| Language packet | LLR blind   | Qwen3.8-27B | Fortran | 40  | 40/39  | -2.5       | 1.09 [0.92, 1.29] | 1.10 [0.82, 1.48] | i/i/i       | 1.28    | 1.53    |
| Language packet | LLR blind   | Qwen3.8-27B | HIP     | 40  | 37/40  | +7.5       | 0.89 [0.53, 1.53] | 0.95 [0.80, 1.13] | i/i/i       | 2.19    | 1.28    |
| Language packet | LLR blind   | OSS-120B    | C       | 40  | 38/37  | -2.5       | 1.06 [0.94, 1.20] | 0.92 [0.73, 1.16] | i/i/i       | 1.19    | 1.39    |
| Language packet | LLR blind   | OSS-120B    | Fortran | 40  | 35/35  | 0          | 0.87 [0.69, 1.09] | 0.79 [0.65, 0.97] | i/i/i       | 1.39    | 1.33    |
| Language packet | LLR blind   | OSS-120B    | HIP     | 40  | 34/32  | -5.0       | 0.92 [0.66, 1.31] | 0.78 [0.61, 0.99] | i/i/i       | 1.66    | 1.42    |
| Language packet | LLR blind   | Kimi-K2.7   | C       | 40  | 37/37  | 0          | 1.05 [0.88, 1.27] | 1.01 [0.82, 1.24] | i/i/i       | 1.30    | 1.34    |
| Language packet | LLR blind   | Kimi-K2.7   | Fortran | 40  | 38/39  | +2.5       | 1.06 [0.91, 1.23] | 1.19 [0.91, 1.55] | i/i/i       | 1.25    | 1.46    |
| Blind           | LLR         | Kimi-K2.7   | C       | 40  | 40/37  | -7.5       | 0.83 [0.73, 0.95] | 2.65 [2.04, 3.45] | i/d/d       | 1.21    | 1.45    |
| Blind           | LLR         | OSS-120B    | C       | 40  | 40/38  | -5.0       | 0.94 [0.82, 1.07] | 1.08 [0.78, 1.50] | i/i/i       | 1.20    | 1.60    |
| Git framing     | Git-SciComp | Qwen3.8-27B | C       | 27  | 27/26  | -3.7       | 1.15 [0.73, 1.77] | 0.87 [0.67, 1.14] | i/i/i       | 1.88    | 1.47    |
| Git framing     | Git-SciComp | OSS-120B    | C       | 27  | 21/26  | +18.5      | 0.90 [0.73, 1.10] | 0.62 [0.40, 0.95] | i/i/d       | 1.34    | 1.86    |
| Git framing     | Git-SciComp | Kimi-K2.7   | C       | 27  | 26/26  | 0          | 0.78 [0.70, 0.88] | 1.99 [1.58, 2.52] | i/d/d       | 1.18    | 1.39    |
| Perf. toolkit   | SciComp40   | Qwen3.8-27B | C       | 40  | 39/35  | -10.0      | 1.19 [0.80, 1.73] | 1.10 [0.87, 1.39] | i/i/i       | 1.78    | 1.39    |
| Perf. toolkit   | SciComp40   | OSS-120B    | C       | 40  | 30/37  | +17.5      | 1.00 [0.91, 1.10] | 0.98 [0.70, 1.38] | i/e/i       | 1.15    | 1.63    |
| Perf. toolkit   | SciComp40   | Kimi-K2.7   | C       | 40  | 38/36  | -5.0       | 0.72 [0.54, 0.97] | 2.29 [1.82, 2.87] | i/i/d       | 1.51    | 1.38    |
| Perf. toolkit   | SciComp40   | Qwen3.8-27B | Fortran | 40  | 32/34  | +5.0       | 1.57 [1.09, 2.28] | 1.22 [0.99, 1.49] | i/i/i       | 1.70    | 1.34    |
| Perf. toolkit   | SciComp40   | OSS-120B    | Fortran | 40  | 30/28  | -5.0       | 0.95 [0.79, 1.15] | 1.28 [0.87, 1.86] | i/i/i       | 1.31    | 1.71    |
| Perf. toolkit   | SciComp40   | Qwen3.8-27B | HIP     | 40  | 31/30  | -2.5       | 0.64 [0.41, 0.92] | 0.96 [0.82, 1.11] | i/d/i       | 1.94    | 1.24    |
| Perf. toolkit   | SciComp40   | OSS-120B    | HIP     | 40  | 29/26  | -7.5       | 0.86 [0.58, 1.26] | 1.04 [0.68, 1.61] | i/i/i       | 1.74    | 1.84    |
| mini-SWE-agent  | Harness20   | Qwen3.8-27B | C       | 20  | 20/19  | -5.0       | 1.48 [0.92, 2.39] | 0.96 [0.70, 1.31] | i/i/i       | 1.95    | 1.56    |
| OpenHands       | Harness20   | Qwen3.8-27B | C       | 20  | 20/19  | -5.0       | 1.01 [0.72, 1.41] | 1.59 [0.98, 2.60] | i/i/i       | 1.60    | 1.99    |
| AutoKernel      | Harness20   | Qwen3.8-27B | C       | 20  | 20/20  | 0          | 1.24 [0.79, 1.95] | 1.06 [0.80, 1.40] | i/i/i       | 1.91    | 1.49    |
| mini-SWE-agent  | Harness20   | OSS-120B    | C       | 20  | 19/17  | -10.0      | 0.99 [0.65, 1.53] | 1.35 [0.98, 1.87] | i/i/i       | 1.85    | 1.60    |
| OpenHands       | Harness20   | OSS-120B    | C       | 20  | 19/16  | -15.0      | 1.09 [0.78, 1.56] | 0.45 [0.29, 0.67] | i/i/d       | 1.65    | 1.80    |
| AutoKernel      | Harness20   | OSS-120B    | C       | 20  | 19/20  | +5.0       | 0.82 [0.57, 1.16] | 0.87 [0.59, 1.29] | i/i/i       | 1.66    | 1.75    |
| Terse           | LLR         | Qwen3.8-27B | C       | 40  | 39/40  | +2.5       | 1.06 [0.89, 1.27] | 0.75 [0.59, 0.95] | i/i/d       | 1.29    | 1.40    |
| Terse           | LLR         | Qwen3.8-27B | HIP     | 40  | 39/40  | +2.5       | 1.03 [0.93, 1.13] | 0.94 [0.77, 1.15] | i/e/i       | 1.15    | 1.33    |
| Terse           | LLR         | OSS-120B    | C       | 40  | 40/40  | 0          | 0.93 [0.82, 1.05] | 1.54 [1.14, 2.08] | i/i/d       | 1.19    | 1.53    |
| Terse           | LLR         | OSS-120B    | HIP     | 40  | 39/39  | 0          | 1.06 [0.67, 1.66] | 1.20 [0.93, 1.54] | i/i/i       | 1.91    | 1.43    |
| Terse           | Harness20   | Qwen3.8-27B | C       | 20  | 20/20  | 0          | 1.21 [0.78, 1.94] | 1.28 [0.96, 1.70] | i/i/i       | 1.93    | 1.50    |
| RCCL hints      | MLScale     | Qwen3.8-27B | HIP     | 20  | 15/12  | -15.0      | 0.87 [0.41, 1.55] | 1.05 [0.83, 1.34] | i/i/i       | 2.69    | 1.40    |
| RCCL hints      | MLScale     | OSS-120B    | HIP     | 20  | 11/10  | -5.0       | 1.02 [0.24, 7.53] | 0.81 [0.53, 1.24] | i/i/i       | 9.32    | 1.82    |

TABLE XVII: All 48 comparisons, 2 of them blind against open submission, every one except CPF from runs under the limits of Table II, under the tests of Appendix D-C. Solved: control/treated; $\Delta R$: solve-rate change in points; verdicts for solve rate, speed, and cost: d different, e equivalent, i inconclusive; MDE__S_, MDE__C_: smallest speed and cost ratio detectable at 80% power. Intervals are uncorrected; verdicts control the false discovery rate at 5% (Benjamini–Hochberg) within each experiment and measure. $\rho_{C}>1$: treated cheaper. Blind rows compare blind with open submission.

| Intervention                | Comp. | Speed (95%)                  | Verdict | Solve rate (95%)           | Verdict | Cost (95%)                   | Verdict |
| --------------------------- | ----- | ---------------------------- | ------- | -------------------------- | ------- | ---------------------------- | ------- |
| Language packet             | 20    | $1.05\times$ ($0.99$–$1.11$) | equiv.  | $-0.1$ ($-2.0$ to $1.8$)   | equiv.  | $0.99\times$ ($0.94$–$1.04$) | equiv.  |
| Blind vs. Open              | 2     | $0.88\times$ ($0.81$–$0.97$) | diff.   | $-6.2$ ($-13.8$ to $-1.4$) | incon.  | $1.69\times$ ($1.35$–$2.13$) | diff.   |
| Blind vs. Single, SciComp40 | 3     | $0.81\times$ ($0.69$–$0.94$) | diff.   | $-8.3$ ($-17.2$ to $0.3$)  | incon.  | $1.78\times$ ($1.49$–$2.12$) | diff.   |
| Blind vs. Single, Focus40   | 9     | $0.86\times$ ($0.78$–$0.95$) | diff.   | $-5.6$ ($-9.2$ to $-2.2$)  | diff.   | $1.42\times$ ($1.30$–$1.55$) | diff.   |
| Git framing                 | 3     | $0.94\times$ ($0.79$–$1.11$) | incon.  | $+4.9$ ($-2.3$ to $13.2$)  | incon.  | $1.02\times$ ($0.83$–$1.26$) | incon.  |
| Perf. toolkit               | 7     | $0.96\times$ ($0.84$–$1.09$) | incon.  | $-1.1$ ($-5.9$ to $3.7$)   | equiv.  | $1.21\times$ ($1.08$–$1.36$) | diff.   |
| CPF^_†_                     | 3     | $1.07\times$ ($0.96$–$1.20$) | incon.  | $-3.3$ ($-8.3$ to $-0.1$)  | equiv.  | $1.29\times$ ($1.05$–$1.59$) | diff.   |
| Harnesses                   | 4     | $1.14\times$ ($0.94$–$1.38$) | incon.  | $-8.8$ ($-18.0$ to $-0.7$) | incon.  | $0.98\times$ ($0.79$–$1.21$) | incon.  |
| AutoKernel plugin           | 2     | $1.02\times$ ($0.76$–$1.36$) | incon.  | $+2.5$ ($-6.5$ to $12.9$)  | incon.  | $0.96\times$ ($0.76$–$1.21$) | incon.  |
| Terse                       | 5     | $1.04\times$ ($0.92$–$1.17$) | equiv.  | $+1.1$ ($-1.6$ to $4.3$)   | equiv.  | $1.09\times$ ($0.97$–$1.23$) | incon.  |

TABLE XVIII: Pooled effect of each intervention, kernels as the unit; cost ratio above $1\times$: cheaper; solve rates in points. Verdicts: Benjamini–Hochberg over the nine rows without CPF, per measure (Table XVI). Every row except CPF comes from runs under the limits of Table II; ^*†*CPF keeps its first runs. Blind vs. Open: Kimi-K2.7 $0.83\times$, OSS-120B $0.94\times$.

**Example.** Illustrative speedups, X unsolved:

$$
\begin{gathered}S^{\text{before}}=(2,\,4,\,\textsf{X},\,1,\,8,\,2,\,4,\,1),\\
S^{\text{after}}=(4,\,4,\,2,\,0.5,\,16,\,2,\,8,\,1).\end{gathered} \tag{6}
$$

Solved kernels rise from $7$ to $8$ ($\rho_{R}=1.14$; $g=1$, $l=0$); over the seven both solve, the geometric-mean speedup rises from $2.44$ to $2.97$ ($\rho_{S}=1.22$; 95% sign-flip interval $[0.71,\,2.00]$, exact $p=0.63$).

**Token counts.** Engine cache counters are not used for equation 4. Without a server count (killed process) the model’s tokenizer counts the transcript, undercounting 2–4%. After compaction the rebuilt prompt counts as input.

## Appendix E Distributed execution and scaling

**Weak-scaling sizes.** In equation 2, $P$ counts PEs, one MPI rank per PE. A manifest names the decomposed size symbols $N=(N_{1},\dots,N_{d})$ and the degree $k$ of the work in them, $W(sN)=s^{k}W(N)$ (a GEMM partitioning one row axis has $k=1$). Fixed work per PE needs $s=P^{1/k}$, an integer $m$ at $P=m^{k}$:

$$
N_{P,j}\;=\;m\,N_{1,j},\qquad j=1,\dots,d,\qquad P=m^{k}, \tag{7}
$$

so $r_{i}(P)=P$, as in isoefficiency [25], HPCG and LULESH [27, 36]. At other $P$ the symbols scale by $P^{1/k}$, rounded, and $r_{i}(P)=W(N_{P})/W(N_{1})$ is recorded. Table XIX gives the work and the exact weak-scaling PE counts per motif.

| Motif                   | Work                                    | Weak $P$        | Strong decomposition    |
| ----------------------- | --------------------------------------- | --------------- | ----------------------- |
| Dense LA / GEMM         | $O(N^{3})$                              | $m^{3}$         | 2D block-cyclic         |
| 2D stencil              | $O(N^{2}T)$                             | $m^{2}$         | 1D / 2D block           |
| 3D stencil              | $O(N^{3}T)$                             | $m^{3}$         | 3D block                |
| SpMV / BFS / map-reduce | $O(\mathrm{nnz})$ / $O(V{+}E)$ / $O(N)$ | any ($k{=}1$)   | row / graph partition   |
| Direct $N$-body         | $O(N^{2})$                              | $m^{2}$         | particle / domain       |
| FFT                     | $O(N\log N)$                            | strong only^_†_ | slab / pencil transpose |

TABLE XIX: Work, exact weak-scaling PE counts, and strong-scaling decomposition per motif. ^*†*No integer growth multiplies $N\log N$ exactly by $P$.

**Ownership.** A submission can request each input’s precision and layout; the judge converts the data outside the timed region, grades at the task’s own precision, and grades distributed outputs from per-rank sums. A kernel declares each array’s layout: a ScaLAPACK [7] block, cyclic or block-cyclic distribution over a process grid, or replication. The agent writes all communication; the drivers only scatter inputs and gather outputs, so the correctness check and timed region keep their single-node definitions.

**MLScale.** The grade measures on $1$, $2$, $4$, $8$ and $16$ GPUs across four nodes, four GPUs per node, and one rank per GPU; a point is the median over runs of the slowest GPU’s time, and $B_{i}$ is the median of PyTorch (`torch.compile`) on one GPU at the base size. Input dimensions and per-GPU blocks are multiples of $64$, the strong-scaling split dimension a multiple of $1024$.

## Appendix F Token-cost conventions of prior work

Where prior work states how it counts tokens, it sums every request’s prompt, so in multi-turn agent sessions cached input dominates the count [80, 87] and varies with the serving engine’s cache policy [85, 45].

## Appendix G Reproducing the results

The only release is one anonymized Zenodo zip (`https://doi.org/10.5281/zenodo.22974128`, 31 MB) with a top-level `README.md` and two folders:

- •

`reproducibility/`, the artifact repository: the pipeline scripts (`download.sh`, `run_all.sh`, `stats.sh`, `fig*.sh`, `tab3.sh`, `lib/`, `tools/`), the measurements, extracted in `data/` and as `data.tar.zst` with one checksum per file in `DATA_SHA256SUMS`, the pooled answers in `work/`, every table and figure, the checksums of all outputs in `SHA256SUMS`, the submitted sources behind §IV-B and §IV-F (`case-studies/`) and every version of the skill packets (`skill_histories/`);

- •

`hpcagent-bench/`, the benchmark at the release tagged `paper-experiments`: benchmark code, experiment scripts and container definitions, with DaCe pinned through the `dace` dependency group of `pyproject.toml`.

User names, paths, host names and commit ids are replaced by placeholders, which changes no number.

### G-A _Regenerating every figure, table and number_

This needs no GPU and no model access, only Linux with Python $\geq 3.12$. From the unpacked zip:

⬇

`cd``reproducibility`

`python3``-``m``venv``.``venv``&&``.``.``venv``/`**bin**`/``activate`

`pip``install``-``e``../``hpcagent``-``bench`

`./``run_all``.``sh`

The measurements ship extracted; `DATA_URL=file://$PWD/data.tar.zst ./download.sh` re-extracts them and fails unless every file matches `DATA_SHA256SUMS`. `run_all.sh` pools every answer at its final grade, runs the paired tests of §III, redraws every figure and table with the benchmark’s plotting library, and checks all $54$ outputs against `SHA256SUMS`. It ends with `OK: 54 files match SHA256SUMS`, or `sha256sum` names each file that differs. Table XX lists the script behind each output.

| Script     | Output                                              | In the paper |
| ---------- | --------------------------------------------------- | ------------ |
| `stats.sh` | pooled answers, paired-test tables (`tables/*.csv`) | every figure |
| `fig2.sh`  | `figures/efficacy_packets_and_scope.pdf`            | Figure 3     |
| `fig3.sh`  | `figures/scope_row.pdf`                             | Figure 5     |
| `fig4.sh`  | `figures/cost_weighting.pdf`                        | Figure 7     |
| `fig5.sh`  | `figures/ml_scaling.pdf`                            | Figure 6     |
| `fig8.sh`  | `figures/cheating_per_kernel.pdf`                   | Figure 8     |
| `tab3.sh`  | `tables/gh200-transfer-table.tex`                   | Table III    |

TABLE XX: Scripts of `reproducibility`; each runs after `stats.sh`.

### G-B _Rerunning an experiment_

**Platform.** The experiments ran on a Slurm 25.05 cluster of MI300A nodes (four APUs per node, each $24$ Zen 4 cores and $228$ CDNA 3 compute units sharing $128$ GB HBM3) with the Enroot container runtime; the GH200 regrade ran on GH200 nodes (four superchips per node, each $72$ Neoverse V2 cores and one H100). The CPU experiments need CPU nodes only; the GPU experiments need AMD GPUs. All toolchains live in the images: ROCm 7.2.0 in the judge, agent and model-server images (SGLang for Qwen3.8-27B and Kimi-K2.7, vLLM for OSS-120B).

**One-time setup.** Two jobs of `hpcagent-bench/containers/cluster/ce-images` prepare the cluster (commands in its `README.md`): `build_and_verify.sbatch` builds the judge, agent and model-server images and checks each against the device, and `inference/fetch_weights.sbatch` downloads the model weights. The CPF setups also read their pre-rendered forms from `HPCAGENT_BENCH_CPF_PRERENDER_DIR`.

**One command per experiment.** Set `SCRATCH` to the directory that holds `hpcagent-bench/` and its virtual environment. From `hpcagent-bench/experiments/`, the command of Table XXI reruns one experiment end to end, with the budgets of Table II; `SUBMIT=0` prints the plan without submitting. It submits one Slurm job per setup, and each job starts the model server, the judge and the agents in the fixed images. Every job ends within its wall limit of at most $23$ h, so graded results are back within a day when the cluster starts an experiment’s jobs together.

| Experiment                             | Commands (from `experiments/`)       |
| -------------------------------------- | ------------------------------------ |
| LLR-Focus40                            | `studies/rev-llr40.md`               |
| CPF (first runs)                       | `SUBMIT=1 ./submit-cpf-llr40.sh`     |
| Blind vs. Open, Blind vs. Single (LLR) | `studies/llr40-blind.md`             |
| SciComp40, Blind vs. Single (SC)       | `studies/rev-scicomp40.md`           |
| Git-SciComp                            | `studies/rev-gitscicomp40.md`        |
| Harness20                              | `studies/harness20.md`               |
| MLScale                                | `studies/mlscale20.md`               |
| A/A study (ML)                         | `studies/rev-repeat3-ml-feedback.md` |
| LLR baselines (no agent)               | `SUBMIT=1 ./submit-canon-llr40.sh`   |

TABLE XXI: Where each experiment’s launch commands are, from `experiments/`. `studies/revision.md` gives the one limit of every run and which earlier runs are reused; `statistics/revision/` holds the scripts behind Tables XVII and XVIII.

**Grading.** Every submit script chains a grading job on each agent job (`finalize_grade.sbatch`), which applies the current grading rules, the ones behind every number in this paper. The final grade re-times each answer on inputs drawn from the secret submission seed (Appendix D); items a grading job does not reach within its wall time are planned again by the next one (`regrade_rest.py`). An answer whose final re-timing yields no valid measurement keeps its last valid grade, and an answer without a final grade keeps the grade the judge gave during the episode. Kernels a setup never ran are excluded from that setup; a kernel that ran and failed counts as unsolved, so it enters the success rate and the token cost but not $\rho_{S}$. The multi-node scaling grade of the ML track is scheduled as its answers arrive.

**From finished runs to figures.** Each job writes its run directory to `$SCRATCH/hpcagent-bench-runs/<experiment>-<date>/<job>`. On the cluster, from `reproducibility/`, `PULL=0 MIRROR=$SCRATCH ./download.sh --from-cluster` rebuilds `data/` from those directories; elsewhere, `./download.sh --from-cluster` first mirrors them over ssh from the host set in `tools/cluster.env` (copied from `tools/cluster.env.example`). `./run_all.sh` then redraws every figure, table and number from the new data, and its checksum check names the outputs that changed. Sampling makes single episodes differ between reruns; the paired intervals are the quantity we expect to reproduce.
