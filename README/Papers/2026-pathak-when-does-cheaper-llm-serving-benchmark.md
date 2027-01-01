# When Does a Cheaper LLM Serving Benchmark Pick the Wrong Deployment? A Preregistered Test Across Models and Engines

> **Paper metadata**
>
> - **Authors:** Prashant Kumar Pathak
> - **Published:** 2026-12-02
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.04608v1`
> - **Source URL:** https://arxiv.org/abs/2612.04608v1
> - **Edition:** arxiv:2612.04608v1
> - **Ingest source:** `README/Papers/pdfs/2026-pathak-when-does-cheaper-llm-serving-benchmark.pdf`
> - **PDF SHA-256:** `d706dee26b108203bfea4b9c5760a6af4726b2e7486bcf94c2d0006db9e62be5`
> - **HTML SHA-256:** `b211b352fd8934560b4d7a7db3a6d771ae22564a7039a4a3e848eb0f2bc8eef8`
> - **Evidence Digest:** `49bc0a95f53798f498efe51b54f2c789aa02b41fce9be3ae3d01ca21c1a97312`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Etalon: Holistic Performance Evaluation Framework for LLM Inference Systems](./2024-agrawal-etalon-holistic-performance-evaluation-framework-llm.md) — cited in references (arXiv:2407.07000)
- **Papers:** [Benchmarking LLM Serving Systems for Agentic AI Workloads with XPerf](./2026-wang-benchmarking-llm-serving-systems-agentic-ai.md) — cited in references (arXiv:2608.20370)
- **Papers:** [A Controlled Experimental Evaluation of Configuration and Cache Architecture in LLM Serving Engines](./2026-anwar-controlled-experimental-evaluation-configuration-cache-archit.md) — cited in references (arXiv:2611.05991)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Operators often choose an LLM serving configuration from a benchmark that is cheaper than the application it serves. A common shortcut flattens multi-call applications into independent requests, removing the dependencies between calls. Is the resulting choice wrong? We separate two questions that are usually conflated: whether a benchmark reproduces application scores, and whether it selects a configuration as good as the one the application would select. We measure the second question as excess selection loss over a live-calibration noise floor, across a sweep of latency deadlines.

In an exploratory study we found that flattening could select deployments up to 48.8 pp worse in narrow deadline windows. A dependency-preserving trace replay never did, and the windows appeared where the two benchmarks disagreed on the best configurations. We then froze a confirmation protocol and ran it on previously unseen GSM8K test questions, eight vLLM and SGLang configurations, and two 7B models on an RTX A6000.

In all three blocks (Qwen and Mistral on vLLM, Qwen on SGLang), replay incurred no observed loss beyond the live-calibration floor at any deadline (upper bounds at most 3.7 pp), although that floor itself reached 6.7 pp. Because selection loss is charged to the worst tied member, a flattened benchmark that agrees with replay can by construction do no worse than replay, so its lack of positive excess loss outside the disagreement set follows from replay’s result. Flattening still selected materially worse Qwen deployments inside the disagreement set, up to 23.8 pp on vLLM and 30.8 pp on SGLang, at the same 45.4 s deadline. However, our preregistered hypothesis that its _mean_ harm there exceeds 5 pp failed on both engines (lower bounds 2.4 and 1.7 pp), and Mistral showed no harm. The exploratory effect shrank from 11.9 pp to 4.2 pp. Post hoc analyses explain the pattern. Flattening compresses task latency to about half, so a slow configuration’s benchmark score saturates at deadlines its live score has not reached. Harm then follows the true gap between the configurations the benchmark wrongly ties. Under uniform random or default-preferring tie-breaking, Qwen’s peak harm falls to 6.1–11.0 pp and the mean over the disagreement set to 1.9–2.4 pp. Replay cost only 5% more GPU time than flattening. We release the protocol, freeze receipts, and analysis code.

###### Index Terms:

LLM serving, benchmarking methodology, configuration selection, trace replay, preregistration, performance evaluation

## I Introduction

Choosing a serving configuration for an LLM application is a measurement problem. The operator runs some benchmark on each candidate, ranks the candidates, and deploys the winner. Running the real application on every candidate is expensive: it needs the full application stack, correctness checking, and realistic task arrivals. Many evaluations therefore use a cheaper representation. Independent requests are captured from the application and replayed without the dependencies between them.

For multi-call applications, such as a draft–review–final reasoning chain, removing the dependencies changes what is measured. Released together, the three calls of a task overlap instead of running in series, so the task finishes in roughly the time of its slowest call rather than the sum. The benchmark score can therefore be far from the application score. Systems such as Parrot [1] and SGLang [2] are motivated by exactly this structure.

A wrong score, however, is not necessarily a wrong decision. The operator needs the benchmark to rank the best candidates first; reproducing the application’s numbers is not required. These are different properties, and they can diverge in both directions. This paper asks the decision question directly:

> _When does a flattened benchmark choose a serving configuration that is worse for the live application, and can the operator tell in advance?_

We answer it in two phases. An exploratory phase (Section V) reanalyzed an earlier, early-stopped campaign. At its single preset deadline neither benchmark lost anything. Sweeping the deadline, however, revealed narrow windows where flattening chose deployments up to 48.8 pp worse, while dependency-preserving replay never did. Those windows coincided with the deadlines at which the two benchmarks disagreed about the top configurations. Because these patterns were found after inspecting the data, we treated them as hypotheses. We froze a confirmation protocol and ran it on new tasks across two models and two serving engines (Section VI).

Our contributions are:

- •

**A decision-level validity measure** for serving benchmarks: tie-aware excess selection loss over a live-calibration noise floor, evaluated across a deadline sweep (Section III). A decomposition explains how a benchmark can be wrong about scores yet right about choices (Section IV).

- •

**A preregistered confirmation** of three exploratory claims, with frozen inputs, code, and decision rules, on fresh GSM8K test questions. It covers Qwen2.5-7B [3] and Mistral-7B [4] on vLLM, and Qwen2.5-7B on SGLang, with a matched-work parallel-vote control.

- •

**Findings for practitioners.** Replay showed no loss beyond the live-calibration floor in any block, with bootstrap upper bounds below the margin. That floor is not zero: neither replay nor live calibration is guaranteed to pick the best configuration. Where flattening agrees with replay it inherits replay’s result, by a containment property of the metric (Proposition 1), so agreement is a consequence rather than a separate discovery. Disagreement is only a warning. Flattening’s harm was real, localized, and model-dependent. It appeared at overlapping deadlines on both engines for Qwen, and was absent for Mistral. Its mean over flagged deadlines did not clear our preregistered 5 pp margin. We report that failed hypothesis and the shrinkage of the exploratory effect.

- •

**A mechanism, separated from the confirmatory evidence** (Section VIII). Post hoc analyses of the same data show that flattened scores were off by up to 97.9 pp while most choices were unaffected. They locate harm at deadlines where latency compression saturates a slow candidate’s score. The size of the harm tracks the replay-score gap that the flattened benchmark hides (Pearson $r=0.72$ over 43 flagged deadlines). We label these results exploratory and state them as hypotheses for future confirmation.

Section III defines the decision target, and Section IV explains how scores and choices diverge. Sections V–VII present the exploratory phase, the confirmation design, and the confirmatory results. Section VIII reports the post hoc analyses, and Sections IX–X discuss their use and limits.

## II Related Work

**Serving systems and workload structure.** Orca [5] introduced iteration-level scheduling, which makes the concurrency limit a first-order configuration choice. PagedAttention [6] and SGLang [2] manage key–value memory and prefix reuse. Sarathi-Serve [7], DistServe [8], Splitwise [9], and Mooncake [10] study the throughput–latency trade-off of batching and prefill scheduling. AlpaServe [11] and DistServe score systems by SLO attainment, the on-time fraction we use as the score. These mechanisms explain why concurrency limits, batch-token budgets, and prefix caching are meaningful configuration dimensions. Parrot [1] and Autellix [12] exploit explicit relationships between the requests of an application. We do not propose a serving mechanism. We ask whether evaluating candidates without those relationships changes which one is chosen.

**Benchmark realism and replay.** MLPerf Inference [13] standardizes comparable inference measurement, and Etalon [14] proposes metrics beyond per-request latency. BurstGPT [15] and Mooncake release production traces. ServeGen [16] synthesizes production-like workloads. XPerf [17] records and replays agentic workloads to control variability, and AgentSysBench [18] characterizes resource use across agent applications. In storage evaluation, //TRACE [19] infers causal dependencies between I/Os so that replay preserves them. Anwar and Keshvadi [20] show that configuration and cache confounds can distort engine comparisons. Vidur [21] searches deployment configurations with a simulator calibrated on request traces. It is another cheaper representation, and our decision-level measure applies to it directly. Our flattened baseline is deliberately close to the application: real prompts, real task arrivals, only the dependencies removed. We do not claim that its behavior transfers to cruder synthetic benchmarks.

**Selection under cheap evaluations.** Choosing the best of several configurations from noisy or low-fidelity measurements is a best-arm identification problem. Successive halving and Hyperband [22, 23] allocate evaluation budget across candidates. Multi-fidelity bandits [24, 25] assume that a cheaper fidelity’s bias is bounded. Our flattened and replay benchmarks are two fidelities of the live application. In our results the discrepancy of the cheaper fidelity varies substantially across deadlines, and a second fidelity can detect where it matters.

**Measurement methodology.** Seemingly innocuous setup choices can bias systems measurements [26, 27]. Repetitions must be analyzed at the right level [28, 29], results should be reported with their variability [30], and open and closed arrivals produce different behavior [31]. Initial discoveries tend to overstate effect sizes [32], and preregistration separates hypothesis generation from testing [33]. We are not aware of serving-benchmark studies that preregister their confirmatory analysis. Our exploratory effect shrank by about two thirds when confirmed, which illustrates why this matters.

## III Decision Target and Metrics

Let $C$ be a finite set of candidate configurations and $d$ a task deadline. For candidate $c$, the _live score_ $U_{d}(c)$ is the fraction of offered tasks that the application answers correctly within $d$ seconds of arrival. Errors, timeouts, and wrong answers count as failures. A benchmark representation $m$ instead produces $B_{m,d}(c)$, the fraction of tasks whose captured work completes within $d$. It is blind to correctness, because it submits recorded prompts rather than generating new answers.

**Tie-aware selection.** Selection by $m$ returns the tie set $W_{m}(d)=\{c:B_{m,d}(c)\geq\max_{c^{\prime}}B_{m,d}(c^{\prime})-\tau\}$ with $\tau=1$ pp. We charge a tie set the loss of its _worst_ member on the test pool:

$$
L_{m}(d)=\max_{c\in W_{m}(d)}\Big[\max_{c^{\prime}\in C}U^{\mathrm{test}}_{d}(c^{\prime})-U^{\mathrm{test}}_{d}(c)\Big]. \tag{1}
$$

An operator who breaks ties arbitrarily can do no worse than this. It is a conservative endpoint: it shows that a benchmark _can_ lead to a bad choice, not that a given tie-breaking policy would. Section VIII reports random and default-preferring tie-breaking.

**Noise floor and excess loss.** Calibration and test runs differ in tasks and in run-to-run behavior; even greedy decoding is not bitwise deterministic under batching. Selecting by the live application’s own calibration score therefore also incurs a loss, $L_{\mathrm{live}}(d)$. We report a benchmark’s _excess loss_ $E_{m}(d)=L_{m}(d)-L_{\mathrm{live}}(d)$: what the operator loses by trusting $m$ instead of a live calibration run. $E_{m}$ can be negative.

**Deadline sweep.** The preset deadline of a study is arbitrary, and selection errors concentrate where scores saturate. We therefore evaluate 40 log-spaced deadlines from 2 to 80 s. All tasks run to completion or a 120 s timeout, and we rescore the saved latencies at each $d$. This changes the scoring threshold, not the execution policy; it is not equivalent to cancelling tasks at $d$, which could change the queueing of later tasks.

**Predicting failure without live targets.** Let _rq_ denote independent requests and _rp_ dependency replay. The _disagreement set_ is

$$
D_{\mathrm{pred}}=\{d:W_{\mathrm{rq}}(d)\not\subseteq W_{\mathrm{rp}}(d)\}: \tag{2}
$$

deadlines at which the flattened benchmark’s top set contains a candidate that replay does not rank at the top. $D_{\mathrm{pred}}$ uses calibration benchmark data only. It needs no live run on any target and no test outcome.

**Proposition 1 (containment).** If $d\notin D_{\mathrm{pred}}$, then $L_{\mathrm{rq}}(d)\leq L_{\mathrm{rp}}(d)$ and $E_{\mathrm{rq}}(d)\leq E_{\mathrm{rp}}(d)$.

_Proof._ Outside $D_{\mathrm{pred}}$, $W_{\mathrm{rq}}(d)\subseteq W_{\mathrm{rp}}(d)$. Worst-member loss is a maximum over the tie set, and a maximum over a subset cannot exceed the maximum over the superset. Subtracting the same floor $L_{\mathrm{live}}(d)$ preserves the inequality. $\square$

Hence, wherever replay has no excess loss, the flattened benchmark has none outside $D_{\mathrm{pred}}$. The proposition holds only for worst-member loss; under other tie-breaking policies a subset can have a larger expected loss, and the relation must be checked empirically (Section VIII).

## IV Why Scores and Choices Diverge

Let $V_{d}(c)$ be the correctness-blind live on-time fraction, the quantity a timing benchmark tries to reproduce. Selection depends only on the order of $B_{m}$, and tie sets are invariant under positive affine maps up to scaling of $\tau$. Suppose $\max_{c}|aB_{m}(c)+k-U(c)|\leq\varepsilon$ for some $a>0$ and $k$. Every $c\in W_{m}$ has $aB_{m}(c)+k$ within $a\tau$ of its maximum, so $U(c)\geq\max_{c^{\prime}}U(c^{\prime})-2\varepsilon-a\tau$. Every tied candidate therefore loses at most $2\varepsilon+a\tau$; the $a\tau$ term vanishes only for exact maximizers. Passing through $V$ with the triangle inequality gives

$$
\begin{split}L_{m}\leq\inf_{a>0}\Big[\,&2a\,\underbrace{\max_{c}|B_{m}(c)-V(c)|}_{\text{timing representation}}\\
&+2\underbrace{\min_{k}\max_{c}|aV(c)+k-U(c)|}_{\text{correctness coupling}}+a\tau\Big],\end{split} \tag{3}
$$

plus a split term $2\min_{k}\max_{c}|U^{\mathrm{cal}}(c)+k-U^{\mathrm{test}}(c)|$ when selection is evaluated on a separate pool. For example, with two candidates whose benchmark and live scores are both 50% and 49.5%, the representation error is zero but the tie set ($\tau=1$ pp) loses 0.5 pp, within the $a\tau=1$ pp term. The bound is elementary. Its value is diagnostic: each term isolates one failure channel and is estimable from saved runs.

**(a) Timing representation.** Flattening a dependent chain releases its calls together, so the latency of a task approaches that of its slowest call rather than the sum of its calls. The error depends on the configuration, because low-concurrency candidates must queue the released calls.

**(b) Correctness coupling.** If every candidate answered the same tasks correctly, $U$ would be the on-time fraction over a fixed subset of tasks. Configuration- or run-dependent outputs at temperature zero break this.

**(c) Trajectory divergence.** Replay submits recorded work. If a target would generate different text, and hence different downstream prompts, the recorded work no longer matches what that target would actually do.

**Score error is not selection loss.** Term (a) can be large while the loss is zero: ties at the top of $B_{m}$ can still contain only optimal candidates. Loss requires a _rank_ error at the top, and for saturating on-time scores this happens in a predictable place. A slow candidate’s flattened latencies all fall below $d$, so its $B_{m}$ saturates and ties with the optimum, while its serial live latencies still exceed $d$. Replay keeps the serial structure, so it does not create such a tie. This is why disagreement between the two benchmarks should flag the dangerous deadlines.

## V Phase 1: Exploratory Findings

The exploratory data come from an earlier campaign. It covered eight vLLM configurations of Qwen2.5-7B-Instruct on RTX A6000 GPUs, three application policies (direct math, a three-call reasoning chain, and retrieval QA) at 1 and 4 tasks/s, and separate 60-question calibration and test pools. The campaign was stopped early for cost. At its single preset deadline (21 s for reasoning), both benchmarks incurred zero test selection loss in all six conditions, including every tied winner.

Rescoring the saved latencies across the deadline grid changed the picture. For the reasoning chain at 4 tasks/s, request-based selection lost up to 48.8 pp at deadlines of 41–48 s, while replay lost nothing anywhere. At those deadlines the flattened latencies of the four configurations limited to 8 concurrent sequences fell under $d$, while their live, serial latencies did not. The disagreement rule of Section III, applied to these data, gave a mean request excess of 11.9 pp over $D_{\mathrm{pred}}$ (bootstrap lower bound 8.7 pp) and zero excess elsewhere.

These analyses were made after the test pool had been inspected, so they generate hypotheses and are not evidence for them. The rule itself was revised once on these data. A first version flagged deadlines where a request winner scored more than 5 pp below the replay maximum, but it missed a boundary deadline at 6.84 s (8.5 pp excess). It was replaced by tie-set containment before any confirmation data existed.

## VI Phase 2: Confirmation Design

**Preregistration and freeze.** Before any confirmation cell ran, we recorded the hypotheses, decision margins, analysis code, task pools, and compiled run queues in a written protocol. The SHA-256 hashes of every input are stored in a freeze receipt. Each GPU host recompiled the queues from the frozen specification and verified that the normalized cell index matched the receipt before running. The analysis script refuses to run if any planned cell is missing, invalid, or synthetic. The SGLang block was frozen separately before its measured cells, and it reuses the byte-identical analysis code.

**Hypotheses.** With margin $\Delta=5$ pp and the condition of interest (reasoning chain, 4 tasks/s):

- •

**H1** (flattening fails where predicted): $D_{\mathrm{pred}}\neq\emptyset$ and the lower bound of the mean $E_{\mathrm{rq}}$ over $D_{\mathrm{pred}}$ exceeds $\Delta$.

- •

**H1b** (agreement implies no excess): the upper bound of the maximum $E_{\mathrm{rq}}$ over deadlines outside $D_{\mathrm{pred}}$ is below $\Delta$.

- •

**H2** (replay adds no loss over live calibration): the upper bound of the maximum $E_{\mathrm{rp}}$ over all deadlines is below $\Delta$.

- •

**H3** (dependency-specific): for a matched-work parallel-vote policy, the upper bound of the maximum $E_{\mathrm{rq}}$ over all deadlines is below $\Delta$.

The four are one family, with one-sided Bonferroni [34] $\alpha=0.0125$ each. Bounds are percentile bootstrap [35] (2,000 replicates). Tasks are resampled within each cohort and split, calibration and test independently, with $D_{\mathrm{pred}}$ held at its point estimate. Reasoning at 1 task/s and the agreement of winners between repetitions are secondary, at unadjusted $\alpha=0.05$.

**What the bounds mean.** The bootstrap resamples questions while keeping every measured execution fixed, so it is conditional on the observed runs. Under queueing, a task’s latency depends on its neighbors, and resampling tasks does not reproduce what a newly drawn workload would experience. Two repetitions say little about deployment-to-deployment variation. The bounds therefore quantify sensitivity to which questions were drawn, not the full uncertainty of a new run. Holding $D_{\mathrm{pred}}$ at its point estimate also ignores uncertainty in the disagreement set itself. We keep the preregistered analysis as specified and add separately labeled per-repetition and per-cohort reruns in Section VIII. We also note, with hindsight, that H1b was not independent of H2: by Proposition 1, its point estimate is implied by H2’s. Only its bootstrap bound, in which tie sets vary while $D_{\mathrm{pred}}$ is fixed, carries separate information.

**Tasks.** Questions come from the official GSM8K test split [36]. None was used in Phase 1, and all 360 Phase 1 question groups are explicitly excluded. A hash of each question assigns it to calibration or test. Each split has two cohorts of 60 questions. A math answer is accepted only if the stripped final answer equals the reference number.

**Policies.** The _reasoning chain_ makes three dependent calls (draft, review, final), each conditioned on the previous output, in the style of self-refinement [37]. The _parallel vote_ makes three independent solver calls with different instructions and takes a client-side majority, as in self-consistency [38]. It issues the same number of calls with no dependencies, so flattening leaves its structure unchanged, which makes it a negative control.

**Candidates and platform.** Table I lists the fixed parameters. The eight candidates cross a concurrency limit (8 or 32 sequences), a batch-token budget (2048 or 8192), and prefix caching (off or on). In SGLang, the batch-token budget maps to the chunked-prefill size and the maximum prefill tokens, and prefix caching maps to the radix cache. The source of every benchmark trace is the 32-sequence, 8192-token, cache-off candidate. In each repetition, its calibration live run supplies the captured prompts, dependencies, and timing structure. Request and replay cells then run that trace against all eight targets. Every candidate also gets its own calibration and test live runs.

TABLE I: Fixed confirmation parameters

| Parameter                  | Value                                                              |
| -------------------------- | ------------------------------------------------------------------ |
| GPU                        | 1$\times$ NVIDIA RTX A6000 (48 GB)                                 |
| Engines (pinned by digest) | vLLM 0.11.2; SGLang 0.5.23                                         |
| Models (pinned by commit)  | Qwen2.5-7B-Instruct; Mistral-7B-Instruct-v0.3                      |
| Decoding                   | FP16, temperature 0, seed 7, 128 tokens/call                       |
| Candidates                 | {8, 32} seqs $\times$ {2048, 8192} tokens $\times$ cache {off, on} |
| Arrivals                   | constant, 1 or 4 tasks/s, 60 tasks/cohort                          |
| Timeouts                   | 90 s per request, 120 s per task                                   |
| Repetitions                | 2, fresh server per candidate block                                |
| Deadline grid              | 40 points, log-spaced, 2–80 s                                      |
| Measured cells             | 256 (Qwen/vLLM), 64 (Mistral/vLLM), 256 (Qwen/SGLang)              |

**Blocks.** _Qwen/vLLM_ is the primary block. It runs reasoning cohorts c1 at 1 and 4 tasks/s and c2 at 4 tasks/s, plus vote cohort c1 at 4 tasks/s. _Mistral/vLLM_ was planned before the confirmation and repeats reasoning c1 at 4 tasks/s; it tests H1, H1b, and H2 on a second model. _Qwen/SGLang_ repeats the primary block with only the engine changed. It runs the same tasks, arrival seeds, and schedule, so every cell pairs with a vLLM cell.

**Deviations.** We report two. (1) The prediction rule revision of Section V, made on Phase 1 data before the freeze. (2) A smoke test of the SGLang harness, run before that block was frozen, showed that SGLang applies the model’s own sampling defaults by default (for Qwen, repetition penalty 1.05). vLLM was run with these defaults ignored. We set SGLang to ignore them too, so that decoding is identical, and logged the change in the protocol. No measured result was inspected before either change.

## VII Results

Every planned cell completed and passed validity checks: 0 failed deployments and 0 invalid cells in all blocks. Table II reports the preregistered statistics, and Figure 1 shows excess loss across the deadline sweep.

TABLE II: Preregistered statistics (percentage points of test selection loss over the live-calibration floor). Each entry is the point estimate followed by its one-sided bootstrap bound in brackets, at $\alpha=0.0125$ (primary) or $0.05$ (^†secondary). Each hypothesis passes if its bound clears $\Delta=5$ pp. The last column is the largest request excess at any deadline. Generated from the frozen result files by `scripts/make_paper_numbers.py`.

| Block          | Condition    | H1: mean $E_{\mathrm{rq}}$ on $D_{\mathrm{pred}}$ [lower]      | H1b: max $E_{\mathrm{rq}}$ elsewhere [upper] | H2: max $E_{\mathrm{rp}}$ [upper] | Max $E_{\mathrm{rq}}$ [upper] |
| -------------- | ------------ | -------------------------------------------------------------- | -------------------------------------------- | --------------------------------- | ----------------------------- |
| Qwen / vLLM    | Chain, 1/s^† | 3.5 [2.4] (fail)                                               | 0.0 [0.0] (**pass**)                         | 0.0 [1.7] (**pass**)              | 15.8 [21.7]                   |
| Qwen / vLLM    | Chain, 4/s   | 4.2 [2.4] (fail)                                               | 0.0 [1.3] (**pass**)                         | 0.0 [1.3] (**pass**)              | 23.8 [32.5]                   |
| Qwen / vLLM    | Vote, 4/s    | $D_{\mathrm{pred}}=\emptyset$; max $E_{\mathrm{rp}}$ 0.0 [0.0] |                                              |                                   | 0.0 [0.0] (**pass**)          |
| Mistral / vLLM | Chain, 4/s   | -0.4 [-3.7] (fail)                                             | 0.0 [0.0] (**pass**)                         | 0.0 [0.0] (**pass**)              | 0.0 [0.0]                     |
| Qwen / SGLang  | Chain, 1/s^† | 3.5 [2.2] (fail)                                               | 0.0 [0.0] (**pass**)                         | 0.0 [2.5] (**pass**)              | 11.7 [18.3]                   |
| Qwen / SGLang  | Chain, 4/s   | 6.0 [1.7] (fail)                                               | 0.0 [0.0] (**pass**)                         | 0.0 [3.7] (**pass**)              | 30.8 [40.0]                   |
| Qwen / SGLang  | Vote, 4/s    | $D_{\mathrm{pred}}=\emptyset$; max $E_{\mathrm{rp}}$ 0.0 [0.0] |                                              |                                   | 0.0 [0.0] (**pass**)          |

2

5

10

20

50

$0$

$10$

$20$

$30$

Deadline $d$ (s)

Excess loss (pp)

Qwen / vLLM

Requests

Replay

$D_{\mathrm{pred}}$

2

5

10

20

50

Deadline $d$ (s)

Mistral / vLLM

2

5

10

20

50

Deadline $d$ (s)

Qwen / SGLang

Fig. 1: Excess selection loss across deadlines for the reasoning chain at 4 tasks/s. Solid: independent requests; dashed: dependency replay; ticks: disagreement set $D_{\mathrm{pred}}$ (computed from calibration benchmarks only). The dotted line is the 5 pp margin. Replay excess is never positive; where negative, replay did better than live calibration. Request excess is positive only at ticked deadlines.

**Replay adds no observed loss over live calibration (H2 passes).** In every block, dependency replay’s excess loss was nonpositive at every deadline: its maximum was zero, and its minimum -3.3 pp (replay chose better than live calibration). The upper bounds at 4 tasks/s were 1.3 pp (Qwen/vLLM), 0.0 pp (Mistral/vLLM), and 3.7 pp (Qwen/SGLang). Zero excess is relative, not absolute. Replay’s own worst-member loss at 4 tasks/s reached 0.8 pp (Qwen/vLLM), 0.0 pp (Mistral), and 2.1 pp (Qwen/SGLang), against live-calibration floors of 3.8, 3.3, and 3.8 pp. At 1 task/s on Qwen/vLLM, both replay and live calibration lost up to 6.7 pp.

**Agreement implies no excess (H1b passes, largely by construction).** No deadline outside $D_{\mathrm{pred}}$ had any positive request excess: 0 such deadlines for Qwen/vLLM at 4 tasks/s, 0 at 1 task/s, 0 for Mistral, and 0 and 0 for Qwen/SGLang at 4 and 1 tasks/s. Given H2, Proposition 1 guarantees this at the point estimate, so it is not independent evidence. The substantive finding is replay’s own reliability. Section VIII tests the same relation under tie-breaking policies where it is not guaranteed. Table III summarizes the rule’s behavior over the 40-deadline grid.

TABLE III: Disagreement rule over the 40-deadline grid. Flagged: $|D_{\mathrm{pred}}|$. Harmful: flagged deadlines with positive request excess; $\geq$5 pp: of those, excess at least 5 pp. Missed: unflagged deadlines with positive request excess.

| Block          | Condition  | Flagged | Harmful | $\geq$5 pp | Missed |
| -------------- | ---------- | ------- | ------- | ---------- | ------ |
| Qwen / vLLM    | Chain, 1/s | 6       | 2       | 2          | 0      |
| Qwen / vLLM    | Chain, 4/s | 10      | 5       | 3          | 0      |
| Qwen / vLLM    | Vote, 4/s  | 0       | 0       | 0          | 0      |
| Mistral / vLLM | Chain, 4/s | 9       | 0       | 0          | 0      |
| Qwen / SGLang  | Chain, 1/s | 8       | 4       | 3          | 0      |
| Qwen / SGLang  | Chain, 4/s | 10      | 6       | 5          | 0      |
| Qwen / SGLang  | Vote, 4/s  | 0       | 0       | 0          | 0      |

**Disagreement is a warning, not a verdict (H1 fails).** For Qwen/vLLM at 4 tasks/s, $D_{\mathrm{pred}}$ contained 10 deadlines. Request excess was positive at 5 of them and at least 5 pp at 3, peaking at 23.8 pp at 45.4 s. The mean over $D_{\mathrm{pred}}$ was 4.2 pp, lower bound 2.4 pp. This is clearly above zero but not above the preregistered 5 pp margin, so H1 fails. At 1 task/s the pattern repeated at smaller scale: 2 of 6 flagged deadlines were harmful, with a peak of 15.8 pp. For Mistral, $D_{\mathrm{pred}}$ flagged 9 deadlines, but flattening lost nothing at any of them (mean -0.4 pp). Mistral’s null is not a lack of room. Its eight configurations differed by up to 16.7 pp in test live score (Qwen: 51.7 pp), exceeding 5 pp at 18 of the 40 deadlines, so a wrong choice could have been costly.

**The engine changed little (preregistered transfer test).** With the same model, GPU, tasks, and schedule on SGLang, H1b, H2, and H3 held again (Table II), and the harm again concentrated in flagged deadlines: 6 of 10 were harmful, peaking at 30.8 pp at 45.4 s, the same deadline as on vLLM. The two engines’ disagreement sets shared 7 of 13 deadlines. The SGLang mean over $D_{\mathrm{pred}}$ was 6.0 pp, above the margin as a point estimate, but its lower bound was 1.7 pp, so H1 fails on SGLang as well. We do not pool the two engines to rescue H1: each block was preregistered to be tested on its own.

**Matched work without dependencies is harmless (H3 passes).** For the parallel vote on both engines, the two benchmarks never disagreed ($D_{\mathrm{pred}}=\emptyset$), and request excess was zero at every deadline. Repeating three calls per task does not by itself create a selection error; removing the dependencies between them can.

**The exploratory effect shrank.** The Phase 1 estimate of the same statistic was 11.9 pp (lower bound 8.7), and the peak was 48.8 pp. On fresh questions the estimates were 4.2 pp and 23.8 pp. Fig. 2 overlays the curves. The harmful windows reappeared at nearly the same deadlines (6.8–10 s and 41–45 s in Phase 1; 7.5–10 s and 45–50 s in Phase 2), so the qualitative structure and replay’s result replicated. The magnitude did not.

2

5

10

20

50

$0$

$20$

$40$

Deadline $d$ (s)

Request excess (pp)

Phase 1 (exploratory, Qwen/vLLM)

Phase 2 Qwen/vLLM

Phase 2 Mistral/vLLM

Phase 2 Qwen/SGLang

Fig. 2: Request excess loss for the reasoning chain at 4 tasks/s: the Phase 1 exploratory reanalysis versus the three preregistered blocks. The windows recur; their height does not.

**Run-to-run variation.** With two repetitions, the per-deadline winner sets agreed between repetitions at 83% (requests) and 78% (replay) of deadlines for Qwen/vLLM, 73%/78% for Mistral, and 80%/78% for Qwen/SGLang. The largest loss of the live-calibration floor was 3.8 pp (Qwen/vLLM), 3.3 pp (Mistral), and 3.8 pp (Qwen/SGLang). This noise is why we report excess over a floor rather than raw loss.

## VIII Post Hoc Analyses: Where and Why Flattening Fails

The analyses in this section were _not_ preregistered. We made them on the confirmation data after the confirmatory results were known, so they explain the results and generate hypotheses; they do not test them. One script, `scripts/make_posthoc_analyses.py`, produces every number, table, and figure here. Before writing any output it recomputes every preregistered point estimate and $D_{\mathrm{pred}}$ with its own scoring code, and it aborts unless they equal the frozen result files.

### VIII-A _Latency compression creates false ties_

Flattening cut median task latency on the calibration tasks to 53% (Qwen/vLLM), 59% (Mistral/vLLM), and 54% (Qwen/SGLang) of the live latency, averaged over the four candidates. Replay stayed within 11% of live (all per-candidate medians are in the artifact). The ratio is similar for every candidate, but the absolute shift is not. The 8-sequence candidates are overloaded at 4 tasks/s, so tasks queue and their live medians reach 44–55 s, against 9–13 s with 32 sequences.

Fig. 3 shows the consequence at the deadline of largest harm. At 45.4 s, 99% of an 8-sequence candidate’s flattened tasks finish on time, so its benchmark score ties with the 32-sequence candidates. Only 41% of its live tasks do. This is the saturation tie of Section IV, observed directly. Table V traces the selection at this deadline. The flattened benchmark scores all eight candidates within $\tau$ of the top and returns a tie set of 8. Replay keeps only the 4 fast ones. The worst member of the flattened tie set is 23.8 pp below the best on the test pool, which is the peak excess of Fig. 1. Live calibration also returns only fast candidates, so the floor is zero here. The second harmful window, at 7.5–10 s, has the same cause at a smaller scale. Among the 32-sequence candidates, prefix caching shortens live tasks by about 0.6 s on Qwen/vLLM. Flattening pushes both the cache-on and cache-off candidates below the deadline, and the benchmark ties them. Replay preserves the gap.

2

5

10

20

50

$0$

$0.2$

$0.4$

$0.6$

$0.8$

$1$

Task latency (s)

Fraction of tasks

32 seqs, live

32 seqs, flattened

8 seqs, live

8 seqs, flattened

Fig. 3: Task latency CDFs for a slow (8-sequence) and a fast (32-sequence) cache-off candidate, Qwen/vLLM, reasoning chain at 4 tasks/s, calibration tasks. Dotted: the 45.4 s deadline of peak request excess. Post hoc.

TABLE IV: Client-observed per-call timing, Qwen/vLLM, reasoning chain at 4 tasks/s, calibration cells (means over cohorts and repetitions). First: mean time from sending a call to receiving its first streamed content, s. Rest: mean remaining time until the stream completes, s. Both include server queueing and computation as well as transport and buffering; they do not isolate server-internal phases. In-flight: peak outstanding calls at the client. Calls/s: completed calls divided by the cohort’s makespan. Task: median task latency, s. Post hoc.

| Candidate          | Mode     | First | Rest | In-flight | Calls/s | Task |
| ------------------ | -------- | ----- | ---- | --------- | ------- | ---- |
| 8 seqs, cache off  | live     | 12.20 | 2.53 | 60        | 3.00    | 46.1 |
|                    | requests | 20.61 | 2.52 | 142       | 3.03    | 24.1 |
|                    | replay   | 12.17 | 2.52 | 60        | 3.00    | 46.0 |
| 32 seqs, cache off | live     | 0.23  | 2.91 | 39        | 7.38    | 9.7  |
|                    | requests | 1.20  | 3.01 | 62        | 8.86    | 5.6  |
|                    | replay   | 0.23  | 2.91 | 39        | 7.39    | 9.7  |
| 32 seqs, cache on  | live     | 0.17  | 2.78 | 37        | 7.57    | 9.0  |
|                    | requests | 0.31  | 2.60 | 40        | 9.56    | 4.2  |
|                    | replay   | 0.14  | 2.67 | 36        | 7.74    | 8.6  |

### VIII-B _Client-observed timing: how waiting adds up_

Table IV shows per-call timing as the client observed it; our instrumentation does not separate server queueing from computation, transport, or buffering. At 4 tasks/s the chain offers 12 calls/s. On the 8-sequence candidate, completed calls per second of makespan were about 3.0 in every mode, a factor of about 4.0 below the offered rate, so calls accumulated. Flattening did not change this measured cohort throughput or the time after first content. It lengthened the time to first content per call (20.6 s versus 12.2 s), consistent with up to 142 outstanding calls instead of 60. The median task still finished in about half the time, because a task’s three calls waited concurrently rather than one after another, so task latency approached the longest of three waits instead of their sum. The 32-sequence candidates had a time to first content under a quarter of a second live, and flattening raised their completed-call rate by letting more calls overlap. Replay reproduced live throughput, time after first content, and task latency within 5%.

This suggests separating two uses of a trace. As a measure of cohort throughput under this load, flattening agreed with live execution in our runs. As a model of application latency it was wrong, and most wrong under overload, which is where the choice between configurations matters most.

TABLE V: Anatomy of the peak-harm deadline (45.4 s), Qwen/vLLM, reasoning chain at 4 tasks/s. Scores in %: benchmark scores and $U^{\mathrm{cal}}$ on calibration tasks, $U^{\mathrm{test}}$ on test tasks. Dots mark tie-set membership ($\tau=1$ pp). Post hoc.

| Candidate                    | $B_{\mathrm{rq}}$ | $B_{\mathrm{rp}}$ | $U^{\mathrm{cal}}$ | $U^{\mathrm{test}}$ | $W_{\mathrm{rq}}$ | $W_{\mathrm{rp}}$ | $W_{\mathrm{live}}$ |
| ---------------------------- | ----------------- | ----------------- | ------------------ | ------------------- | ----------------- | ----------------- | ------------------- |
| 32 seqs, 2048 tok, cache off | 100.0             | 100.0             | 43.8               | 51.7                | $\bullet$         | $\bullet$         |                     |
| 32 seqs, 2048 tok, cache on  | 100.0             | 100.0             | 43.8               | 51.7                | $\bullet$         | $\bullet$         |                     |
| 32 seqs, 8192 tok, cache off | 100.0             | 100.0             | 44.2               | 51.7                | $\bullet$         | $\bullet$         | $\bullet$           |
| 32 seqs, 8192 tok, cache on  | 100.0             | 100.0             | 45.0               | 51.7                | $\bullet$         | $\bullet$         | $\bullet$           |
| 8 seqs, 8192 tok, cache on   | 99.6              | 66.3              | 25.0               | 31.7                | $\bullet$         |                   |                     |
| 8 seqs, 2048 tok, cache on   | 100.0             | 60.0              | 26.3               | 30.8                | $\bullet$         |                   |                     |
| 8 seqs, 8192 tok, cache off  | 99.2              | 43.8              | 17.5               | 30.0                | $\bullet$         |                   |                     |
| 8 seqs, 2048 tok, cache off  | 99.2              | 43.3              | 18.8               | 27.9                | $\bullet$         |                   |                     |

### VIII-C _Score error is not choice error_

Fig. 4 plots the score error $\max_{c}|B_{m}(c)-V(c)|$ of each benchmark against the calibration live on-time fraction $V$. This is term (a) of Eq. (3), plotted with the request excess loss. The flattened score was off by up to 97.9 pp on Qwen/vLLM. Of the 27 deadlines where its error was at least 10 pp, its choice was still no worse than the live floor at 22. The corresponding counts are 28 of 28 for Mistral and 20 of 26 for Qwen/SGLang. Even replay’s score error reached 57.5 pp on the steep parts of the latency CDFs, where a one-second shift moves many tasks across the deadline, and yet replay’s excess never rose above zero. Large score errors alone do not establish selection harm. The decision metric separates them.

2

5

10

20

50

$0$

$50$

$100$

Deadline $d$ (s)

pp

Qwen / vLLM

Request score error

Replay score error

Request excess loss

2

5

10

20

50

Deadline $d$ (s)

Mistral / vLLM

2

5

10

20

50

Deadline $d$ (s)

Qwen / SGLang

Fig. 4: Score error versus choice error, reasoning chain at 4 tasks/s. Solid: score error of the flattened benchmark; dashed: score error of replay; dotted: request excess selection loss (as in Fig. 1). Large score errors usually leave the choice intact. Post hoc.

### VIII-D _What sets the size of the harm_

A flagged deadline is harmful only if the candidates that flattening wrongly ties actually differ on the live application. Replay measures one part of that difference: the _replay deficit_ of the request tie set, $\max_{c\in W_{\mathrm{rq}}}[\max_{c^{\prime}}B_{\mathrm{rp}}(c^{\prime})-B_{\mathrm{rp}}(c)]$. Fig. 5 plots it against the realized request excess at all 43 flagged deadlines of all blocks and conditions. The correlation was $r=0.72$ (Spearman 0.68), and $r=0.75$ over the 34 Qwen deadlines. Of the 18 flagged deadlines with a deficit below 5 pp, 1 had positive excess, at most 1.7 pp. Of the 25 with a larger deficit, 16 were harmful, with mean excess 6.2 pp.

$0$

$10$

$20$

$30$

$40$

$50$

$60$

$70$

$80$

$90$

$100$

$110$

$0$

$10$

$20$

$30$

Replay deficit of request tie set (pp)

Request excess loss (pp)

Qwen / vLLM

Mistral / vLLM

Qwen / SGLang

Fig. 5: Replay deficit of the flattened benchmark’s tie set versus request excess loss, at every flagged deadline in every block and condition. The dotted line is the 5 pp margin. Post hoc.

This explains why H1 failed: the rule also flags deadlines where the hidden gap is small and the harm nil, which dilutes the mean. Requiring a deficit of at least 5 pp would have given a mean excess of 6.2 pp, but we chose that threshold after seeing the data. The deficit needs replay on all candidates, so its value is diagnostic, not a way to save measurement.

**Mistral: correctness absorbs the timing error.** Mistral’s flagged deadlines had replay deficits up to 36.7 pp, yet no harm. The reason is term (b) of Eq. (3). Under the preregistered strict answer check, Mistral’s accuracy was 17% (Qwen: 52%), and its accepted tasks finished earlier than its rejected ones (median 9.5 s versus 12.6 s on the 32-sequence test runs; Qwen: 8.6 versus 9.4 s). From 12.1 s on, every 32-sequence candidate had the same test live score, 16.7%. The timing differences that flattening erased therefore never changed which tasks were both correct and on time. At the late flagged deadline (54.8 s), all eight candidates had equal test live scores. The Mistral null is thus a property of how correctness and timing were coupled for this model and answer check. It is not evidence that flattening is safe for Mistral in general.

### VIII-E _Cost of the faithful benchmark_

Across all blocks, a replay cell took 5% more GPU wall time than a flattened cell. The mean was 41 s versus 39 s per cell on Qwen/vLLM, 50 versus 47 s on Mistral, and 42 versus 40 s on Qwen/SGLang. A live cell took about as long (42 s), so the expense of live evaluation is not GPU time but reproducing the application, its correctness oracle, and its inputs for every candidate. Replay needs only a captured trace.

### VIII-F _Practical tie-breaking_

TABLE VI: Request and replay excess loss (pp) at 4 tasks/s under three tie-breaking policies, each applied to the benchmark and to the live-calibration floor alike. Random: expected loss under uniform choice within the tie set. Default: keep the default configuration (32 sequences, 8192 tokens, cache off) if it is tied, else random. Peak: maximum $E_{\mathrm{rq}}$; Mean $D_{\mathrm{p}}$: mean $E_{\mathrm{rq}}$ over $D_{\mathrm{pred}}$; Else: maximum $E_{\mathrm{rq}}$ outside $D_{\mathrm{pred}}$; $E_{\mathrm{rp}}$: maximum replay excess. Post hoc.

| Block          | Tie-break       | Peak | Mean $D_{\mathrm{p}}$ | Else | $E_{\mathrm{rp}}$ |
| -------------- | --------------- | ---- | --------------------- | ---- | ----------------- |
| Qwen / vLLM    | Worst (prereg.) | 23.8 | 4.2                   | 0.0  | 0.0               |
|                | Random          | 10.8 | 1.9                   | 0.0  | 0.2               |
|                | Default         | 10.8 | 2.0                   | 0.0  | 0.2               |
| Mistral / vLLM | Worst (prereg.) | 0.0  | -0.4                  | 0.0  | 0.0               |
|                | Random          | 0.0  | -0.2                  | 0.0  | 0.0               |
|                | Default         | 0.0  | -0.2                  | 0.0  | 0.0               |
| Qwen / SGLang  | Worst (prereg.) | 30.8 | 6.0                   | 0.0  | 0.0               |
|                | Random          | 6.1  | 1.9                   | 0.0  | 0.6               |
|                | Default         | 11.0 | 2.4                   | 0.0  | 0.6               |

Worst-member loss shows what a benchmark permits, not what a deployment would do. Table VI replaces it with two practical policies. Under uniform random tie-breaking, the peak request excess fell from 23.8 to 10.8 pp on Qwen/vLLM and from 30.8 to 6.1 pp on Qwen/SGLang, and the mean over $D_{\mathrm{pred}}$ fell to 1.9 and 1.9 pp. Keeping the default when tied gave peaks of 10.8 and 11.0 pp. At the 45 s deadline the default, a fast candidate, is in the flattened tie set, so that window disappears under this policy. The 8–12 s window remains because there the default is the cache-off candidate that the flattened benchmark wrongly ties with the cache-on one. Two results do not depend on Proposition 1 under these policies, and both held. Request excess outside $D_{\mathrm{pred}}$ was at most 0.0 pp, and replay excess was at most 0.6 pp. Flattening’s practical harm is therefore real but moderate: 6.1–11.0 pp at single deadlines and 1.9–2.4 pp on average over flagged ones.

### VIII-G _Per-repetition and per-cohort reruns_

TABLE VII: Point statistics (pp) of the reasoning chain at 4 tasks/s, recomputed on each repetition and each cohort alone. Columns as in Table VI, worst-member loss. Post hoc.

| Block          | Subset    | $\|D_{\mathrm{p}}\|$ | Peak | Mean $D_{\mathrm{p}}$ | Else | $E_{\mathrm{rp}}$ |
| -------------- | --------- | -------------------- | ---- | --------------------- | ---- | ----------------- |
| Qwen / vLLM    | rep. 0    | 7                    | 24.2 | 4.2                   | 0.0  | 0.0               |
|                | rep. 1    | 11                   | 23.3 | 1.8                   | 0.0  | 0.0               |
|                | cohort c1 | 11                   | 21.7 | 6.1                   | 0.0  | 0.0               |
|                | cohort c2 | 10                   | 20.8 | 1.9                   | 0.0  | 0.0               |
| Mistral / vLLM | rep. 0    | 9                    | 0.0  | -0.4                  | 0.0  | 0.0               |
|                | rep. 1    | 8                    | 0.0  | 0.0                   | 0.0  | 0.0               |
| Qwen / SGLang  | rep. 0    | 8                    | 31.7 | 6.4                   | 0.0  | 0.0               |
|                | rep. 1    | 11                   | 31.7 | 3.2                   | 0.0  | 0.0               |
|                | cohort c1 | 10                   | 33.3 | 8.8                   | 0.0  | 0.0               |
|                | cohort c2 | 8                    | 6.7  | 1.5                   | 0.0  | 1.7               |

To see how much the conclusions depend on one run or one question set, Table VII reruns the analysis on each repetition and each cohort separately (10 subsets). Request excess outside $D_{\mathrm{pred}}$ never exceeded zero in any of them. Replay excess was positive in 1 subset, at most 1.7 pp. Flattening’s peak varied much more. For Qwen/SGLang it was 31.7–33.3 pp in three subsets but 6.7 pp on cohort c2 alone, so the 45 s window depends on the question set as well as on the run. Both the effect and its mean over $D_{\mathrm{pred}}$ should be read as unstable at this sample size.

### VIII-H _Sensitivity to the tie margin_

Recomputing the statistics for $\tau\in\{0,0.5,1,2,3\}$ pp (table in the artifact): replay’s maximum excess stayed at or below 1.3 pp for every margin. With $\tau\leq 0.5$ pp, the disagreement rule missed four Qwen/vLLM deadlines, but the excess there was at most 0.4 pp. The mean excess over $D_{\mathrm{pred}}$ moved between -1.1 and 8.5 pp, rising with $\tau$ as fewer, more severe deadlines remain flagged. We do not use this to revisit H1, whose margin was fixed in advance.

## IX Discussion

**What an operator should do.** (1) If a dependency-preserving replay is available, select with it. In our data it added no observed loss relative to a live calibration run, and it took only 5% more GPU time than flattening. (2) Use the disagreement rule to audit flattened results, not to save measurement. Computing $D_{\mathrm{pred}}$ needs a replay pass over every candidate, and an operator who has one can select with it directly. Its value is in auditing choices already made with a flattened benchmark, such as published comparisons. Where the two agree, the flattened choice is no worse than replay’s under worst-member loss (Proposition 1), and in our data also under random and default tie-breaking. Where they disagree, the flattened choice should be re-made with replay. (3) Fix the service-level deadline before ranking, and check whether it falls near a capacity knee of the candidate set. A single preset deadline can sit inside or outside a harmful window by chance.

**Why harm is localized.** The harmful deadlines sit where a concurrency-limited candidate’s flattened latencies have saturated below $d$ while its serial latencies have not (Section IV), which requires the candidate set to straddle a capacity knee at the offered load. The window should move with load, model, and hardware, and a preset deadline may miss it, which is why our single-deadline Phase 1 reported no loss.

**Why Mistral differs.** Before the post hoc analysis we expected the decomposition’s correctness term to be the likely cause, and Section VIII supports it: Mistral’s accepted tasks finished early on every fast candidate, so timing differences did not change its live score. This explanation is post hoc. It implies that the risk of flattening depends on the application’s correctness profile as well as on its timing, so a benchmark validated on one model does not carry over automatically to another.

**For benchmark designers.** Score fidelity is the wrong acceptance test for a selection benchmark. Both of our benchmarks had large score errors (Fig. 4), and only one made bad choices. A benchmark intended for configuration selection should be validated by selection loss across the deadlines and loads it will be used for. It should also be compared against a live floor, because live runs disagree with each other.

**On the failed hypothesis.** H1 asked whether harm inside the disagreement set is large on average. Harm there is real and sometimes large at single deadlines, but diluted by flagged deadlines where nothing goes wrong. Under practical tie-breaking the mean harm is smaller still, 1.9–2.4 pp. The practical message that survives is about replay, whose excess stayed at or near zero under every policy and subset we tried. The specific quantitative claim about flattening does not survive, and we do not restate it in a weaker form.

## X Threats to Validity

**External.** One GPU type, two 7B models, one task family (GSM8K arithmetic reasoning), and one eight-point candidate grid. The windows depend on the capacity knee of the candidate set at the offered load, so other hardware or loads will move them; we do not claim their locations generalize. Other dependency structures, such as tools, retrieval, and long agent loops, are untested. With one task family, one serial-chain structure, two repetitions, and one GPU type, the study is an audited empirical case study, not a general characterization of serving benchmarks.

**Statistical.** Each cohort has 60 questions, and the bootstrap resamples questions, not hosts, server instances, or arrival schedules; as Section VI explains, its bounds are conditional on the measured runs. With two repetitions, run-to-run variance is not negligible (winner agreement, per-subset reruns). Bonferroni correction controls the family-wise error rate under arbitrary dependence among the four tests, provided each individual bound is valid; the open question is the validity of the individual bootstrap bounds under queueing dependence and with $D_{\mathrm{pred}}$ held fixed. The Mistral and SGLang blocks reuse the primary $\alpha$ although they corroborate rather than replace the primary block. The SGLang block reuses the primary block’s questions, so the two engines are not independent samples of tasks.

**Construct.** The preregistered answer check requires the final answer to be exactly a number. Mistral often added units or text, so its strict accuracy was 17% versus 35% under a lenient first-number check (Qwen: 52% under both). The strict check is part of the application’s contract, but it compresses Mistral’s live scores and contributes to its null (Section VIII). A model that followed the format would likely behave more like Qwen. Benchmarks submit recorded prompts and therefore cannot reproduce trajectory divergence (term (c)). The live-calibration floor reuses the calibration questions of the benchmarks, so it is a noise floor, not an oracle. Prefix-cache residency is uncontrolled beyond fresh server starts. SGLang’s knobs are close equivalents, not identical ones, to vLLM’s batch-token budget and prefix cache.

**Process.** The protocol was preregistered with the author’s own hash receipts, not with a third-party registry. The hashes make post-hoc changes to the inputs detectable but do not by themselves prove when the receipt was written. Phase 1 shaped the hypotheses and the rule was revised once on Phase 1 data; both are disclosed. Section VIII analyzes the confirmation data after unblinding. Its explanations and its candidate refined rule share the exploratory status of Phase 1.

## XI Conclusion

A serving benchmark that reports the wrong numbers can still make the right deployment choice, and whether it does is measurable. In this audited case study, across two models and two engines on fresh questions, dependency-preserving replay added no observed loss beyond a live calibration run, although neither was always optimal. Where a cheaper flattened benchmark agreed with replay, it inherited that result by construction. Flattening’s tie sets admitted materially worse deployments for one model on both engines, only in narrow deadline windows that the benchmarks’ disagreement flagged in advance; under practical tie-breaking the harm was moderate. Its average harm over the flagged deadlines did not clear our preregistered margin. Post hoc, the harm traced to latency compression that saturates a slow candidate’s benchmark score, and its size followed the live gap that the false tie hid. For a model whose correct answers finished early, that gap vanished. We recommend that serving studies report selection loss across a deadline sweep, not score error at one deadline. They should use benchmark disagreement to decide where a more faithful measurement is needed, and confirm effects found by sweeping saved data on fresh tasks before trusting their size.

## Artifact Availability

The protocol, freeze receipts, task pools with provenance, pinned deployment specifications, per-task results for every cell, and all analysis code will be released on acceptance. CPU-only scripts generate every number, table, and figure from the frozen results; the post hoc script first reproduces the preregistered estimates, and an independent script recomputes them from raw per-task records.

## Acknowledgments

AI tools (OpenAI Codex and Anthropic Claude) assisted with experiment code, analysis scripts, and drafting. The author reviewed all content. All numbers were generated by the released scripts from saved measurements.

## References

[1] C. Lin, Z. Han, C. Zhang, Y. Yang, F. Yang, C. Chen, and L. Qiu, “Parrot: Efficient serving of LLM-based applications with semantic variable,” in _Proc. USENIX OSDI_, 2024, pp. 929–945. [Online]. Available: `https://www.usenix.org/conference/osdi24/presentation/lin-chaofan`
[2] L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng, “SGLang: Efficient execution of structured language model programs,” in _Advances in Neural Information Processing Systems_, vol. 37, 2024, pp. 62 557–62 583.
[3] Qwen Team, “Qwen2.5 technical report,” arXiv:2412.15115, 2024. [Online]. Available: `https://arxiv.org/abs/2412.15115`
[4] A. Q. Jiang, A. Sablayrolles, A. Mensch _et al._, “Mistral 7B,” arXiv:2310.06825, 2023. [Online]. Available: `https://arxiv.org/abs/2310.06825`
[5] G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, and B.-G. Chun, “Orca: A distributed serving system for Transformer-based generative models,” in _Proc. USENIX OSDI_, 2022, pp. 521–538.
[6] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, “Efficient memory management for large language model serving with PagedAttention,” in _Proc. ACM SOSP_, 2023, pp. 611–626.
[7] A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. Gulavani, A. Tumanov, and R. Ramjee, “Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve,” in _Proc. USENIX OSDI_, 2024, pp. 117–134. [Online]. Available: `https://www.usenix.org/conference/osdi24/presentation/agrawal`
[8] Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang, “DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving,” in _Proc. USENIX OSDI_, 2024, pp. 193–210. [Online]. Available: `https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin`
[9] P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki, and R. Bianchini, “Splitwise: Efficient generative LLM inference using phase splitting,” in _Proc. ACM/IEEE ISCA_, 2024, pp. 118–132.
[10] R. Qin, Z. Li, W. He, J. Cui, F. Ren, M. Zhang, Y. Wu, W. Zheng, and X. Xu, “Mooncake: Trading more storage for less computation: A KVCache-centric architecture for serving LLM chatbot,” in _Proc. USENIX FAST_, 2025, pp. 155–170.
[11] Z. Li, L. Zheng, Y. Zhong, V. Liu, Y. Sheng, X. Jin, Y. Huang, Z. Chen, H. Zhang, J. E. Gonzalez, and I. Stoica, “AlpaServe: Statistical multiplexing with model parallelism for deep learning serving,” in _Proc. USENIX OSDI_, 2023, pp. 663–679.
[12] M. Luo, X. Shi, C. Cai, T. Zhang, J. Wong, Y. Wang, C. Wang, Y. Huang, Z. Chen, J. E. Gonzalez, and I. Stoica, “Autellix: An efficient serving engine for LLM agents as general programs,” arXiv:2502.13965, 2025. [Online]. Available: `https://arxiv.org/abs/2502.13965`
[13] V. J. Reddi, C. Cheng, D. Kanter _et al._, “MLPerf inference benchmark,” in _Proc. ACM/IEEE ISCA_, 2020, pp. 446–459.
[14] A. Agrawal, A. Agarwal, N. Kedia, J. Mohan, S. Kundu, N. Kwatra, R. Ramjee, and A. Tumanov, “Etalon: Holistic performance evaluation framework for LLM inference systems,” arXiv:2407.07000, 2024. [Online]. Available: `https://arxiv.org/abs/2407.07000`
[15] Y. Wang, Y. Chen, Z. Li, X. Kang, Y. Fang, Y. Zhou, Y. Zheng, Z. Tang, X. He, R. Guo, X. Wang, Q. Wang, A. C. Zhou, and X. Chu, “BurstGPT: A real-world workload dataset to optimize LLM serving systems,” in _Proc. ACM SIGKDD_, 2025, pp. 5831–5841.
[16] Y. Xiang, X. Li, K. Qian, Y. Zhang, W. Yu, E. Zhai, X. Jin, and J. Zhou, “ServeGen: Workload characterization and generation of large language model serving in production,” in _Proc. USENIX NSDI_, 2026, pp. 1845–1859. [Online]. Available: `https://www.usenix.org/conference/nsdi26/presentation/xiang-servegen`
[17] M. Wang, Y. Yue, S. Li, Y. E. Zhou, C. Wang, and J. Huang, “Benchmarking LLM serving systems for agentic AI workloads with XPerf,” arXiv:2608.20370, 2026. [Online]. Available: `https://arxiv.org/abs/2608.20370`
[18] C. Chang, Y. Zhou, K. Fu, D. An, T. Feng, H. Lu, S. Yao, P. Guo, Y. Yu, Y. Shan, B. Li, B. Yuan, and W. Wang, “From LLM inference to agentic workloads: Characterization and implications for serving systems,” arXiv:2608.15127, 2026. [Online]. Available: `https://arxiv.org/abs/2608.15127`
[19] M. P. Mesnier, M. Wachs, R. R. Sambasivan, J. Lopez, J. Hendricks, G. R. Ganger, and D. O’Hallaron, “//TRACE: Parallel trace replay with approximate causal events,” in _Proc. USENIX FAST_, 2007, pp. 153–167.
[20] M. F. Anwar and S. Keshvadi, “A controlled experimental evaluation of configuration and cache architecture in LLM serving engines,” arXiv:2611.05991, 2026. [Online]. Available: `https://arxiv.org/abs/2611.05991`
[21] A. Agrawal, N. Kedia, J. Mohan, A. Panwar, N. Kwatra, B. S. Gulavani, R. Ramjee, and A. Tumanov, “Vidur: A large-scale simulation framework for LLM inference,” in _Proc. Conference on Machine Learning and Systems (MLSys)_, vol. 6, 2024, pp. 351–366.
[22] K. Jamieson and A. Talwalkar, “Non-stochastic best arm identification and hyperparameter optimization,” in _Proc. AISTATS_, ser. Proceedings of Machine Learning Research, vol. 51, 2016, pp. 240–248. [Online]. Available: `https://proceedings.mlr.press/v51/jamieson16.html`
[23] L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh, and A. Talwalkar, “Hyperband: A novel bandit-based approach to hyperparameter optimization,” _Journal of Machine Learning Research_, vol. 18, no. 185, pp. 1–52, 2018. [Online]. Available: `https://jmlr.org/papers/v18/16-558.html`
[24] K. Kandasamy, G. Dasarathy, J. Oliva, J. Schneider, and B. Póczos, “Multi-fidelity Gaussian process bandit optimisation,” _Journal of Artificial Intelligence Research_, vol. 66, pp. 151–196, 2019.
[25] R. Poiani, A. M. Metelli, and M. Restelli, “Multi-fidelity best-arm identification,” in _Advances in Neural Information Processing Systems_, vol. 35, 2022, pp. 17 857–17 870.
[26] T. Mytkowicz, A. Diwan, M. Hauswirth, and P. F. Sweeney, “Producing wrong data without doing anything obviously wrong!” in _Proc. ACM ASPLOS_, 2009, pp. 265–276.
[27] C. Curtsinger and E. D. Berger, “STABILIZER: Statistically sound performance evaluation,” in _Proc. ACM ASPLOS_, 2013, pp. 219–228.
[28] T. Kalibera and R. Jones, “Rigorous benchmarking in reasonable time,” in _Proc. ACM ISMM_, 2013, pp. 63–74.
[29] A. Georges, D. Buytaert, and L. Eeckhout, “Statistically rigorous Java performance evaluation,” in _Proc. ACM OOPSLA_, 2007, pp. 57–76.
[30] T. Hoefler and R. Belli, “Scientific benchmarking of parallel computing systems: Twelve ways to tell the masses when reporting performance results,” in _Proc. ACM/IEEE SC_, 2015, pp. 1–12.
[31] B. Schroeder, A. Wierman, and M. Harchol-Balter, “Open versus closed: A cautionary tale,” in _Proc. USENIX NSDI_, 2006. [Online]. Available: `https://www.usenix.org/conference/nsdi-06/open-versus-closed-cautionary-tale`
[32] J. P. A. Ioannidis, “Why most discovered true associations are inflated,” _Epidemiology_, vol. 19, no. 5, pp. 640–648, 2008.
[33] B. A. Nosek, C. R. Ebersole, A. C. DeHaven, and D. T. Mellor, “The preregistration revolution,” _Proceedings of the National Academy of Sciences_, vol. 115, no. 11, pp. 2600–2606, 2018.
[34] O. J. Dunn, “Multiple comparisons among means,” _Journal of the American Statistical Association_, vol. 56, no. 293, pp. 52–64, 1961.
[35] B. Efron and R. J. Tibshirani, _An Introduction to the Bootstrap_. New York: Chapman & Hall, 1993.
[36] K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman, “Training verifiers to solve math word problems,” arXiv:2110.14168, 2021. [Online]. Available: `https://arxiv.org/abs/2110.14168`
[37] A. Madaan, N. Tandon, P. Gupta _et al._, “Self-Refine: Iterative refinement with self-feedback,” in _Advances in Neural Information Processing Systems_, vol. 36, 2023, pp. 46 534–46 594.
[38] X. Wang, J. Wei, D. Schuurmans, Q. Le, E. Chi, S. Narang, A. Chowdhery, and D. Zhou, “Self-consistency improves chain of thought reasoning in language models,” in _Proc. ICLR_, 2023.
