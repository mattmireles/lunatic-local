# Stacking LLM Inference Optimizations: When Individual Speedups Fail to Combine

> **Paper metadata**
>
> - **Authors:** Arif Billah, Jarin Anan Jasia
> - **Published:** 2026-10-31
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.29477v1`
> - **Source URL:** https://arxiv.org/abs/2612.29477v1
> - **Edition:** arxiv:2612.29477v1
> - **Ingest source:** `README/Papers/pdfs/2026-billah-stacking-llm-inference-optimizations-when-individual.pdf`
> - **PDF SHA-256:** `b935f000324c5a5f39d4cf9c824bbffe843f66b0d65f651d9eeabfcebfdcd309`
> - **HTML SHA-256:** `2b1ece11d472a2f2e4263526ad7a9f4bc83e881be1b63c11a08d9db50ca34cdf`
> - **Evidence Digest:** `730e496c9c80846fc75d05ee3dd1dbfbc08c77f51f585b9c7ff64d33b7a085db`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Decomposing Runtime, Kernel, and Quantization Speedups via a Matched FP16 Intermediate: A Hardware-Conditioned Case Study on Four NVIDIA RTX A5000 GPUs](./decomposing-runtime-kernel-and-quantization-speedups-via-a-matched-fp16-intermediate.md) — cited in references (arXiv:2607.11368)
- **Papers:** [An Interpretable Latency Model for Speculative Decoding in LLM Serving](./an-interpretable-latency-model-for-speculative-decoding-in-llm-serving.md) — cited in references (arXiv:2605.15051)
- **Papers:** [D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](./d-cut-adaptive-verification-depth-pruning-for-batched-speculative-decoding.md) — cited in references (arXiv:2607.14647)
- **Papers:** [TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput](./turbospec-closed-loop-speculation-control-system-for-optimizing-llm-serving-goodput.md) — cited in references (arXiv:2406.14066)
- **Papers:** [MLPerf Inference Benchmark](./2020-reddi-mlperf-inference-benchmark.md) — cited in references (arXiv:2020.00045)
- **Papers:** [The Synergy of Speculative Decoding and Batching in Serving Large Language Models](./the-synergy-of-speculative-decoding-and-batching-in-serving-large-language-models.md) — cited in references (arXiv:2310.18813)
- **Papers:** [Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design](./speculative-decoding-meets-quantization-compatibility-evaluation-and-hierarchical.md) — cited in references (arXiv:2505.22179)
- **Papers:** [Attention to Detail: Evaluating Energy, Performance, and Accuracy Trade-offs Across vLLM Configurations](./2026-zine-attention-detail-evaluating-energy-performance-accuracy.md) — cited in references (arXiv:2607.09172)
- **Papers:** [MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models](./marlin-mixed-precision-auto-regressive-parallel-inference-on-large-language-models.md) — cited in references (DOI 10.1145/3710848.3710871)
- **Papers:** [Decoding Speculative Decoding](./decoding-speculative-decoding.md) — cited in references (DOI 10.18653/v1/2025.naacl-long.328)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

marginparsep has been altered. topmargin has been altered. marginparwidth has been altered. marginparpush has been altered.

**The page layout violates the ICML style.**

Please do not change the page layout, or include packages like geometry, savetrees, or fullpage, which change it for you.

We’re not able to reliably undo arbitrary changes to the style. Please remove the offending package(s), or layout-changing commands and try again.

Stacking LLM Inference Optimizations: When Individual Speedups Fail to Combine

**Arif Billah** ^1 **Jarin Anan Jasia** ^2

(Footnote †: footnotetext: ^1University of Dhaka, Dhaka, Bangladesh ^2Bangladesh University of Professionals, Dhaka, Bangladesh. Correspondence to: Arif Billah <mdarif-2019617815@cs.du.ac.bd>, Jarin Anan Jasia <2252421002@student.bup.edu.bd>. _Preprint._ Copyright 2026 by the author(s).)

## Abstract

Inference deployments combine training-free techniques that are usually evaluated one at a time; we ask whether a technique’s speedup on its own predicts whether to enable it alongside the others. We measure all 32 combinations of prompt-lookup speculation, SnapKV eviction, windowed attention, int4 weights and a batch size of one or eight across three Qwen2.5 model sizes in ten implementation and workload contexts, and replay selection rules against the measured grid. Enabling every technique that helps alone can yield a poor choice: on the 7B model in our CUDA-graph loop, the best combination decodes 2.04 times as fast, a gap reproduced on a second GPU and partly caused by verifying nine positions per sequence, which increases the row count per weight-matrix multiplication and erases int4’s gain under batching (verifying three positions narrows the gap to a factor of 1.20). In vLLM, the conditional slowdown appears in 11 of 13 Qwen settings with calibrated weights; with batch size fixed, the faster-alone rule in our measured grid is near-best about as often as random search with the same number of measurements. Backward elimination from the full stack finds the fastest combination in every context using 10 to 15 of the 32 measurements, yet at a quality tolerance of 0.02, only 12 of 18 quality-filtered choices meet the constraint on held-out items. Measure combinations using the intended runtime, batch size and evaluation metric, and check quality as well as speed.

## 1 Introduction

Several techniques can accelerate large language model inference without retraining, and a deployment can combine them. Their individual speedups may not carry over: techniques can share bottlenecks, change matrix shapes or alter batch work. We test simple selection rules against every combination in a small configuration space.

The _faster-alone rule_ enables each technique that improves speed on its own, as multiplying individual speedups would suggest. All speedups use the same setup. We compare this rule with backward elimination and random search, which measure combinations directly.

Figure 1: Study design. Each grid measures all 32 combinations of four inference techniques and a batch-size factor. A context is one grid–model pair, giving ten contexts. Labels above arrows name the changes between grids. These are implementation and workload comparisons: in particular, the H100 grid changes the GPU, int4 kernel and attention path together.

##### A failure, and where it comes from.

On Qwen2.5-7B-Instruct with long prompts in our CUDA-graph loop, speculation alone gives a 1.23-fold decode speedup, yet adding it to eviction, windowing, int4 and batching reduces their combined speedup from 3.91 to 1.92: the faster-alone choice takes 2.04 times as long per generated token as the best, and 2.06 on a second card. The loop verifies nine positions per sequence whether or not the lookup found a draft, so at batch size eight, weight multiplies grow from eight to 72 rows and int4’s advantage disappears; verifying three positions cuts the regret to 1.20 (Section 5.2). vLLM reproduces the direction of the effect—adding speculation to int4 and batching slows decode in 11 of 13 Qwen settings—but not the full pattern or the size of the slowdown (Section 6.2). The metric matters as well: by end-to-end time per query, the rule is near-best on this 7B at the point estimate (Section 6.1).

##### What we measure.

We combine prompt-lookup speculation (Spec), SnapKV eviction (Evict), windowed attention (Window), weight-only int4 (Int4), and static batch size one or eight (Batch). A _grid_ measures every configuration under one setup; a _context_ pairs a grid with a model. Four grids cover three Qwen2.5 model sizes and ten contexts. We measure decode throughput, end-to-end time and task quality. Section 3 gives technique settings and shared cache budgets.

A choice’s _regret_ is the best measured speedup divided by its speedup; one is best. Our default _reference margin_, $\phi=1.050$, is exhaustive search’s largest regret when choosing on one item slice and evaluating on two others. It describes these data, without a calibrated guarantee (Section 3.3).

##### Main findings.

Backward elimination from the full stack is point-best in all ten contexts with 10–15 measurements and matches exhaustive search on held-out replicates in 18 of 18 cases. With batch size fixed, the faster-alone rule is near-best about as often as random search with the same budget (Section 4.3). Rankings change with the metric (Section 6.1). A held-out replay of quality-constrained selection, with no new runs, finds quality failures that in-sample filtering misses: at tolerance 0.02, 6 of 18 choices that pass the observed quality filter fail it on held-out items (Section 4.5). These findings give no minimum budget or general guarantee. We will release the exhaustive comparison, code and data on publication; Appendix A provides an index of additional results and experimental details.

## 2 Related Work

##### The techniques and their known pairs.

We combine prompt-lookup speculation (Saxena, 2023; vLLM Team, 2024), a draft-model-free form of speculative decoding (Leviathan et al., 2023; Chen et al., 2023), with SnapKV (Li et al., 2024), windowed attention (Xiao et al., 2024) and int4 kernels (Mobius Labs, 2024; Or et al., 2025). The vLLM checks (Kwon et al., 2023) use calibrated AWQ/GPTQ checkpoints (Frantar et al., 2023; Lin et al., 2024), Marlin/Machete kernels (Wilkinson, 2024; Frantar et al., 2025) and a limited continuous-batching setting (Yu et al., 2022). Speculation depends on batch size, load and cache bottlenecks (Su et al., 2023; Liu et al., 2024; Sadhukhan et al., 2025), drafting and verification costs (Yan et al., 2025; Liu et al., 2026b), and quantisation (Zhang et al., 2025; Zhao et al., 2025; Tiwari et al., 2025). Zhang et al. (2025) show that wider verification erodes four-bit gains. We measure this effect for batched prompt lookup within the full five-factor space and follow its consequences through to configuration selection. Adaptive policies prune verification depth, use a proxy verifier or adapt draft length (Liu et al., 2025; Liu et al., 2026a; Jiang et al., 2026), and serving systems set batch composition from latency targets (Agrawal et al., 2024b; Zhong et al., 2024); we test fixed widths and fixed batch sizes. Int4 gains diminish at larger batches (Frantar et al., 2025; Lin et al., 2025; Han & Qu, 2026). Cache compression trades accuracy for speed and need not improve end-to-end time (Yuan et al., 2024a; Gao et al., 2025; Agrawal & Mayer, 2026); adaptive policies choose what to keep per head or from self-attention after prefill (Ge et al., 2024; Wang et al., 2025), and compressing to fit larger batches raises throughput (Metel et al., 2024), whereas our Evict and Window use fixed budgets that do not adapt to the batch. We measure these pairwise and higher-order interactions together.

##### Choosing among interacting options.

Compiler tuning uses Batch, Iterative and Combined Elimination (Pan & Eigenmann, 2006). Configurable-system models sample options individually and in pairs (Siegmund et al., 2015) and test transfer across hardware and workloads (Jamshidi et al., 2017; Mühlbauer et al., 2023). Learned predictors and tuners address larger spaces (Hutter et al., 2011; Ashouri et al., 2016; Van Aken et al., 2017; Ha & Zhang, 2019; Cummins et al., 2022; Cheng et al., 2025; Xu et al., 2026). We compare selection with exhaustive search and count-matched random search (Bergstra & Bengio, 2012), including held-out replicates and transfer across contexts.

##### Factorial and stacking studies of inference options.

Zine et al. (2026) cross three vLLM options and find no universal winner; Lukassen et al. (2026) give a factorial framework for compound AI pipelines. Compression combinations can behave differently from their individual components (Ahmed et al., 2025; Chhawri et al., 2025; Hu & Wang, 2026; Benazir et al., 2026). Closest to us, Tumkur et al. (2026) combine AWQ 4-bit, FP8, n-gram speculation, batching and simulated sparse attention in a simulator calibrated on 54 measured configurations. We directly measure all 32 combinations, evaluate selection regret, and test transfer. Efficiency depends on the metric, hardware and scenario (Reddi et al., 2020; Hooker, 2021; Dehghani et al., 2022); precision and batched speculation can also change outputs (Du et al., 2026; Zhang et al., 2026). Our uncalibrated quantiser and absence of pruning limit comparisons with compression studies.

##### Cost models of a decode step.

Existing models balance weight and cache traffic against computation (Pope et al., 2023; Yuan et al., 2024b). Simulators estimate step or request time (Imai et al., 2024; Agrawal et al., 2024a; Zhang et al., 2024; Bambhaniya et al., 2024; Łazuka et al., 2024; Kong et al., 2026; Shokoufa et al., 2026). We fit on configurations with at most two factors enabled and test the model’s configuration choices (Section 5.3).

## 3 Measurement Setup

### 3.1 Four Techniques and a Batch-Size Factor

We measure all 32 combinations of five binary factors. The baseline, _all off_, is the bf16 model decoding one sequence greedily with a full cache. The four inference techniques are:

- •

**Spec:** prompt-lookup speculation. A 3-token n-gram match drafts up to eight tokens, which the model verifies greedily (Saxena, 2023); _acceptance_ is the share of drafted tokens kept.

- •

**Evict:** SnapKV, retaining 50 % of each sequence’s prompt KV cache once after prefill (Li et al., 2024).

- •

**Window:** four attention sinks plus a sliding window of half the prompt length (Xiao et al., 2024).

- •

**Int4:** weight-only, round-to-nearest int4 with group size 128 and no calibration data (Or et al., 2025). The RTX grids use tinygemm; the H100 uses gemlite with the same quantisation codes.

**Batch** sets the static batch size to one or eight. Spec and Batch preserve greedy decoding in exact arithmetic, but bf16 rounding can change outputs. The other techniques approximate the computation.

A _configuration_ names enabled factors joined by “+”. A _stack_ enables at least two factors; the _full stack_ enables all five. Captured Spec verifies nine positions per sequence even without a lookup match. Weight multiplies process 1, 8, 9 or 72 rows depending on Spec and Batch. Eager Spec uses the batch’s longest draft. Evict and Window use overlapping initial budgets: half the prompt for Evict, four sinks plus half for Window. Their interaction depends on these budgets and token-retention policies.

### 3.2 Grids, Contexts, Models and Tasks

A _grid_ measures every configuration under one setup; a _context_ is one grid–model pair. Figure 1 lists the ten contexts. All models are Qwen2.5-Instruct, at 0.5B, 3B and 7B parameters. The _eager loop_ calls PyTorch at every decode step with a growing cache (Paszke et al., 2019). The _captured loop_ replays the forward pass from a CUDA graph with a static cache. The bridge, captured and H100 grids use this second loop. The bridge grid runs the captured loop on the eager grid’s short-prompt tasks, so the loop change and the workload change can be read separately; grid comparisons remain observational.

Nine contexts copy KV heads to match query heads. H100 alone uses native grouped-query attention. In an eight-item 7B check at Batch 8, the native path took 26 % of the copying path’s step time, or 37 % with Evict and Window. Copying may reduce Batch’s measured speedup and exaggerate cache reduction’s benefit. We have not measured the full ranking with native attention in these contexts.

The short-prompt tasks are GSM8K (Cobbe et al., 2021), HotpotQA (Yang et al., 2018) and CNN/DailyMail (Hermann et al., 2015). The long-prompt tasks are GSM8K with as many shots as fit, Qasper (Dasigi et al., 2021) and GovReport (Huang et al., 2021), capped at 8,000 tokens. Quality metrics are exact match, token F1 and ROUGE-L, respectively. Table A3 gives prompt lengths and row counts.

A _replicate_ uses a disjoint 100-item slice per task, run in a separate time block. Each row identifies configuration, model, task and replicate. Grids change several variables together; dedicated runs examine loop, prompt-length, kernel and verification-width changes more directly (Sections 5 and 6.3).

### 3.3 Metrics and Uncertainty

##### Performance and quality.

Decode time per token is the batch’s decode duration divided by the total number of tokens generated across its sequences. Finished sequences retain their slots until the batch ends. At Batch 8, this measures inverse throughput, not request latency, and favours Batch by construction (Section 4.3 fixes the batch size). End-to-end time adds prefill and is reported per query by default, or per generated token where stated. Loading, warm-up, detokenisation and scoring are excluded. End-to-end time also excludes CUDA-graph capture; these comparisons describe steady-state operation, excluding cold starts.

Task quality is the mean item score in $[0,1]$; differences include one standard error. The additional fidelity analysis measures teacher-forced total-variation distance between next-token distributions and those of the dense bf16 Batch-1 model; its protocol and results are in Appendix B.5.

##### Speedup and selection.

For configuration $c$ on each task, we geometrically average times across replicates, then divide baseline time by configuration time. Speedup $S(c)$ is the geometric mean of these ratios across the three tasks. Values above one indicate a speedup. Selection regret is

$$
R(c)=\frac{S(c^{*})}{S(c)},\qquad c^{*}=\mathop{\mathrm{arg\,max}}_{c}S(c).
$$

Regret one is best; 1.20 means 20 % slower than the best measured configuration, the _point-best_. At fixed batch size, we compare only that subspace. _In-sample_ evaluation chooses and evaluates using the same replicate means. _Out-of-replicate_ evaluation chooses on one replicate and evaluates on the other two: 18 cases across six replicated contexts.

##### Conditional effects and interactions.

The effect of adding $X$ to background $P$ is $S(P{+}X)/S(P)$. For a pair $X,Y$, the interaction on background $P$ is $S(P{+}X{+}Y)S(P)/[S(P{+}X)S(P{+}Y)]$. Values below one mean less speedup than the separate effects predict. The averaged term is its geometric mean over all settings of the remaining factors; the all-off term sets $P$ to the empty set, giving $S(XY)/(S(X)S(Y))$. The two definitions answer different questions and may differ in size or sign (Montgomery, 2017): on bridge 7B, the decode Spec $\times$ Int4 term is 0.54 averaged over the other factors but 0.85 with them off.

##### Intervals.

Intervals use 2,000-draw percentile bootstraps, resampling replicate rows on the eager and captured grids, and tasks on the one-replicate grids. Factorial effects preserve replicate pairing across configurations. Selection intervals resample cells independently, dropping shared item-slice and time-block dependence, to give descriptive sensitivity ranges; a post hoc paired variant gives similar ranges (Appendix F).

With only three resampling units, these intervals show sensitivity; their 95 % coverage is not calibrated. Resampling tasks on a one-replicate grid measures sensitivity to task mix, not run repeatability. Appendix C.1 gives higher-order interaction formulas, other bootstrap variants, and the timing and stopping rules.

##### Reference margins and near-best regions.

In the 0.5B all-off timing controls, repeated timings of the same items vary less than item slices do across cells. Standard deviations are 4.7 % versus 1.5 % on eager and 5.6 % versus 0.3 % on captured (Appendix C.2), which motivates held-out evaluation.

The default reference margin $\phi$ is the largest out-of-replicate regret of exhaustive search over the 18 cases. For decode, it is 1.050, with task-bootstrap range [1.023, 1.191]; one case sets the maximum. The _near-best region_, $\{c:R(c)\leq\phi\}$, contains configurations within this margin.

The margin is an empirical indifference threshold, set at the loss exhaustive search itself incurred on held-out replicates. It defines which configurations count as acceptable, in the sense of an indifference zone (Bechhofer, 1954). It is not a tested equivalence bound, which three replicates could not support, and gives no guarantee for future items. Applying it to bridge and H100 assumes their selection variability is similar to that of the replicated contexts; this is unverified. Table A4 gives other metrics and batch sizes.

## 4 Choosing a Configuration

We score each rule by replaying it on the measured grid, against every measured configuration (Figure 2).

Figure 2: Decode speedup of all 32 configurations in each context, sorted from fastest to slowest, so horizontal position is rank; the full stack’s regret is the best configuration’s speedup divided by the diamond’s, a vertical distance on the log axis. Intervals are 95 % bootstrap sensitivity ranges (Section 3.3). Filled circles mark configurations within the reference margin 1.050, triangles those added at its upper sensitivity endpoint, 1.191.

### 4.1 The Full Stack and the Faster-Alone Rule

The full stack never wins on either metric. Its decode speedup over all off is 1.46–5.38, but median regret is 1.74 and maximum regret 3.81. The maximum is bridge 7B: one replicate, on a throttled card, without retesting. End-to-end speedups are clearly below one on captured 3B and 7B (0.69 and 0.49), and below one at the point estimate on bridge 3B and 7B.

The faster-alone rule measures all off and the five single-factor configurations, then enables every individually helpful factor. On decode, it selects the full stack in all seven captured-loop contexts, with regrets from 1.155 to 3.808. On the eager contexts, it performs better: two choices are within the reference margin, and the 0.5B has regret 1.082. End to end, it selects the full stack in only two contexts, largely because Int4 alone is often slower once prefill is included.

On captured 7B, decode regret is 2.042 [1.947, 2.143], reproduced as 2.06 on a second card (Section 5.2). Choosing by end-to-end time per query instead gives regret 1.02 [1.00, 1.10]. This describes a separate choice, not the full stack selected for decode.

### 4.2 Searching Combinations and Counting Measurements

_Forward selection_ starts at all off, measures every single-factor addition, and takes the fastest improvement. _Backward elimination_ starts at the full stack and instead removes factors (Iterative Elimination; Pan & Eigenmann, 2006). Both stop when no move improves speed. Random search samples uniformly without replacement and returns the fastest configuration. Fixed-order search tries each factor once, retaining it if faster: Spec first uses Spec, Evict, Window, Int4, Batch; Batch first reverses this order. The shallow rule returns the fastest of the 16 settings with at most two factors on. Mains + pairs fits log speedup on these settings using main and pair effects, then chooses among all 32 predictions. Best of half measures the 16 settings with an even number of enabled factors, including all off, and returns the fastest.

Figure 3: Decode regret by rule and context (one is best). Random search supplies six- and sixteen-configuration benchmarks. The six-configuration comparisons have equal measurement counts; backward elimination in the lower block uses 10–15 rather than 16. Outlines mark bootstrap intervals wholly above the reference margin; “shallow” configurations have at most two factors on.

With six measurements, faster-alone has higher decode regret than random search’s expectation in 7 [5, 7] of ten contexts. Across all 120 fixed factor orders, trying Batch first reaches the near-best region in eight to ten contexts; Batch last reaches two to four. Enabling Spec and Int4 first can hide Batch’s benefit.

In sample, backward elimination is point-best in all ten contexts with 10–15 measurements. Forward selection uses 13–16 and is near-best everywhere. Random search over 16 has median expected regret 1.027, versus 1.000 for backward elimination. Both meet the margin, but this does not establish statistical equivalence. Main effects plus pairs, fitted on the 16 configurations with at most two factors on, reach the region in seven contexts.

##### Selection on one replicate, evaluation on the other two.

Backward elimination matches exhaustive search on the selection replicate in all 18 cases. Its worst held-out regret therefore equals exhaustive search’s maximum, 1.050, which defines the margin. At fixed margins of 2, 5 and 10 %, backward elimination is within the margin in 13, 18 and 18 of 18 held-out cases, against 3, 6 and 8 for faster-alone. The ordering therefore does not depend on the value 1.050. A leave-one-case-out margin changes only the case that set it: exhaustive search and both eliminations fall to 17 of 18, while faster-alone stays at 6. The match shows which configurations elimination visits; it does not independently validate the margin.

Random search over 16 configurations has maximum expected held-out regret 1.051 and median 1.033. Backward elimination’s median is 1.000; faster-alone reaches 2.08.

##### What the budget counts.

Counts include rejected moves; previously measured configurations are reused. Backward elimination need not measure all off; it measures 10–15 of the 32 configurations, a reduction of two- to threefold in measurements and in recorded time against exhaustive search, not an order of magnitude. Appendix F reports measurement and validation times, paired-resampling sensitivity and fixed-margin results, with the all-off quality baseline included.

### 4.3 Selection at a Fixed Batch Size

Batch size is often set by the workload. We therefore repeat selection within each of the two 16-configuration subspaces, evaluating every other factor relative to that batch size alone (Table A8; a post hoc analysis).

At Batch 8, faster-alone is within the reference margin in 8 [5, 9] of ten contexts, versus an expected 7.2 for five-configuration random search. Its failures are the one-replicate bridge 0.5B (regret 1.18) and the captured 7B (2.04). Its interval reaches one because Spec alone at Batch 8 is only marginally helpful. The width experiment of Section 5.2 gives regret 2.06 with nine-position verification and 1.20 with three positions; on the 0.5B and 3B there, the rule drops Int4 and is within 3 % of the best.

At Batch 1, faster-alone’s maximum regret is 1.14, but only four contexts meet the tighter margin (1.035), versus random search’s expected 5.4. Its held-out median regret is lower than random search’s: 1.036 versus 1.090; at Batch 8, 1.024 versus 1.062.

Backward elimination is point-best in every context at either batch size. Near-best regions share a configuration across batch sizes in only five of ten contexts. The selection problem changes when batch size is fixed.

### 4.4 Sets of Competitive Configurations

At the reference margin, decode regions contain two to eight configurations. Batch appears in every member of every region, whereas the other factors depend on the context. Spec is absent from the bridge 3B, bridge 7B and captured 7B regions. Int4 appears in every member of three decode regions and in no end-to-end region. On the captured 7B, both decode region members contain Evict, and one also contains Window (Table A5).

These are margin-dependent competitive sets, not confidence sets for the optimum.

### 4.5 Quality Changes the Selection Problem

Spec and Batch have small measured quality effects. Evict, Window and especially Int4 can reduce quality: 162 configuration–context pairs lose over 0.05 on at least one task, and 133 include Int4 (Table A2). The largest resolved Int4 main effect is a 0.218 drop on eager 0.5B GSM8K.

GSM8K scoring stops at the first blank line, so some losses reflect answer layout rather than correctness. In the stop-rule rerun, reading the final answer wherever it appears reduces the 7B Int4 drop from 0.147 to 0.046 and raises the 3B all-off score from 0.20 to 0.70 (Appendix C.8).

An exhaustive quality filter allows 12–30 configurations when every task’s mean score must remain within 0.05 of all off. It changes the decode winner in two contexts at 0.05 and six at 0.02; the thresholds are not equally strict across exact match, F1 and ROUGE-L.

Filtering the full grid is an oracle comparison: it requires every configuration’s quality score. A held-out replay instead sees quality only for measured configurations, selects the fastest acceptable choice, then evaluates quality and speed on held-out replicates (Appendix F).

At tolerance 0.02, only 12 of 18 decode choices meet the held-out quality constraint; all six failures are on GSM8K, whose scorer truncates at the first blank line, with held-out drops of 0.03–0.055. Among those 12, the worst regret is 6.29 (eager 7B, third split): the filter falls back to all off, although a much faster configuration meets the held-out constraint. At tolerance 0.05, 17 of 18 remain feasible, with worst regret 1.22. Count-matched random search has similar expected feasible counts, 12.2 and 16.9. A search that selects well for speed can still miss the quality constraint.

## 5 Why the Combinations Behave Differently

### 5.1 Why a Technique Can Help Alone and Hurt in Combination

Enabling other factors can change whether a technique helps. On captured 7B, Spec gives a 1.23-fold decode speedup alone but a 0.49-fold speedup given the other four factors. On captured 3B, it helps with Int4 (1.39) but not clearly with Int4+Batch (0.94 [0.87, 1.01]). Figure 4 shows these conditional effects and the corresponding interaction terms. Spec $\times$ Batch is below one in every grid and in the eager 3B long-prompt rerun (Section 6.3); where resolved, the other highlighted terms exceed one only in that rerun.

Figure 4: (a) Effect of switching Spec (top) or Batch (bottom) on, $S(P{+}X)/S(P)$, decode, with primary 95 % intervals; the gap between “alone” and “given the other four” is the interaction. (b) Four averaged terms, decode, pooled per grid and for the eager 3B long-prompt rerun (“3B long”); point estimates, resolved where the 95 % interval excludes 1 and the point is over 2 % from 1; top row: the sign of each term over its five pool rows ($-$ always below 1, $\pm$ changes sign).

##### Higher-order terms.

The full stack achieves only 0.16–0.84 of the decode speedup predicted by multiplying the five individual speedups (Table A1). On captured 3B, pair terms combine to 1.25 but triples to 0.36, helping explain why a main-effects-plus-pairs predictor selects the poor full stack.

##### Finished slots and step cost.

Part of Spec $\times$ Batch comes from counting work: static batches retain finished slots, and speculation changes when sequences finish. Removing that charge in a counterfactual moves the term from 0.79 to 0.97 on eager 0.5B, but only from 0.65 to 0.72 on captured 7B. This assumes refilling without changing step cost (Appendix C.5 gives the accounting); it is not a measured scheduler.

Output lengths also affect Int4 $\times$ Batch. On eager 7B’s GSM8K and HotpotQA rows, changing the stop rule moves that term from 0.68 to 1.01 [0.98, 1.04]. Some apparent interactions therefore come from how work is counted; the continuous-batching check (Section 6.2) does not isolate either mechanism.

##### Int4 and verification width.

Captured Spec at Batch 8 increases the row count per weight-matrix multiplication from eight to 72. On the 7B at Batch 8 with Evict and Window off, Int4’s decode speedup falls with row count under every tested kernel and GPU: from 1.22 to 0.79 with tinygemm on captured 7B. Kernel sweeps and paired int4 reruns support this dependence, though sweeps are single measurements and not every kernel shows it in isolation (Appendix D.5). Adding Spec to Int4 and Batch on captured 7B gives speedup 0.66 [0.62, 0.71], a slowdown.

Prompt-lookup acceptance is 0.080–0.401 and changes little with Batch, yet the loop pays for nine positions even without a match.

Clocks were not locked; Batch-on clocks were 0.54–0.64 of Batch-off clocks on captured 3B and 7B, so the 3.91 speedup in Section 1 is not a fixed-clock result.

### 5.2 Verification Width

To test whether the fixed nine-position verification drives the loss, we repeated the full captured design on a second RTX 6000 Ada, measuring every Spec-on configuration at nine and at three positions. The original card had thermally throttled; on the second, all 1,296 rows passed the throttle check with the software power cap active. Using the same items tests reproducibility under changed run conditions, not transfer to new items (Appendix E).

Table 1: Faster-alone regret R (1 $=$ best) and Spec given the other four, G (below 1: Spec slows the others), decode, batch size free, at two verification widths on the second card. On the original card (captured grid, nine positions): R $=$ 1.155, 1.398, 2.042, with the same best configurations.

|       | R      |        | G      |        |
| ----- | ------ | ------ | ------ | ------ |
| model | 9 pos. | 3 pos. | 9 pos. | 3 pos. |
| 0.5B  | 1.14   | 1.04   | 1.08   | 1.19   |
| 3B    | 1.40   | 1.08   | 0.79   | 1.04   |
| 7B    | 2.06   | 1.20   | 0.49   | 0.84   |

At nine positions, 7B faster-alone regret is 2.06 [2.02, 2.12], versus 2.04 on the original card. Spec’s speedup given the other four factors remains 0.49. The 7B full stack and best configuration run at similar clocks, 2,385 and 2,400 MHz. The failure persists without thermal throttling.

Narrower verification reduces the loss. On the 7B with other factors enabled, Spec’s speedup rises 1.72-fold ($t$ interval [1.66, 1.79]), from 0.49 to 0.84. It still slows the combination at three positions, so width explains only part of the loss. Cheaper steps offset slightly fewer accepted tokens per step.

Faster-alone regret falls to 1.20, still outside the margin; corresponding regrets are 1.04 on 0.5B and 1.08 on 3B. This model-size trend is exploratory. Backward elimination is point-best in all six model–width cases, with close agreement in task quality across widths.

### 5.3 A Fitted Account of Step Cost

The cost account combines a base cost, measured weight-multiply time and cache-related terms:

$$
t_{\mathrm{step}}={} a+a_{8}[\mathrm{Batch}]+sW(\mathrm{kernel},\mathrm{rows})
$$

$$
+k_{1}\mathrm{KV}\cdot\mathrm{batch}+k_{2}\mathrm{KV}.
$$

Here $W$ is a kernel sweep at the configuration’s row count, KV is one sequence’s cache size, and $a$, $a_{8}$, $s$, $k_{1}$, $k_{2}$ are fitted coefficients. This extends the weight-plus-cache view of Pope et al. (2023) with row dependence; Appendix D.4 specifies the fit and inputs.

We fit on the 16 configurations with at most two factors enabled and test on the other 16. Across seven captured-loop contexts, held-out decode-time error is 4.5–9.7 %, versus 8.4–22.2 % for main effects plus pairs and 14.4–28.3 % for a fitted main-effects model. Removing row dependence substantially worsens predictions. The account also uses kernel sweeps and measured output lengths, so the comparison does not use equal measurement budgets.

Better predictions do not improve this selection count: the cost account meets the margin in five of seven contexts, as does the main-effects-plus-pairs model. One miss is by 0.0003.

Cache size uses measured prompt/output lengths; kernel-sweep uncertainty is not propagated. Coefficients describe effective costs, not physical quantities.

##### Failure on the eager loop.

Applying the account to the eager RTX 4090 grid gives selection regret 1.53–2.59. This uses kernel sweeps from the RTX 6000 Ada, since none was taken on the 4090. Because execution mode and kernel inputs change together, the result does not isolate an eager-loop failure of the model. A constant step-time floor at each Int4 level fits better, consistent with launch-related costs masking additional GPU work. This is an interpretation supported by the same-GPU loop checks, not a universal model of eager execution.

## 6 What Transfers Across Metrics, Engines and Contexts

### 6.1 Decode Throughput and End-to-End Time Can Disagree

Decode and end-to-end rankings agree closely on eager (Spearman 0.98–0.99), but differ on captured 3B and 7B (0.18 [0.11, 0.19] and 0.02 [0.01, 0.08]; Figure 5a). Prefill changes relative costs, especially for Int4 and Batch.

Figure 5: (a) Configuration ranks on decode and end-to-end time per query. (b) Transfer between contexts: region overlap (ordered pairs) and target regret. The source point-best uses source measurements only; the target-best source-region member is an _oracle diagnostic_ that uses target measurements, not a deployable rule. Intervals are bootstrap sensitivity ranges (Section 3.3).

Int4 has a pooled end-to-end loss on every grid and appears in no end-to-end near-best region. The four Int4-containing decode winners have end-to-end regrets of 1.47–2.96. These losses are for data-free round-to-nearest int4; vLLM’s calibrated AWQ/GPTQ cells test speed only. In vLLM, 7B AWQ/Marlin beats bf16 end to end per generated token on RTX 6000 Ada (1.37 [1.35, 1.40] at Batch 8), but loses on H100.

Throughput also differs from latency: on the second card, median time per item is 53 s for the decode-best 7B configuration versus 3.7 s for all off, largely because of int4 prefill (Section 5.2).

### 6.2 Results in the Serving Engine

The vLLM 0.11 check covers Spec, Int4 and Batch. Adding Spec to Int4 and batching reduces decode throughput in 11 of 13 Qwen cells, with intervals below one. The loss is smaller than in our captured loop on 7B (0.73 versus 0.66), but not 3B. The two Llama-3.1-8B cells give 0.99 and 1.06. At batch sizes 16 and 32 on the H100, Spec alone on bf16 falls from 1.01 to 0.91 and Spec with Int4 stays below one. End-to-end effects are smaller (Table A12).

Faster-alone selects all three factors in eight of nine cases, with maximum decode regret 1.39; backward elimination finds the best in all nine. At fixed Batch 8, faster-alone regret is 1.00 on the RTX 6000 Ada, where Spec alone is already harmful, and at most 1.20 on the H100; this does not reproduce our loop’s fixed-batch reversal.

A continuous-batching check queues 100 requests and refills eight slots on 7B AWQ/Marlin. With Int4 and Batch on, Spec’s speedup is 0.950 [0.925, 0.976]. This effect is unresolved under its decision rule and is 0.995 of the static effect, within $\phi$. Wall time per token includes prefill, shrinking the static loss to 5 %, so the check does not isolate step cost as intended. Per-request decode time suggests refilling may reduce idle-slot costs, while occupied slots still incur verification work; this experiment does not separate the two or vary arrival rate (Appendix D.6).

### 6.3 A Good Source Configuration Need Not Transfer

Near-best regions overlap when they share a configuration. Between grids, the implementation differences are the decode loop, int4 kernel, attention path and GPU, and the workload differences are prompt length and tasks (Figure 1). Only bridge-to-captured changes workload alone. No step changes a single implementation variable. Across model sizes within a grid, eight of nine pairs overlap, but the source’s point-best remains near-best in only 12 of 18 directed transfers.

Eager and bridge same-model decode regions overlap in none of three pairs at the reference margin, but in two at its upper endpoint; with one bridge replicate, this is unresolved.

Captured 7B and H100 7B decode regions do not overlap: only captured includes Int4, whose speedup with Batch is 1.22 there versus 0.91 on H100. Bridge and captured overlap in three of three pairs; Table A10 gives other comparisons, none isolating a GPU effect.

##### Same-card controls.

On one RTX 6000 Ada, captured and eager loops using the same static buffer produce identical tokens in all 576 configuration–model–task pairs run on both loops. The captured-to-eager ratios of averaged per-step effects are 0.55–0.78 for Batch, 0.74–0.95 for Spec and 1.19–2.06 for Int4. This is consistent with capture removing launch costs that mask extra work (Appendix C.4).

On the 7B with captured-grid tasks, this 20-item estimate (same static cache and width, not a full grid) gives faster-alone regret 1.97 versus 2.04 on captured, so capture alone does not explain the failure; the other five cases range from 1.00 to 1.37. Repeating eager 3B HotpotQA with 7,945 rather than 1,420 tokens improves Evict and Window effects by factors of 1.21 and 1.16 at Batch 8, versus at most 1.03 at Batch 1. This is consistent with a cache-length mechanism, though added passages also change content and output lengths.

## 7 Discussion

### 7.1 Scope and Limitations

##### Implementation scope.

The full five-factor grids use one model family, one setting per technique (Int4 is uncalibrated round-to-nearest) and static batches of 1 and 8; shared cache budgets, copying attention in nine contexts and fixed-width verification affect their results. The smaller vLLM checks add Llama, calibrated weights, match-gated drafting and batches up to 32, but cover Spec, Int4 and Batch only. Arrival-rate variation, stronger drafters, other cache budgets and adaptive verification (Liu et al., 2026a), the policy most likely to change the Spec–Int4–Batch result, are untested.

##### Uncertainty and analysis.

Several variables change between grids, so GPU effects cannot be isolated; the loop check isolates graph capture, the kernel swap holds card and loop fixed, and the prompt-length check also changes content and output length (Sections 5.1 and 6.3). Bridge and H100 have one replicate; elsewhere, three item slices are confounded with time blocks. Intervals are descriptive, without multiplicity adjustment. Clocks are logged but not locked. On the second card, Spec’s effect and its width ratio keep their labels under an inverse-frequency clock rescaling. This is a sensitivity check, not a bound (Appendices C.9, E). The margin comes from the evaluation cases themselves (Section 4.2). Fixed-batch selection and the quality-constrained and cost analyses are post hoc.

### 7.2 Practical Steps from These Experiments

1. 1.

**Fix the target:** runtime, GPU, workload, batch size, objective and quality tolerances. Choices may not transfer across batches or metrics (Sections 4.3, 6.1). 2. 2.

**Start backward elimination from the full stack:** point-best here with 10–15 measurements, 11–16 including all off for quality; validate on the target workload. Fixed-order searches should try Batch first. Median measurement time here was 101 minutes, versus 134 for random search and 314 for exhaustive search. 3. 3.

**Report competitive choices.** Re-time held-out items; report all within a stated margin (5 % here). 4. 4.

**Check held-out quality.** If quality fails, widen the search: 6 of 18 quality-filtered elimination choices failed the filter on held-out items at tolerance 0.02 (Section 4.5). 5. 5.

**Check verification width.** Under Batch and Int4, test Spec off and fewer positions (Section 5.2).

### 7.3 Conclusion

When it can choose batch size, faster-alone selects the full stack in all seven captured-loop contexts, and none is near-best on decode. With batch fixed, it is near-best about as often as random search. Verifying three positions instead of nine cuts the 7B regret from 2.06 to 1.20. Backward elimination is near-best in sample everywhere with 10–15 measurements. Tune by elimination on the target runtime and validate quality.

## References

- Agrawal et al. (2024a) Agrawal, A., Kedia, N., Mohan, J., Panwar, A., Kwatra, N., Gulavani, B., Ramjee, R., and Tumanov, A. Vidur: A Large-Scale Simulation Framework For LLM Inference. In _Proceedings of Machine Learning and Systems (MLSys)_, volume 6, pp. 351–366, 2024a.
- Agrawal et al. (2024b) Agrawal, A., Kedia, N., Panwar, A., Mohan, J., Kwatra, N., Gulavani, B. S., Tumanov, A., and Ramjee, R. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_, pp. 117–134, 2024b.
- Agrawal & Mayer (2026) Agrawal, N. and Mayer, R. Benchmarking KV-Cache Optimizations across Task Quality and System Performance for Long-Context Serving, 2026. arXiv:2607.05399.
- Ahmed et al. (2025) Ahmed, A., Di, S., Cappello, F., Liu, Z., Han, J., and Anwar, A. Systematic Evaluation of Optimization Techniques for Long-Context Language Models, 2025. arXiv:2508.00305.
- Ashouri et al. (2016) Ashouri, A. H., Mariani, G., Palermo, G., Park, E., Cavazos, J., and Silvano, C. COBAYN: Compiler Autotuning Framework Using Bayesian Networks. _ACM Transactions on Architecture and Code Optimization_, 13(2):1–25, 2016. doi: 10.1145/2928270.
- Bambhaniya et al. (2024) Bambhaniya, A., Raj, R., Jeong, G., Kundu, S., Srinivasan, S., Subramanian, S., Elavazhagan, M., Kumar, M., and Krishna, T. Demystifying AI Platform Design for Distributed Inference of Next-Generation LLM models, 2024. arXiv:2406.01698.
- Bechhofer (1954) Bechhofer, R. E. A single-sample multiple decision procedure for ranking means of normal populations with known variances. _The Annals of Mathematical Statistics_, 25(1):16–39, 1954.
- Benazir et al. (2026) Benazir, A., Chen, C., Qu, R., Huang, J., Li, J., and Lyu, L. Benchmarking Composable Compression Techniques in Mixture-of-Experts LLMs, 2026. arXiv:2608.21693.
- Bergstra & Bengio (2012) Bergstra, J. and Bengio, Y. Random Search for Hyper-Parameter Optimization. _Journal of Machine Learning Research_, 13:281–305, 2012.
- Chen et al. (2023) Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. Accelerating Large Language Model Decoding with Speculative Sampling, 2023. arXiv:2302.01318.
- Cheng et al. (2025) Cheng, K., Wang, Z., Hu, W., Yang, T., Li, J., and Zhang, S. SCOOT: SLO-Oriented Performance Tuning for LLM Inference Engines. In _Proceedings of the ACM Web Conference (WWW)_, pp. 829–839, 2025. doi: 10.1145/3696410.3714930.
- Chhawri et al. (2025) Chhawri, S., Mahadik, R., and Rooj, S. A Systematic Study of Compression Ordering for Large Language Models, 2025. arXiv:2511.19495.
- Cobbe et al. (2021) Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training Verifiers to Solve Math Word Problems, 2021. arXiv:2110.14168.
- Cummins et al. (2022) Cummins, C., Wasti, B., Guo, J., Cui, B., Ansel, J., Gomez, S., Jain, S., Liu, J., Teytaud, O., Steiner, B., Tian, Y., and Leather, H. CompilerGym: Robust, Performant Compiler Optimization Environments for AI Research. In _IEEE/ACM International Symposium on Code Generation and Optimization (CGO)_, pp. 92–105, 2022. doi: 10.1109/CGO53902.2022.9741258.
- Dasigi et al. (2021) Dasigi, P., Lo, K., Beltagy, I., Cohan, A., Smith, N. A., and Gardner, M. A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers. In _Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)_, pp. 4599–4610, 2021. doi: 10.18653/v1/2021.naacl-main.365.
- Dehghani et al. (2022) Dehghani, M., Arnab, A., Beyer, L., Vaswani, A., and Tay, Y. The Efficiency Misnomer. In _International Conference on Learning Representations (ICLR)_, 2022. arXiv:2110.12894.
- Du et al. (2026) Du, G., Khan, A. N., Zhou, R., Liu, X., Chakrabarti, D., Suya, F., and Li, X. Greedy Decoding Is Not Precision-Invariant: Cross-Precision Output Divergence in LLM Inference. _Transactions on Machine Learning Research_, 2026. URL `https://openreview.net/forum?id=QDOKyg7a5e`.
- Frantar et al. (2023) Frantar, E., Ashkboos, S., Hoefler, T., and Alistarh, D. OPTQ: Accurate Quantization for Generative Pre-trained Transformers. In _International Conference on Learning Representations (ICLR)_, 2023.
- Frantar et al. (2025) Frantar, E., Castro, R. L., Chen, J., Hoefler, T., and Alistarh, D. MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models. In _Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP)_, pp. 239–251, 2025. doi: 10.1145/3710848.3710871.
- Gao et al. (2025) Gao, W., Zhou, X., Sun, P., Zhang, T., and Wen, Y. Rethinking Key-Value Cache Compression Techniques for Large Language Model Serving. In _Proceedings of Machine Learning and Systems (MLSys)_, volume 7, 2025.
- Ge et al. (2024) Ge, S., Zhang, Y., Liu, L., Zhang, M., Han, J., and Gao, J. Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs. In _International Conference on Learning Representations (ICLR)_, 2024.
- Ha & Zhang (2019) Ha, H. and Zhang, H. DeepPerf: Performance Prediction for Configurable Software with Deep Sparse Neural Network. In _IEEE/ACM 41st International Conference on Software Engineering (ICSE)_, pp. 1095–1106, 2019. doi: 10.1109/ICSE.2019.00113.
- Han & Qu (2026) Han, W. and Qu, L. Decomposing Runtime, Kernel, and Quantization Speedups via a Matched FP16 Intermediate: A Hardware-Conditioned Case Study on Four NVIDIA RTX A5000 GPUs, 2026. arXiv:2607.11368.
- Hermann et al. (2015) Hermann, K. M., Kočiský, T., Grefenstette, E., Espeholt, L., Kay, W., Suleyman, M., and Blunsom, P. Teaching Machines to Read and Comprehend. In _Advances in Neural Information Processing Systems 28 (NIPS)_, 2015.
- Hooker (2021) Hooker, S. The Hardware Lottery. _Communications of the ACM_, 64(12):58–65, 2021. doi: 10.1145/3467017.
- Hu & Wang (2026) Hu, G. and Wang, Z. A Study and Formal Framework of the Composability of LLM Compression Techniques. _Frontiers of Computer Science_, 20(9):2009616, 2026. doi: 10.1007/s11704-025-50814-1.
- Huang et al. (2021) Huang, L., Cao, S., Parulian, N., Ji, H., and Wang, L. Efficient Attentions for Long Document Summarization. In _Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)_, pp. 1419–1436, 2021. doi: 10.18653/v1/2021.naacl-main.112.
- Hutter et al. (2011) Hutter, F., Hoos, H. H., and Leyton-Brown, K. Sequential Model-Based Optimization for General Algorithm Configuration. In _Learning and Intelligent Optimization (LION 5)_, pp. 507–523. Springer, 2011. doi: 10.1007/978-3-642-25566-3_40.
- Imai et al. (2024) Imai, S., Nakazawa, R., Amaral, M., Choochotkaew, S., and Chiba, T. Predicting LLM Inference Latency: A Roofline-Driven ML Method. In _Machine Learning for Systems Workshop at the Conference on Neural Information Processing Systems (NeurIPS)_, 2024. URL `https://neurips.cc/virtual/2024/103606`.
- Jamshidi et al. (2017) Jamshidi, P., Siegmund, N., Velez, M., Kästner, C., Patel, A., and Agarwal, Y. Transfer Learning for Performance Modeling of Configurable Systems: An Exploratory Analysis. In _32nd IEEE/ACM International Conference on Automated Software Engineering (ASE)_, pp. 497–508, 2017. doi: 10.1109/ASE.2017.8115661.
- Jiang et al. (2026) Jiang, H., He, J., Hong, F., Yang, X., Zhang, J., Li, Z., Zhuge, Z., Chen, Z., Han, B., Lin, J., and Yao, J. TriSpec: Ternary Speculative Decoding via Lightweight Proxy Verification, 2026. arXiv:2601.23180.
- Kong et al. (2026) Kong, L., Flynn, M., Peng, M., Shavit, N., Kurtz, M., and Marques, A. An Interpretable Latency Model for Speculative Decoding in LLM Serving, 2026. arXiv:2605.15051.
- Kwon et al. (2023) Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient Memory Management for Large Language Model Serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)_, pp. 611–626, 2023. doi: 10.1145/3600006.3613165.
- Łazuka et al. (2024) Łazuka, M., Anghel, A., and Parnell, T. LLM-Pilot: Characterize and Optimize Performance of your LLM Inference Services. In _International Conference for High Performance Computing, Networking, Storage and Analysis (SC)_, pp. 1–18, 2024. doi: 10.1109/SC41406.2024.00022.
- Leviathan et al. (2023) Leviathan, Y., Kalman, M., and Matias, Y. Fast Inference from Transformers via Speculative Decoding. In _Proceedings of the 40th International Conference on Machine Learning (ICML)_, volume 202 of _Proceedings of Machine Learning Research_, pp. 19274–19286, 2023.
- Li et al. (2024) Li, Y., Huang, Y., Yang, B., Venkitesh, B., Locatelli, A., Ye, H., Cai, T., Lewis, P., and Chen, D. SnapKV: LLM Knows What You are Looking for Before Generation. In _Advances in Neural Information Processing Systems 37 (NeurIPS)_, pp. 22947–22970, 2024.
- Lin et al. (2024) Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., and Han, S. AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration. In _Proceedings of Machine Learning and Systems (MLSys)_, volume 6, pp. 87–100, 2024.
- Lin et al. (2025) Lin, Y., Tang, H., Yang, S., Zhang, Z., Xiao, G., Gan, C., and Han, S. QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving. In _Proceedings of Machine Learning and Systems (MLSys)_, volume 7, 2025.
- Liu et al. (2025) Liu, T., Li, Y., Lv, Q., Liu, K., Zhu, J., Hu, W., and Sun, X. PEARL: Parallel Speculative Decoding with Adaptive Draft Length. In _International Conference on Learning Representations (ICLR)_, 2025.
- Liu et al. (2026a) Liu, T., Shen, Y., Cen, R., Shi, J., Zhang, J., Qin, G., Liu, H., Liu, S., Yu, G., and Zhu, J. D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding, 2026a. arXiv:2607.14647.
- Liu et al. (2024) Liu, X., Park, J., Hu, L., Kwon, W., Li, Z., Zhang, C., Du, K., Mo, X., You, K., Cheung, A., Deng, Z., Stoica, I., and Zhang, H. TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput, 2024. arXiv:2406.14066.
- Liu et al. (2026b) Liu, X., Yu, J., Park, J., Stoica, I., and Cheung, A. Speculative Decoding: Performance or Illusion? In _Proceedings of Machine Learning and Systems (MLSys)_, volume 8, pp. 1719–1741, 2026b.
- Llama Team, AI @ Meta (2024) Llama Team, AI @ Meta. The Llama 3 Herd of Models, 2024. arXiv:2407.21783.
- Lukassen et al. (2026) Lukassen, F., Weisser, C., Kneib, T., and Silbersdorff, A. CAFE: A Compound-AI Factorial Evaluation Framework, 2026. arXiv:2607.10380.
- Metel et al. (2024) Metel, M. R., Chen, B., and Rezagholizadeh, M. Batch-Max: Higher LLM Throughput using Larger Batch Sizes and KV Cache Compression, 2024. arXiv:2412.05693.
- Mobius Labs (2024) Mobius Labs. GemLite: Triton Kernels for Efficient Low-Bit Matrix Multiplication. `https://github.com/dropbox/gemlite`, 2024. Software.
- Montgomery (2017) Montgomery, D. C. _Design and Analysis of Experiments_. Wiley, ninth edition, 2017.
- Mühlbauer et al. (2023) Mühlbauer, S., Sattler, F., Kaltenecker, C., Dorn, J., Apel, S., and Siegmund, N. Analysing the Impact of Workloads on Modeling the Performance of Configurable Software Systems. In _IEEE/ACM 45th International Conference on Software Engineering (ICSE)_, pp. 2085–2097, 2023. doi: 10.1109/ICSE48619.2023.00176.
- Or et al. (2025) Or, A., Jain, A., Vega-Myhre, D., Cai, J., Hernandez, C. D., Zheng, Z., Guessous, D., Kuznetsov, V., Puhrsch, C., Saroufim, M., Rao, S., Tran, T., and Samardžić, A. TorchAO: PyTorch-Native Training-to-Serving Model Optimization, 2025. arXiv:2507.16099.
- Pan & Eigenmann (2006) Pan, Z. and Eigenmann, R. Fast and Effective Orchestration of Compiler Optimizations for Automatic Performance Tuning. In _International Symposium on Code Generation and Optimization (CGO)_, pp. 319–332, 2006. doi: 10.1109/CGO.2006.38.
- Paszke et al. (2019) Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., and Chintala, S. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In _Advances in Neural Information Processing Systems 32 (NeurIPS)_, 2019.
- Pope et al. (2023) Pope, R., Douglas, S., Chowdhery, A., Devlin, J., Bradbury, J., Heek, J., Xiao, K., Agrawal, S., and Dean, J. Efficiently Scaling Transformer Inference. In _Proceedings of Machine Learning and Systems (MLSys)_, volume 5, pp. 606–624, 2023.
- Reddi et al. (2020) Reddi, V. J., Cheng, C., Kanter, D., Mattson, P., Schmuelling, G., Wu, C.-J., Anderson, B., Breughe, M., Charlebois, M., Chou, W., Chukka, R., Coleman, C., Davis, S., Deng, P., Diamos, G., Duke, J., Fick, D., Gardner, J. S., Hubara, I., Idgunji, S., Jablin, T. B., Jiao, J., John, T. S., Kanwar, P., Lee, D., Liao, J., Lokhmotov, A., Massa, F., Meng, P., Micikevicius, P., Osborne, C., Pekhimenko, G., Rajan, A. T. R., Sequeira, D., Sirasao, A., Sun, F., Tang, H., Thomson, M., Wei, F., Wu, E., Xu, L., Yamada, K., Yu, B., Yuan, G., Zhong, A., Zhang, P., and Zhou, Y. MLPerf Inference Benchmark. In _ACM/IEEE 47th Annual International Symposium on Computer Architecture (ISCA)_, pp. 446–459, 2020. doi: 10.1109/ISCA45697.2020.00045.
- Sadhukhan et al. (2025) Sadhukhan, R., Chen, J., Chen, Z., Tiwari, V., Lai, R., Shi, J., Yen, I. E.-H., May, A., Chen, T., and Chen, B. MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding. In _International Conference on Learning Representations (ICLR)_, 2025.
- Saxena (2023) Saxena, A. Prompt Lookup Decoding. `https://github.com/apoorvumang/prompt-lookup-decoding`, 2023.
- Schuirmann (1987) Schuirmann, D. J. A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. _Journal of Pharmacokinetics and Biopharmaceutics_, 15(6):657–680, 1987.
- Shokoufa et al. (2026) Shokoufa, S., Sadeghi, M. E., Kamal, M., and Pedram, M. Multi-Level Modeling of Large Language Model Inference Latency and Energy via Hybrid Analytical–Machine-Learning Predictors, 2026. arXiv:2608.06723.
- Siegmund et al. (2015) Siegmund, N., Grebhahn, A., Apel, S., and Kästner, C. Performance-Influence Models for Highly Configurable Systems. In _Proceedings of the 10th Joint Meeting on Foundations of Software Engineering (ESEC/FSE)_, pp. 284–294, 2015. doi: 10.1145/2786805.2786845.
- Su et al. (2023) Su, Q., Giannoula, C., and Pekhimenko, G. The Synergy of Speculative Decoding and Batching in Serving Large Language Models, 2023. arXiv:2310.18813.
- Tiwari et al. (2025) Tiwari, R., Xi, H., Tomar, A., Hooper, C. R. C., Kim, S., Horton, M., Najibi, M., Mahoney, M. W., Keutzer, K., and Gholami, A. QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache. In _Proceedings of the 42nd International Conference on Machine Learning (ICML)_, volume 267 of _Proceedings of Machine Learning Research_, pp. 59668–59686, 2025.
- Tumkur et al. (2026) Tumkur, S. D., Iyer, J., Simhadri, M., Kumar, S. P., Kumar, S. K., and Nampelly, R. The Inference Engineering Pareto Atlas: Which Optimizations Dominate the Cost, Quality, and Latency Frontier?, 2026. arXiv:2609.17863.
- Van Aken et al. (2017) Van Aken, D., Pavlo, A., Gordon, G. J., and Zhang, B. Automatic Database Management System Tuning Through Large-scale Machine Learning. In _Proceedings of the 2017 ACM International Conference on Management of Data (SIGMOD)_, pp. 1009–1024, 2017. doi: 10.1145/3035918.3064029.
- vLLM Team (2024) vLLM Team. How Speculative Decoding Boosts vLLM Performance by up to 2.8x. `https://vllm.ai/blog/2024-10-17-spec-decode`, October 2024. Blog post.
- Wang et al. (2025) Wang, G., Upasani, S., Wu, C., Gandhi, D., Li, J., Hu, C., Li, B., and Thakker, U. LLMs Know What to Drop: Self-Attention Guided KV Cache Eviction for Efficient Long-Context Inference, 2025. arXiv:2503.08879.
- Wilkinson (2024) Wilkinson, L. Introducing Machete, a Mixed-Input GEMM Kernel Optimized for NVIDIA Hopper GPUs. `https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel`, October 2024. Blog post.
- Xiao et al. (2024) Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. Efficient Streaming Language Models with Attention Sinks. In _International Conference on Learning Representations (ICLR)_, 2024.
- Xu et al. (2026) Xu, T., Liu, Y., Lu, X., Zhao, Y., Zhou, X., Feng, A., Chen, Y., Shen, Y., Zhou, Q., Chen, X., Sherstyuk, I., Li, H., Thakkar, R., Hamm, B., Li, Y., Huang, X., Wu, W., Shanbhag, A., Kim, H., Chen, C., and Lai, J. AIConfigurator: Lightning-Fast Configuration Optimization for Multi-Framework LLM Serving, 2026. arXiv:2601.06288.
- Yan et al. (2025) Yan, M., Agarwal, S., and Venkataraman, S. Decoding Speculative Decoding. In _Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL)_, pp. 6460–6473, 2025. doi: 10.18653/v1/2025.naacl-long.328.
- Yang et al. (2018) Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W. W., Salakhutdinov, R., and Manning, C. D. HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. In _Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, pp. 2369–2380, 2018. doi: 10.18653/v1/D18-1259.
- Yu et al. (2022) Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., and Chun, B.-G. Orca: A Distributed Serving System for Transformer-Based Generative Models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_, pp. 521–538, 2022.
- Yuan et al. (2024a) Yuan, J., Liu, H., Zhong, S., Chuang, Y.-N., Li, S., Wang, G., Le, D., Jin, H., Chaudhary, V., Xu, Z., Liu, Z., and Hu, X. KV Cache Compression, But What Must We Give in Return? A Comprehensive Benchmark of Long Context Capable Approaches. In _Findings of the Association for Computational Linguistics: EMNLP 2024_, pp. 4623–4648, 2024a. doi: 10.18653/v1/2024.findings-emnlp.266.
- Yuan et al. (2024b) Yuan, Z., Shang, Y., Zhou, Y., Dong, Z., Zhou, Z., Xue, C., Wu, B., Li, Z., Gu, Q., Lee, Y. J., Yan, Y., Chen, B., Sun, G., and Keutzer, K. LLM Inference Unveiled: Survey and Roofline Model Insights, 2024b. arXiv:2402.16363.
- Zhang et al. (2024) Zhang, H., Ning, A., Prabhakar, R. B., and Wentzlaff, D. LLMCompass: Enabling Efficient Hardware Design for Large Language Model Inference. In _ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA)_, pp. 1080–1096, 2024. doi: 10.1109/ISCA59077.2024.00082.
- Zhang et al. (2026) Zhang, R. H., Dey, S., Mishra, A., Wu, H., Li, B., and Zhang, R. Correctness Forensics for Batch Speculative Decoding: Diagnosing the Ragged Tensor Problem. In _Findings of the Association for Computational Linguistics: EMNLP 2026_, 2026. To appear.
- Zhang et al. (2025) Zhang, Y., Zhao, W., Han, X., Zhao, T., Xu, W., Cao, H., and Zhu, C. Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design, 2025. arXiv:2505.22179.
- Zhao et al. (2025) Zhao, J., Lu, W., Wang, S., Kong, L., and Wu, C. QSpec: Speculative Decoding with Complementary Quantization Schemes. In _Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, pp. 4779–4795, 2025. doi: 10.18653/v1/2025.emnlp-main.240.
- Zhong et al. (2024) Zhong, Y., Liu, S., Chen, J., Hu, J., Zhu, Y., Liu, X., Jin, X., and Zhang, H. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_, pp. 193–210, 2024.
- Zine et al. (2026) Zine, N., Coignion, T., Stoico, V., Quinton, C., Malavolta, I., Rouvoy, R., and Lago, P. Attention to Detail: Evaluating Energy, Performance, and Accuracy Trade-offs Across vLLM Configurations, 2026. arXiv:2607.09172.

## AI Usage Disclosure

We used Anthropic’s Claude Opus and Claude Sonnet extensively during implementation and manuscript preparation. These tools generated code for the experimental implementation, scripts for running experiments, plotting code used to produce the figures, and test code. They also assisted with grammar correction and prose editing. Their contribution therefore included substantial code generation, in addition to language editing. The authors take responsibility for the implementation, experimental results, analyses, and claims presented in this paper, including the correctness of AI-generated code and text.

## Appendix A Guide to the Appendices

Additional evidence and methodological details are included below. Appendix B reports the factorial, quality and fidelity findings; Appendix C gives measurement details and validity checks; Appendix D gives selection, transfer, cost-model and serving-engine results; Appendix E reports the verification-width experiment and its decision rules; and Appendix F reports paired resampling, held-out quality and tuning cost. Tables that these appendices do not print are in the supplementary tables (ancillary file `supplement.pdf` on the arXiv page), whose Sections S1–S3 follow Appendices B–D and whose Section S4 holds setup details and the transfer matrices.

## Appendix B Factorial Effects and Quality

Conventions follow Section 3.3. Ratios above one indicate faster execution; interaction ratios below one indicate less speedup than the component effects predict. With three resampling units, intervals are descriptive sensitivity ranges. A term is called resolved when its interval excludes one and its point estimate differs from one by more than 2 %; these counts are not adjusted for multiplicity.

### B.1 Configuration and Interaction Summaries

Figure 2 shows all 32 decode configurations in every context; Table A5 lists the competitive configurations. Int4 alone is slower than all off on the eager grid: 0.62 [0.61, 0.63], 0.64 [0.64, 0.65] and 0.64 [0.63, 0.66] for 0.5B, 3B and 7B. It is faster alone in all seven captured-loop contexts.

The averaged and all-off interaction definitions answer different questions (formulas in Appendix C.1). For example, on bridge 7B the decode Spec $\times$ Int4 term is 0.54 [0.51, 0.60] averaged and 0.85 [0.77, 0.99] all off. Table A9 reports the pooled terms used to compare decode with end-to-end time; Figure 4 includes the long-prompt run.

### B.2 Product-Rule Error

The product rule predicts a stack’s speedup by multiplying its single-factor speedups. Table A1 compares this prediction with the measurements. It is optimistic on average, but underestimates some stacks in every context. Higher-order terms can cancel pair terms: on captured 3B the product of all-off pair terms is 1.25 [1.12, 1.39], whereas the product of triples is 0.36 [0.30, 0.44]. These are descriptive decompositions, not estimates of predictive importance.

Table A1: How far the product rule is off, decode time per token. $S(\text{full})/\text{product}$: measured speedup of the full stack over the product of the five speedups alone (below 1 = slower than the product). Typical factor off: $\exp$ of the mean absolute log ratio of predicted to measured speedup, over all 26 stacks. Underestimates: stacks faster than the product, of 26. Intervals: replicate bootstrap (eager, captured), task bootstrap (bridge, H100).

| grid     | model | $S(\text{full})/\text{product}$ | typical factor off | underestimates |
| -------- | ----- | ------------------------------- | ------------------ | -------------- |
| eager    | 0.5B  | 0.84 [0.79, 0.89]               | 1.11 [1.10, 1.12]  | 9 [4, 11]      |
|          | 3B    | 0.84 [0.77, 0.91]               | 1.08 [1.05, 1.11]  | 7 [2, 9]       |
|          | 7B    | 0.64 [0.58, 0.69]               | 1.12 [1.11, 1.16]  | 5 [3, 16]      |
| bridge   | 0.5B  | 0.63 [0.47, 0.90]               | 1.15 [1.09, 1.28]  | 9 [6, 12]      |
|          | 3B    | 0.31 [0.29, 0.34]               | 1.31 [1.30, 1.34]  | 6 [5, 10]      |
|          | 7B    | 0.16 [0.12, 0.19]               | 1.56 [1.45, 1.71]  | 7 [5, 8]       |
| captured | 0.5B  | 0.53 [0.51, 0.54]               | 1.24 [1.23, 1.26]  | 7 [7, 8]       |
|          | 3B    | 0.48 [0.47, 0.50]               | 1.25 [1.24, 1.26]  | 10 [9, 11]     |
|          | 7B    | 0.34 [0.33, 0.35]               | 1.30 [1.29, 1.31]  | 9 [7, 9]       |
| H100     | 7B    | 0.35 [0.30, 0.39]               | 1.33 [1.29, 1.39]  | 5 [2, 5]       |

### B.3 Conditional Effects

For technique $X$ and background $P$, the conditional effect is $S(P{+}X)/S(P)$. On captured 7B, Spec is 1.03 [0.97, 1.09] times faster given Batch but 0.66 [0.62, 0.71] given Int4+Batch. Given the other four factors, its effects on the three replicates separately are 0.49, 0.47 and 0.51. Int4 is 1.63 [1.60, 1.66] alone, 1.22 [1.16, 1.28] given Batch, and 0.61 [0.57, 0.64] given the other four. Evict is 1.24 [1.22, 1.26] alone and 1.72 [1.60, 1.83] given Batch; Window is 1.22 [1.20, 1.24] and 1.70 [1.61, 1.80], respectively. Evict given Window is 1.00 [0.98, 1.02]. On captured 3B and 7B, Batch helps in the twelve backgrounds without Spec+Int4 and hurts in the four containing both. These are conditional effects on this implementation, including its cache budgets and static-batch accounting.

### B.4 Task Quality

Task quality is the mean of 100 item scores per row: exact match for GSM8K, token F1 for HotpotQA and Qasper, and ROUGE-L for CNN/DailyMail and GovReport. Of the 310 non-baseline configuration–context pairs, 162 lose more than 0.05 on at least one task; 133 include Int4. The affected tasks are predominantly GSM8K (87) and GSM8K (long) (46). Table A2 gives each technique’s largest resolved main effect; per-configuration task scores with each context’s all-off score are in supplementary Section S1. The main effect averages over the other four factors; it is not the effect of the technique alone.

The standard error of a configuration’s quality difference from all off is 0.004–0.008 at the median cell and 0.019–0.030 at the 90th percentile. Thus a 0.02 tolerance can be close to sampling variability. A 0.05 tolerance corresponds to 8.3–27.6 replicate standard deviations of ROUGE-L, but only 1.1–1.6 of exact match and 1.4–2.7 of token F1. It is not an equally strict quality requirement across tasks. Appendix C.8 explains the scoring sensitivity; Appendix F evaluates feasibility on held-out items rather than treating an exhaustive quality filter as deployable.

Table A2: Quality cost of each technique. Main effect on task score: the mean over the 16 configurations with the technique on minus the mean over the 16 with it off, $\pm$ one paired per-item standard error; shown is the largest resolved effect per grid (absolute value above 0.02 and more than two standard errors from 0), with model and task; “none” means none is resolved. Captured and H100 tasks are the long-prompt versions. Fidelity: mean teacher-forced TV distance to the dense bf16 model ($\times 1000$) of the technique alone, on the captured grid’s tasks run on the eager loop, mean over nine (model, task) cells with a bootstrap interval over cells; Spec’s and Batch’s values are the numerical floor of a wider step and of eight sequences.

|           | largest resolved main effect on task score |                                |                               |                             | TV $\times 1000$, alone         |
| --------- | ------------------------------------------ | ------------------------------ | ----------------------------- | --------------------------- | ------------------------------- |
| technique | eager                                      | bridge                         | captured                      | H100                        | captured-grid tasks, eager loop |
| Spec      | none                                       | none                           | none                          | none                        | 7.18 [5.67, 8.58]               |
| Evict     | $+0.032\pm 0.008$ 3B, HotpotQA             | $+0.048\pm 0.014$ 3B, HotpotQA | none                          | none                        | 78.54 [44.27, 115.01]           |
| Window    | $-0.039\pm 0.007$ 7B, GSM8K                | $-0.036\pm 0.011$ 3B, HotpotQA | none                          | $-0.022\pm 0.010$ 7B, GSM8K | 190.14 [102.49, 266.98]         |
| Int4      | $-0.218\pm 0.022$ 0.5B, GSM8K              | $-0.207\pm 0.038$ 0.5B, GSM8K  | $-0.210\pm 0.021$ 0.5B, GSM8K | none                        | 132.72 [99.17, 165.29]          |
| Batch     | none                                       | none                           | none                          | $+0.021\pm 0.009$ 7B, GSM8K | 9.36 [7.10, 11.41]              |

### B.5 Output Fidelity

Fidelity is the mean per-token total-variation distance (TV) between a configuration’s next-token distribution and the dense bf16 model’s at Batch 1, teacher-forced on the bf16 reference continuations of 32 held-out items per task, over the reference’s top 1,024 tokens plus the tail (a lower bound on the full distance). It was run on the eager loop for the eager and captured grids’ models and tasks; there are no fidelity runs for the bridge and H100 grids. Fidelity ranks configurations similarly to task quality: the Spearman correlation over the 32 configurations between mean TV and mean quality loss is 0.96 [0.84, 0.99] on the eager grid and 0.80 [0.56, 0.92] on the captured grid. On the captured grid, Evict, Int4 and Window are about one order of magnitude further from the dense model than the numerical floor that Spec and Batch measure (TV $\times$ 1000 of 78.54, 132.72 and 190.14 against 7.18 and 9.36; Table A2, last column).

## Appendix C Measurement Details and Checks

This appendix specifies the workload, execution and uncertainty conventions, followed by checks of the loop, cache policies, output scoring and clocks. The additional measurements are not pooled with the four grids.

### C.1 Setup and Statistical Definitions

Table A3: The four grids; tasks with mean prompt tokens per item, in the order given.

| grid     | GPU          | loop     | int4 kernel | attention | models     | tasks (mean prompt tokens per item)            | reps | rows |
| -------- | ------------ | -------- | ----------- | --------- | ---------- | ---------------------------------------------- | ---- | ---- |
| eager    | RTX 4090     | eager    | tinygemm    | copying   | 0.5B/3B/7B | CNN/DM, GSM8K, HotpotQA (706, 1,329, 1,420)    | 3    | 864  |
| bridge   | RTX 6000 Ada | captured | tinygemm    | copying   | 0.5B/3B/7B | CNN/DM, GSM8K, HotpotQA (712, 1,328, 1,423)    | 1    | 288  |
| captured | RTX 6000 Ada | captured | tinygemm    | copying   | 0.5B/3B/7B | GovReport, GSM8K, Qasper (6,620, 7,860, 4,490) | 3    | 864  |
| H100     | H100 NVL     | captured | gemlite     | native    | 7B         | GovReport, GSM8K, Qasper (6,828, 7,859, 4,699) | 1    | 96   |

##### Models and workload.

The main grids use Qwen/Qwen2.5-0.5B-Instruct, Qwen/Qwen2.5-3B-Instruct and Qwen/Qwen2.5-7B-Instruct. The short-prompt tasks are GSM8K with the first eight training examples as demonstrations, HotpotQA in the distractor setting, and CNN/DailyMail 3.0.0; HotpotQA context and CNN/DailyMail article text are truncated to their first 16,000 characters. GSM8K, CNN/DailyMail, Qasper and GovReport use their test splits; HotpotQA uses validation. Items follow dataset order. Qasper items enumerate paper–question pairs, using the first annotator’s answer as the reference. Long GSM8K prompts retain as many whole demonstrations from the start of the training split as fit. Qasper prompts put the paper’s title, abstract and sections before its question; GovReport prompts request a three-sentence summary. These two document texts are truncated at a whole word so the complete prompt fits within 8,000 tokens. Prompts are raw completions without a chat template. Output caps are 256 tokens for math, 48 for question answering and 128 for summarization. Generation stops at an end-of-sequence token, the first blank line after content, or the cap. Replicate $r$ uses items $100r$ through $100r+99$; the bridge and H100 grids use replicate zero only. At Batch 8, prompts are left-padded and grouped in order; the last group contains four items.

##### Execution order and cache policies.

Int4 is applied before prompt processing, using torchao 0.13.0’s weight-only int4 configuration with group size 128. Groups run along each linear weight’s input dimension; all eligible linear layers, including the output head, are quantized, while embeddings, normalization and biases remain bf16. The stored unsigned codes $q\in\{0,\ldots,15\}$ reconstruct weights as $(q-8)s+z$ using a scale $s$ and floating offset $z$ per group. The H100 kernel receives the same codes and scales. Each prompt is prefilled with a full cache. SnapKV then scores prompt positions using attention from the last 32 prompt positions, with width-7 average pooling, and retains $\lfloor n/2\rfloor$ positions per layer and KV head for prompt length $n$. The first four and last 32 positions receive priority within that budget. Retained positions are sorted in original order. Window keeps the first four retained positions and the newest $\lfloor n/2\rfloor$ live positions; its total cap is $4+\lfloor n/2\rfloor$. It acts during the static-cache handoff and after decode steps, with per-query masking inside speculative blocks. Thus Evict’s initial cache fits inside Window’s cap, but the policies need not retain the same tokens; Window also limits subsequent growth. Evicted, rejected and padded slots are masked, and periodic compaction preserves the live tokens’ order.

##### Speculation and graph capture.

Spec finds the newest earlier occurrence of the 3-gram ending at the pending token in the full prompt or emitted history, including positions no longer in the KV cache. It drafts up to eight following tokens. The captured loop always verifies the pending token plus eight positions; the eager loop uses the longest draft in the batch. The captured forward replays a CUDA graph on a preallocated cache; lookup, acceptance, mask updates and compaction run outside the graph. Static buffers include room for generated tokens and verification blocks; their allocation is reduced when cache policies reduce the initial live set.

##### Timing and run order.

Each cell runs in a fresh process after an untimed eight-token warm-up. The RTX 6000 Ada and H100 wait until GPU temperature is at most 85 ^∘C. Runs are model-major and replicate-major, with a seeded random order within each block. Software is PyTorch 2.8.0, CUDA 12.8, Transformers 4.56.1 and torchao 0.13.0. Prompt-processing time includes the dense prefill, initial eviction, static-cache handoff and lookup-index construction. Graph capture and its warm-up are recorded separately and subtracted from reported end-to-end time. Decode timing begins after this setup and a device synchronization, and ends with the synchronization after the decode loop. It includes per-step cache operations and host work. Times sum over all batches; tokenization, loading, detokenization and scoring are outside the objective. Appendix F distinguishes acquisition cost, which includes recorded capture time.

##### Bootstrap variants.

The serving-engine check of Section 6.2 uses 10,000 draws and the loop contrast of Section 6.3 all 27 task resamples. The task bootstrap is also used for the cost account, the loop contrast and out-of-replicate statistics. Speedups of single configurations come from the _factorial bootstrap_ (one replicate draw per task, shared by all 32 configurations), choices and regrets from the _selection bootstrap_ (independent draws per cell). The latter does not retain shared item-slice and time-block dependence across configurations. Appendix F compares it with paired selection resampling; the body reports the independent-draw intervals, which are descriptive sensitivity ranges.

##### Interaction terms and intervals in full.

Code each technique $X$ as $x_{X}=\pm 1$ and let $t$ be a row’s time. The averaged term of a set $U$ of $k$ techniques is

$$
\exp\!\left(-2^{k}\,b_{U}\right),\qquad b_{U}=\operatorname{mean}_{\text{rows}}\Big[\Big(\textstyle\prod_{X\in U}x_{X}\Big)\log t\Big],
$$

where $b_{U}$ is the coefficient of $U$ in the usual $\pm 1$-coded regression on log time and the factor $2^{k}$ puts the averaged term on the scale of the all-off term; for $k=1$ it is the speedup of switching $X$ on averaged over the other four. The all-off term is $I_{U}=\prod_{V\subseteq U}S(V)^{(-1)^{|U|-|V|}}$, so that $S(\text{full})=\prod_{U\neq\emptyset}I_{U}$ over the 31 non-empty sets; it is computed per task and averaged geometrically over tasks. Each bootstrap draw also recomputes every pooled statistic; intervals of maxima and counts need not be centred on the point estimate.

### C.2 Noise and Reference Margins

Replicates are different 100-item slices and consecutive time blocks, so item and run-period effects are confounded. The timing repeats use 0.5B all off on the same 100 GSM8K items: short prompts on RTX 4090 and long prompts on RTX 6000 Ada. They describe these particular configurations, rather than every cell in the grids. Back-to-back timing repeats give log-decode-time standard deviations of 1.47 [0.83, 5.46] % on eager (four runs) and 0.28 [0.15, 1.78] % on captured (three runs), with chi-square intervals. Across item slices the corresponding spreads are 4.7 [3.3, 5.9] % and 5.6 [4.8, 6.4] %, with intervals over model–task clusters. The eager intervals overlap; the captured difference is clearer.

The reference margin is the maximum regret over 18 cases that choose on one replicate and evaluate on the other two. Its decode value, 1.050 [1.023, 1.191], is set by captured 3B chosen on replicate 1. The five largest case regrets are 1.050, 1.043, 1.027, 1.027 and 1.024. A 90th-percentile margin is 1.032 [1.004, 1.060]. These are descriptive statistics of these cases, not future-item guarantees.

##### Relation to equivalence testing and decision thresholds.

In the language of ranking and selection, $\phi$ is an indifference zone (Bechhofer, 1954): configurations whose speedup is within a factor $\phi$ of the best are treated as interchangeable, and a rule succeeds when its choice lies in that zone. The regret $R$ is the loss function, and a choice within $\phi$ is $\log\phi$-optimal on the log-time scale. We set $\phi$ from the data rather than from a cost model because the loss a deployment can tolerate depends on the deployment; the value 1.050 is what exhaustive search itself lost on held-out replicates, so no rule is held to a stricter standard than the oracle. We do not run an equivalence test in the sense of two one-sided tests (Schuirmann, 1987): with three replicates per context such a test would have little power, the regret statistic involves a selected configuration and an estimated optimum, and $\phi$ is itself set from the evaluation cases, so we do not describe any configuration as equivalent to the best. The outlines in Figure 3 are descriptive: they mark rules whose entire bootstrap sensitivity interval exceeds $\phi$, and they are not a calibrated hypothesis test. Reporting results at fixed margins of 2, 5 and 10 % (Appendix F) and at the leave-one-case-out margin shows how the counts move with the threshold a reader prefers. Because the margin is the maximum over the same 18 cases, a leave-one-case-out margin (the maximum over the other 17) is 1.043 for the case that set it and 1.050 otherwise; under it exhaustive search, forward selection and backward elimination are within the margin in 17 of 18 cases instead of 18, and faster-alone remains at 6 of 18. At the decode margin’s lower endpoint, point estimate and upper endpoint, regions contain respectively 1–4, 2–8 and 3–11 configurations. The full stack enters only at the upper endpoint, on bridge 0.5B and captured 0.5B. Fixed-batch and other-metric margins are in Table A4.

Table A4: Reference margins $\phi$ (task bootstrap) and 90th-percentile margins, over all 32 configurations and within each batch size (point only for the latter; the per-batch rows are used in Section 4.3). On decode the Batch-8 margin equals the margin over all 32 because in all 18 cases both the choice and the best lie at Batch 8.

|         | decode per token     |                      | end to end per query |                      | end to end per token |                      |
| ------- | -------------------- | -------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| space   | $\phi$               | 90th pct.            | $\phi$               | 90th pct.            | $\phi$               | 90th pct.            |
| all 32  | 1.050 [1.023, 1.191] | 1.032 [1.004, 1.060] | 1.059 [1.048, 1.218] | 1.029 [1.020, 1.070] | 1.098 [1.045, 1.241] | 1.026 [1.013, 1.105] |
| Batch 1 | 1.035 [1.000, 1.102] | 1.019                | 1.052 [1.044, 1.114] | 1.019                | –                    | –                    |
| Batch 8 | 1.050 [1.023, 1.191] | 1.032                | 1.059 [1.047, 1.218] | 1.029                | –                    | –                    |

### C.3 Validity and Feasibility

CPU self-tests check greedy speculation, ragged batches, the cache budgets, compaction, static versus growing caches in fp32, scorers, stop rules and disjoint item slices. No configuration was excluded from the main grids: each grid contains every configuration–model–task–replicate row. The largest recorded peaks were 31.5 GiB on the 47.4 GiB RTX 6000 Ada and 28.9 GiB on the 93.1 GiB H100. Cache policies roughly halve the static buffer but leave peak memory at 0.92–1.02 of Batch alone, consistent with a prefill peak before cache reduction; that mechanism was not measured directly. Eager Int4 peak memory is not interpreted as a steady-state weight footprint.

### C.4 Loop and Prompt-Length Checks

On one RTX 6000 Ada, all 32 configurations, three models and six tasks were run on both static-buffer loops with 20 items each: 576 pairs, 1,152 runs, all with identical tokens. The contrast therefore changes graph capture without changing outputs, static-cache layout or verification width. Intervals enumerate the 27 ordered resamples of the three tasks. Captured-to-eager ratios of averaged per-step effects are 0.55–0.78 for Batch, 0.74–0.95 for Spec and 1.19–2.06 for Int4. Per-step levels are not per-token speedups. Multiplying the 100-item grid’s decode time by the 20-item eager/captured step-time ratio constructs an estimated eager grid. On captured-grid 7B tasks its faster-alone regret is 1.97 [1.75, 2.23], versus 2.04 [1.78, 2.38] captured. The other five model–task-set cases range from 1.00 to 1.37; this is not a fully measured alternative grid.

The prompt-length run repeats all 32 eager 3B HotpotQA configurations over three replicates with more passages: mean length 7,945 versus 1,420 tokens, 96 rows. Each item’s existing passages are retained; additional passages come from validation items 1,000–1,199. Donor order and the final paragraph order are shuffled with seed $20260922+1000r+i$, where $r$ is replicate and $i$ the within-slice item index. Whole donor paragraphs are added while the prompt fits the 8,000-token target. GPU, loop, model and dataset are fixed, but prompt content and output length also change. The long/short ratio of averaged decode effects at Batch 8 is 1.21 [1.14, 1.29] for Evict and 1.16 [1.09, 1.24] for Window; at Batch 1 it is 1.01 [0.99, 1.03] and 1.03 [1.02, 1.05]. Intervals resample the two sets of replicate rows independently.

### C.5 Static-Batch Accounting

Decode time per token charges every row of a static batch until the batch’s longest sequence ends. _Live decode_ removes the share of row-steps spent on rows that had already finished: it is the time per token if every finished slot were refilled with live work at the same step cost, a refill counterfactual and not a bound. The _accounting factor_ of a term is its value on decode divided by its value on live decode; below 1 means that charging finished rows makes the interaction look worse than its step cost. Charging finished rows explains most of the averaged Spec $\times$ Batch term on the 0.5B and less on the 7B: on the eager 0.5B it goes from 0.79 [0.78, 0.80] on decode to 0.97 [0.97, 0.98] on live decode (accounting factor 0.81 [0.80, 0.82]), on the captured 7B from 0.65 [0.63, 0.66] to 0.72 [0.70, 0.73] (0.90 [0.90, 0.91]). Spec ends sequences at uneven steps: at Batch 8 on the captured 0.5B it raises the finished share of slot-steps from 0.21 [0.20, 0.23] to 0.36 [0.35, 0.36].

### C.6 Speculation and Output Changes

Spec and Batch preserve greedy output in exact arithmetic but change matrix shapes and rounding in bf16. On captured-grid item pairs, Spec changes 44.0 [43.1, 45.0] % of texts and Batch with Spec off changes 55.4 [54.3, 56.4] %. Mean score change over divergent Spec pairs is $-0.0005$ [$-0.0031$, 0.0021]. A check of eight GSM8K (long) items per model at Batch 8 recomputed each verification position one position wide on the same cache. The bf16 9-wide and 1-wide forwards disagreed at four used positions on 0.5B and two on 7B, at near-tied logits. On 0.5B in fp32, all eight Spec-on texts matched Spec off. These small checks support a numerical explanation; they do not trace every grid-wide divergence.

### C.7 The Attention-Path Check

The eager, bridge and captured grids use PyTorch’s scaled-dot-product attention, which copies keys and values for every query head (the copying path); the H100 grid uses the native grouped-query path. The check runs 8 Qasper items on the RTX 6000 Ada, 18 cells on the 0.5B and 10 on the 7B (Evict and Window switched together; Int4 off except two cells per model), each on both paths and both loops, once. Outputs are identical on the two paths on every item of every cell, on both loops, and the largest logit difference in eight one-step checks at 2,000 live slots is 0. The native path runs the 7B bf16 Batch-8 step 3.91 times faster than the copying path with Evict and Window off and 2.72 times with them on; at Batch 1 the gain is 1.12. On the 0.5B the gain at Batch 8 is 1.32–1.67 in bf16 and at Batch 1 the paths are within 8 %.

### C.8 The Stop-Rule Rerun

The prompts are raw few-shot completions, so an instruct model rarely emits an end-of-sequence token; every grid stops a sequence at the first blank line after content, or at the output cap. The stop-rule rerun repeats the eager grid’s GSM8K and HotpotQA rows (same GPU, loop, models, items and replicates; 576 rows) with task stop rules: after the answer line on GSM8K and at the first newline on HotpotQA. Only the stopping rule changes, but output length moves in both directions: on the 7B from 103.8 to 144.6 tokens per GSM8K item and from 34.0 to 10.5 per HotpotQA item; per-query time follows (the 3B GSM8K runs at 0.33 [0.33, 0.33] of the eager grid’s per-query speed, the 7B HotpotQA at 1.58 [1.55, 1.62]), while item scores are identical in 77 to 96 of 96 rows per model and task. The rule moves the Batch terms: on the 7B Batch goes from 4.00 [3.95, 4.05] to 2.94 [2.90, 2.99] and Int4 $\times$ Batch from 0.68 [0.67, 0.70] to 1.01 [0.98, 1.04] on decode.

##### GSM8K scoring.

The GSM8K scorer reads a completion only up to its first blank line and takes the `####` answer in it, or else its last number. A model that separates reasoning steps with blank lines is scored on a block that may not hold its answer, and the grids’ blank-line stop ends generation there. Rescoring the stop-rule rerun, whose generations continue past blank lines, with the final `####` or boxed answer taken wherever it appears changes all-off accuracy from 0.337 to 0.337 (0.5B), 0.197 to 0.703 (3B) and 0.760 to 0.860 (7B); the Int4 main effect from $-$0.218 to $-$0.218, $-$0.048 to $-$0.071 and $-$0.147 to $-$0.046; and the number of 7B configurations more than 0.05 below all off from 20 to 0. In the main grids an answer line appears in 13 % (Int4 off) and 11 % (on) of bridge 3B GSM8K outputs, and in 71 % and 47 % on the captured 3B, so GSM8K scores, and the quality filters and replay built on them, partly measure answer layout. They cannot be rescored, because generation stopped at the blank line; this sensitivity analysis is post hoc.

### C.9 Clock Sensitivity

Clocks were not locked. One-second logs cover 571 of 864 captured rows (none of 0.5B, 283 of 3B and all 288 of 7B), every bridge row and every H100 row; there is no RTX 4090 log. A row’s clock is the median within its prefill, capture and decode window. The end-of-row field does not represent the working clock. Batch-on/off clock ratios are 0.54 [0.53, 0.55] on captured 3B, 0.64 [0.62, 0.66] on captured 7B and 0.70 [0.66, 0.73] on H100. Thus measured speedups include clock behavior.

Sensitivity checks use no adjustment, a within-cell log-time/log-clock slope, or a slope of $-1$. The fitted slopes are $-0.43$ [$-0.51$, $-0.36$] on 3B and $-0.24$ [$-0.28$, $-0.20$] on 7B; because replicates change items, these are associations, not measured clock responses. The $-1$ scenario scales time in proportion to the observed clock relative to a common reference; it assumes inverse-frequency scaling and can over-correct memory-bound work. On captured 7B it changes the best to Evict+Int4+Batch, while the original best remains within the margin. On bridge 0.5B the new winner lies outside the original region, and on bridge 3B forward-selection regret rises to 1.69. Clock sensitivity can therefore change choices as well as interaction magnitudes. Appendix E directly repeats the central width comparison on a card that passes the throttle checks.

## Appendix D Selection, Mechanisms and Transfer

### D.1 Competitive Configurations and Selection Rules

Table A5 lists the decode near-best sets. These are descriptive regions defined by a margin, not confidence sets for the optimum. Region overlap does not imply that a source’s point-best transfers.

Table A5: Near-best regions per context, decode time per token. Members: the configurations within the reference margin $\phi=1.050$ of the best, fastest first, written by initials (S Spec, E Evict, W Window, I Int4, B Batch; here initials name a configuration, EIB = Evict+Int4+Batch). Region size at the lower end, the point and the upper end of the margin’s interval (margin held fixed in each column). Full stack: rank among the 32 (1 = fastest) and decode regret. Last column: end-to-end-per-query region size at that metric’s margin, 1.059. Primary bootstrap intervals.

|            |                                        | decode region size at $\phi$ |              |                   | full stack, decode |                      | e2e/query |
| ---------- | -------------------------------------- | ---------------------------- | ------------ | ----------------- | ------------------ | -------------------- | --------- |
| model      | decode region members                  | $\phi$ low 1.023             | $\phi$ 1.050 | $\phi$ high 1.191 | rank               | regret               | size      |
| _eager_    |                                        |                              |              |                   |                    |                      |           |
| 0.5B       | SB; SWB                                | 1 [1, 2]                     | 2 [2, 2]     | 6 [5, 6]          | 11 [9, 12]         | 1.498 [1.453, 1.540] | 1 [1, 2]  |
| 3B         | SB; SEB; SEWB                          | 1 [1, 3]                     | 3 [1, 4]     | 4 [4, 7]          | 11 [9, 12]         | 1.706 [1.618, 1.806] | 3 [3, 4]  |
| 7B         | SEB; SEWB; SWB                         | 3 [1, 3]                     | 3 [2, 4]     | 6 [6, 7]          | 13 [13, 15]        | 2.422 [2.344, 2.513] | 3 [3, 6]  |
| _bridge_   |                                        |                              |              |                   |                    |                      |           |
| 0.5B       | EIB; SEB; EWIB                         | 1 [1, 2]                     | 3 [1, 3]     | 11 [5, 12]        | 11 [3, 13]         | 1.177 [1.066, 1.468] | 2 [1, 5]  |
| 3B         | EIB; WIB; EWIB                         | 1 [1, 3]                     | 3 [1, 3]     | 3 [3, 3]          | 15 [14, 22]        | 2.492 [2.139, 3.058] | 5 [3, 5]  |
| 7B         | EIB; EWIB; WIB                         | 1 [1, 3]                     | 3 [2, 3]     | 6 [3, 6]          | 21 [19, 25]        | 3.808 [3.636, 4.963] | 3 [2, 3]  |
| _captured_ |                                        |                              |              |                   |                    |                      |           |
| 0.5B       | SWB; SEB; SEWB                         | 2 [1, 3]                     | 3 [2, 3]     | 8 [5, 10]         | 5 [4, 9]           | 1.155 [1.107, 1.209] | 3 [3, 3]  |
| 3B         | SWB; SEWB; SEB; WB; EWB; EB; EIB; EWIB | 3 [1, 6]                     | 8 [2, 9]     | 9 [9, 9]          | 13 [13, 15]        | 1.398 [1.351, 1.483] | 6 [4, 6]  |
| 7B         | EWIB; EIB                              | 1 [1, 3]                     | 2 [1, 3]     | 4 [3, 6]          | 18 [17, 21]        | 2.042 [1.947, 2.143] | 4 [1, 5]  |
| _H100_     |                                        |                              |              |                   |                    |                      |           |
| 7B         | EB; EWB; WB; SEB; SEWB                 | 4 [1, 5]                     | 5 [2, 6]     | 9 [5, 9]          | 13 [13, 14]        | 1.770 [1.632, 2.114] | 6 [6, 7]  |

##### Rules and acquisition counts.

Faster-alone measures all off and the five singles, then enables every individually helpful factor. Forward selection tests all one-factor additions to its current configuration and takes the fastest improvement; backward elimination starts from the full stack and tests removals instead. Both stop when no move improves speed. Rejected moves count, and previously measured configurations are reused. Fixed-order search tests each factor once, retaining it if faster: Spec first uses Spec, Evict, Window, Int4, Batch; Batch first reverses that order. The best of 16 shallow configurations measures all settings with at most two factors on. The mains + pairs model fits a log-linear model to those same 16 settings and chooses among all 32 predictions. Best of half, all off in it, measures the 16 configurations whose $\pm 1$ factor codes multiply to $-1$ and returns the fastest; this defines the additional row in Figure 3. Random search draws uniformly without replacement and returns the fastest; its expected regret is exact conditional on the measured speedups. Counts exclude later validation, which is reported separately in Appendix F.

Table A6: Selection rules and random search by measurement count, decode time per token. “Measured”: distinct configurations read (range over contexts). In sample, ten contexts: median and maximum regret, contexts whose choice is in the near-best region (for random search, the expected number; then at the 90th-percentile margin, 1.032), and contexts in which the rule is worse than random (for the full stack, against one configuration drawn at random). Out of replicate, the 18 cases of the eager and captured grids: median and maximum regret. Intervals: primary bootstrap in sample, task bootstrap out of replicate. End to end per query: Table A7.

| _in sample, 10 contexts_     |          |                      |                      |                |                       |                   |
| ---------------------------- | -------- | -------------------- | -------------------- | -------------- | --------------------- | ----------------- |
| rule                         | measured | median regret        | max regret           | in region      | in region (90th pct.) | worse than random |
| full stack                   | 1        | 1.738 [1.649, 1.883] | 3.808 [3.636, 4.963] | 0 [0, 0]       | 0                     | 2 [1, 3]          |
| faster alone                 | 6        | 1.288 [1.254, 1.440] | 3.808 [3.636, 4.963] | 2 [1, 3]       | 2                     | 7 [5, 7]          |
| fixed order, Spec first      | 6        | 1.185 [1.128, 1.277] | 2.627 [2.083, 4.010] | 3 [2, 4]       | 3                     | 6 [4, 6]          |
| fixed order, Batch first     | 6        | 1.023 [1.000, 1.028] | 1.087 [1.034, 1.427] | 9 [7, 10]      | 8                     | 0 [0, 1]          |
| forward selection            | 13–16    | 1.000 [1.000, 1.003] | 1.016 [1.000, 1.071] | 10 [9, 10]     | 10                    | 0 [0, 2]          |
| backward elimination         | 10–15    | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.055] | 10 [9, 10]     | 10                    | 0 [0, 1]          |
| best of 16 shallow           | 16       | 1.081 [1.037, 1.117] | 1.427 [1.359, 1.607] | 4 [3, 5]       | 4                     | 7 [5, 8]          |
| mains + pairs model          | 16       | 1.025 [1.010, 1.042] | 1.398 [1.351, 1.483] | 7 [5, 8]       | 6                     | 4 [3, 5]          |
| measure all 32               | 32       | 1.000                | 1.000                | 10             | 10                    | –                 |
| random search, $k=6$         | 6        | 1.198 [1.166, 1.211] | 1.321 [1.240, 1.469] | 5.1 [3.9, 5.1] | –                     | –                 |
| random search, $k=10$        | 10       | 1.073 [1.061, 1.080] | 1.156 [1.120, 1.228] | 7.0 [5.8, 7.1] | –                     | –                 |
| random search, $k=16$        | 16       | 1.027 [1.021, 1.034] | 1.057 [1.045, 1.089] | 8.8 [7.7, 8.9] | –                     | –                 |
| _out of replicate, 18 cases_ |          |                      |                      |                |                       |                   |
| rule                         | measured | median regret        | max regret           |                |                       |                   |
| full stack                   | 1        | 1.600 [1.527, 1.752] | 2.444 [2.164, 3.242] |                |                       |                   |
| faster alone                 | 6        | 1.139 [1.043, 1.268] | 2.084 [1.742, 2.571] |                |                       |                   |
| fixed order, Spec first      | 6        | 1.159 [1.030, 1.247] | 1.718 [1.427, 2.149] |                |                       |                   |
| fixed order, Batch first     | 6        | 1.023 [1.000, 1.025] | 1.104 [1.032, 1.191] |                |                       |                   |
| forward selection            | 13–16    | 1.000 [1.000, 1.019] | 1.050 [1.036, 1.191] |                |                       |                   |
| backward elimination         | 10–15    | 1.000 [1.000, 1.014] | 1.050 [1.027, 1.191] |                |                       |                   |
| best of 16 shallow           | 16       | 1.055 [1.009, 1.143] | 1.262 [1.213, 1.518] |                |                       |                   |
| mains + pairs model          | 16       | 1.004 [1.000, 1.043] | 1.449 [1.383, 1.855] |                |                       |                   |
| measure all 32               | 32       | 1.000 [1.000, 1.012] | 1.050 [1.023, 1.191] |                |                       |                   |
| random search, $k=6$         | 6        | 1.201 [1.164, 1.232] | 1.251 [1.219, 1.394] |                |                       |                   |
| random search, $k=10$        | 10       | 1.071 [1.058, 1.092] | 1.101 [1.089, 1.176] |                |                       |                   |
| random search, $k=16$        | 16       | 1.033 [1.024, 1.041] | 1.051 [1.041, 1.119] |                |                       |                   |

Table A7: Selection rules and random search by measurement count, end-to-end time per query (counterpart of Table A6, without its 90th-percentile column and with fewer rows; the columns kept are defined there). Regrets have three decimals for comparison with the margin, 1.059. Intervals: primary bootstrap in sample, task bootstrap out of replicate.

| _in sample, 10 contexts_     |          |                      |                      |                |                   |
| ---------------------------- | -------- | -------------------- | -------------------- | -------------- | ----------------- |
| rule                         | measured | median regret        | max regret           | in region      | worse than random |
| full stack                   | 1        | 2.202 [2.159, 2.273] | 3.822 [3.742, 4.360] | 0 [0, 0]       | 5 [4, 5]          |
| faster alone                 | 6        | 1.026 [1.016, 1.056] | 3.600 [1.520, 4.157] | 6 [5, 9]       | 3 [1, 3]          |
| fixed order, Batch first     | 6        | 1.000 [1.000, 1.012] | 1.074 [1.021, 1.219] | 9 [8, 10]      | 0 [0, 1]          |
| forward selection            | 13–15    | 1.000 [1.000, 1.000] | 1.011 [1.000, 1.049] | 10 [10, 10]    | 1 [0, 2]          |
| backward elimination         | 13–15    | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.021] | 10 [10, 10]    | 0 [0, 0]          |
| mains + pairs model          | 16       | 1.001 [1.000, 1.027] | 1.109 [1.046, 1.339] | 8 [7, 10]      | 3 [2, 6]          |
| random search, $k=16$        | 16       | 1.020 [1.016, 1.025] | 1.047 [1.037, 1.057] | 8.7 [8.3, 9.3] | –                 |
| _out of replicate, 18 cases_ |          |                      |                      |                |                   |
| rule                         | measured | median regret        | max regret           |                |                   |
| full stack                   | 1        | 2.219 [2.017, 2.553] | 3.859 [3.349, 4.974] |                |                   |
| faster alone                 | 6        | 1.026 [1.009, 1.047] | 1.081 [1.064, 1.151] |                |                   |
| fixed order, Batch first     | 6        | 1.002 [1.000, 1.024] | 1.086 [1.066, 1.224] |                |                   |
| forward selection            | 13–15    | 1.005 [1.000, 1.014] | 1.059 [1.048, 1.307] |                |                   |
| backward elimination         | 13–15    | 1.000 [1.000, 1.012] | 1.059 [1.057, 1.234] |                |                   |
| mains + pairs model          | 16       | 1.002 [1.000, 1.031] | 1.082 [1.033, 1.226] |                |                   |
| random search, $k=16$        | 16       | 1.023 [1.021, 1.036] | 1.070 [1.067, 1.161] |                |                   |

##### Fixed-order and fixed-batch comparisons.

Across all 120 orders, placing Batch first reaches the decode region in 8–10 contexts, whereas placing it last reaches 2–4. This is an in-sample comparison, not a universal ordering prescription. Within a fixed batch size, the four other factors are tested relative to that batch’s baseline and each subspace uses its own margin (Table A4). Table A8 gives the core rules. At Batch 8 on captured 7B, faster-alone regret is 2.042 [1.000, 2.135]: Spec’s effect given Batch is only 1.03, so the bootstrap sometimes excludes it. In held-out cases the rule’s median regret is 1.036 versus 1.090 for five-configuration random search at Batch 1, and 1.024 versus 1.062 at Batch 8.

Table A8: Selection with the batch size held fixed, decode time per token: the 16 configurations of Spec, Evict, Window and Int4 at Batch 1 and at Batch 8. Regret is against the best at that batch size; “in region” uses that subspace’s own margin (Table A4). Maximum regret over the ten contexts, count of contexts in the region, count of contexts worse than random search at equal measurement count, and out-of-replicate maximum over the 18 cases (point estimate). “Measured”: range over contexts. Intervals: primary bootstrap.

| rule                 | measured | max regret           | in region      | worse than random | out-of-replicate max |
| -------------------- | -------- | -------------------- | -------------- | ----------------- | -------------------- |
| _within Batch 1_     |          |                      |                |                   |                      |
| faster alone         | 5        | 1.141 [1.094, 1.225] | 4 [1, 5]       | 3 [2, 5]          | 1.105                |
| forward selection    | 8–11     | 1.040 [1.016, 1.061] | 9 [8, 10]      | 2 [1, 3]          | 1.055                |
| backward elimination | 8–11     | 1.000 [1.000, 1.078] | 10 [8, 10]     | 0 [0, 2]          | 1.035                |
| random search, $k=5$ | 5        | 1.134 [1.121, 1.146] | 5.4 [4.8, 6.1] | –                 | 1.138                |
| random search, $k=8$ | 8        | 1.051 [1.046, 1.064] | 7.2 [6.7, 8.0] | –                 | 1.053                |
| _within Batch 8_     |          |                      |                |                   |                      |
| faster alone         | 5        | 2.042 [1.093, 2.410] | 8 [5, 9]       | 2 [1, 5]          | 2.084                |
| forward selection    | 8–11     | 1.016 [1.000, 1.071] | 10 [9, 10]     | 1 [0, 4]          | 1.050                |
| backward elimination | 8–11     | 1.000 [1.000, 1.055] | 10 [9, 10]     | 0 [0, 1]          | 1.050                |
| random search, $k=5$ | 5        | 1.141 [1.108, 1.208] | 7.2 [5.9, 7.3] | –                 | 1.092                |
| random search, $k=8$ | 8        | 1.051 [1.041, 1.084] | 8.9 [7.8, 9.0] | –                 | 1.049                |

### D.2 Mechanisms and the Eager-Loop Limitation

The cache policies have overlapping initial budgets, not identical token choices (Appendix C.1). On captured 7B, Evict given Window has decode effect 1.00 [0.98, 1.02]. Spec’s acceptance ranges from 0.080 on captured 3B GSM8K (long) to 0.401 on the 0.5B HotpotQA stop-rule rerun. Batch’s paired acceptance ratio is 0.984–1.009 across the ten contexts and the long-prompt run. Thus the observed Spec–Batch interaction is not explained by a large acceptance change.

Step profiles use Qwen2.5-7B, 8,000 live tokens with random keys and values, batches 1 and 8, and one or nine positions per sequence. Each profile is the median of 50 repetitions; instrumentation synchronization inflates the remaining-time category. On RTX 6000 Ada’s bf16 copying path, attention and cache work rise from 29 % of the step at Batch 1 to 64 % at Batch 8, including 32 percentage points of key/value copying. The native path’s share stays at 23 %. These profiles support the cache-cost interpretation, but the H100 grid changes GPU and kernel together with attention path.

On the eager grid, the cost account of Section 5.3 uses the RTX 6000 Ada kernel sweep because no RTX 4090 sweep was taken. It fits negative weight scales and predicts nonpositive step times for 36, 27 and 36 of 144 held-out rows on 0.5B, 3B and 7B. Its selection regret is 1.53–2.59. A simpler model, the median training step time separately for bf16 and Int4, gives held-out errors of 2.5 [2.3, 2.8] %, 1.9 [1.7, 2.2] % and 10.5 [9.9, 11.1] %, respectively. The implied constants are 0.92–0.96 ms per layer in bf16 and 1.41–1.49 ms in Int4. This is consistent with a launch-related floor; the same-GPU loop check in Appendix C.4 provides a separate comparison without changing outputs. Neither establishes a universal eager-loop cost model.

### D.3 Metrics and Transfer

Table A9 contrasts pooled effects on decode and end-to-end time. For the four decode winners containing Int4, end-to-end-per-query regrets are 1.473 [1.000, 1.820] on bridge 0.5B, 1.967 [1.419, 2.724] on bridge 3B, 2.472 [1.006, 2.733] on bridge 7B and 2.961 [2.855, 3.120] on captured 7B. Figure 5 shows the ranking disagreement.

Table A9: Averaged terms pooled per grid (geometric mean over the grid’s models), decode time per token (upper line) and end-to-end time per query (lower line). For main effects, below 1 = slower; for interaction terms, below 1 = less speedup than the component effects predict. Intervals: replicate bootstrap (eager, captured), task bootstrap (bridge, H100).

| term                | metric | eager             | bridge            | captured          | H100              |
| ------------------- | ------ | ----------------- | ----------------- | ----------------- | ----------------- |
| Spec                | decode | 1.22 [1.21, 1.23] | 0.86 [0.82, 0.91] | 1.06 [1.05, 1.06] | 0.91 [0.88, 0.97] |
|                     | e2e    | 1.20 [1.19, 1.20] | 0.98 [0.94, 1.01] | 1.07 [1.06, 1.07] | 1.00 [0.98, 1.01] |
| Evict               | decode | 1.00 [0.99, 1.00] | 1.10 [1.07, 1.12] | 1.21 [1.21, 1.22] | 1.14 [1.13, 1.15] |
|                     | e2e    | 1.01 [1.01, 1.01] | 1.04 [1.02, 1.07] | 1.09 [1.08, 1.09] | 1.07 [1.03, 1.11] |
| Window              | decode | 0.99 [0.99, 1.00] | 1.05 [1.04, 1.07] | 1.21 [1.21, 1.21] | 1.13 [1.09, 1.15] |
|                     | e2e    | 0.99 [0.99, 1.00] | 1.03 [1.01, 1.05] | 1.10 [1.09, 1.10] | 1.07 [1.04, 1.10] |
| Int4                | decode | 0.61 [0.61, 0.62] | 1.17 [1.11, 1.23] | 1.12 [1.11, 1.13] | 0.87 [0.83, 0.89] |
|                     | e2e    | 0.53 [0.53, 0.54] | 0.73 [0.63, 0.84] | 0.55 [0.55, 0.56] | 0.70 [0.66, 0.72] |
| Batch               | decode | 4.71 [4.67, 4.77] | 2.55 [2.20, 3.00] | 1.93 [1.91, 1.96] | 4.47 [3.79, 5.41] |
|                     | e2e    | 3.42 [3.38, 3.45] | 1.70 [1.45, 2.00] | 1.13 [1.12, 1.14] | 1.47 [1.11, 1.77] |
| Spec $\times$ Batch | decode | 0.82 [0.81, 0.82] | 0.60 [0.56, 0.65] | 0.74 [0.73, 0.74] | 0.76 [0.67, 0.87] |
|                     | e2e    | 0.84 [0.83, 0.85] | 0.80 [0.76, 0.84] | 0.89 [0.88, 0.90] | 0.92 [0.91, 0.94] |
| Int4 $\times$ Batch | decode | 0.88 [0.87, 0.90] | 0.52 [0.45, 0.56] | 0.62 [0.61, 0.63] | 0.71 [0.64, 0.75] |
|                     | e2e    | 0.69 [0.68, 0.70] | 0.45 [0.40, 0.50] | 0.70 [0.69, 0.71] | 0.68 [0.64, 0.72] |

Table A10 distinguishes source-only point-best selection from an oracle that chooses the best target performer among the source region’s members. Region overlap is symmetric; its ordered-pair counts are twice the unordered counts in the body. The eight of nine model-size pairs with overlapping decode regions become five at the margin’s lower endpoint and remain eight at its upper endpoint. Eager/bridge regions overlap in zero of three same-model pairs at the point margin and two at its upper endpoint. Bridge/captured regions overlap in three of three; captured/H100 7B do not overlap at the point. None of these cross-grid comparisons isolates a hardware effect.

Table A10: Decode near-best regions by what differs between contexts. Same-model pairs of contexts grouped by what differs between their grids, and all 90 ordered pairs (all models; “regions meet” is symmetric, so those counts are twice the unordered counts quoted in the body). Regrets are $S_{t}(\text{best}_{t})/S_{t}(\cdot)$, three decimals for comparison with the margins (decode 1.050, per query 1.059). Each cell is a point estimate (a count of pairs or a regret) with its primary bootstrap interval, regions recomputed per draw with the margin held fixed. The loop and prompt-length checks are described in Appendix C.4. The oracle member is selected using target performance among the source region’s members.

|                          | model size           | prompt length + tasks | GPU + int4 kernel + attention path | decode loop + GPU    | all 90               |
| ------------------------ | -------------------- | --------------------- | ---------------------------------- | -------------------- | -------------------- |
| ordered pairs            | 18                   | 6                     | 2                                  | 6                    | 90                   |
| _Decode_                 |                      |                       |                                    |                      |                      |
| regions meet             | 16 [8, 16]           | 6 [0, 6]              | 0 [0, 0]                           | 0 [0, 0]             | 56 [30, 58]          |
| oracle member, median    | 1.000 [1.000, 1.066] | 1.008 [1.000, 1.164]  | 1.160 [1.114, 1.233]               | 1.459 [1.171, 1.901] | 1.024 [1.022, 1.144] |
| oracle member, max       | 1.237 [1.205, 3.836] | 1.037 [1.027, 1.607]  | 1.189 [1.133, 1.260]               | 2.049 [1.948, 2.147] | 2.049 [1.975, 3.836] |
| point-best within margin | 12 [5, 12]           | 3 [0, 4]              | 0 [0, 0]                           | 0 [0, 0]             | 30 [17, 34]          |
| point-best, max          | 1.300 [1.251, 3.836] | 1.716 [1.277, 1.946]  | 1.228 [1.163, 1.341]               | 2.049 [1.980, 2.235] | 2.065 [2.049, 3.836] |
| _End to end per query_   |                      |                       |                                    |                      |                      |
| regions meet             | 16 [14, 18]          | 6 [4, 6]              | 2 [2, 2]                           | 2 [2, 6]             | 68 [60, 82]          |
| oracle member, median    | 1.000 [1.000, 1.009] | 1.000 [1.000, 1.013]  | 1.000 [1.000, 1.012]               | 1.061 [1.002, 1.080] | 1.005 [1.000, 1.010] |
| oracle member, max       | 1.189 [1.038, 1.246] | 1.010 [1.000, 1.100]  | 1.000 [1.000, 1.024]               | 1.180 [1.047, 1.243] | 1.389 [1.188, 1.472] |

### D.4 Cost Account: Inputs, Fitting and Held-Out Evaluation

The account in Section 5.3 is fitted separately per model and task on the 16 configurations with at most two factors on and tested on the other 16. It minimizes squared relative step-time error. Here $W$ is the sum of measured isolated weight-multiply times for one model forward at the configuration’s row count: batch size times one or nine positions. Sweeps cover row counts 1–128, with tinygemm on RTX 6000 Ada and gemlite on H100, and bf16 when Int4 is off. Each sweep entry is one measurement; its uncertainty is not propagated.

The cache feature is an approximation in decimal GB:

$$
\mathrm{KV}=\frac{4Lh_{\rm KV}d}{10^{9}}\left(\kappa\,\bar{n}_{\rm prompt}+\frac{\bar{n}_{\rm generated}}{2}\right),
$$

$$
\kappa=\begin{cases}0.5,&\text{Evict or Window on},\\
1,&\text{otherwise}.\end{cases}
$$

$L$ is layer count, $h_{\rm KV}$ the number of KV heads, $d$ head dimension, and the factor four accounts for keys and values at two bytes each. The bars denote per-item mean lengths in a measured row. This feature approximates cache traffic rather than exactly tracking each policy’s live slots. Held-out predictions use measured lengths, so the comparison is not a fully measurement-free configuration selector. The five fitted coefficients are the base time, Batch-8 offset, weight-time scale and two cache coefficients. Predicted step times are clipped below at $10^{-6}$ seconds.

Decode time per token divides predicted step time by predicted tokens per step. The latter is a log-linear fit with main effects, all pairs and replicate offsets on the same training rows. The comparison models fit log decode time directly: main effects alone, or main effects plus pairs, both with replicate offsets. The fitted main-effects baseline uses all 16 training configurations; it differs from the product of measured single-factor speedups in Appendix B.2. Figure A1 reports mean absolute relative error over 16 held-out configurations and three tasks. Intervals enumerate all 27 ordered task resamples.

Figure A1: Held-out error of the cost account against (a) the fitted main-effects model and the mains + pairs model, (b) two ablations. The error is the mean of $|T_{\text{pred}}/T_{\text{meas}}-1|$ in decode time per token, in per cent, over the 16 deep configurations and three tasks of each captured-loop context; 95 % task-bootstrap intervals.

Better timing predictions do not improve the number of choices inside the reference margin: both the account and the mains + pairs model reach five of seven contexts. The account’s misses are bridge 0.5B (regret 1.0501, against an unrounded margin of 1.0498) and H100 7B (1.0677). Replacing predicted with measured tokens per step puts its choice inside the region in all seven; that is an oracle diagnostic.

Reading $W$ at one row for every configuration raises held-out error to 15.6–32.5 % on the 3B and 7B contexts. Removing the cache-times-batch term raises error to 11.6–14.5 % on captured and 9.0–17.6 % on bridge, but changes H100 little (4.8 versus 4.7 %). Removing the per-sequence cache term changes error by at most 0.6 percentage points. Fitted coefficients describe effective costs; negative offsets and cache coefficients preclude a direct physical interpretation.

### D.5 Int4 on the Study’s Loop: Kernel Sweeps and the Kernel Swap

Int4’s per-step gain depends on the rows per weight multiply (Section 3.1). Paired cells run each int4 configuration of the 7B at Batch 8 (Evict and Window off, Spec off and on) next to its bf16 counterpart: on the H100 with both kernels (tinygemm and gemlite, the same round-to-nearest codes), on the RTX 6000 Ada with gemlite; the captured grid supplies the RTX 6000 Ada tinygemm values. Int4’s decode speedup at 72 rows is below its speedup at 8 under every kernel and GPU measured: on the RTX 6000 Ada 1.06 [1.03, 1.09] to 0.93 [0.91, 0.94] with gemlite and, on the captured grid, 1.22 [1.17, 1.27] to 0.79 [0.74, 0.85] with tinygemm. The Spec $\times$ Int4 term at Batch 8 (all-off definition) is lower with tinygemm than with gemlite (Table A11). Figure A2 places these measurements alongside the isolated kernel sweeps and engine results.

Table A11: Spec on the captured loop with and without Int4 (7B, Evict and Window off, decode): Spec alone (bf16 / bf16+Spec), Spec with Int4 (int4 / int4+Spec) and the Spec $\times$ Int4 term at that batch (all-off definition). Intervals: the engine check’s 10,000-draw bootstrap. Selection’s primary intervals for these cells can differ in the third digit (Section 3.3).

| GPU          | measurement                       | kernel   | batch | Spec alone (bf16) | Spec with Int4    | Spec $\times$ Int4 term |
| ------------ | --------------------------------- | -------- | ----- | ----------------- | ----------------- | ----------------------- |
| RTX 6000 Ada | paired cells                      | gemlite  | 8     | 1.05 [1.04, 1.07] | 0.92 [0.91, 0.94] | 0.88 [0.86, 0.89]       |
| H100         | paired cells                      | tinygemm | 8     | 1.08 [1.08, 1.09] | 0.72 [0.71, 0.72] | 0.66 [0.65, 0.67]       |
| H100         | paired cells                      | gemlite  | 8     | 1.08 [1.08, 1.09] | 0.97 [0.95, 0.99] | 0.89 [0.88, 0.91]       |
| H100         | H100 grid (Evict, Window off)     | gemlite  | 1     | 1.15 [1.12, 1.20] | 1.02 [0.97, 1.10] | 0.88 [0.87, 0.91]       |
| H100         | H100 grid (Evict, Window off)     | gemlite  | 8     | 0.95 [0.90, 1.06] | 0.70 [0.66, 0.78] | 0.73 [0.73, 0.74]       |
| RTX 6000 Ada | captured grid (Evict, Window off) | tinygemm | 1     | 1.23 [1.21, 1.25] | 1.08 [1.04, 1.11] | 0.88 [0.84, 0.91]       |
| RTX 6000 Ada | captured grid (Evict, Window off) | tinygemm | 8     | 1.03 [0.98, 1.08] | 0.66 [0.63, 0.70] | 0.65 [0.61, 0.68]       |

Figure A2: Int4 decode speedup over bf16 (log scale; above 1 = int4 faster) against rows per weight multiply (log scale), Qwen2.5-7B, one panel per GPU. Study-loop settings (paired cells, captured grid, H100 grid) at exact row counts and engine settings at their measured mean rows, with 95 % bootstrap intervals; engine markers are filled grey with Spec on and open with Spec off, and their horizontal bar spans $\pm 1$ standard deviation of the measured rows per multiply; the isolated kernel sweep at the same rows as small grey markers. Loop and engine differ in kernel, checkpoint, attention path, scheduler and step, so the panel is a view of scope, not a like-for-like comparison.

### D.6 Serving-Engine Checks

Table A12: The engine check: does “drop Spec when Int4 and Batch are on” hold in vLLM 0.11? Spec with Int4 = int4 time without Spec / int4 time with Spec at the same batch size, draft length 8 (below 1: drop Spec). One row per (GPU, model, kernel, batch); reps = number of replicates used and their indices. On the H100 7B at batch size 8, replicate 0 ran in a separate run whose decode time also counts the final batch of 4, while replicates 1–2 count only full batches, so replicates 1–2 are used; replicate 0 alone gives 0.85 [0.73, 0.93] (Marlin) and 0.92 [0.87, 0.96] (Machete), the same verdict. Decode is per generated token, end to end per token; long-prompt tasks. Verdict from the decode interval: drop Spec, the interval lies below 1; reaches 1, the point is below 1 and the upper end is 1.00; spans 1, the interval has 1 inside; Spec helps, the interval lies above 1. Intervals: 10,000-draw bootstrap over replicates within task, or over tasks where there is one replicate.

| GPU          | model    | weights / kernel            | batch | reps    | decode            | e2e/token         | verdict (decode) |
| ------------ | -------- | --------------------------- | ----- | ------- | ----------------- | ----------------- | ---------------- |
| RTX 6000 Ada | 0.5B     | AWQ / Marlin                | 8     | 3 (0–2) | 0.78 [0.76, 0.79] | 0.88 [0.87, 0.89] | drop Spec        |
|              | 3B       | AWQ / Marlin                | 8     | 3 (0–2) | 0.72 [0.71, 0.73] | 0.92 [0.91, 0.93] | drop Spec        |
|              | 7B       | AWQ / Marlin                | 8     | 3 (0–2) | 0.73 [0.71, 0.74] | 0.93 [0.92, 0.94] | drop Spec        |
| H100         | 7B       | AWQ / Marlin                | 8     | 2 (1–2) | 0.87 [0.85, 0.89] | 0.98 [0.96, 0.99] | drop Spec        |
|              |          |                             | 16    | 3 (0–2) | 0.82 [0.81, 0.83] | 0.98 [0.98, 0.99] | drop Spec        |
|              |          |                             | 32    | 3 (0–2) | 0.79 [0.79, 0.80] | 0.98 [0.97, 0.99] | drop Spec        |
|              | 7B       | GPTQ / Machete              | 8     | 2 (1–2) | 0.91 [0.88, 0.94] | 0.99 [0.98, 1.00] | drop Spec        |
|              |          |                             | 16    | 3 (0–2) | 0.92 [0.90, 0.94] | 0.99 [0.99, 0.99] | drop Spec        |
|              |          |                             | 32    | 3 (0–2) | 0.91 [0.91, 0.92] | 0.99 [0.99, 1.00] | drop Spec        |
|              | 7B       | GPTQ / Marlin               | 8     | 1 (0)   | 0.83 [0.80, 0.88] | 0.97 [0.96, 0.98] | drop Spec        |
|              | 14B      | AWQ / Marlin                | 8     | 1 (0)   | 0.97 [0.95, 1.00] | 0.99 [0.98, 1.00] | reaches 1        |
|              |          |                             | 16    | 1 (0)   | 0.95 [0.89, 0.98] | 0.99 [0.97, 1.00] | drop Spec        |
|              |          |                             | 24    | 1 (0)   | 0.94 [0.85, 1.00] | 1.00 [0.98, 1.00] | reaches 1        |
| H100         | Llama-8B | AWQ / Marlin                | 8     | 1 (0)   | 0.99 [0.97, 1.02] | 1.00 [1.00, 1.00] | spans 1          |
|              | Llama-8B | W4A16 (act order) / Machete | 8     | 1 (0)   | 1.06 [1.03, 1.10] | 1.02 [1.01, 1.03] | Spec helps       |

The engine check runs Spec, Int4 and Batch inside vLLM 0.11 with calibrated int4 checkpoints on the Marlin and Machete kernels (Wilkinson, 2024; Frantar et al., 2025), a $2^{3}$ design in Spec $\times$ Int4 $\times$ Batch with vLLM’s n-gram speculation: Qwen2.5-0.5B, 3B and 7B on the RTX 6000 Ada; Qwen2.5-7B, Qwen2.5-14B and Llama-3.1-8B-Instruct (Llama Team, AI @ Meta, 2024) on the H100; the three long-prompt tasks; Batch is a static batch of that many concurrent requests. Evict and Window do not exist in the engine. The 24 rows of the 14B GPTQ checkpoint on Machete are excluded before any summary: its mean task scores were 0.045 on GSM8K, 0.063 on Qasper and 0.086 on GovReport against 0.910, 0.286 and 0.137 for the same model in bf16, across every batch and Spec setting, so the arm did not produce usable completions. Whether the checkpoint, the quantiser or the kernel path is responsible was not diagnosed; the rows remain in the released data. Spec drafts 8 tokens (4 and 7 in a draft-length check of the H100 7B and 14B at batch size 8). Every request of a static batch is submitted at once, with prefix caching off. On the RTX 6000 Ada the 0.5B, 3B and 7B run at batch sizes 1 and 8 with replicates 0–2. On the H100 the 7B runs at batch sizes 1, 8, 16 and 32, the 14B at 1, 8, 16 and 24, and Llama-3.1-8B at 1 and 8. The H100 7B has replicates 0–2 in bf16, AWQ on Marlin and GPTQ on Machete at 8, 16 and 32 (Spec off and with 8 drafted tokens); its GPTQ-on-Marlin cells, its draft-length cells and every other H100 cell have replicate 0 only. In the engine, decode time runs from the point at which every request of a batch holds its first token, and that token is counted as generated; in the study’s loop it runs from the end of prompt processing. The engine’s token count therefore includes each request’s first token, generated before the timed span. Removing it changes a row by 1–3 % and the Spec-off to Spec-on ratio by at most 0.05 % in the 162 static pairs at batch sizes up to 8; at 16 and 32 the requests prefilled first also decode a few tokens before the mark, and these are counted too.

##### Checkpoints.

Qwen dense models are `Qwen/Qwen2.5-{0.5B,3B,7B,14B}-Instruct`; their activation-aware weight quantization (AWQ) checkpoints append `-AWQ`. The 7B and 14B GPTQ checkpoints append `-GPTQ-Int4`. The Llama dense comparator is `unsloth/Llama-3.1-8B-Instruct`; its quantized checkpoints are `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` and `RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w4a16`. W4A16 denotes four-bit weights and 16-bit activations; the latter Llama checkpoint uses activation ordering, which permutes activation columns during quantized multiplication. These public calibrated checkpoints differ from the main grids’ round-to-nearest quantization, so cross-runtime comparisons do not hold quantized weights fixed.

On RTX 6000 Ada 7B at Batch 8, Spec alone already has effect 0.89 [0.87, 0.90], so the engine does not reproduce the study loop’s fixed-batch reversal. The engine drafts only on a lookup match; at draft length eight its mean rows per multiply are 17.7, 31.7 and 55.5 at batch sizes 8, 16 and 32. This is consistent with lower verification work, but does not isolate its contribution because kernels, checkpoints and runtime also differ. Without Spec, AWQ/Marlin on RTX 6000 Ada 7B at Batch 8 gives prefill speedup 1.24 [1.23, 1.25] and end-to-end-per-token speedup 1.37 [1.35, 1.40]. On H100 7B at batches 8–32, prefill speedup is 0.56–0.57 and end-to-end speedup 0.61–0.70. The two engine environments differ, so these are context comparisons.

##### Selection rules on the engine’s own space.

Each (GPU, model, int4 checkpoint) of the engine check holds eight configurations: Spec off or on, bf16 or int4, batch size 1 or 8. Table A13 scores three rules on them as Section 4.2 does on the 32. On decode, the faster-alone rule picks the full stack in 8 of the 9 cases (on the RTX 6000 Ada 0.5B Spec is not faster alone), with an interval above 1 in five, all Qwen 3B or 7B; backward elimination finds the best in all nine. With the batch size fixed at 8 and Spec and Int4 each tested alone there, the rule drops Spec on the RTX 6000 Ada (regret 1.00) and keeps it on the H100, at regrets whose intervals reach 1. End to end per token, the rule picks the full stack in 7 of 9 cases, at regret 1.01 to 1.55; the best there is Int4+Batch on the RTX 6000 Ada and Spec+Batch on the H100, where Int4 loses prefill. The engine comparison uses eight configurations rather than the study loop’s 32 and does not isolate the cause of the difference in regret.

Table A13: Selection rules on the engine’s eight configurations (Spec, Int4, batch size 1 or 8), decode time per token. Regret = best of the 8 / chosen. Faster alone: every technique faster than all off with the other two off. Last column: within batch size 8, Spec and Int4 each tested alone there. The best of 8 is Int4+Batch in every row but the last (Spec+Int4+Batch). Intervals: 10,000-draw bootstrap over replicates within each cell (RTX 6000 Ada, three replicates) or over tasks (H100, one replicate).

| GPU          | model    | weights / kernel            | full stack        | faster alone      | backward elimination | faster alone, batch 8 |
| ------------ | -------- | --------------------------- | ----------------- | ----------------- | -------------------- | --------------------- |
| RTX 6000 Ada | 0.5B     | AWQ / Marlin                | 1.29 [1.26, 1.32] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00]    | 1.00 [1.00, 1.00]     |
|              | 3B       | AWQ / Marlin                | 1.39 [1.36, 1.42] | 1.39 [1.36, 1.42] | 1.00 [1.00, 1.00]    | 1.00 [1.00, 1.00]     |
|              | 7B       | AWQ / Marlin                | 1.38 [1.34, 1.42] | 1.38 [1.34, 1.42] | 1.00 [1.00, 1.00]    | 1.00 [1.00, 1.00]     |
| H100         | 7B       | AWQ / Marlin                | 1.18 [1.07, 1.37] | 1.18 [1.07, 1.37] | 1.00 [1.00, 1.00]    | 1.18 [1.00, 1.37]     |
|              | 7B       | GPTQ / Machete              | 1.09 [1.04, 1.15] | 1.09 [1.04, 1.15] | 1.00 [1.00, 1.00]    | 1.09 [1.00, 1.15]     |
|              | 7B       | GPTQ / Marlin               | 1.20 [1.14, 1.24] | 1.20 [1.14, 1.24] | 1.00 [1.00, 1.00]    | 1.20 [1.00, 1.22]     |
|              | 14B      | AWQ / Marlin                | 1.03 [1.00, 1.06] | 1.03 [1.00, 1.06] | 1.00 [1.00, 1.00]    | 1.03 [1.00, 1.06]     |
|              | Llama-8B | AWQ / Marlin                | 1.01 [1.00, 1.03] | 1.01 [1.00, 1.03] | 1.00 [1.00, 1.00]    | 1.01 [1.00, 1.03]     |
|              | Llama-8B | W4A16 (act order) / Machete | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00]    | 1.00 [1.00, 1.00]     |

##### Continuous batching.

The design and decision rules below were fixed before the run; the plan is released with the data. On one RTX 6000 Ada (driver 570.195.03) the 7B AWQ checkpoint on Marlin runs the four batch-8 cells, Spec off or on by Int4 off or on, in two modes: static groups of 8 run to completion, as in the engine check, and all 100 requests queued at once, with vLLM refilling each of 8 slots as its sequence ends. The two modes of a cell run back to back, in a drawn order, on three long-prompt tasks by three replicates (72 rows, all passing the clock-validity rule below, no preemptions). The metric is wall time per generated token, since prefill and decode interleave under continuous batching. G is Spec’s speedup given Int4 and Batch, and Q $=$ G${}_{\text{continuous}}$/G${}_{\text{static}}$; the margin is 1.05, and a label needs a paired $t$ interval (8 df) and a bootstrap within tasks to agree. G${}_{\text{continuous}}$ is 0.950 $t$[0.925, 0.976] (unresolved: below 1 but crossing 1/1.05) and G${}_{\text{static}}$ 0.954 [0.934, 0.976]; Q is 0.995 $t$[0.979, 1.012], bootstrap [0.985, 1.008], so the mode has no effect beyond the margin; as G${}_{\text{static}}$ is itself within the margin of 1, this test could detect little short of a reversal. Two mechanisms could differ between the modes, and this experiment separates neither. Refilling may remove the idle-slot accounting share of Spec $\times$ Batch, which on the captured 7B was small under the refill counterfactual of Appendix C.5 (0.65 to 0.72); but a finite queue also drains, so occupancy is not full throughout. Occupied slots still incur verification work: with match-gated drafting the engine measured 17.7, 31.7 and 55.5 rows per weight multiply at 8, 16 and 32 slots (Table A12), and Spec given Int4 falls with batch on AWQ/Marlin (0.87, 0.82, 0.79) but not on GPTQ/Machete (0.91, 0.92, 0.91), so no kernel-general trend with concurrency is established. Arrival rate and the sequence-length mix, which set occupancy and how many slots are mid-draft, were not varied; the check used a full queue of similar prompts. On wall time the loss is diluted by prefill of prompts up to 8,000 tokens: on decode time per token G${}_{\text{static}}$ is 0.798 [0.756, 0.842] (unlabelled), against 0.73 [0.71, 0.74] in the engine check’s 7B rows on another machine and driver, a difference larger than the margin. On vLLM’s mean time per output token, G is 0.922 [0.891, 0.953] continuous and 0.849 [0.791, 0.912] static (unlabelled). The quality check, continuous within 0.02 of static, fails in 2 of 36 pairs, both GSM8K, by 3 items of 100, as greedy bf16 outputs can change with how sequences are grouped. Arrival rates below a full queue, other batch sizes and the study’s own loop are not covered.

##### Continuous-batching decision and validity rules.

The software is vLLM 0.11.0 with prefix caching off, greedy decoding, 3-gram matching, eight drafted tokens, and eight sequence slots. Static and continuous modes share prompts, caps and stop rules. A row passes the clock screen when the one-second log covers at least half its timed window and at most 5 % of busy seconds carry a thermal or hardware-throttle flag; the software power cap is allowed. An invalid row is repeated once, and a twice-invalid row is dropped with its pair for the affected quantity. Every Int4 row must use Marlin and every Spec-on row must draft tokens. Quality differences above 0.02 are reported.

For an interval $[l,u]$, $G_{\rm continuous}$ is harmful if $u<1/\phi$, harmless if $l\geq 1/\phi$, and unresolved otherwise. For $Q$, continuous batching raises Spec’s effect if $l>1$ and $u>\phi$, lowers it if $u<1$ and $l<1/\phi$, and has no effect beyond the margin if $[l,u]\subseteq[1/\phi,\phi]$; otherwise it is unresolved. The bootstrap uses 2,000 within-task replicate draws (seed 20261016); labels require agreement with the paired $t$ interval. The planned interpretation that an unchanged wall-time effect would isolate step cost is not supported, because prefill dilutes the static decode loss (Section 6.2).

## Appendix E The Verification-Width Experiment

##### Plan.

The design, checks, analysis and the sentence for each outcome of the one confirmatory test (P1, decided on the 7B) were fixed before any experimental run. The design and decision rules are specified below. The rerun keeps the captured grid’s GPU model (RTX 6000 Ada), decode loop (CUDA graph, static cache), attention path (copying), int4 kernel (tinygemm), long-prompt tasks, items, output caps and stop rule, on a second card rented on demand. For each model, it runs the 16 Spec-off configurations once and the 16 Spec-on configurations at two verification widths: draft length 8 (9 positions per sequence, 72 rows per weight multiply at Batch 8, as in the captured grid) and draft length 2 (3 positions, 24 rows). Each width is a complete $2^{5}$ grid sharing the Spec-off cells; the two widths of a Spec-on cell run back to back on the same items, in a drawn order; replicates are time blocks; every cell is a fresh process. That gives 48 cells $\times$ 3 tasks $\times$ 3 replicates $=432$ rows per model. Afterwards, on the 7B, the first replicate of three cells (all off, Evict+Window+Int4+Batch, and the full stack at both widths) was rerun on the same items and three tasks (12 rows) and two Spec-on cells were run at draft 4 (5 positions; 18 rows).

##### Checks.

Before the grid, the CUDA-graph loop matched the static eager loop token for token, with equal counters, in 48 of 48 Spec-on (cell, task) pairs at draft 2 on the 7B (draft 8 passed the same check on the first card). Clocks cannot be locked on the host, so every row is checked against a one-second UTC log of clocks, power, temperature and NVML event flags: a row is valid if at most 5 % of its busy seconds carry a thermal or hardware throttle flag (the 300 W software power cap is allowed and reported). A 20-minute heat test of the heaviest cell found no throttle flag in 927 busy seconds, at a peak of 62 ^∘C (the original card’s whole clock log, described in Appendix C.9, carries the software thermal flag in 82 % of its busy seconds, at a median 89 ^∘C). All 1,296 grid rows and all 30 additional rows are valid; no invalid row required replacement and none failed. The margin is the paper’s reference margin, $\phi=1.050$, fixed in advance; the experiment’s own out-of-replicate maximum is 1.043 (median 1.007, 18 cases). Busy seconds have GPU utilization at least 50 %. The disallowed NVML flags are hardware slowdown, software thermal slowdown, hardware thermal slowdown and hardware power brake (`0x08`, `0x20`, `0x40`, `0x80`); the software power cap (`0x04`) is allowed. An invalid row is repeated once; a second invalid result excludes the affected paired comparison.

##### Intervals and decision rules.

For log times $x_{i}$ within each task and configuration, resampling uses $\widetilde{x}_{i}=\bar{x}+\sqrt{n/(n-1)}(x_{i}-\bar{x})$, with $n=3$ valid replicates. The 2,000 bootstrap draws (seed 20261012) share indices across widths; configuration cells are sampled independently. A paired $t$-interval uses the nine task–replicate log ratios with eight degrees of freedom, then exponentiates its endpoints. Let $G$ be Spec’s speedup given the other four factors and $K=G_{\rm three\ positions}/G_{\rm nine\ positions}$. For interval $[l,u]$, $G$ is harmful if $u<1/\phi$, harmless if $l\geq 1/\phi$, and unresolved otherwise. For $K$, narrower verification helps if $l>1$, hurts if $u<1$, otherwise has no width effect if $[l,u]\subseteq[1/\phi,\phi]$, and is unresolved otherwise; these rules are applied in that order. The labels for $G$ and $K$ require bootstrap and $t$-interval agreement. For faster-alone regret $R$, only the bootstrap interval is used: near-best if $u\leq\phi$, not near-best if $l>\phi$, and unresolved otherwise. Table A14 reports the results; the 7B $G$ and $K$ labels decide the confirmatory test, while other models and secondary analyses are descriptive.

##### Clocks.

The median busy SM clock is 2,565, 2,250 and 2,415 MHz on the 0.5B, 3B and 7B (the first card’s: 1,110 MHz), with the power cap set in 61, 74 and 94 % of busy seconds. On the 7B the full stack and the best configuration run at the same clock (2,385 and 2,400 MHz), while Batch alone runs at 1,755 and Spec+Batch at 1,380 (draft 8) or 1,650 MHz (draft 2). Scaling each row’s decode time to its model’s median busy clock, a sensitivity scenario rather than a bound, since inverse-frequency scaling over-corrects memory-bound steps, leaves the G and K labels of Table A14 unchanged (the R labels were not rescaled).

Table A14: P1 and its context, decode, batch size free. R: the faster-alone rule’s regret; G: Spec given the other four, $S(\text{full})/S(\text{Evict+Window+Int4+Batch})$; K $=$ G at draft 2 / G at draft 8. Bootstrap intervals, $t$-intervals as $t[\cdot]$. The rule picks the full stack in all six cases; backward elimination finds the best in all six. The captured grid on the original card (draft 8): R $=$ 1.155, 1.398, 2.042 and the same best configuration on each model at nine-position verification.

| model                                                                                                                                                                  | verify | R (label)                            | G (label)                            | best of 32              |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ | ------------------------------------ | ------------------------------------ | ----------------------- |
| 0.5B                                                                                                                                                                   | 9      | 1.143 [1.089, 1.203] (not near-best) | 1.078 $t$[0.904, 1.284] (unresolved) | Spec+Window+Batch       |
| 0.5B                                                                                                                                                                   | 3      | 1.040 [1.000, 1.105] (unresolved)    | 1.187 $t$[1.038, 1.357] (harmless)   | Spec+Window+Batch       |
| 3B                                                                                                                                                                     | 9      | 1.398 [1.365, 1.463] (not near-best) | 0.793 $t$[0.756, 0.833] (harmful)    | Spec+Window+Batch       |
| 3B                                                                                                                                                                     | 3      | 1.078 [1.062, 1.117] (not near-best) | 1.043 $t$[1.009, 1.079] (harmless)   | Spec+Evict+Window+Batch |
| 7B                                                                                                                                                                     | 9      | 2.057 [2.021, 2.117] (not near-best) | 0.486 $t$[0.439, 0.539] (harmful)    | Evict+Window+Int4+Batch |
| 7B                                                                                                                                                                     | 3      | 1.195 [1.177, 1.229] (not near-best) | 0.837 $t$[0.775, 0.904] (harmful)    | Evict+Window+Int4+Batch |
| K, all _narrower helps Spec_: 0.5B 1.101 $t$[1.047, 1.158]; 3B 1.315 $t$[1.283, 1.347]; 7B 1.721 $t$[1.658, 1.786] (decides P1).                                       |        |                                      |                                      |                         |
| K at the full stack $=$ (step cost, draft 8 / 2) $\times$ (tokens per step, draft 2 / 8): 0.5B 1.188 $\times$ 0.927; 3B 1.373 $\times$ 0.957; 7B 1.742 $\times$ 0.988. |        |                                      |                                      |                         |

Table A15: Secondary analyses of the width experiment, decode. Left: the faster-alone rule within one batch size; share of bootstrap draws above the margin in parentheses. Right: Spec given the other four at three verify widths on the 7B, and Spec given Batch (draft 4 run after the grid, not twinned: indicative). E+W+I+B: Evict+Window+Int4+Batch.

| model, verify | Batch 1      | Batch 8      | 7B: Spec on / off  | 3 positions    | 5              | 9              |
| ------------- | ------------ | ------------ | ------------------ | -------------- | -------------- | -------------- |
| 0.5B, 9       | 1.044 (0.38) | 1.027 (0.03) | full / E+W+I+B     | 0.837          | 0.674          | 0.486          |
| 0.5B, 3       | 1.058 (0.79) | 1.024 (0.04) | $t$-interval       | [0.775, 0.904] | [0.618, 0.736] | [0.439, 0.539] |
| 3B, 9         | 1.058 (0.77) | 1.001 (0.01) | Spec+Batch / Batch | 1.103          | 1.105          | 1.050          |
| 3B, 3         | 1.043 (0.24) | 1.000 (0.00) | $t$-interval       | [1.021, 1.192] | [1.018, 1.199] | [0.963, 1.144] |
| 7B, 9         | 1.020 (0.00) | 2.057 (0.99) |                    |                |                |                |
| 7B, 3         | 1.024 (0.00) | 1.195 (1.00) |                    |                |                |                |

##### Batch size fixed.

Table A15 reports the within-batch comparisons. At Batch 8, faster-alone drops Int4 on the 0.5B and 3B, but retains both Int4 and Spec on the 7B. The captured 7B’s regret of 2.042 [1.000, 2.135] on the original card becomes 2.057 [2.015, 2.117] here at nine positions; the share of draws above the margin rises from 0.81 to 0.99.

##### Backward elimination.

It finds the best of 32 in all six (model, width) cases with 10–13 measurements; random search with as many measurements has expected regret 1.015–1.072. Chosen on one replicate and judged on the other two, its regret is at most 1.043 and within the margin in 18 of 18 cases.

##### Per-request service time.

At draft 8, each item’s time from the start of its batch (prefill without graph capture, plus decode until that item stops; no queueing) has a median of 3.74 s with all off on the 7B and 53.0 s for its decode-best configuration, Evict+Window+Int4+Batch (0.5B: 0.97 and 2.2 s; 3B: 2.21 and 8.6 s, both for Spec+Window+Batch). On the 7B row for GovReport prefill takes 614 of its 684 seconds: int4 prefill of eight long prompts at once, the end-to-end cost of Section 6.1. Decode-time choices at Batch 8 are throughput choices; they are not latency choices.

##### Repeats, outputs and quality.

Re-timing the same items after the grid moves a row’s time by a median 0.0 % and at most 0.4 % (12 pairs); different item slices of the same cell differ by a median 1.7 % and at most 9.2 %. On this card and model, then, replicates differ mainly by their items. In each arm, at least 0.45 of Spec-on outputs equal the Spec-off output for the same item, as the plan specified (bf16 rounding differs between block widths), and the two arms’ mean quality agrees within 0.002.

## Appendix F Post Hoc Checks: Paired Resampling, Quality-Constrained Selection and Measurement Cost

These checks re-analyse the measurements already reported; they add no GPU runs. The fixed margins of 2%, 5%, and 10% below are post hoc sensitivity settings, not independently calibrated tolerances.

##### Paired replicate resampling.

Within each task, paired draws share replicate indices across all 32 configurations. Tasks are held fixed in the six replicated contexts; the four one-replicate contexts retain identical task draws in both variants (Section 3.3). Choices and regrets are recomputed in 2,000 draws. Table A16 gives 2.5th–97.5th percentile ranges for the replicated contexts. These are descriptive: three blocks do not establish precise coverage, and pairing does not separate item-slice from time-block effects.

Table A16: Sensitivity to replicate pairing. Entries describe the maximum in-sample regret over the six replicated contexts. Counts give contexts within 2%, 5%, and 10% of the measured optimum. Point estimates do not depend on resampling.

| Objective        | Rule         | Max.  | Independent range | Paired range   | Counts |
| ---------------- | ------------ | ----- | ----------------- | -------------- | ------ |
| Decode/token     | backward     | 1.000 | [1.000, 1.057]    | [1.000, 1.034] | 6/6/6  |
| Decode/token     | faster alone | 2.042 | [1.951, 2.146]    | [1.959, 2.115] | 2/2/3  |
| End-to-end/query | backward     | 1.000 | [1.000, 1.020]    | [1.000, 1.015] | 6/6/6  |
| End-to-end/query | faster alone | 1.059 | [1.032, 1.102]    | [1.026, 1.096] | 3/5/6  |

In the 18 held-out decode cases, backward elimination is within 2%, 5%, and 10% of the held-out optimum in 13, 18 and 18 cases, respectively. The corresponding counts for taking every technique that is faster alone are 3, 6 and 8. The exhaustive-search maximum is an observed transfer statistic from these same cases, not a separate success guarantee.

##### Quality-constrained replay.

Each of six contexts supplies three splits: select on one replicate and evaluate on the other two, giving 18 overlapping cases. The speed-driven backward path acquires every tested removal, including rejected ones, plus all off if unvisited. It selects the fastest acquired configuration whose observed quality drop from all off is at most $\delta$ on every task. Unvisited quality scores are unavailable; quality filters the acquired set but does not guide the path. Random search applies the same filter to all off plus $k-1$ configurations sampled uniformly without replacement, where $k$ matches the backward-elimination acquisition count. We use 1,000 subsets per case with a fixed seed, matching count rather than elapsed time. Table A17 separates held-out feasibility from regret. Regret compares only feasible choices with the fastest held-out feasible configuration; this exhaustive optimum is used solely for evaluation. Conditional regrets do not compensate for feasibility failures.

Table A17: Quality-constrained held-out replay. Feasible is the count out of 18 (random: Monte Carlo expected count). Backward regret is median/maximum conditional on held-out feasibility; random regret is the pooled median of feasible outcomes. A maximum over thousands of random outcomes would not be comparable to the maximum over 18 backward choices. The cases share replicate data and are not independent trials.

|                  |          | Backward |             | Random   |        |       |
| ---------------- | -------- | -------- | ----------- | -------- | ------ | ----- |
| Objective        | $\delta$ | Feasible | Regret      | Feasible | Regret | $k$   |
| Decode/token     | 0.02     | 12       | 1.000/6.289 | 12.2     | 1.172  | 11–16 |
| Decode/token     | 0.05     | 17       | 1.000/1.224 | 16.9     | 1.027  | 11–16 |
| End-to-end/query | 0.02     | 14       | 1.000/4.558 | 13.4     | 1.080  | 11–16 |
| End-to-end/query | 0.05     | 18       | 1.002/1.198 | 17.4     | 1.025  | 11–16 |

All 6 held-out failures at tolerance 0.02 on decode are on gsm8k, gsm8k_long (held-out drops 0.030–0.055; the same choices’ in-sample drops -0.010–0.020); the chosen configurations are eager 7B replicate 0: Spec+Evict+Batch; eager 7B replicate 1: Spec+Evict+Batch; captured 3B replicate 0: Spec+Evict+Batch; captured 3B replicate 1: Evict+Window+Batch; captured 7B replicate 1: Evict+Window+Int4+Batch; captured 7B replicate 2: Evict+Window+Int4+Batch. GSM8K is the task whose scorer reads only the text before the first blank line (Appendix C.8), so part of these drops may reflect answer layout rather than correctness; the main-grid generations stopped at that line and cannot be rescored. The same numerical tolerance is applied to heterogeneous task scores as a sensitivity check, not as a universal acceptance criterion. Feasibility is relative to the all-off baseline on the evaluation split; it is an observed comparison rather than a population-level quality guarantee.

##### Recorded measurement cost.

Table A18 sums wall time over acquired configurations and tasks, including recorded graph capture but excluding unrecorded setup, loading, scoring and decision overhead. It distinguishes validating the full visited set on two held-out replicates from validating only the finalist and baseline. The latter cannot assess unvisited competitors or certify distance to the global optimum.

Table A18: Recorded costs in minutes: median [minimum, maximum] over the 18 split cases. Random acquisition is the mean over subsets within each case, then summarized across cases. Finalist validation and random acquisition use $\delta=0.05$, and finalist validation includes the baseline; all-path costs are independent of $\delta$.

| Measured stage                           | Decode/token         | End-to-end/query     |
| ---------------------------------------- | -------------------- | -------------------- |
| Backward acquisition                     | 101.0 [40.9, 358.5]  | 100.2 [40.9, 336.6]  |
| Random acquisition (mean)                | 133.7 [51.8, 299.4]  | 133.5 [52.0, 384.3]  |
| Exhaustive acquisition                   | 313.8 [115.2, 881.4] | 313.8 [115.2, 881.4] |
| Backward: two-replicate path validation  | 202.4 [82.1, 706.7]  | 202.6 [82.1, 669.5]  |
| Backward: finalist + baseline validation | 30.1 [15.3, 117.5]   | 30.1 [15.3, 70.9]    |
