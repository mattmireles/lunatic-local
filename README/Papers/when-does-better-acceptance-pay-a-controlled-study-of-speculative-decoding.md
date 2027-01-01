# When Does Better Acceptance Pay? A Controlled Study of Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Yongchao Long, Chunrui Zheng, Yuxuan Zhou, Guangkun Nie, Tian-Chi Ma, Chao Pang, Shuohuan Wang, Yuchen Ding, Xianbin Wen, Dianhai Yu, Junyuan Shang, Yuxi Zhou, Shenda Hong
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-10-18; revision 2026-10-25
> - **Identifier:** arXiv:2610.24993v3
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2610.24993v3)
> - **Ingest source:** `README/Papers/pdfs/when-does-better-acceptance-pay-a-controlled-study-of-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2610.24993v3))
> - **Source SHA-256:** `677bac8dc90014f158135587be0e28d467bde59557015fac298ee9278ffbfc7b`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) — Hold the execution path fixed when comparing acceptance gains.
- [SPEED-Bench: A Unified and Diverse Benchmark for Speculative Decoding](./speed-bench-a-unified-and-diverse-benchmark-for-speculative-decoding.md) — Check whether more accepted tokens produce a wall-clock benefit under the same load.
- [Decoding Speculative Decoding](./decoding-speculative-decoding.md) — Check whether more accepted tokens produce a wall-clock benefit under the same load.
- **Papers:** [Trees from Marginals: Autoregressive drafting with factorized priors](./trees-from-marginals-autoregressive-drafting-with-factorized-priors.md) — cited in references (arXiv:2607.06763)

---

# When Does Better Acceptance Pay? A Controlled Study of Speculative Decoding

**Yongchao Long**<sup>1,2,*</sup> **Chunrui Zheng**<sup>2,4,*</sup> **Yuxuan Zhou**<sup>2</sup> **Guangkun Nie**<sup>2,5</sup> **Tian-Chi Ma**<sup>2,6</sup> **Chao Pang**<sup>2</sup> **Shuohuan Wang**<sup>2</sup> **Yuchen Ding**<sup>2</sup> **Xianbin Wen**<sup>1</sup> **Dianhai Yu**<sup>2</sup> **Junyuan Shang**<sup>2,†</sup> **Yuxi Zhou**<sup>1,†</sup> **Shenda Hong**<sup>3</sup>

<sup>1</sup>Department of Computer Science, Tianjin University of Technology
<sup>2</sup>Baidu Inc.
<sup>3</sup>National Institute of Health Data Science, Peking University
<sup>4</sup>School of Information Science and Engineering, Shandong University
<sup>5</sup>School of Intelligence Science and Technology, Peking University
<sup>6</sup>National Key Laboratory for Novel Software Technology, Nanjing University

github.com/ernie-research/DCore

## Abstract

The throughput gains of speculative decoding depend on the trade-off between acceptance length and execution latency. We ask when additional acceptance is worth the cost of obtaining it. We establish a comparison protocol spanning training, inference, and evaluation, remeasuring released checkpoints and retraining six drafter recipes on shared target-generated data across ten benchmarks and two target models. Alignment changes the picture: gaps that appear large in published comparisons shrink substantially under shared training and inference conditions. This narrowing motivates two deeper questions: how is acceptance improved at different costs, and when do these gains improve throughput? We find that acceptance can be improved through nearly free objective and context changes or more expensive token-to-token conditioning, which pays off most clearly under sampled drafting. DCore illustrates the former route as a strong baseline with little additional measured drafting overhead. The payoff is conditional: task uncertainty and serving conditions affect acceptance returns, execution costs, and the preferred drafter and budget. These findings inform future drafter design and deployment choices.

## 1 Introduction

Speculative decoding uses a lightweight drafter to propose tokens that a target model verifies in parallel, preserving the target's output distribution through lossless verification (Leviathan et al., 2023; Chen et al., 2023). A memory-bound target pass can then commit several tokens instead of one (Pope et al., 2023; Shazeer, 2019), making longer accepted drafts appealing. **The ultimate goal, however, is higher throughput; acceptance length is an intermediate measure.** Acceptance length is relatively straightforward to measure, whereas throughput depends on the serving implementation and operating conditions, making comparisons more demanding. The accepted tokens must repay the computation spent proposing and verifying them. We therefore ask: **when is additional acceptance worth the cost of obtaining it?**

*Equal contribution.

†Corresponding authors: shangjunyuan@baidu.com (Junyuan Shang) and joy_yuxi@pku.edu.cn (Yuxi Zhou).

This work was completed while Yongchao Long, Chunrui Zheng, Guangkun Nie, and Tian-Chi Ma were interns at Baidu.

Figure 1: **Observed gaps narrow after inference and training alignment.** Four drafters on GSM8K, representing the low-entropy half of our benchmark suite, and MT-Bench, representing the high-entropy half, on Qwen3-8B. Pale bars: acceptance length _τ_ (left axis); solid bars: speedup over the target-only baseline (right axis). _As reported_ : each paper's own published numbers. _Re-measured_ : its released checkpoint re-run in our engine. _Re-trained_ : a drafter we train on the same training data.

We begin by examining how acceptance is improved. Training data and supervision shape proposal quality, while architectural components change how proposals are generated. Recent recipes pursue these improvements across three families. Autoregressive (AR) Eagle-3 maintains token-to-token conditioning through sequential backbone calls (Li et al., 2025). Block-parallel DFlash predicts multiple positions in one pass (Chen et al., 2026); DFlare changes target-state conditioning (Zhang et al., 2026), and D-PACE changes the training objective (Wu et al., 2026b). Semi-autoregressive (semi-AR) Domino and DSpark add causal correction to parallel predictions (Huang et al., 2026; Cheng et al., 2026b). Published comparisons often change training data, components, and inference protocols together, obscuring which routes deliver the observed gains.

To make these trade-offs interpretable, we establish a comparison protocol spanning training, inference, and evaluation. It defines shared experimental conditions, documents recipe-specific differences, and measures acceptance alongside throughput, providing a common basis for assessing what each design gains and what it costs. Within this framework, we first remeasure released checkpoints under common inference and evaluation conditions, then retrain the recipes on shared target-generated data. The observed method gaps narrow substantially: on GSM8K, the fastest–slowest spread falls from 4.60 as reported to 2.84 after remeasurement and 1.53 after retraining, in units of speedup over each stage's target-only reference (Fig. 1). This narrowing reflects the combined effect of aligning training and evaluation conditions and provides a common reference for examining the remaining design trade-offs.

With this reference established, we next ask which components improve acceptance and at what execution cost. Our analysis distinguishes two routes: improving proposal quality with little additional inference overhead, or spending more computation on token-to-token conditioning. To explore the nearly free route, we start from DFlash's low-latency block-parallel backbone and ablate candidate components (Fig. 2), retaining improvements that raise acceptance without a measurable increase in drafting latency. This yields DCore, a strong baseline combining existing context and objective components, which achieves the highest mean throughput in 15 of the 24 single-request settings spanning target, budget, temperature pair $T_t|T_d$, and entropy group, including every greedy-draft $1|0$ setting (Tab. 1). More expensive conditioning can also be worthwhile: for comparable measurements, throughput improves when the proportional acceptance gain exceeds the proportional increase in complete step cost (Section 3). Sampled drafting is one such case: semi-AR DSpark leads all eight $1|1$ settings, while block-parallel drafters, which propose each position without seeing the tokens sampled before it, lose far more acceptance than semi-AR recipes after a non-argmax predecessor, an accepted previous token that is not the target's argmax (Fig. 6).

Having identified how acceptance can be improved and at what cost, we examine when those gains translate into higher throughput. Task uncertainty, characterized by the target's next-token entropy, helps describe these returns. Across three drafter families, accepted prefixes tend to have lower target entropy than the rejected positions ending their paths (Fig. 3). Complementary benchmark-level analysis associates higher measured entropy with shorter acceptance and smaller budget returns for block-parallel and semi-AR recipes; tree-budget returns show a weaker association. These observations help characterize which workloads reward more speculation. Whether those rewards repay their cost also depends on execution conditions: concurrency and target scale change relative costs and the measured preferences among methods and budgets. Together, these analyses connect workload-dependent acceptance gains to their throughput value under particular operating conditions.

Our study covers six drafter recipes and ten benchmarks using target models supported by most of the evaluated methods (App. D).

**Findings and their implications.**

- **Alignment narrows the observed method gaps.** Report released-checkpoint remeasurement and controlled retraining separately, since they answer different questions (Section 4).
- **Acceptance can be improved at different execution costs.** Test improvements with little additional drafting overhead, exemplified by DCore, and assess more expensive conditioning against the complete step-cost increase; under sampled drafting, prefix-conditioned proposals avoid a mismatch that loss reweighting alone does not remove (Sections 5 and 6).
- **Workload and serving conditions determine whether extra acceptance pays.** Use task uncertainty to characterize acceptance and budget returns, and evaluate the drafter and budget jointly under the intended operating conditions (Section 6).

## 2 Related Work

**Obtaining acceptance at different costs.** Blockwise parallel decoding introduced the draft-and-verify approach (Stern et al., 2018), and speculative sampling established lossless decoding that preserves the target distribution (Leviathan et al., 2023; Chen et al., 2023). Retrieval and parallel prediction reduce proposal cost (He et al., 2024; Fu et al., 2024), while candidate trees spend additional computation to increase the chance of acceptance (Miao et al., 2024; Li et al., 2024b). Learned drafting has practical relevance across design families. DeepSeek-V3 explicitly relates its causal MTP design to EAGLE (Li et al., 2024c; DeepSeek-AI, 2024); Qwen3.8 and Tencent Hy4 preview also support native autoregressive MTP drafting (Qwen Team, 2026; Tencent Hy Team, 2026). MiMo-V2.5-Pro's UltraSpeed mode adopts block-parallel DFlash (Xiaomi MiMo, 2026), and NVIDIA Nemotron 3.5 Lightning provides both DFlash and semi-AR DSpark drafters (NVIDIA, 2026a,b); DeepSeek-V4-Pro also provides a DSpark module (DeepSeek-AI, 2026). Motivated by this coverage, we select six target-hidden-state-conditioned recipes spanning AR, block-parallel, and semi-AR drafting (Li et al., 2025; Chen et al., 2026; Zhang et al., 2026; Wu et al., 2026b; Huang et al., 2026; Cheng et al., 2026b). Their shared conditioning basis supports a common comparison protocol; variations in context, supervision, and causal modeling expose different routes to acceptance and their execution costs. Tab. 3 summarizes the evaluated recipes; full method definitions appear in the cited papers.

**From controlled comparison to deployment decisions.** Benchmarks and system studies characterize speculative decoding across tasks, model scales, and serving conditions (Xia et al., 2024; Abramovich et al., 2026; Sun et al., 2025; Kim et al., 2026; Yan et al., 2025; Liu et al., 2026b; Mainardi et al., 2026). Shared-data evaluations and component ablations examine drafter design (Hui et al., 2026; Chen et al., 2026; Zhang et al., 2026; Huang et al., 2026; Cheng et al., 2026b; Liu et al., 2026a), while entropy analyses characterize token rejection and task-dependent acceptance (Cheng et al., 2026a; Abramovich et al., 2026; Rusanovsky et al., 2026). However, a shared-data ablation can establish a component's benefit in its own setting without showing how much of a headline method advantage survives common training and evaluation conditions. To the best of our knowledge, this is the first study to explicitly quantify how reported performance gaps across AR, block-parallel, and semi-AR drafters change through both released-checkpoint remeasurement and shared-data retraining. We find that the observed gaps narrow substantially, providing a common reference for assessing the remaining design trade-offs. On this basis, we distinguish acceptance improvements with little additional inference overhead from more expensive conditioning, and examine how task uncertainty and serving conditions determine whether those gains repay their execution cost in throughput.

## 3 Controlled Protocol

Our protocol distinguishes _remeasurement_ of released checkpoints under common inference and evaluation conditions from _retraining_ of drafter recipes on shared target-generated data under the same conditions. Together, these stages quantify how method gaps change with alignment while retaining each recipe's defining architectural components, objective, and training strategy. The protocol connects proposal quality and execution costs to throughput across tasks and serving loads. Apps. D and E document checkpoints and source-paper conditions.

### 3.1 Training

Targets are Qwen3-4B and Qwen3-8B (Yang et al., 2025), with thinking disabled. We choose this pair because five of the six evaluated methods report results on both models (App. E). Their shared target coverage enables direct comparison with the original papers and provides a common reference for our released-checkpoint remeasurement and shared-data retraining. Each target regenerates responses to the same Open-PerfectBlend prompts (Labonne, 2024), yielding one shared corpus per target. Block-parallel and semi-AR drafters use five-layer backbones, the default depth for most of these recipes; DFlare defaults to seven layers and is retrained at five layers to align backbone depth. Eagle-3 retains its single-layer AR backbone and training schedule. Tab. 4 reports parameter counts and their differences across drafters.

Beyond the shared settings above, we retain each method's defining architectural components, loss terms, and training procedures. App. A documents recipe-specific settings, hyperparameters, and data details.

### 3.2 Inference

All methods run in SGLang (Zheng et al., 2024), with common settings within each sweep and CUDA-graph optimization of draft paths. We compare fixed verification budgets $B \in \{8, 16\}$, excluding adaptive budget control. We label Eagle-3 configurations as (draft steps / top-$k$ / verification budget); for example, $7/10/16$ denotes seven draft steps, $k=10$, and $B=16$. App. C documents budget conventions, method-specific settings, graph coverage, and timing boundaries.

**Lossless sampling.** We evaluate target/draft temperatures $T_t|T_d$ of $0|0$, $1|0$, and $1|1$ with lossless verification, excluding Eagle-3 trees from $1|1$ (App. B).

### 3.3 Evaluation

We evaluate ten benchmarks spanning mathematics, code, chat, and agentic tasks: GSM8K (Cobbe et al., 2021), MATH-500 (Hendrycks et al., 2021; Lightman et al., 2024), AIME25 (Mathematical Association of America, 2025), HumanEval (Chen et al., 2021), MBPP (Austin et al., 2021), LiveCodeBench (Jain et al., 2025), MT-Bench (Zheng et al., 2023), AlpacaEval (Li et al., 2023), ArenaHard (Li et al., 2024a), and SWE-Bench (Jimenez et al., 2024).

We group benchmarks by task entropy rather than domain to characterize the difficulty of obtaining accepted drafts, using a median split (App. F). Task entropy reflects variation in continuation predictability that broad domain labels can obscure. For example, LiveCodeBench and SWE-Bench are both code tasks, yet exhibit the lowest and highest measured entropy, respectively.

To emulate serving traffic that mixes requests from different tasks, we construct SPECMIX by pooling 3331 prompts from all ten benchmarks and shuffling them into a fixed mixture. We denote the number of concurrent requests by $C$ and sweep $C \in \{1, 2, 4, 8, 16, 32, 64\}$.

**Metrics and comparison rule.** We report acceptance length $\tau$, defined as committed tokens per verification step including the bonus token, proposal latency $\lambda_D$, and throughput in tokens per second (TPS). We denote speedup over target-only decoding by $S$. With a sampled target ($1|0$ and $1|1$), TPS and $\tau$ are means over three repeats with seeds 0, 1, and 42; greedy targets use a single run. Let $\lambda_{\text{step}}$ be the complete step time, including drafting, verification, and other overhead, and $\lambda_{\text{base}}$ the target-only time per token. For the same workload and concurrency, with compatible token/step aggregation,

$$S = \tau \frac{\lambda_{\text{base}}}{\lambda_{\text{step}}} \equiv \tau \eta. \tag{1}$$

Here $\eta$ denotes effective efficiency. For two schemes $A$ and $B$ under these conditions,

$$\mathrm{TPS}_A > \mathrm{TPS}_B \iff \frac{\tau_A}{\tau_B} > \frac{\lambda_{\text{step},A}}{\lambda_{\text{step},B}}. \tag{2}$$

This rule organizes the evidence: additional acceptance must cover additional complete step cost.

## 4 Alignment Narrows the Observed Gaps

Comparing a newly trained drafter with competitors' released checkpoints without aligning their training data is not a fair test of drafter design. Rerunning those checkpoints under a common evaluation protocol does not remove the training mismatch: their performance differences still combine recipe and training conditions. We therefore distinguish published results, released-checkpoint remeasurement, and shared-data retraining to examine how much of the reported advantage remains.

Fig. 1 summarizes how the observed gaps change through these three stages for four recipes spanning all three families. On MT-Bench, the maximum-minus-minimum speedup gap falls from 1.36 in published results to 0.85 after remeasurement and 0.23 after retraining, in speedup multiples. The corresponding GSM8K gaps are 4.60, 2.84, and 1.53. The measured stages share the inference protocol; published rows retain their source-paper conditions. The substantial narrowing shows that released-checkpoint comparisons can overstate the differences between recipes under shared training and evaluation conditions.

App. Tab. 9 expands the three-stage comparison summarized in Fig. 1, providing detailed acceptance lengths on seven benchmarks, both targets, and the reported temperature pairs. Across both targets, Eagle-3 gains acceptance length on every benchmark shown after retraining, whereas DFlare's acceptance length decreases on most benchmarks, narrowing its advantage over DFlash under matched greedy settings.

**From alignment to design and deployment.** Aligning training and evaluation narrows the observed gaps, but the remaining differences still matter for throughput.

- _How do different designs obtain additional acceptance, and at what execution cost?_ (Section 5)
- _Under which task and serving conditions does that additional acceptance translate into higher throughput?_ (Section 6)

## 5 Acceptance Gains and Execution Costs

To answer the first question, we examine how components and training objectives change acceptance length, proposal latency, and speedup in the design ablation roadmap (Fig. 2). We organize these contrasts by whether acceptance gains add measured proposal latency.

**Additional acceptance follows two cost routes. Improving supervision and context** can raise acceptance with little additional measured proposal latency. Starting from DFlash's 3.004× speedup, D-PACE reaches 3.205× at unchanged 1.79 ms latency; KL+TV reaches 3.180× at 1.78 ms. DFlare's richer target-state context reaches 3.109× at 1.79 ms with the same five-layer depth. **Adding computation** can also raise acceptance, but its value depends on the cost. Increasing either parallel backbone from five to seven layers raises acceptance yet increases proposal latency to 2.15 ms and lowers speedup. Replacing DSpark's Markov head with a recurrent neural network (RNN) raises acceptance from 4.91 to 5.05 and latency from 2.71 to 2.88 ms, leaving speedup nearly unchanged. Conversely, widening Eagle-3's tree from 7/10/16 to 7/10/60 raises acceptance from 4.51 to 5.26 and speedup from 2.484× to 2.67×, with only a small latency increase (3.13 to 3.19 ms). Extra computation can therefore pay when the acceptance gain covers the added complete step cost. Execution cost can also be improved independently: Domino's candidate pool preserves acceptance while reducing latency from 2.64 to 2.35 ms and raising speedup from 3.150× to 3.241×. We suggest prioritizing the low-overhead route and testing combinations: D-PACE lifts DFlash to 3.205×, but on DSpark, even paired with KL (D-PAKL), it reaches only 3.153× against 3.146×. App. M details objective interactions; App. H documents configurations and distinguishes exploratory runs from repeated anchors.

Figure 2: Key design ablation roadmap on Qwen3-8B (_B_ =16, $T_t|T_d$ =1|0, weight-averaged over ten benchmarks). Most points are single design-search runs; branches illustrate design changes. ■/■: architecture/loss-ablation speedup; ■: acceptance length; ⋆/⋆: proposal latency, gold = DCore. L: backbone layer count; HS: number of target layers supplying hidden states; Curr.: curriculum learning; Anchor Pred.: anchor-position prediction. Cand. Pool restricts conditioned predictions to top-$K$ marginal candidates following Oda et al. (2026). KL+TV is an LK-style objective (Samarin et al., 2026); D-PAKL pairs KL supervision with D-PACE position weights.

**DCore improves acceptance at DFlash's low proposal latency.** We therefore start from DFlash and retain two improvements: DFlare's target-layer context mixture and the D-PACE objective. With the five-layer backbone, this combination yields DCore, reaching 3.261× speedup and acceptance length 4.74 at unchanged 1.79 ms proposal latency in the design search. App. G gives the full recipe. Tab. 1 evaluates this selected recipe alongside all

Table 1: **Main results.** Cells are TPS(_τ_ ): tokens/s with acceptance length _τ_ subscripted, averaged over each entropy half's five benchmarks. Entropy split, temperature pair $T_t|T_d$, budget BGT., Eagle-3 configuration triple and the missing 1|1 trees (the dashes) all follow §3. **Bold** /underline: best/second-best in a column of one target–BGT. block, the only comparable unit, TPS and _τ_ ranked apart. Per-benchmark values: App. J.

| TGT. | BGT. | Method | 0\|0 LOW-ENT. | 0\|0 HIGH-ENT. | 1\|0 LOW-ENT. | 1\|0 HIGH-ENT. | 1\|1 LOW-ENT. | 1\|1 HIGH-ENT. |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 8 | Eagle-3 (7/1/8) | 616.1(4.69) | 435.0(3.20) | 514.9(4.18) | 347.9(2.77) | 526.6(4.16) | 358.5(2.76) |
| Qwen3-4B | 8 | Eagle-3 (7/4/8) | 591.9(4.93) | 439.6(3.57) | 509.5(4.48) | 366.7(3.16) | — | — |
| Qwen3-4B | 8 | DFlash | 809.3(5.37) | 595.4(3.86) | 697.4(4.73) | 487.7(3.23) | 703.3(4.69) | 487.4(3.19) |
| Qwen3-4B | 8 | DFlare | 815.5(5.43) | 604.3(3.94) | 707.4(4.77) | 495.7(3.28) | 712.5(4.75) | 497.2(3.26) |
| Qwen3-4B | 8 | D-PACE | 825.8(5.49) | 611.0(3.96) | 715.0(4.83) | 494.3(3.27) | 729.6(4.88) | 510.7(3.35) |
| Qwen3-4B | 8 | Domino | 807.4(5.71) | 616.8(4.26) | 699.3(5.02) | 495.5(3.49) | 729.0(5.20) | 528.6(3.70) |
| Qwen3-4B | 8 | DSpark | 810.2(5.76) | 607.4(4.21) | 708.5(5.04) | 496.1(3.45) | 753.3(5.38) | 546.3(3.83) |
| Qwen3-4B | 8 | DCore | 837.7(5.57) | 622.0(4.05) | 725.0(4.91) | 502.7(3.33) | 743.3(4.97) | 521.8(3.42) |
| Qwen3-4B | 16 | Eagle-3 (15/1/16) | 546.6(5.53) | 351.3(3.43) | 443.4(4.77) | 274.8(2.88) | 438.4(4.69) | 273.9(2.85) |
| Qwen3-4B | 16 | Eagle-3 (7/10/16) | 661.0(5.71) | 495.9(4.14) | 570.8(5.23) | 408.6(3.65) | — | — |
| Qwen3-4B | 16 | Eagle-3 (7/10/60) | 696.2(6.53) | 543.6(4.91) | 597.6(6.07) | 440.0(4.34) | — | — |
| Qwen3-4B | 16 | DFlash | 968.7(6.60) | 624.4(4.14) | 799.6(5.52) | 489.3(3.30) | 776.6(5.30) | 482.5(3.22) |
| Qwen3-4B | 16 | DFlare | 980.9(6.69) | 630.7(4.19) | 809.4(5.60) | 498.7(3.37) | 793.9(5.42) | 490.4(3.27) |
| Qwen3-4B | 16 | D-PACE | 1009.0(6.92) | 645.6(4.28) | 831.2(5.75) | 501.8(3.38) | 847.2(5.80) | 510.5(3.40) |
| Qwen3-4B | 16 | Domino | 975.5(7.56) | 639.2(4.79) | 794.9(6.21) | 484.6(3.69) | 828.0(6.48) | 511.2(3.90) |
| Qwen3-4B | 16 | DSpark | 979.4(7.56) | 626.2(4.67) | 807.0(6.21) | 487.8(3.66) | 870.8(6.72) | 538.6(4.05) |
| Qwen3-4B | 16 | DCore | 1037.6(7.10) | 654.7(4.35) | 850.7(5.89) | 511.2(3.45) | 866.8(5.94) | 524.7(3.50) |
| Qwen3-8B | 8 | Eagle-3 (7/1/8) | 465.2(4.94) | 322.0(3.33) | 384.6(4.30) | 252.4(2.78) | 398.4(4.37) | 271.2(2.91) |
| Qwen3-8B | 8 | Eagle-3 (7/4/8) | 458.4(5.16) | 336.3(3.69) | 386.5(4.61) | 271.1(3.18) | — | — |
| Qwen3-8B | 8 | DFlash | 574.3(5.48) | 409.7(3.83) | 490.0(4.73) | 328.4(3.11) | 486.5(4.66) | 335.5(3.16) |
| Qwen3-8B | 8 | DFlare | 583.5(5.58) | 417.9(3.91) | 496.0(4.79) | 333.6(3.16) | 500.6(4.80) | 345.0(3.25) |
| Qwen3-8B | 8 | D-PACE | 599.2(5.72) | 426.2(3.99) | 505.1(4.89) | 338.5(3.21) | 522.3(5.02) | 358.6(3.38) |
| Qwen3-8B | 8 | Domino | 592.8(5.93) | 431.8(4.22) | 500.5(5.05) | 339.3(3.35) | 544.3(5.48) | 384.0(3.79) |
| Qwen3-8B | 8 | DSpark | 594.3(5.96) | 432.0(4.23) | 505.0(5.06) | 339.7(3.34) | 550.9(5.58) | 391.5(3.88) |
| Qwen3-8B | 8 | DCore | 601.5(5.76) | 433.2(4.06) | 510.5(4.93) | 341.1(3.23) | 528.5(5.08) | 364.0(3.43) |
| Qwen3-8B | 16 | Eagle-3 (15/1/16) | 412.9(5.77) | 261.8(3.56) | 329.7(4.82) | 201.4(2.88) | 330.2(4.83) | 209.0(2.99) |
| Qwen3-8B | 16 | Eagle-3 (7/10/16) | 506.8(5.98) | 374.0(4.30) | 433.6(5.35) | 304.2(3.67) | — | — |
| Qwen3-8B | 16 | Eagle-3 (7/10/60) | 533.5(6.73) | 407.5(5.00) | 462.2(6.19) | 331.1(4.33) | — | — |
| Qwen3-8B | 16 | DFlash | 693.9(6.78) | 425.0(4.03) | 562.3(5.53) | 332.2(3.19) | 518.6(5.07) | 322.7(3.09) |
| Qwen3-8B | 16 | DFlare | 720.9(7.06) | 443.7(4.22) | 576.7(5.68) | 342.6(3.29) | 564.0(5.52) | 345.8(3.31) |
| Qwen3-8B | 16 | D-PACE | 758.7(7.46) | 445.9(4.30) | 602.5(5.95) | 347.1(3.34) | 618.9(6.09) | 364.6(3.49) |
| Qwen3-8B | 16 | Domino | 755.8(8.10) | 465.7(4.83) | 592.9(6.39) | 339.8(3.56) | 651.4(7.06) | 388.7(4.09) |
| Qwen3-8B | 16 | DSpark | 752.7(8.04) | 464.0(4.79) | 594.2(6.34) | 342.3(3.55) | 660.9(7.12) | 399.0(4.18) |
| Qwen3-8B | 16 | DCore | 772.6(7.59) | 462.4(4.39) | 612.5(6.05) | 350.7(3.37) | 630.2(6.20) | 370.7(3.55) |

six shared-data retrained drafters across the full benchmark suite, pairing throughput with acceptance length. DCore achieves the highest mean throughput in 15 of 24 single-request settings, defined by target, budget, temperature pair, and entropy group, including all greedy-draft $1|0$ settings; DSpark leads all eight $1|1$ settings. D-PACE changes only the training weights, so DCore's proposals remain prefix-independent. On the larger target, 74–77% of the $1|1$ acceptance gain at $j \ge 1$ of D-PACE over DFlash and of DCore over DFlare comes after argmax predecessors (previous accepted tokens that are the target's argmax), and acceptance after non-argmax predecessors rises only from 0.32–0.34 to 0.40–0.41 (App. L.3). At $B=16$, $1|0$ on the larger target, DCore raises mean speedup over DFlash from 3.011× to 3.242×. Matched greedy profiles also show nearly unchanged proposal latency (Tab. 7). This broader comparison supports DCore as a strong baseline obtained through the low-overhead route identified in the roadmap.

**Higher acceptance does not guarantee higher throughput.** On the larger target's high-entropy half at $B=16$, $1|0$, Eagle-3 achieves $\tau = 3.67$ versus DFlash's 3.19, but only 2.05× speedup versus 2.24×. In the larger-target, $B=16$ summary, greedy-draft effective efficiency $\eta$ is approximately 0.69 for block-parallel recipes, 0.63 for semi-AR recipes, and 0.55 for Eagle-3. With sampled drafts, both values hold: about 0.69 for block-parallel recipes and 0.63 for Domino and DSpark. We next deepen this analysis by examining how task and serving conditions change the acceptance–cost trade-off.

## 6 Operating Conditions and Throughput Returns

To answer the second question, we examine when the acceptance gains identified by the component analysis repay their cost under different workloads and execution environments. We first examine uncertainty on the acceptance side, progressing from accepted paths to task-level differences and budget returns. We then examine serving conditions on the execution side, relating changes in load and target scale to drafter comparisons and execution costs.

Figure 3: **Accepted paths tend to have lower target entropy than their rejected endpoints across three drafter families.** Qwen3-8B at $1|0$: Eagle-3 (chain), DFlash, and DSpark. Cells show mean raw-$T=1$ target entropy at draft position $j$; rows show committed tokens $n_c + 1$, where $n_c$ is the number of accepted drafts. Black borders mark rejected positions; grey bars show the share of steps at each length (full strip 36%). $B=16$ is the main grid and $B=8$ the inset. Other targets and temperatures are in Fig. 13.

### 6.1 Task uncertainty and budget returns

**Accepted paths motivate uncertainty-aware budgets.** Across Eagle-3, DFlash, and DSpark, accepted prefixes tend to have lower target entropy than the rejected position ending the path. This contrast recurs at both budgets on both target under $1|0$ (Figs. 3 and 13), suggesting uncertainty as a signal for where further drafting may yield diminishing returns.

One deployment hypothesis is to use draft entropy as a proxy for target uncertainty: shorten the proposal horizon and reduce the verification budget when draft entropy is high, while allowing more speculation when it is low. This could limit computation on drafts likely to be rejected. The proxy and adaptive policy remain to be evaluated against end-to-end throughput, since acceptance also depends on draft–target agreement (App. F).

**Across tasks: uncertainty and acceptance.** We next examine benchmark-level uncertainty as a complementary view of proposal acceptance. Task entropy aggregates the target's raw $T=1$ uncertainty on separate greedy trajectories, whereas the heatmaps measure uncertainty at positions on realized decoding paths. On the larger target at $B=16$, $1|0$, $C=1$, mean $\tau$ falls from 5.35 to 3.67 for Eagle-3, 5.72 to 3.27 for the block-parallel family, and 6.36 to 3.55 for the semi-AR family between the low- and high-entropy groups.

Across all ten benchmarks, higher task entropy is consistently associated with shorter acceptance lengths across the evaluated drafter families (App. Fig. 7). The next question is whether it also helps identify where a larger budget improves throughput.

**Budget returns depend on uncertainty and proposal structure.** Block-parallel recipes best preserve effective efficiency as $B$ increases from 8 to 16: efficiency falls by only 1.3–2.2%, compared with 5.1–6.4% for semi-AR recipes. Both families are nevertheless sensitive to task entropy, gaining up to about 20% in throughput on low-entropy tasks but at most 2.8% on high-entropy tasks. Eagle-3's tree instead achieves similar throughput gains of about 12% in both entropy groups, suggesting that wider candidate coverage may make budget returns less sensitive to task uncertainty. Extending its token-by-token chain from 7 to 15 steps lowers throughput in both groups, as the additional sequential drafting cost outweighs the acceptance gain (Fig. 4).

### 6.2 Serving conditions and execution costs

Task uncertainty helps characterize acceptance returns. We deepen the comparison by examining how serving load changes the preferred drafter and budget, and how target scale changes their relative execution costs.

**Concurrency: the preferred budget and drafter change with load.** At high concurrency, a smaller budget preserves more of the speculative speedup on the measured mixed workload. Under $1|0$ on the larger target, budget-8 non-AR recipes retain about 1.43–1.50× speedup at $C=64$, compared with 0.98–1.10× for budget 16 (Fig. 5; App. Fig. 10). The task-level benefit of a larger budget therefore needs to be assessed under the intended load.

At $B=8$, DCore achieves the highest or tied speedup under $0|0$ and $1|0$ at the measured concurrencies $C \le 16$, reaching 3.27× and 2.67×, respectively, at $C=1$ (Fig. 5). At $C=32$ and 64, it remains within about 1.3% of the best result in these two settings; for example, under $1|0$ at $C=64$, DCore reaches 1.493× versus Domino's 1.501×, a 0.5% gap. Under $1|1$, semi-AR recipes instead lead, with Domino and DSpark occupying the top two positions across the measured concurrency range. For example, DSpark's advantage over DCore grows from about 6.2% at $C=1$ (2.96× versus 2.78×) to 10.5% at $C=64$ (1.71× versus 1.55×). DSpark's edge over Domino may partly reflect its TV-related loss alongside CE, which explicitly promotes distributional overlap. These results highlight DCore's competitiveness under greedy drafting and the semi-AR family's advantage under sampled drafting, with the ordering also varying with load. Eagle-3 is chain-decoded here. App. Fig. 9 provides the separate chain/tree comparison.

**Sampled drafts expose prefix-independent proposals.** A block-parallel drafter proposes position $j$ from $q_j$ without seeing the tokens drafted before it. When those tokens are sampled ($T_d=1$), its rejection rate at $j$ is at least half the mean total-variation distance between the target's next-token distributions after two independently reached prefixes; under $T_d=0$ the only reached prefix is the greedy path and the bound is zero (App. L.1). Fig. 6 localizes the change from $1|0$ to $1|1$ on the larger target. At $j=0$, where both settings condition on the same context, sampling raises entropy-standardized acceptance by 0.056–0.071 for every non-AR recipe. At $j \ge 1$, the Shapley term is −0.06 to −0.41 committed tokens for block-parallel recipes and +0.14 to +0.25 for semi-AR recipes, accounting for 76–94% of each semi-AR versus block-parallel difference in $\Delta\tau$. After a non-argmax predecessor, block-parallel acceptance falls 0.38–0.43 below the rate after an argmax predecessor, against 0.08–0.09 for semi-AR recipes, and $\mathrm{KL}(q \| p)$ rises by 9.0–10.1 versus 0.9–1.0 nats. These measurements are consistent with the marginalization over prior tokens noted in prior work (Cheng et al., 2026b; Karimi et al., 2026; Rusanovsky et al., 2026).

**Target scale: higher acceptance can become more valuable.** When drafting latency grows more slowly than target latency, the relative drafting premium can shrink, making higher acceptance more valuable. Matched $0|0$, $C=1$ profiles illustrate this pattern between the two evaluated target sizes. At $B=16$, DCore's target-forward time rises from 4.63 to 6.97 ms, while its proposal latency rises from 1.33 to 1.78 ms (Tab. 7). DSpark's recorded device-step premium over DCore narrows from 13.3% to 9.5%; at $B=8$, it narrows from 7.2% to 5.0%. These measurements motivate a conditional interpretation: a more expressive drafter becomes more competitive if it retains its acceptance advantage while its relative complete step cost falls (Eq. (2)).

Figure 4: **Budget elasticity: what a larger budget buys, and what it costs** (Qwen3-8B, $1|0$). We use log changes to express throughput gains as the sum of acceptance gains and efficiency changes, revealing whether additional acceptance repays its execution cost. Axes: log change in acceptance length _τ_ and throughput from _B_ =8 to 16. Eagle-3(tree) compares 7/4/8 → 7/10/16; Eagle-3(chain) compares 7/1/8 → 15/1/16. Parallel guide labels give 100 $\Delta\ln\eta$ via Eq. (1), not ordinary percentage changes. Negative TPS changes indicate throughput loss.

Figure 5: **Speedup under concurrency (Qwen3-8B, budget** 8 **).** Request output throughput relative to the target-only baseline at the same temperature and concurrency; dashed is 1×. _C_ is per replica and doubles at each tick. Eagle-3 is chain-decoded. Insets use local _y_ ranges to resolve method ordering at _C_ = 4 and 8. Fig. 10 adds the other target and budget; App. K defines the metric and documents repeats.

Figure 6: **Where sampled drafting gains or loses acceptance (Qwen3-8B).** (a) Two-factor Shapley split of the change in mean committed tokens Δ_τ_ from 1|0 to 1|1 into the first draft position (_j_ =0, light) and all later positions (_j_≥1, solid); the bar pair sums to Δ_τ_ (black line). (b) Acceptance at _j_≥1 under 1|1 after an argmax predecessor (filled: the previous accepted token is the target's argmax) or a non-argmax predecessor (open: it is not), standardized to a common target-entropy mix. Block-parallel recipes (first four of each group) lose at _j_≥1 and lose far more after non-argmax predecessors than semi-AR recipes. App. L gives the estimators, intervals, and per-position curves.

## 7 Conclusion

Published drafter comparisons often combine differences in training conditions, proposal design, and inference protocols, making reported rankings difficult to interpret as evidence of design advantages. We establish a common reference across autoregressive, block-parallel, and semi-autoregressive drafting through a protocol spanning training, inference, and evaluation. Remeasuring available checkpoints and retraining six recipes on shared target-generated data substantially narrows the observed gaps. The remaining differences can then be assessed through their acceptance gains and execution costs.

Against this reference, component ablations identify two routes to better acceptance: improvements to supervision and context with little additional measured drafting overhead, exemplified by DCore, and more expensive conditioning whose benefits must repay its execution cost, as prefix-conditioned proposals do under sampled drafting.

Task uncertainty and proposal structure shape acceptance and budget returns, while serving load and target scale change relative costs and preferred configurations. Together, these findings connect controlled design comparisons to practical deployment decisions: prioritize low-overhead improvements, and select the drafter and budget jointly by end-to-end throughput under the intended workload and serving conditions. The resulting contribution is an empirical basis for judging both which advantages remain under common conditions and when those advantages become useful throughput gains.

## Limitations

**Coverage and recipe-level comparison.** The study covers two target sizes within one model family, chosen because most evaluated methods report results on both, enabling comparison with the original papers. To strengthen the comparison within this scope, we evaluate six drafter recipes across three families and ten benchmarks, remeasure released checkpoints, and retrain on shared target-generated data. We preserve defining recipe differences, so the findings concern complete recipes rather than isolated architectures. Matched profiles of both target sizes (Tab. 7) suggest that costlier drafters may become more competitive as their latency premium shrinks relative to target execution, provided their acceptance advantage persists. Experiments on larger targets and other model families remain necessary to assess this transfer and are left to future work.

**Serving portability.** Throughput depends on hardware, kernels, and workload. We use a common engine, optimize draft paths, and compare speedups against matched target-only baselines across budgets and concurrency. End-to-end throughput establishes performance differences; separate stage profiles diagnose costs without substituting for complete step measurements. Implementation boundaries, reference baselines, and evaluation repeats are documented in Apps. C, J, and K.

## Acknowledgments

Our implementation is built on SpecForge and SGLang. We thank their authors and maintainers for the training and serving foundations of this work.

We also thank the authors and maintainers of EAGLE (EAGLE-3), DFlash, D-PACE, AngelSlim (DFlare), Domino, and DeepSpec (DSpark), whose open-source implementations informed our training and evaluation code.

## References

- Talor Abramovich, Maor Ashkenazi, Izzy Putterman, Benjamin Chislett, Tiyasa Mitra, Bita Darvish Rouhani, Ran Zilberstein, and Yonatan Geifman. 2026. SPEED-Bench: A unified and diverse benchmark for speculative decoding. _arXiv preprint arXiv:2604.09557_ . ICML 2026.
- Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and Charles Sutton. 2021. Program synthesis with large language models. _arXiv preprint arXiv:2108.07732_ .
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_ .
- Jian Chen, Yesheng Liang, and Zhijian Liu. 2026. DFlash: Block Diffusion for Flash Speculative Decoding. _arXiv preprint arXiv:2602.06036_ .
- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. 2021. Evaluating large language models trained on code. _arXiv preprint arXiv:2107.03374_ .
- Longkai Cheng, Ximing Wang, Jiangcai Zhu, Kailai Shao, Chao Chen, and Haixiang Hu. 2026a. EDSD: Entropy-driven design for faster speculative decoding. In _Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 46243–46260, San Diego, California, United States. Association for Computational Linguistics.
- Xin Cheng, Xingkai Yu, Chenze Shao, Jiashi Li, Yunfan Xiong, Yi Qian, Jiaqi Zhu, Shirong Ma, Xiaokang Zhang, Jiasheng Ye, Qinyu Chen, Chengqi Deng, Jiping Yu, Damai Dai, Zhengyan Zhang, Yixuan Wei, Yixuan Tan, Wenkai Yang, Runxin Xu, and 14 others. 2026b. DSpark: Confidence-scheduled speculative decoding with semi-autoregressive generation. _arXiv preprint arXiv:2607.05147_ .
- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_ .
- DeepSeek-AI. 2024. DeepSeek-V3 technical report. _arXiv preprint arXiv:2412.19437_ .
- DeepSeek-AI. 2026. DeepSeek-V4-Pro-DSpark model card. Hugging Face.
- Yichao Fu, Peter Bailis, Ion Stoica, and Hao Zhang. 2024. Break the sequential dependency of LLM inference using lookahead decoding. In _International Conference on Machine Learning_ .
- Zhenyu He, Zexuan Zhong, Tianle Cai, Jason D Lee, and Di He. 2024. REST: Retrieval-based speculative decoding. In _Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_ .
- Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. 2021. Measuring mathematical problem solving with the math dataset. In _Advances in Neural Information Processing Systems Datasets and Benchmarks Track_ .
- Jianuo Huang, Yaojie Zhang, Qituan Zhang, Hao Lin, Hanlin Xu, and Linfeng Zhang. 2026. Domino: Decoupling causal modeling from autoregressive drafting in speculative decoding. _Preprint_ , arXiv:2605.29707.
- Mude Hui, Xin Huang, Jaime Campos Salas, Yue Sun, Nathan Pemberton, Xiang Song, Ashish Khetan, and George Karypis. 2026. P-EAGLE: Parallel-drafting EAGLE with scalable training. _arXiv preprint arXiv:2602.01469_ .
- Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida I. Wang, Armando SolarLezama, Koushik Sen, and Ion Stoica. 2025. Livecodebench: Holistic and contamination free evaluation of large language models for code. In _International Conference on Learning Representations_ .
- Carlos E. Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik Narasimhan. 2024. SWE-bench: Can language models resolve real-world github issues? In _International Conference on Learning Representations_ .
- Amirmohammad Karimi, Chao Gao, and Negar Hassanpour. 2026. DBLast: Dependent block drafting for stochastic speculative decoding. _arXiv preprint arXiv:2608.05448_ .
- Sungkyun Kim, Jaemin Kim, Yeongpil Cho, and Jiwon Seo. 2026. Runtime-controlled evaluation of speculative decoding methods. _Electronics_ , 15(14):3179.
- Maxime Labonne. 2024. Open-PerfectBlend. https://huggingface.co/datasets/mlabonne/ open-perfectblend.
- Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In _International Conference on Machine Learning_ .
- Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E. Gonzalez, and Ion Stoica. 2024a. From crowdsourced data to highquality benchmarks: Arena-hard and benchbuilder pipeline. _arXiv preprint arXiv:2406.11939_ .
- Xuechen Li, Tianyi Zhang, Yann Dubois, Rohan Taori, Ishaan Gulrajani, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. 2023. AlpacaEval: An automatic evaluator of instruction-following models. https://github.com/tatsu-lab/alpaca_eval.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024b. EAGLE-2: Faster inference of language models with dynamic draft trees. In _Conference on Empirical Methods in Natural Language Processing_ .
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024c. EAGLE: Speculative sampling requires rethinking feature uncertainty. In _International Conference on Machine Learning_ .
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025. Eagle-3: Scaling up inference acceleration of large language models via training-time test. In _Advances in Neural Information Processing Systems_ , volume 38, pages 136737–136756. Curran Associates, Inc.
- Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. 2024. Let's verify step by step. In _International Conference on Learning Representations_ .
- Hong Liu, Rui Cen, Junhan Shi, Guangshuo Qin, Jiebin Zhang, Tianyu Liu, Runzhi Fan, Guoliang Zhao, Ruobing Xie, Kai Zhang, Song Liu, Guanghua Yu, and Jianchen Zhu. 2026a. AngelSpec: Towards realworld high performance inference with speculative decoding. _arXiv preprint arXiv:2607.25852_ .
- Xiaoxuan Liu, Jiaxiang Yu, Jongseok Park, Ion Stoica, and Alvin Cheung. 2026b. Speculative decoding: Performance or illusion? _arXiv preprint arXiv:2601.11580_ .
- Luca Mainardi, Selcuk Sandikci, and Joaquin Vanschoren. 2026. An empirical study of speculative decoding for small language models. In _Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 5483–5497, Rabat, Morocco. Association for Computational Linguistics.
- Mathematical Association of America. 2025. American invitational mathematics examination (aime) 2025. https://maa.org/ maa-invitational-competitions/.
- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. 2024. SpecInfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems_ , pages 932–949.
- NVIDIA. 2026a. NVIDIA-Nemotron-3.5-Lightning30B-A3B-BF16 model card. Hugging Face.
- NVIDIA. 2026b. NVIDIA-Nemotron-3.5-Lightning30B-A3B-NVFP4-DFlash model card. Hugging Face.
- Yuma Oda, Ryan Mathieu, Roman Knyazhitskiy, and Artur Chakhvadze. 2026. Trees from marginals: Autoregressive drafting with factorized priors. _Preprint_ , arXiv:2607.06763.
- Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury, Anselm Levskaya, Jonathan Heek, Kefan Xiao, Shivani Agrawal, and Jeff Dean. 2023. Efficiently scaling transformer inference. In _Proceedings of Machine Learning and Systems_ .
- Qwen Team. 2026. Qwen3.8-27B model card. Hugging Face.
- Matan Rusanovsky, Yoav Miron, Roy Uziel, Omer Belhasin, Hao Guo, Ran Zilberstein, Maor Ashkenazi, and Michael Elad. 2026. LiLiCorr: Lightweight likelihood correlation of parallel drafts for speculative decoding. _arXiv preprint arXiv:2608.20530_ .
- Alexander Samarin, Sergei Krutikov, Anton Shevtsov, Sergei Skvortsov, Filipp Fisin, and Alexander Golubev. 2026. LK losses: Direct acceptance rate optimization for speculative decoding. _arXiv preprint arXiv:2602.23881_ . ICML 2026.
- Noam Shazeer. 2019. Fast transformer decoding: One write-head is all you need. _arXiv preprint arXiv:1911.02150_ .
- Mitchell Stern, Noam Shazeer, and Jakob Uszkoreit. 2018. Blockwise parallel decoding for deep autoregressive models. In _Advances in Neural Information Processing Systems_ .
- Shengyin Sun, Yiming Li, Xing Li, Yingzhao Lian, Weizhe Lin, Hui-Ling Zhen, Zhiyuan Yang, Chen Chen, Xianzhi Yu, Mingxuan Yuan, and Chen Ma. 2025. Scaling up, speeding up: A benchmark of speculative decoding for efficient LLM test-time scaling. _arXiv preprint arXiv:2509.04474_ .
- Tencent Hy Team. 2026. Hy4 preview. Official model repository.
- Tianyu Wu, Zhuohan Wang, Jonathan Geuter, Yu Yao, Weifan Jiang, Chengxi Zhang, Ju Li, and Minlan Yu. 2026a. Beyond the point mass: Acceptance-derived weights and distributional losses for speculative decoding. _arXiv preprint arXiv:2610.28355_ .
- Tianyu Wu, Yu Yao, Zhenting Qi, Han Zheng, Zhuohan Wang, Haoran Ma, Lawrence Liao, Himabindu Lakkaraju, Ju Li, and Yilun Du. 2026b. D-PACE: Dynamic position-aware cross-entropy for parallel speculative drafting. _Preprint_ , arXiv:2605.18810.
- Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. 2024. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In _Findings of the Association for Computational Linguistics: ACL 2024_ , pages 7655–7671.
- Xiaomi MiMo. 2026. Xiaomi MiMo partners with TileRT: 1T model breaks 1000 tokens/s output speed for the first time. Official technical announcement.
- Minghao Yan, Saurabh Agarwal, and Shivaram Venkataraman. 2025. Decoding speculative decoding. In _Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies_ , pages 6460–6473.
- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. 2025. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_ .
- Jiebin Zhang, Zhenghan Yu, Song Liu, Eugene J Yu, Zheng Li, Dawei Zhu, Jiangshan Duo, Weimin Xiong, Yifan Song, Guanghua Yu, Jianchen Zhu, and Sujian Li. 2026. DFlare: Scaling up draft capacity for block diffusion speculative decoding. _arXiv preprint arXiv:2606.02091_ .
- Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica. 2023. Judging llm-as-a-judge with mt-bench and chatbot arena. In _Advances in Neural Information Processing Systems Datasets and Benchmarks Track_ .
- Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. 2024. SGLang: Efficient execution of structured language model programs. In _Advances in Neural Information Processing Systems_ .

## A Training Details

**Optimization.** Tab. 2 lists the shared optimization settings and Eagle-3's family-specific schedule.

| | BP / Semi-AR | Eagle-3 |
|---|---|---|
| Epochs | 3 | 3 |
| Learning rate | 6e−4 | 1e−4 |
| Warmup ratio | 0.04 | 0.015 |
| Gradient clip | 1.0 | 0.5 |
| Optimiser | AdamW (0.9, 0.999) | AdamW (0.9, 0.999) |
| Weight decay | 0 | 0 |
| LR schedule | cosine → 0 | cosine → 0 |
| Precision | bf16, FSDP | bf16, FSDP |

Table 2: Training settings. Common settings such as epochs, optimizer, and precision are unified across the two columns. The left column is shared by DFlash, DFlare, D-PACE, Domino, DSpark, and DCore; Eagle-3 keeps its family-specific defaults.

**Evaluated recipes.** Tab. 3 summarizes the recipes used in our comparison; the original papers provide their full architectural and objective definitions (Li et al., 2025; Chen et al., 2026; Zhang et al., 2026; Wu et al., 2026b; Huang et al., 2026; Cheng et al., 2026b). DFlash, D-PACE, Domino, and DSpark share a projection over five target layers; DFlare uses draft-layer-specific projections over nine. Eagle-3 fuses three target layers and uses a reduced 32k draft vocabulary. App. G specifies DCore's combined recipe. Parallel and semi-AR checkpoints are trained separately for each budget.

Table 3: The evaluated drafter recipes viewed through the common framework. We use AR for autoregressive, Block Parallel for block-parallel, and Semi-AR for semi-autoregressive.

| Drafter | Family | Architectural distinction | Training target |
|---|---|---|---|
| Eagle-3 | AR | Token-conditioned decoder with target-layer fusion and a reduced draft vocabulary | KL to target next-token distributions |
| DFlash | Block Parallel | Shared projection over selected target layers; masked block input | Decayed cross-entropy |
| DFlare | Block Parallel | Per-draft-layer target-state mixing | Decayed cross-entropy |
| D-PACE | Block Parallel | Parallel backbone with acceptance-oriented position weighting | D-PACE weighted cross-entropy |
| Domino | Semi-AR | Parallel backbone plus a correction head and curriculum | Base/final cross-entropy curriculum |
| DSpark | Semi-AR | Parallel backbone with a token-dependent correction path | Decayed CE, distribution matching, and confidence BCE |
| DCore | Block Parallel | Five-layer DFlash backbone with DFlare target-layer mixing | D-PACE weighted cross-entropy |

**Objective settings.** Eagle-3 uses target-distribution KL without feature regression. DFlash and the evaluated DFlare use fixed exponential position decay with $\gamma = 7$ for a block of 16; D-PACE retains its published position weights. Domino retains its base/final cross-entropy curriculum, with the base-loss coefficient decreasing linearly from one to zero. DSpark keeps decayed cross-entropy, L1 distribution matching, and confidence BCE with coefficients (0.1, 0.9, 1.0) and a detached soft confidence target, following Cheng et al. (2026b). Its confidence head remains part of training, while its serving policy is excluded as described in App. C. The separate loss-ablation sweep is specified in App. M.

**Response regeneration and prompts.** Each target regenerates responses to the Open-PerfectBlend prompts with thinking disabled, temperature 0, a 4096-token generation cap, and seed 42, yielding one shared training corpus per target.

**Training-seed robustness.** We retrain DCore on Qwen3-4B at budget 8 with three seeds, each controlling both data shuffling and initialization. Across seeds, entropy-half mean $\tau$ varies by at most 0.03 under every temperature pair (Tab. 5), so the recipe comparison is not driven by a favorable seed. We deliberately reduce these runs to 256 block anchors per sequence, half of the 512 used for the Tab. 1 checkpoint; they remain within 0.1 of it, so the anchor count also has a limited effect.

Table 5: **Training-seed robustness (DCore, Qwen3-4B, budget** 8 **).** Mean _τ_ over each entropy half. Each seed sets both data shuffling and initialization. The last row is the Tab. 1 checkpoint.

| Seed | Anchors | 0\|0 Low | 0\|0 High | 1\|0 Low | 1\|0 High | 1\|1 Low | 1\|1 High |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 5.53 | 3.96 | 4.84 | 3.27 | 4.88 | 3.34 |
| 1 | 256 | 5.53 | 3.96 | 4.83 | 3.27 | 4.87 | 3.33 |
| 42 | 256 | 5.53 | 3.96 | 4.82 | 3.29 | 4.89 | 3.34 |
| Tab. 1 | 512 | 5.57 | 4.05 | 4.91 | 3.33 | 4.97 | 3.42 |

## B Serving and Measurement Details

**Lossless verification.** For target distribution $p$ and a sampled proposal $\hat{x} \sim q$, rejection sampling accepts with probability $\min\{1, p(\hat{x})/q(\hat{x})\}$ and, on rejection, draws from $p'(v) \propto [p(v) - q(v)]_+$, preserving the target distribution (Leviathan et al., 2023; Chen et al., 2023). Expected token acceptance is

$$\alpha(p, q) = \sum_v \min\{p(v), q(v)\} = 1 - \mathrm{TV}(p, q). \tag{3}$$

For a greedy draft, $q_j$ is a point mass at $\hat{x}_j$, giving

$$\Pr[\text{accept } \hat{x}_j] = p_j(\hat{x}_j), \tag{4}$$

$$p'_j(v) = p_j(v) \frac{\mathbf{1}[v \neq \hat{x}_j]}{1 - p_j(\hat{x}_j)}. \tag{5}$$

The residual is used only after rejection, when its denominator is nonzero. At $T_t = 0$, acceptance reduces to greedy-token agreement. For sampled proposals it reaches one at $q = p$, without generally ordering sampled and greedy drafts. For comparison, independent sampling followed by token-equality verification yields

$$\mathbb{E}[\alpha_{\text{indep}}] = \sum_v p(v)q(v), \tag{6}$$

which is no greater than maximal-coupling acceptance for fixed $p, q$. Our $1|1$ comparison excludes Eagle-3 trees, whose deterministic candidate selection requires separate tree verification.

Table 4: Drafter parameters (millions) under both targets. LAYERS is the number of drafter decoder layers. FUSION is the projection from the selected target layers into the drafter width: a shared projection over five layers for DFlash, D-PACE, Domino, and DSpark; per-draft-layer projections over nine layers for DFlare and DCore; a three-layer fusion FC for Eagle-3. BACKBONE is the transformer decoder stack. CORR. is the within-block correction module (Domino's correction head, DSpark's token-dependent correction path). HEAD is the output unembedding; entries marked with † are the frozen LM head shared with the target model—not trained, but executed in every draft forward pass and therefore included in TOTAL. All other columns are trainable. The target embedding table reused by all drafters is excluded. The counts are independent of the draft block size, which only sets the number of mask placeholders per drafted block.

| Drafter | LAYERS | 4B FUSION | 4B BACKBONE | 4B CORR. | 4B HEAD | 4B TOTAL | 8B FUSION | 8B BACKBONE | 8B CORR. | 8B HEAD | 8B TOTAL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Eagle-3 | 1 | 19.7 | 116.7 | — | 81.9 | 218.2 | 50.3 | 218.1 | — | 131.1 | 399.5 |
| DFlash | 5 | 32.8 | 504.7 | — | 389.0† | 926.4 | 83.9 | 964.7 | — | 622.3† | 1671.0 |
| DFlare | 5 | 26.2 | 504.7 | — | 389.0† | 919.8 | 41.9 | 964.7 | — | 622.3† | 1629.0 |
| D-PACE | 5 | 32.8 | 504.7 | — | 389.0† | 926.4 | 83.9 | 964.7 | — | 622.3† | 1671.0 |
| Domino | 5 | 32.8 | 504.7 | 50.8 | 389.0† | 977.2 | 83.9 | 964.7 | 55.9 | 622.3† | 1726.9 |
| DSpark | 5 | 32.8 | 504.7 | 77.8 | 389.0† | 1004.2 | 83.9 | 964.7 | 77.8 | 622.3† | 1748.8 |
| DCore | 5 | 26.2 | 504.7 | — | 389.0† | 919.8 | 41.9 | 964.7 | — | 622.3† | 1629.0 |
| Target | — | | | | total parameters: | 4022.5 | | | | total parameters: | 8190.7 |

**Serving configuration.** Measurements use eight single-GPU SGLang replicas, with concurrency $C$ per replica and $8C$ requests in flight. All methods and the target-only baseline share bf16 precision, FlashInfer attention and CUDA graphs within each sweep. App. C specifies execution and timing boundaries; App. K defines the request-throughput metric.

**Benchmark configuration and SpecMix.** Benchmarks run zero-shot with a 2048-token generation cap. SPECMIX pools GSM8K (500), MATH-500 (500), AIME25 (30), HumanEval (164), MBPP (257), LiveCodeBench (500), MT-Bench (80), AlpacaEval (500), Arena-Hard (500), and SWE-Bench (300). Its 3331 prompts are shuffled once with a fixed seed and shared across methods and concurrencies.

## C Serving Implementation and Stage Costs

All methods use a common SGLang fork. Tab. 6 documents step execution; Tab. 7 reports matched device-stage medians at $0|0$, $C=1$ on both targets and budgets.

**Engine and configuration.** We use SGLang v0.5.14, FlashInfer 0.6.12, PyTorch 2.9.1, and CUDA 12.8 on H800 GPUs. Both greedy and sampled draft paths use CUDA-graph replay across the measured batch sizes, with device-resident acceptance handling. DSpark's confidence head and adaptive-length policy are disabled at inference, excluding general serving budget control from the fixed-budget comparison.

**Budget convention.** The verification budget $B$ counts the window including its committed/bonus token convention. For context-only anchors, block size is $B$; the anchor supplies context and is not a draft position. DSpark's predictive anchor uses block size $B - 1$, aligning verification windows across serving paths. Eagle-3's default $B=60$ is reported separately.

**Timing and profiling scope.** CUDA-event timers measure proposal generation, verification, acceptance, and the complete device step; Tab. 7 reports stage medians. Throughput is measured separately without stage timers. Timers follow worker boundaries: Eagle-3's verification region includes auxiliary mask and bonus handling. _Resid._ covers device work outside named stages, included in the complete device step.

**Matched cost observations.** Across the 32 greedy $C=1$ configurations, the host/device step-time gap ∆ is at most 0.10 ms (1.6% of the recorded step). Target-forward medians among the six parallel and semi-AR recipes differ by at most 0.01 ms within a configuration. These diagnostics assess launch overhead and verification costs under matched configurations.

Table 6: Execution stages of one speculative decode step, using the labels in Tab. 7. AR and parallel/semi-AR drafters differ in proposal generation and cache resynchronization; a dash denotes an absent stage. Model forwards use CUDA-graph replay and accepted-length bookkeeping stays on device. The table describes greedy drafts; sampled paths also use graph replay, with distribution-dependent sampling tails outside the rollout graph.

| Stage | AUTOREGRESSIVE DRAFTER | BLOCK-PARALLEL AND SEMI-AR DRAFTERS | EXECUTION |
|---|---|---|---|
| Setup | Allocates the drafter's key–value slots for the whole rollout and builds its positions and forward metadata in one pass, sized from an upper bound so that no per-step count is read back. | Writes the draft block — the previous step's bonus token, then mask tokens — with its positions and cache slots, and gathers its input embeddings from the target's embedding table. | Metadata kernels ahead of the replay. Timed for the autoregressive drafter, part of RESID. for the others. |
| Rollout | Every drafter forward and, between consecutive forwards, the top-$k$ expansion that turns one step's logits into the next step's input, with the running score and parent bookkeeping. | One forward over the whole block, with the output head and argmax that turn its hidden states into the proposal; Domino's and DSpark's correction paths run here as fused kernels. | One replayed graph, holding all of the work in this row. |
| Proposal assembly | One kernel writes the verification mask in the attention backend's bit-packed layout, the proposal's positions, and the three retrieval arrays acceptance indexes with. | — The block is contiguous and causal, so verification needs no custom mask and no retrieval arrays. | One kernel launch, writing straight into the verification graph's buffers. |
| Target forward | The target verifies the entire proposal in one forward using the shared target model and serving framework. | | CUDA-graph replay for the target forward. |
| Acceptance | Constructs the target's distribution where the protocol needs one, runs the tree or chain acceptance kernel, then extracts the bonus token; above top-$k$ one the accepted path is compacted to the front of the cache. | Compares the block against the target's argmax, or against its distribution at a sampled target; one kernel writes the accepted length, the commit length, the bonus token, the output tokens and the new sequence lengths. | Device-resident kernels writing preallocated buffers. The host's view of the accepted length is deliberately lagging. |
| Resync | A drafter forward over the tokens verification has just committed, which both refreshes its key–value cache and emits the first candidate of the next rollout. | The target's hidden states for the committed prefix, projected to the drafter's width and written into the drafter's key–value cache. | A third replayed graph for the autoregressive drafter, one fused kernel for the others. |

Table 7: Device-stage latency (ms), greedy decoding ($0|0$), one request per replica. Entries are medians over timed steps with CUDA graphs enabled. _Rollout_ measures proposal compute; _Total_ includes its bracketing stages. _Drafter resync_ updates the cache through KV writes or an AR forward. A dash denotes an absent stage. Eagle-3's _Target fwd._ includes bonus handling and tree cache compaction, giving an upper bound on forward time. _Resid._ captures device work outside named timers; _Device_ records the complete device step. ∆ is host minus device step time. These profiles diagnose stage costs; Fig. 5 reports end-to-end speedup from unprofiled runs. App. C defines the timing boundaries.

| Drafter | Rollout | Total | Target fwd. | Acceptance | KV write | Resync fwd. | Resid. | Device | ∆ |
|---|---|---|---|---|---|---|---|---|---|
| **QWEN3-4B, budget 8** | | | | | | | | | |
| Eagle-3 (7/1/8) | 2.02 | 2.14 | 4.57 | 0.025 | — | 0.320 | 0.010 | 7.07 | 0.020 |
| Eagle-3 (7/4/8) | 2.44 | 2.47 | 4.82 | 0.026 | — | 0.430 | 0.000 | 7.75 | 0.020 |
| DFlash | 1.28 | 1.31 | 4.54 | 0.018 | 0.076 | — | 0.266 | 6.21 | 0.090 |
| DFlare | 1.28 | 1.31 | 4.55 | 0.018 | 0.070 | — | 0.262 | 6.21 | 0.090 |
| D-PACE | 1.28 | 1.31 | 4.54 | 0.018 | 0.077 | — | 0.255 | 6.20 | 0.100 |
| Domino | 1.66 | 1.69 | 4.54 | 0.018 | 0.077 | — | 0.265 | 6.59 | 0.090 |
| DSpark | 1.74 | 1.77 | 4.54 | 0.046 | 0.140 | — | 0.164 | 6.66 | 0.030 |
| DCore | 1.28 | 1.31 | 4.54 | 0.018 | 0.070 | — | 0.272 | 6.21 | 0.100 |
| **QWEN3-4B, budget 16** | | | | | | | | | |
| Eagle-3 (15/1/16) | 4.26 | 4.39 | 4.66 | 0.028 | — | 0.330 | 0.010 | 9.42 | 0.020 |
| Eagle-3 (7/10/16) | 2.48 | 2.52 | 4.91 | 0.029 | — | 0.440 | 0.010 | 7.91 | 0.020 |
| DFlash | 1.29 | 1.32 | 4.62 | 0.021 | 0.079 | — | 0.270 | 6.31 | 0.090 |
| DFlare | 1.29 | 1.32 | 4.63 | 0.021 | 0.084 | — | 0.265 | 6.32 | 0.080 |
| D-PACE | 1.29 | 1.32 | 4.62 | 0.021 | 0.079 | — | 0.270 | 6.31 | 0.090 |
| Domino | 2.12 | 2.15 | 4.62 | 0.021 | 0.080 | — | 0.259 | 7.13 | 0.100 |
| DSpark | 2.15 | 2.18 | 4.62 | 0.047 | 0.140 | — | 0.183 | 7.17 | 0.030 |
| DCore | 1.29 | 1.33 | 4.63 | 0.021 | 0.085 | — | 0.264 | 6.33 | 0.080 |
| **QWEN3-8B, budget 8** | | | | | | | | | |
| Eagle-3 (7/1/8) | 2.58 | 2.61 | 6.89 | 0.025 | — | 0.440 | 0.010 | 9.98 | 0.020 |
| Eagle-3 (7/4/8) | 2.91 | 2.94 | 7.18 | 0.026 | — | 0.550 | 0.000 | 10.7 | 0.000 |
| DFlash | 1.74 | 1.77 | 6.84 | 0.018 | 0.120 | — | 0.262 | 9.01 | 0.060 |
| DFlare | 1.74 | 1.77 | 6.85 | 0.018 | 0.088 | — | 0.264 | 8.99 | 0.080 |
| D-PACE | 1.74 | 1.77 | 6.84 | 0.018 | 0.120 | — | 0.262 | 9.01 | 0.060 |
| Domino | 2.12 | 2.15 | 6.84 | 0.018 | 0.120 | — | 0.272 | 9.40 | 0.050 |
| DSpark | 2.21 | 2.24 | 6.84 | 0.046 | 0.200 | — | 0.114 | 9.44 | 0.030 |
| DCore | 1.74 | 1.77 | 6.84 | 0.018 | 0.089 | — | 0.273 | 8.99 | 0.080 |
| **QWEN3-8B, budget 16** | | | | | | | | | |
| Eagle-3 (15/1/16) | 5.63 | 5.67 | 6.99 | 0.027 | — | 0.450 | 0.060 | 13.2 | 0.000 |
| Eagle-3 (7/10/16) | 3.01 | 3.05 | 7.30 | 0.029 | — | 0.570 | 0.050 | 11.0 | 0.000 |
| DFlash | 1.75 | 1.79 | 6.96 | 0.021 | 0.120 | — | 0.259 | 9.15 | 0.060 |
| DFlare | 1.75 | 1.78 | 6.97 | 0.021 | 0.081 | — | 0.268 | 9.12 | 0.090 |
| D-PACE | 1.75 | 1.79 | 6.96 | 0.021 | 0.120 | — | 0.259 | 9.15 | 0.060 |
| Domino | 2.59 | 2.62 | 6.96 | 0.020 | 0.120 | — | 0.260 | 9.98 | 0.020 |
| DSpark | 2.62 | 2.66 | 6.96 | 0.047 | 0.200 | — | 0.123 | 9.99 | 0.010 |
| DCore | 1.75 | 1.78 | 6.97 | 0.021 | 0.081 | — | 0.268 | 9.12 | 0.090 |

## D Verification Protocols of the Published Baselines

Tab. 8 records source-method verification rules, training data, and released checkpoints at the listed repository revisions.

**Source-specific verification.** DFlare uses deterministic proposals with a sampled target (Eq. (4)). Eagle-3 constructs deterministic top-$k$ trees, whose acceptance also depends on candidate traversal. Domino's Transformers path uses independent sampling and token equality (Eq. (6)); DFlash and DSpark use maximal coupling (Eq. (3)), and D-PACE inherits DFlash's verifier. App. B gives our common verification rules.

**Checkpoint provenance.** Released-checkpoint measurements use the linked weights, including AngelSlim's Qwen3 Eagle-3 checkpoints. D-PACE has no released weights and enters only the retrained comparison. Its reported training corpus reuses DFlash data for Qwen3-4B and ShareGPT for Qwen3-8B. Dataset sizes are transcribed from the source reports.

Table 8: **Verification protocols, training sets and released weights of the published baselines.** _Tt_ and _Td_ are the target and draft temperatures the pinned commit's code actually reaches, not the flag value; one row per pair. _x_ ˆ is the drafted token, _p, q_ the target and drafter distributions, _R_ the rejected set. NPT2/CA/S3.5/OPB = Nemotron-Post-Training-Dataset-v2 / CodeAlpaca / Step-3.5-Flash-SFT / Open-PerfectBlend; n/r = unreported. _∗_ D-PACE's 4B setting; its 8B corpus is ShareGPT.

| Tt | Td | ACCEPTANCE RULE | RESAMPLING RULE | LOSSLESS COUPLING | DATASET | SAMPLES |
|---|---|---|---|---|---|---|
| **Eagle-3** — SafeAILab/EAGLE @ cb7e0841; third-party weights Qwen3-4B, Qwen3-8B | | | | | | |
| 0 | 0 | 1[ˆx = arg max p] | — (bonus = arg max p) | ✓ δ | n/r | n/r |
| T | 0 | min{1, p(ˆx)/1} = p(ˆx); q(ˆx) is the constant 1 | p(v) 1[v ∉ R] / (1 − Σ_{u∈R} p(u)) | ✓ δ | | |
| **DFlash**, authors' repository — z-lab/dflash @ 07ebd93d; weights Qwen3-4B, Qwen3-8B | | | | | | |
| 0 | 0 | 1[ˆx = arg max p] | — (bonus = arg max p) | ✓ δ | NPT2+CA | 800K |
| 1 | 1 | min{1, p(ˆx)/q(ˆx)} | (p − q)+ / Σ_v (p − q)+ | ✓ maximal | | |
| **DFlare** — Tencent/AngelSlim @ 9366604d; weights Qwen3-4B, Qwen3-8B | | | | | | |
| 0 | 0 | 1[ˆx = arg max p] | — (bonus = arg max p) | ✓ δ | NPT2+CA +S3.5 | 2.4M |
| 1 | 0 | p(ˆx), i.e. 1[ˆx = y] with y ∼ p and q = δ_ˆx | — (bonus = y ∼ p) | ✓ δ | | |
| **D-PACE**, training code only — Lucas-TY/D-PACE @ f36bad6e; _no public weights_ | | | | | | |
| 0 | 0 | 1[ˆx = arg max p] | — (bonus = arg max p) | ✓ δ | NPT2+CA∗ | 100K∗ |
| 1 | 1 | min{1, p(ˆx)/q(ˆx)} | (p − q)+ / Σ_v (p − q)+ | ✓ maximal | | |
| **Domino**, Transformers path — jianuo-huang/Domino @ 44e1e691; weights Qwen3-4B, Qwen3-8B | | | | | | |
| 0 | 0 | 1[ˆx = arg max p] | — (bonus = arg max p) | ✓ δ | OPB | 1.42M |
| 1 | 1 | 1[ˆx = y] with y ∼ p, so E[α] = Σ_v p(v)q(v) | — (bonus = y ∼ p) | ✓ independent | | |
| **DSpark** — deepseek-ai/DeepSpec @ 005e03b8; weights Qwen3-4B, Qwen3-8B | | | | | | |
| 1 | 1 | min{1, p(ˆx)/q(ˆx)} | (p − q)+ / Σ_v (p − q)+ | ✓ maximal | OPB | 1.3M |

## E Published and Aligned Acceptance Lengths

Tab. 9 distinguishes published acceptance lengths (A), released-checkpoint remeasurement (Ì), and shared-data recipe retraining (\Ì). Published values are transcribed from the source main tables, with Eagle-3's Qwen3 results taken from DFlash. 1 Blue and orange shading indicate acceptance increases and decreases relative to the preceding column.

Fig. 1 summarizes four budget-16 recipes at target temperature 1. The measured stages use $1|0$, three-repeat means, and a shared 149.9 TPS target-only reference; published bars retain their source protocols and references.

Table 9: **Acceptance length, as published, as re-measured and as re-trained.** Three columns per benchmark: A is _τ_ exactly as reported by the source paper, the only column taken from the literature; Ì re-runs that method's released checkpoint, and \Ì a drafter we retrain on one common training set, both under the single protocol of App. B. $T_t|T_d$ is the target and draft temperature pair set by each method's own evaluation code (Tab. 8); parenthesised numbers are verification budgets. '—' marks a configuration the paper does not report (A) or a drafter with no released weights (Ì). **Shading shows within-row changes** : each measured cell is filled by its percentage change in _τ_ against the cell to its left (legend below), grey where that cell is '—'. Cross-method comparisons use matched budgets and temperature pairs.

| Tt\|Td | Method | GSM8K A | GSM8K Ì | GSM8K \Ì | MATH A | MATH Ì | MATH \Ì | HE A | HE Ì | HE \Ì | MBPP A | MBPP Ì | MBPP \Ì | LCB A | LCB Ì | LCB \Ì | AIME25 A | AIME25 Ì | AIME25 \Ì | MT-B A | MT-B Ì | MT-B \Ì |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-4B** | | | | | | | | | | | | | | | | | | | | | | |
| 0\|0 | Eagle-3(16) | 3.30 | 3.33 | 6.33 | 3.08 | 3.14 | 6.09 | 3.05 | 3.11 | 5.51 | 2.95 | 2.98 | 5.34 | 2.91 | 3.01 | 5.28 | 3.05 | 3.10 | 5.52 | 3.02 | 2.93 | 3.75 |
| 0\|0 | Eagle-3(60) | 3.77 | 3.85 | 7.05 | 3.52 | 3.63 | 6.91 | 3.47 | 3.53 | 6.36 | 3.38 | 3.43 | 6.21 | 3.22 | 3.39 | 6.11 | 3.51 | 3.59 | 6.49 | 3.49 | 3.33 | 4.51 |
| 0\|0 | DFlash(16) | 6.53 | 6.23 | 8.05 | 7.84 | 7.87 | 7.56 | 6.64 | 6.49 | 6.00 | 6.09 | 5.70 | 5.50 | 7.09 | 6.70 | 5.88 | 7.27 | 7.08 | 6.41 | 4.35 | 3.27 | 3.50 |
| 0\|0 | DFlare(16) | 7.93 | 7.66 | 8.17 | 8.97 | 8.96 | 7.68 | 7.17 | 6.97 | 6.07 | 7.08 | 6.55 | 5.58 | — | 7.64 | 5.96 | 8.35 | 8.07 | 6.37 | 5.30 | 4.04 | 3.59 |
| 0\|0 | D-PACE(16) | 5.54 | — | 8.48 | 6.61 | — | 7.97 | 5.54 | — | 6.16 | 4.99 | — | 5.71 | — | — | 6.28 | — | — | 6.87 | 3.79 | — | 3.51 |
| 0\|0 | Domino(16) | 10.12 | 8.96 | 9.14 | 9.01 | 8.36 | 8.59 | 7.02 | 6.80 | 6.95 | 7.11 | 6.34 | 6.48 | 6.86 | 6.53 | 6.65 | 7.49 | 7.18 | 7.47 | 5.12 | 3.84 | 4.03 |
| 1\|0 | Eagle-3(16) | 3.22 | 3.24 | 5.91 | 2.99 | 2.97 | 5.29 | 3.01 | 3.03 | 5.21 | 2.89 | 2.92 | 4.98 | 2.77 | 2.76 | 4.74 | 2.79 | 2.76 | 4.41 | 2.95 | 2.77 | 3.51 |
| 1\|0 | Eagle-3(60) | 3.68 | 3.75 | 6.74 | 3.44 | 3.43 | 6.13 | 3.39 | 3.45 | 6.08 | 3.33 | 3.36 | 5.91 | 3.14 | 3.13 | 5.51 | 3.20 | 3.23 | 5.24 | 3.36 | 3.20 | 4.19 |
| 1\|0 | DFlare(16) | 7.14 | 6.69 | 6.91 | 7.34 | 6.40 | 5.69 | 6.43 | 6.12 | 5.38 | 6.39 | 5.75 | 5.07 | — | 6.27 | 4.97 | 5.20 | 4.86 | 4.25 | 4.77 | 3.55 | 3.19 |
| 1\|1 | DFlash(16) | 6.00 | 5.34 | 6.71 | 6.67 | 5.85 | 5.58 | 6.04 | 5.46 | 5.13 | 5.66 | 4.80 | 4.49 | 6.50 | 5.16 | 4.59 | 4.92 | 4.65 | 4.28 | 4.07 | 2.80 | 2.96 |
| 1\|1 | D-PACE(16) | 5.31 | — | 7.27 | 5.73 | — | 6.05 | 5.19 | — | 5.49 | 4.73 | — | 5.02 | — | — | 5.17 | — | — | 4.60 | 3.49 | — | 3.04 |
| 1\|1 | Domino(16) | 8.61 | 7.97 | 8.14 | 7.35 | 6.59 | 6.75 | 6.30 | 6.09 | 6.34 | 6.36 | 5.50 | 5.75 | 6.45 | 5.25 | 5.39 | 4.83 | 5.15 | 5.22 | 4.56 | 3.39 | 3.54 |
| 1\|1 | DSpark(7) | 6.11 | 6.13 | 6.09 | 5.70 | 5.74 | 5.54 | 5.38 | 5.49 | 5.32 | 5.13 | 5.15 | 5.01 | 4.86 | 5.04 | 4.94 | 4.89 | 4.87 | 4.79 | 3.64 | 3.64 | 3.57 |
| **Qwen3-8B** | | | | | | | | | | | | | | | | | | | | | | |
| 0\|0 | Eagle-3(16) | 3.23 | 3.26 | 6.42 | 3.02 | 3.14 | 6.30 | 3.17 | 3.23 | 5.86 | 2.82 | 2.91 | 5.55 | 2.65 | 2.95 | 5.75 | 3.00 | 3.10 | 5.80 | 2.83 | 2.73 | 3.97 |
| 0\|0 | Eagle-3(60) | 3.71 | 3.78 | 7.12 | 3.49 | 3.63 | 7.05 | 3.65 | 3.76 | 6.61 | 3.25 | 3.41 | 6.46 | 3.03 | 3.34 | 6.42 | 3.44 | 3.53 | 6.61 | 3.26 | 3.15 | 4.67 |
| 0\|0 | DFlash(16) | 6.54 | 6.24 | 8.04 | 7.87 | 7.77 | 7.60 | 6.50 | 6.47 | 6.21 | 5.95 | 5.65 | 5.49 | 7.27 | 7.08 | 6.54 | 7.08 | 6.73 | 6.20 | 4.24 | 3.22 | 3.40 |
| 0\|0 | DFlare(16) | 7.88 | 7.59 | 8.36 | 8.95 | 8.85 | 7.88 | 7.08 | 7.04 | 6.54 | 6.86 | 6.41 | 5.75 | — | 7.97 | 6.80 | 8.12 | 7.87 | 6.49 | 5.09 | 3.95 | 3.57 |
| 0\|0 | Domino(16) | 10.03 | 9.19 | 9.57 | 9.43 | 8.52 | 9.04 | 7.39 | 7.11 | 7.60 | 7.04 | 6.43 | 6.71 | 7.04 | 7.06 | 7.60 | 7.41 | 7.10 | 7.49 | 5.18 | 3.91 | 4.06 |
| 1\|0 | Eagle-3(16) | 3.12 | 3.14 | 5.94 | 2.91 | 2.90 | 5.39 | 3.05 | 3.05 | 5.21 | 2.74 | 2.79 | 5.06 | 2.57 | 2.59 | 5.18 | 2.74 | 2.67 | 4.64 | 2.70 | 2.53 | 3.59 |
| 1\|0 | Eagle-3(60) | 3.59 | 3.66 | 6.73 | 3.38 | 3.37 | 6.27 | 3.54 | 3.55 | 6.06 | 3.16 | 3.25 | 5.95 | 2.92 | 2.95 | 5.94 | 3.18 | 3.11 | 5.37 | 3.05 | 2.91 | 4.28 |
| 1\|0 | DFlare(16) | 7.07 | 6.49 | 6.88 | 7.18 | 6.20 | 5.78 | 5.76 | 5.60 | 5.31 | 5.77 | 5.28 | 4.87 | — | 6.49 | 5.58 | 5.24 | 4.69 | 4.34 | 4.37 | 3.37 | 3.13 |
| 1\|1 | DFlash(16) | 5.98 | 5.18 | 6.16 | 6.40 | 5.71 | 5.35 | 5.52 | 5.18 | 4.87 | 5.21 | 4.55 | 4.27 | 6.69 | 5.29 | 4.68 | 4.73 | 4.65 | 4.14 | 3.80 | 2.79 | 2.85 |
| 1\|1 | Domino(16) | 8.34 | 7.97 | 8.82 | 7.20 | 6.59 | 7.46 | 5.98 | 6.10 | 6.70 | 6.02 | 5.64 | 6.07 | 6.72 | 5.72 | 6.23 | 4.92 | 5.23 | 5.85 | 4.61 | 3.49 | 3.67 |
| 1\|1 | DSpark(7) | 6.17 | 6.22 | 6.21 | 5.78 | 5.80 | 5.78 | 5.52 | 5.50 | 5.43 | 5.16 | 5.15 | 5.16 | 5.17 | 5.28 | 5.30 | 5.01 | 4.98 | 4.98 | 3.72 | 3.68 | 3.60 |

Fill: change in _τ_ against the cell to its left. Rose / fell , from 2/5/10/25/60%; <2% unshaded.

1 Eagle-3(16), Eagle-3(60), and DFlash: Chen et al. (2026), Tab. 1; DFlare: Zhang et al. (2026), Tab. 1; D-PACE: Wu et al. (2026b), Tab. 1, depth 5L; Domino: Huang et al. (2026), Tab. 1; DSpark: Cheng et al. (2026b), Tab. 1.

## F Task Entropy and Acceptance

**Entropy measurement and grouping.** The target generates greedily, and we compute entropy $H$ from its raw $T=1$ next-token probabilities at each generated position. We average within each response, then across at most 500 prompts per benchmark, giving responses equal weight. The available top-64 log-probabilities yield a lower bound on full-vocabulary entropy. Tab. 10 reports both targets; the five lowest-entropy benchmarks form LOW-ENTROPY, and the remaining five form HIGH-ENTROPY.

**Acceptance under the three temperature settings.** The rules in App. B show that $0|0$ tests greedy-token agreement, $1|0$ depends on target probability at the proposed token, and $1|1$ depends on distributional overlap (Eq. (3)). Task entropy describes continuation uncertainty; together with draft–target agreement, it helps interpret the workload patterns in Section 6.

**Continuous analysis.** Fig. 7 complements the grouping with benchmark-level Pearson correlations. Entropy–acceptance correlations are −0.86, −0.84, and −0.86 for Eagle-3, DFlash, and DSpark, respectively. The accompanying script records the benchmark means and correlations; the caption specifies the measured configurations and budget return calculation.

Figure 7: **Continuous task variation, without an entropy split.** Each method has one point per benchmark (Qwen3-8B, $1|0$). Left: $B=16$ acceptance length. Right: throughput change $100(\mathrm{TPS}_{16}/\mathrm{TPS}_{8} - 1)$, using three-repeat means from the evaluation logs. Entropy follows Tab. 10. Eagle-3 widens a tree using one checkpoint; DFlash and DSpark use budget-specific checkpoints. Points summarize benchmark-level associations.

Table 10: Target-model token-distribution entropy _H_ per benchmark, in nats (_±_ std. across prompts), sorted by the Qwen3-8B column. The rule separates the five LOW-ENTROPY from the five HIGH-ENTROPY benchmarks of Tab. 1: that grouping is exactly the top and bottom half of this ordering, under either target.

| DATASET | QWEN3-4B | QWEN3-8B |
|---|---|---|
| LCB | 0.064 ± 0.057 | 0.069 ± 0.065 |
| GSM8K | 0.124 ± 0.054 | 0.142 ± 0.059 |
| MATH-500 | 0.171 ± 0.088 | 0.192 ± 0.094 |
| MBPP | 0.128 ± 0.066 | 0.195 ± 0.076 |
| HumanEval | 0.133 ± 0.050 | 0.209 ± 0.071 |
| Alpaca | 0.261 ± 0.149 | 0.313 ± 0.172 |
| MT-Bench | 0.270 ± 0.174 | 0.331 ± 0.191 |
| AIME25 | 0.326 ± 0.143 | 0.341 ± 0.128 |
| Arena-Hard | 0.308 ± 0.117 | 0.398 ± 0.147 |
| SWE-Bench | 0.407 ± 0.079 | 0.525 ± 0.102 |

## G DCore Recipe

DCore combines DFlash's five-layer block-parallel backbone, DFlare's draft-layer-specific projections over nine target layers, and D-PACE's position-weighted cross-entropy objective (Fig. 8). It retains the context-only anchor and frozen target LM head, with a separate checkpoint per verification budget. The objective adds no inference operations.

Figure 8: **DCore recipe.** Orange: DFlash backbone; blue: DFlare context mixture; purple: D-PACE objective; grey: frozen target and replaced defaults. **(a)** Draft layer _i_ mixes nine target layers using its own $\alpha^{(i)} = \mathrm{softmax}(W_{\text{fuse}}[i, :])$. **(b)** Position weights $\bar{w}_j = \sum_{m \ge j} \prod_{i \le m} \tilde{q}_i$ use smoothed draft confidences $\tilde{q}_i$. Bars illustrate the normalized weights for uniform early/late confidences; the inset shows the corresponding prefix products. Fusion shading and confidence curves are schematic, not measured. App. G specifies the recipe.

## H Design Ablation Notes

**Search and evaluation results.** The roadmap uses single-run design-search measurements, with three-repeat means for Eagle-3 anchors. Tab. 1 evaluates the selected DCore recipe using the full benchmark protocol. The objective sweep is in App. M.

**Configuration details.** Most roadmap edges change one component. Eagle-3's 7/10/16 tree to 7/1/8 chain changes both budget and decoding mode; the intermediate 7/4/8 tree is reported in Tab. 11. Domino's candidate-pool variant restricts conditioned predictions to the top-2048 marginal candidates, following Oda et al. (2026).

## I Eagle-3 Chains and Trees Under Concurrency

Fig. 9 compares five decoding configurations using one Eagle-3 checkpoint.

**Load changes the preferred configuration.** The budget-60 tree has the highest speedup at $C = 1$ (2.49×), the budget-16 tree at $C = 4, 8$, and the budget-8 chain from $C = 16$ onward. At budget 8, the tree is about 5% faster at $C = 1$ but the chain is 33% faster at $C = 64$. At budget 16, the tree leads by 45% at $C = 1$, while the chain leads by 9% at $C = 64$. The widest tree falls below 1× between $C = 8$ and 16 and reaches 0.34× at $C = 64$; only the budget-8 chain stays above the baseline throughout.

**Execution costs.** The budget-8 pair shares draft depth, while the budget-16 pair compares 15-step chains with 7-step trees. A similar load-dependent reversal is reported by Liu et al. (2026b).

Figure 9: **Eagle-3 configurations under concurrency (Qwen3-8B,** 1|0 **).** Settings are depth/top-_k_/budget; filled markers denote chains and open markers trees. Lines show unprofiled speedup relative to the target-only baseline at the same concurrency. Bars show drafting and verification GPU-stage medians (_λD_ + _λV_ ) through _C_ = 64, measured separately from the throughput runs; they provide supplementary stage-cost diagnostics. Acceptance is approximately stable across load within each setting (3.17, 3.56, 3.34, 4.09, 4.80 in legend order).

## J Per-Benchmark Results on Both Targets

Tabs. 11 and 12 expand the main summaries into ten benchmarks at $B = 8$ and 16, respectively, for both targets at $C = 1$. The larger-budget table also includes the budget-60 Eagle-3 tree; budget-16 chain results appear in Tab. 1. Sampled-target cells are three-repeat means; greedy cells are single runs. Tree Eagle-3 is excluded from $1|1$ because its deterministic top-$k$ candidate selection is not a sampled proposal distribution.

**Speedup normalization.** Speedups normalize measured throughput by the target-only reference for each target–temperature block. Within each benchmark column, all methods share the same divisor, so normalization preserves their throughput ranking.

**Task variation within entropy groups.** AIME25's unusually high greedy speedup changes when the target samples, illustrating variation beyond the entropy-group means.

**Acceptance and throughput remain distinct.** On 4B at $B = 16$, $1|1$, Domino has longer acceptance length than DCore on all ten benchmarks, yet has lower speedup on nine. The budget-8 table also compares Eagle-3's depth-matched tree and chain. Across greedy-draft blocks, the tree improves speedup on chat and agentic benchmarks by 1.9–9.7%, while low-entropy tree/chain ratios range from about 0.95 to 1.02.

Table 11: **Per-benchmark speedup and acceptance length on both targets** ( _B_ =8, _C_ =1). Cells and ranking marks follow Tab. 12, using the same target-only references. Eagle-3 includes both the 7 _/_ 1 _/_ 8 chain and the 7 _/_ 4 _/_ 8 tree; sampled 1|1 results use the chain.

| TGT. | Tt\|Td | Method | GSM8K | MATH | HE | MBPP | LCB | AIME25 | SWE-B | MT-B | Alpaca | Arena-H |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 0\|0 | Target only | 229.6 | | | | | | | | | |
| Qwen3-4B | 0\|0 | Eagle-3 (7/1/8)<sup>A</sup> | 2.97(5.29) | 2.94(5.00) | 2.62(4.53) | 2.42(4.22) | 2.46(4.41) | 2.60(4.37) | 1.72(2.91) | 1.68(2.84) | 1.66(2.85) | 1.81(3.04) |
| Qwen3-4B | 0\|0 | Eagle-3 (7/4/8)<sup>A</sup> | 2.82(5.47) | 2.82(5.26) | 2.49(4.72) | 2.37(4.51) | 2.39(4.70) | 2.47(4.59) | 1.78(3.31) | 1.76(3.28) | 1.73(3.25) | 1.84(3.40) |
| Qwen3-4B | 0\|0 | DFlash<sup>B</sup> | 3.91(5.99) | 3.90(5.83) | 3.38(5.09) | 3.21(4.84) | 3.23(5.08) | 3.57(5.29) | 2.43(3.63) | 2.29(3.41) | 2.19(3.28) | 2.49(3.69) |
| Qwen3-4B | 0\|0 | DFlare<sup>B</sup> | 3.94(6.08) | 3.94(5.93) | 3.40(5.14) | 3.23(4.90) | 3.24(5.10) | 3.61(5.37) | 2.45(3.68) | 2.33(3.50) | 2.23(3.34) | 2.53(3.77) |
| Qwen3-4B | 0\|0 | D-PACE<sup>B</sup> | 3.97(6.10) | 3.99(5.97) | 3.45(5.21) | 3.28(4.96) | 3.29(5.19) | 3.66(5.45) | 2.51(3.74) | 2.34(3.49) | 2.23(3.33) | 2.57(3.80) |
| Qwen3-4B | 0\|0 | Domino<sup>S</sup> | 3.85(6.30) | 3.87(6.17) | 3.41(5.50) | 3.27(5.26) | 3.18(5.34) | 3.63(5.73) | 2.49(3.96) | 2.42(3.84) | 2.31(3.69) | 2.59(4.08) |
| Qwen3-4B | 0\|0 | DSpark<sup>S</sup> | 3.86(6.34) | 3.87(6.18) | 3.42(5.53) | 3.25(5.26) | 3.25(5.47) | 3.59(5.71) | 2.47(3.94) | 2.37(3.75) | 2.25(3.60) | 2.55(4.04) |
| Qwen3-4B | 0\|0 | DCore<sup>B</sup> | 4.02(6.17) | 4.04(6.06) | 3.51(5.31) | 3.32(5.04) | 3.35(5.29) | 3.75(5.59) | 2.54(3.80) | 2.37(3.56) | 2.27(3.40) | 2.62(3.90) |
| Qwen3-4B | 1\|0 | Target only | 224.2 | | | | | | | | | |
| Qwen3-4B | 1\|0 | Eagle-3 (7/1/8)<sup>A</sup> | 2.63(4.85) | 2.36(4.22) | 2.30(4.15) | 2.17(3.93) | 2.03(3.77) | 1.89(3.37) | 1.40(2.51) | 1.49(2.67) | 1.46(2.64) | 1.51(2.67) |
| Qwen3-4B | 1\|0 | Eagle-3 (7/4/8)<sup>A</sup> | 2.55(5.08) | 2.35(4.54) | 2.29(4.45) | 2.16(4.25) | 2.03(4.07) | 1.96(3.77) | 1.49(2.89) | 1.59(3.08) | 1.55(3.03) | 1.58(3.06) |
| Qwen3-4B | 1\|0 | DFlash<sup>B</sup> | 3.52(5.36) | 3.17(4.72) | 3.04(4.65) | 2.96(4.45) | 2.87(4.47) | 2.59(3.84) | 2.01(3.00) | 2.09(3.11) | 2.02(3.03) | 2.16(3.19) |
| Qwen3-4B | 1\|0 | DFlare<sup>B</sup> | 3.59(5.46) | 3.20(4.77) | 3.13(4.69) | 2.98(4.47) | 2.87(4.47) | 2.66(3.93) | 2.03(3.03) | 2.11(3.14) | 2.07(3.08) | 2.18(3.23) |
| Qwen3-4B | 1\|0 | D-PACE<sup>B</sup> | 3.58(5.45) | 3.22(4.79) | 3.17(4.76) | 3.04(4.57) | 2.93(4.57) | 2.60(3.85) | 2.06(3.06) | 2.11(3.13) | 2.07(3.08) | 2.19(3.24) |
| Qwen3-4B | 1\|0 | Domino<sup>S</sup> | 3.48(5.62) | 3.14(4.96) | 3.12(4.98) | 2.99(4.78) | 2.86(4.74) | 2.56(4.03) | 2.03(3.20) | 2.16(3.41) | 2.11(3.35) | 2.19(3.45) |
| Qwen3-4B | 1\|0 | DSpark<sup>S</sup> | 3.52(5.64) | 3.18(4.98) | 3.16(5.00) | 3.01(4.78) | 2.93(4.81) | 2.59(4.01) | 2.04(3.20) | 2.14(3.34) | 2.08(3.27) | 2.21(3.44) |
| Qwen3-4B | 1\|0 | DCore<sup>B</sup> | 3.63(5.52) | 3.26(4.86) | 3.20(4.82) | 3.09(4.66) | 2.99(4.67) | 2.63(3.90) | 2.09(3.11) | 2.16(3.21) | 2.10(3.14) | 2.24(3.32) |
| Qwen3-4B | 1\|1 | Target only | 224.2 | | | | | | | | | |
| Qwen3-4B | 1\|1 | Eagle-3 (7/1/8)<sup>A</sup> | 2.74(4.95) | 2.55(4.42) | 2.34(4.11) | 2.13(3.76) | 1.99(3.58) | 2.10(3.61) | 1.46(2.53) | 1.47(2.55) | 1.44(2.50) | 1.52(2.61) |
| Qwen3-4B | 1\|1 | DFlash<sup>B</sup> | 3.61(5.43) | 3.27(4.82) | 3.13(4.65) | 2.85(4.23) | 2.82(4.34) | 2.70(3.96) | 2.05(3.02) | 2.03(2.99) | 1.96(2.89) | 2.13(3.12) |
| Qwen3-4B | 1\|1 | DFlare<sup>B</sup> | 3.65(5.49) | 3.31(4.87) | 3.15(4.69) | 2.93(4.35) | 2.85(4.38) | 2.77(4.06) | 2.08(3.07) | 2.07(3.05) | 2.00(2.96) | 2.16(3.17) |
| Qwen3-4B | 1\|1 | D-PACE<sup>B</sup> | 3.68(5.53) | 3.36(4.95) | 3.25(4.83) | 3.02(4.49) | 2.96(4.58) | 2.80(4.10) | 2.15(3.18) | 2.13(3.13) | 2.06(3.03) | 2.25(3.30) |
| Qwen3-4B | 1\|1 | Domino<sup>S</sup> | 3.67(5.91) | 3.40(5.34) | 3.23(5.13) | 3.06(4.87) | 2.89(4.75) | 2.92(4.56) | 2.22(3.50) | 2.18(3.43) | 2.16(3.40) | 2.31(3.61) |
| Qwen3-4B | 1\|1 | DSpark<sup>S</sup> | 3.79(6.09) | 3.52(5.54) | 3.35(5.32) | 3.15(5.01) | 2.99(4.94) | 3.06(4.79) | 2.28(3.60) | 2.26(3.57) | 2.20(3.47) | 2.39(3.73) |
| Qwen3-4B | 1\|1 | DCore<sup>B</sup> | 3.73(5.61) | 3.42(5.04) | 3.31(4.92) | 3.10(4.61) | 3.02(4.65) | 2.83(4.15) | 2.20(3.25) | 2.19(3.22) | 2.10(3.11) | 2.31(3.37) |
| Qwen3-8B | 0\|0 | Target only | 151.0 | | | | | | | | | |
| Qwen3-8B | 0\|0 | Eagle-3 (7/1/8)<sup>A</sup> | 3.33(5.41) | 3.32(5.22) | 3.03(4.82) | 2.80(4.48) | 2.92(4.78) | 2.97(4.62) | 1.86(2.90) | 1.93(3.03) | 1.88(2.97) | 2.02(3.14) |
| Qwen3-8B | 0\|0 | Eagle-3 (7/4/8)<sup>A</sup> | 3.25(5.59) | 3.27(5.45) | 2.99(5.05) | 2.79(4.72) | 2.88(5.00) | 2.98(4.91) | 1.98(3.28) | 2.06(3.43) | 2.01(3.37) | 2.11(3.48) |
| Qwen3-8B | 0\|0 | DFlash<sup>B</sup> | 4.16(6.05) | 4.14(5.87) | 3.68(5.25) | 3.40(4.86) | 3.63(5.39) | 3.75(5.28) | 2.50(3.54) | 2.39(3.38) | 2.31(3.28) | 2.61(3.67) |
| Qwen3-8B | 0\|0 | DFlare<sup>B</sup> | 4.22(6.13) | 4.19(5.95) | 3.76(5.37) | 3.47(4.97) | 3.68(5.48) | 3.79(5.32) | 2.56(3.62) | 2.44(3.46) | 2.37(3.37) | 2.68(3.77) |
| Qwen3-8B | 0\|0 | D-PACE<sup>B</sup> | 4.32(6.27) | 4.30(6.09) | 3.85(5.50) | 3.57(5.11) | 3.79(5.63) | 3.90(5.47) | 2.61(3.71) | 2.49(3.51) | 2.39(3.39) | 2.73(3.85) |
| Qwen3-8B | 0\|0 | Domino<sup>S</sup> | 4.24(6.46) | 4.25(6.30) | 3.85(5.76) | 3.59(5.38) | 3.69(5.76) | 3.83(5.64) | 2.64(3.91) | 2.56(3.78) | 2.49(3.70) | 2.78(4.08) |
| Qwen3-8B | 0\|0 | DSpark<sup>S</sup> | 4.24(6.47) | 4.25(6.31) | 3.87(5.79) | 3.59(5.39) | 3.74(5.83) | 3.88(5.71) | 2.65(3.93) | 2.53(3.75) | 2.47(3.68) | 2.77(4.07) |
| Qwen3-8B | 0\|0 | DCore<sup>B</sup> | 4.33(6.30) | 4.33(6.15) | 3.87(5.53) | 3.59(5.16) | 3.81(5.67) | 3.98(5.60) | 2.66(3.78) | 2.49(3.55) | 2.42(3.45) | 2.78(3.92) |
| Qwen3-8B | 1\|0 | Target only | 148.5 | | | | | | | | | |
| Qwen3-8B | 1\|0 | Eagle-3 (7/1/8)<sup>A</sup> | 2.90(4.85) | 2.64(4.31) | 2.52(4.15) | 2.39(3.96) | 2.49(4.21) | 2.11(3.45) | 1.46(2.38) | 1.67(2.73) | 1.64(2.69) | 1.62(2.62) |
| Qwen3-8B | 1\|0 | Eagle-3 (7/4/8)<sup>A</sup> | 2.86(5.12) | 2.65(4.63) | 2.57(4.51) | 2.43(4.30) | 2.50(4.51) | 2.25(3.89) | 1.60(2.77) | 1.80(3.15) | 1.75(3.08) | 1.73(2.99) |
| Qwen3-8B | 1\|0 | DFlash<sup>B</sup> | 3.71(5.34) | 3.38(4.76) | 3.17(4.51) | 3.02(4.29) | 3.21(4.74) | 2.74(3.84) | 1.97(2.77) | 2.13(3.00) | 2.07(2.91) | 2.15(3.00) |
| Qwen3-8B | 1\|0 | DFlare<sup>B</sup> | 3.74(5.38) | 3.41(4.81) | 3.23(4.59) | 3.06(4.35) | 3.26(4.83) | 2.79(3.91) | 2.00(2.82) | 2.15(3.02) | 2.12(3.00) | 2.17(3.05) |
| Qwen3-8B | 1\|0 | D-PACE<sup>B</sup> | 3.82(5.50) | 3.44(4.87) | 3.26(4.65) | 3.14(4.47) | 3.35(4.98) | 2.83(3.96) | 2.06(2.90) | 2.18(3.08) | 2.13(3.01) | 2.20(3.09) |
| Qwen3-8B | 1\|0 | Domino<sup>S</sup> | 3.75(5.63) | 3.39(4.99) | 3.28(4.87) | 3.11(4.62) | 3.32(5.12) | 2.77(4.04) | 2.03(2.98) | 2.23(3.28) | 2.20(3.24) | 2.21(3.23) |
| Qwen3-8B | 1\|0 | DSpark<sup>S</sup> | 3.78(5.64) | 3.42(4.99) | 3.30(4.87) | 3.15(4.65) | 3.36(5.15) | 2.77(4.05) | 2.04(2.98) | 2.22(3.24) | 2.18(3.20) | 2.23(3.24) |
| Qwen3-8B | 1\|0 | DCore<sup>B</sup> | 3.84(5.52) | 3.47(4.89) | 3.31(4.70) | 3.18(4.53) | 3.39(5.03) | 2.81(3.94) | 2.07(2.91) | 2.21(3.11) | 2.16(3.05) | 2.24(3.13) |
| Qwen3-8B | 1\|1 | Target only | 148.5 | | | | | | | | | |
| Qwen3-8B | 1\|1 | Eagle-3 (7/1/8)<sup>A</sup> | 3.05(5.01) | 2.84(4.53) | 2.67(4.31) | 2.47(4.01) | 2.39(3.97) | 2.43(3.85) | 1.59(2.53) | 1.73(2.77) | 1.67(2.69) | 1.71(2.71) |
| Qwen3-8B | 1\|1 | DFlash<sup>B</sup> | 3.71(5.30) | 3.45(4.83) | 3.18(4.49) | 2.96(4.18) | 3.07(4.50) | 2.85(3.97) | 2.10(2.94) | 2.12(2.97) | 2.05(2.87) | 2.18(3.03) |
| Qwen3-8B | 1\|1 | DFlare<sup>B</sup> | 3.80(5.43) | 3.52(4.93) | 3.30(4.65) | 3.08(4.36) | 3.16(4.63) | 2.91(4.06) | 2.15(3.02) | 2.19(3.06) | 2.12(2.98) | 2.25(3.13) |
| Qwen3-8B | 1\|1 | D-PACE<sup>B</sup> | 3.96(5.67) | 3.65(5.11) | 3.42(4.83) | 3.22(4.56) | 3.34(4.92) | 3.05(4.25) | 2.24(3.14) | 2.26(3.17) | 2.17(3.05) | 2.35(3.27) |
| Qwen3-8B | 1\|1 | Domino<sup>S</sup> | 4.11(6.18) | 3.87(5.69) | 3.62(5.37) | 3.40(5.05) | 3.32(5.11) | 3.33(4.86) | 2.38(3.50) | 2.40(3.53) | 2.34(3.45) | 2.47(3.61) |
| Qwen3-8B | 1\|1 | DSpark<sup>S</sup> | 4.12(6.21) | 3.92(5.78) | 3.63(5.43) | 3.45(5.16) | 3.42(5.30) | 3.40(4.98) | 2.43(3.58) | 2.44(3.60) | 2.38(3.53) | 2.52(3.70) |
| Qwen3-8B | 1\|1 | DCore<sup>B</sup> | 3.97(5.69) | 3.68(5.16) | 3.47(4.90) | 3.26(4.62) | 3.42(5.04) | 3.09(4.31) | 2.26(3.17) | 2.30(3.22) | 2.23(3.14) | 2.38(3.32) |

Table 12: **Per-benchmark speedup and acceptance length on both targets** ( _B_ =16, _C_ =1), with an additional budget-60 Eagle-3 tree. Cells are _S_ ( _τ_ ), normalized to the _Target only_ reference in the same target–temperature block. **Bold** /underline mark best/second-best values within a benchmark column; speedup and acceptance are ranked separately. Superscripts denote AR (A), block-parallel (B), and semi-AR (S). All recipes use shared-data retraining. The Eagle-3 rows use tree decoding; its budget-16 chain is summarized in Tab. 1.

| TGT. | Tt\|Td | Method | GSM8K | MATH | HE | MBPP | LCB | AIME25 | SWE-B | MT-B | Alpaca | Arena-H |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 0\|0 | Target only | 229.6 | | | | | | | | | |
| Qwen3-4B | 0\|0 | Eagle-3<sup>A</sup> | 3.14(6.33) | 3.15(6.09) | 2.81(5.51) | 2.70(5.34) | 2.60(5.28) | 2.90(5.52) | 1.97(3.77) | 1.94(3.75) | 1.93(3.74) | 2.06(3.90) |
| Qwen3-4B | 0\|0 | Eagle-3(60)<sup>A</sup> | 3.21(7.05) | 3.31(6.91) | 2.99(6.36) | 2.89(6.21) | 2.75(6.11) | 3.15(6.49) | 2.14(4.45) | 2.17(4.51) | 2.13(4.48) | 2.24(4.60) |
| Qwen3-4B | 0\|0 | DFlash<sup>B</sup> | 5.07(8.05) | 4.94(7.56) | 3.89(6.00) | 3.56(5.50) | 3.63(5.88) | 4.21(6.41) | 2.43(3.71) | 2.30(3.50) | 2.14(3.27) | 2.52(3.81) |
| Qwen3-4B | 0\|0 | DFlare<sup>B</sup> | 5.15(8.17) | 5.00(7.68) | 3.92(6.07) | 3.59(5.58) | 3.70(5.96) | 4.18(6.37) | 2.45(3.75) | 2.36(3.59) | 2.18(3.33) | 2.57(3.89) |
| Qwen3-4B | 0\|0 | D-PACE<sup>B</sup> | 5.30(8.48) | 5.18(7.97) | 3.96(6.16) | 3.67(5.71) | 3.86(6.28) | 4.53(6.87) | 2.52(3.85) | 2.31(3.51) | 2.12(3.25) | 2.58(3.90) |
| Qwen3-4B | 0\|0 | Domino<sup>S</sup> | 5.06(9.14) | 4.95(8.59) | 3.95(6.95) | 3.66(6.48) | 3.63(6.65) | 4.36(7.47) | 2.43(4.19) | 2.34(4.03) | 2.23(3.85) | 2.56(4.39) |
| Qwen3-4B | 0\|0 | DSpark<sup>S</sup> | 5.05(9.07) | 4.91(8.51) | 3.97(6.95) | 3.68(6.45) | 3.73(6.81) | 4.16(7.11) | 2.44(4.18) | 2.32(3.98) | 2.17(3.74) | 2.55(4.34) |
| Qwen3-4B | 0\|0 | DCore<sup>B</sup> | 5.44(8.67) | 5.32(8.20) | 4.08(6.32) | 3.80(5.90) | 3.95(6.41) | 4.48(6.83) | 2.57(3.93) | 2.37(3.60) | 2.18(3.34) | 2.66(4.03) |
| Qwen3-4B | 1\|0 | Target only | 224.2 | | | | | | | | | |
| Qwen3-4B | 1\|0 | Eagle-3<sup>A</sup> | 2.84(5.91) | 2.63(5.29) | 2.56(5.21) | 2.44(4.98) | 2.26(4.74) | 2.22(4.41) | 1.65(3.31) | 1.75(3.51) | 1.73(3.51) | 1.77(3.52) |
| Qwen3-4B | 1\|0 | Eagle-3(60)<sup>A</sup> | 2.91(6.74) | 2.76(6.13) | 2.70(6.08) | 2.59(5.91) | 2.37(5.51) | 2.39(5.24) | 1.78(3.93) | 1.88(4.19) | 1.87(4.20) | 1.90(4.16) |
| Qwen3-4B | 1\|0 | DFlash<sup>B</sup> | 4.38(6.83) | 3.66(5.55) | 3.48(5.33) | 3.24(4.98) | 3.08(4.91) | 2.74(4.14) | 1.99(3.02) | 2.05(3.10) | 1.99(3.01) | 2.14(3.22) |
| Qwen3-4B | 1\|0 | DFlare<sup>B</sup> | 4.41(6.91) | 3.74(5.69) | 3.51(5.38) | 3.29(5.07) | 3.12(4.97) | 2.82(4.25) | 2.02(3.06) | 2.11(3.19) | 2.01(3.06) | 2.17(3.27) |
| Qwen3-4B | 1\|0 | D-PACE<sup>B</sup> | 4.52(7.09) | 3.84(5.83) | 3.61(5.53) | 3.32(5.11) | 3.26(5.21) | 2.91(4.39) | 2.04(3.10) | 2.08(3.15) | 1.97(2.99) | 2.18(3.29) |
| Qwen3-4B | 1\|0 | Domino<sup>S</sup> | 4.33(7.66) | 3.54(6.08) | 3.51(6.10) | 3.31(5.77) | 3.03(5.45) | 2.67(4.55) | 1.92(3.28) | 2.08(3.56) | 2.02(3.47) | 2.12(3.61) |
| Qwen3-4B | 1\|0 | DSpark<sup>S</sup> | 4.36(7.60) | 3.63(6.12) | 3.58(6.11) | 3.29(5.63) | 3.14(5.58) | 2.71(4.54) | 1.96(3.30) | 2.07(3.48) | 2.00(3.38) | 2.14(3.58) |
| Qwen3-4B | 1\|0 | DCore<sup>B</sup> | 4.65(7.28) | 3.91(5.94) | 3.70(5.69) | 3.41(5.25) | 3.30(5.28) | 2.91(4.38) | 2.09(3.16) | 2.12(3.22) | 2.03(3.08) | 2.25(3.39) |
| Qwen3-4B | 1\|1 | Target only | 224.2 | | | | | | | | | |
| Qwen3-4B | 1\|1 | DFlash<sup>B</sup> | 4.34(6.71) | 3.71(5.58) | 3.39(5.13) | 2.97(4.49) | 2.92(4.59) | 2.87(4.28) | 1.99(2.98) | 1.97(2.96) | 1.87(2.80) | 2.06(3.07) |
| Qwen3-4B | 1\|1 | DFlare<sup>B</sup> | 4.40(6.79) | 3.76(5.65) | 3.51(5.32) | 3.06(4.64) | 2.98(4.67) | 2.86(4.26) | 2.03(3.05) | 2.02(3.02) | 1.91(2.87) | 2.12(3.16) |
| Qwen3-4B | 1\|1 | D-PACE<sup>B</sup> | 4.69(7.27) | 4.02(6.05) | 3.62(5.49) | 3.30(5.02) | 3.27(5.17) | 3.08(4.60) | 2.12(3.19) | 2.03(3.04) | 1.94(2.92) | 2.20(3.28) |
| Qwen3-4B | 1\|1 | Domino<sup>S</sup> | 4.59(8.14) | 3.93(6.75) | 3.65(6.34) | 3.30(5.75) | 3.00(5.39) | 3.06(5.22) | 2.09(3.58) | 2.06(3.54) | 2.00(3.44) | 2.19(3.73) |
| Qwen3-4B | 1\|1 | DSpark<sup>S</sup> | 4.75(8.32) | 4.17(7.07) | 3.79(6.49) | 3.45(5.93) | 3.26(5.81) | 3.23(5.43) | 2.19(3.71) | 2.17(3.66) | 2.09(3.54) | 2.32(3.90) |
| Qwen3-4B | 1\|1 | DCore<sup>B</sup> | 4.78(7.41) | 4.07(6.12) | 3.75(5.71) | 3.40(5.17) | 3.33(5.26) | 3.16(4.72) | 2.17(3.25) | 2.11(3.16) | 1.99(2.99) | 2.27(3.39) |
| Qwen3-8B | 0\|0 | Target only | 151.0 | | | | | | | | | |
| Qwen3-8B | 0\|0 | Eagle-3<sup>A</sup> | 3.56(6.42) | 3.62(6.30) | 3.32(5.86) | 3.13(5.55) | 3.16(5.75) | 3.36(5.80) | 2.17(3.77) | 2.28(3.97) | 2.23(3.91) | 2.34(4.03) |
| Qwen3-8B | 0\|0 | Eagle-3(60)<sup>A</sup> | 3.69(7.12) | 3.79(7.05) | 3.51(6.61) | 3.40(6.46) | 3.28(6.42) | 3.58(6.61) | 2.37(4.39) | 2.51(4.67) | 2.48(4.66) | 2.55(4.68) |
| Qwen3-8B | 0\|0 | DFlash<sup>B</sup> | 5.39(8.04) | 5.26(7.60) | 4.27(6.21) | 3.76(5.49) | 4.29(6.54) | 4.35(6.20) | 2.48(3.57) | 2.37(3.40) | 2.24(3.23) | 2.62(3.74) |
| Qwen3-8B | 0\|0 | DFlare<sup>B</sup> | 5.58(8.36) | 5.43(7.88) | 4.49(6.54) | 3.92(5.75) | 4.45(6.80) | 4.53(6.49) | 2.60(3.73) | 2.48(3.57) | 2.34(3.39) | 2.74(3.92) |
| Qwen3-8B | 0\|0 | D-PACE<sup>B</sup> | 5.94(8.94) | 5.76(8.35) | 4.64(6.78) | 4.07(5.95) | 4.72(7.28) | 4.56(6.79) | 2.67(3.85) | 2.45(3.52) | 2.29(3.34) | 2.79(4.01) |
| Qwen3-8B | 0\|0 | Domino<sup>S</sup> | 5.82(9.57) | 5.71(9.04) | 4.77(7.60) | 4.18(6.71) | 4.54(7.60) | 4.80(7.49) | 2.69(4.21) | 2.59(4.06) | 2.49(3.92) | 2.86(4.46) |
| Qwen3-8B | 0\|0 | DSpark<sup>S</sup> | 5.80(9.49) | 5.65(8.92) | 4.72(7.50) | 4.18(6.68) | 4.56(7.61) | 4.79(7.44) | 2.70(4.21) | 2.56(4.00) | 2.46(3.87) | 2.85(4.43) |
| Qwen3-8B | 0\|0 | DCore<sup>B</sup> | 6.02(9.05) | 5.86(8.50) | 4.75(6.94) | 4.17(6.11) | 4.78(7.36) | 4.83(6.89) | 2.73(3.92) | 2.52(3.62) | 2.37(3.43) | 2.87(4.10) |
| Qwen3-8B | 1\|0 | Target only | 148.5 | | | | | | | | | |
| Qwen3-8B | 1\|0 | Eagle-3<sup>A</sup> | 3.21(5.94) | 3.00(5.39) | 2.86(5.21) | 2.77(5.06) | 2.76(5.18) | 2.60(4.64) | 1.76(3.15) | 1.99(3.59) | 1.96(3.55) | 1.92(3.42) |
| Qwen3-8B | 1\|0 | Eagle-3(60)<sup>A</sup> | 3.36(6.73) | 3.22(6.27) | 3.08(6.06) | 3.00(5.95) | 2.90(5.94) | 2.78(5.37) | 1.91(3.70) | 2.20(4.28) | 2.17(4.25) | 2.09(4.03) |
| Qwen3-8B | 1\|0 | DFlash<sup>B</sup> | 4.56(6.71) | 3.94(5.65) | 3.56(5.13) | 3.28(4.75) | 3.59(5.42) | 2.98(4.23) | 1.95(2.79) | 2.11(3.00) | 2.03(2.90) | 2.12(3.01) |
| Qwen3-8B | 1\|0 | DFlare<sup>B</sup> | 4.65(6.88) | 4.03(5.78) | 3.68(5.31) | 3.36(4.87) | 3.69(5.58) | 3.05(4.34) | 2.01(2.87) | 2.19(3.13) | 2.10(3.01) | 2.18(3.10) |
| Qwen3-8B | 1\|0 | D-PACE<sup>B</sup> | 4.92(7.28) | 4.22(6.06) | 3.81(5.51) | 3.46(5.02) | 3.87(5.88) | 3.19(4.54) | 2.04(2.92) | 2.17(3.10) | 2.06(2.96) | 2.22(3.16) |
| Qwen3-8B | 1\|0 | Domino<sup>S</sup> | 4.75(7.67) | 4.06(6.34) | 3.79(5.99) | 3.51(5.55) | 3.85(6.37) | 2.93(4.54) | 1.96(3.07) | 2.20(3.43) | 2.15(3.37) | 2.19(3.40) |
| Qwen3-8B | 1\|0 | DSpark<sup>S</sup> | 4.78(7.65) | 4.06(6.28) | 3.82(5.96) | 3.51(5.51) | 3.83(6.27) | 2.96(4.53) | 2.00(3.08) | 2.22(3.42) | 2.14(3.32) | 2.20(3.38) |
| Qwen3-8B | 1\|0 | DCore<sup>B</sup> | 4.98(7.36) | 4.24(6.08) | 3.85(5.57) | 3.51(5.09) | 4.04(6.15) | 3.14(4.46) | 2.07(2.96) | 2.22(3.17) | 2.11(3.03) | 2.25(3.20) |
| Qwen3-8B | 1\|1 | Target only | 148.5 | | | | | | | | | |
| Qwen3-8B | 1\|1 | DFlash<sup>B</sup> | 4.21(6.16) | 3.75(5.35) | 3.39(4.87) | 2.97(4.27) | 3.14(4.68) | 2.92(4.14) | 1.98(2.81) | 2.00(2.85) | 1.91(2.72) | 2.06(2.91) |
| Qwen3-8B | 1\|1 | DFlare<sup>B</sup> | 4.56(6.69) | 4.02(5.74) | 3.66(5.27) | 3.28(4.73) | 3.47(5.20) | 3.16(4.47) | 2.11(3.00) | 2.15(3.06) | 2.03(2.90) | 2.20(3.12) |
| Qwen3-8B | 1\|1 | D-PACE<sup>B</sup> | 5.06(7.48) | 4.46(6.37) | 3.96(5.71) | 3.54(5.11) | 3.82(5.77) | 3.44(4.88) | 2.22(3.16) | 2.21(3.15) | 2.08(2.98) | 2.32(3.29) |
| Qwen3-8B | 1\|1 | Domino<sup>S</sup> | 5.41(8.82) | 4.74(7.46) | 4.22(6.70) | 3.81(6.07) | 3.76(6.23) | 3.75(5.85) | 2.31(3.63) | 2.34(3.67) | 2.25(3.55) | 2.42(3.78) |
| Qwen3-8B | 1\|1 | DSpark<sup>S</sup> | 5.40(8.73) | 4.76(7.44) | 4.27(6.74) | 3.91(6.19) | 3.91(6.50) | 3.75(5.81) | 2.39(3.73) | 2.42(3.79) | 2.33(3.64) | 2.54(3.94) |
| Qwen3-8B | 1\|1 | DCore<sup>B</sup> | 5.16(7.63) | 4.50(6.43) | 4.02(5.80) | 3.63(5.25) | 3.91(5.91) | 3.47(4.92) | 2.24(3.19) | 2.26(3.22) | 2.14(3.07) | 2.37(3.35) |

## K Speedup Under Concurrency

Fig. 10 compares seven drafters on SPECMIX, using both targets, budgets 8 and 16, and three temperature pairs. Its third row also appears in Fig. 5.

Eagle-3 is chain-decoded throughout (7/1/8 or 15/1/16).

Figure 10: **Speedup under concurrency.** Request output throughput normalized to the target-only baseline at the same target, temperature, and concurrency; dashed is 1×. Rows show Qwen3-4B at budgets 8, 16, then Qwen3-8B at 8, 16; columns show temperature pairs. _C_ is per-replica concurrency and doubles at each tick. All panels share a speedup axis. Insets use local _y_ ranges to resolve method ordering at _C_ = 4 and 8. Metric and repeat provenance are in App. K.

**Speedup definition and repeats.** Each point divides mean request output throughput by the target-only mean at the same target, temperature, and concurrency. Within a run, this metric is $\sum_i n_i / \sum_i \ell_i$, using output tokens $n_i$ and request latencies $\ell_i$. Curves use unprofiled evaluations: one run for greedy targets, three for sampled settings.

**The preferred budget depends on load.** At $B=16$, greedy speedup for the six parallel and semi-AR recipes falls from 3.08–3.27× at $C=1$ to 1.30–1.43× at $C=64$ on 4B, and from 3.31–3.63× to 1.19–1.36× on 8B. At $B=8$, the corresponding high-load ranges are 1.65–1.74× and 1.67–1.78×. Budget 16 benefits most parallel recipes at $C=1$ under greedy decoding, whereas budget 8 is faster for every method at the sampled loads $C \ge 16$ in all twelve panels. Eagle-3's chain prefers budget 8 throughout.

**Sampling changes the acceptance–cost balance.** On 4B at $B=16$, $C=64$, DSpark exceeds DFlash by 9.8% under $0|0$ and 9.2% under $1|0$. Under $1|1$, high-load speedups at $B=16$ span 1.09–1.34× for the six parallel and semi-AR recipes on 4B and 0.94–1.25× on 8B. DSpark has the highest speedup at every concurrency in all four $1|1$ panels. App. I reports the separate chain/tree comparison.

## L Sampled Drafts and Prefix-Independent Proposals

### L.1 A prefix-mismatch bound

Fix a context and draft positions $j = 0, \ldots, K - 1$, $K = B - 1$. Let $P_j(\cdot \mid y)$ be the target's $T=1$ next-token distribution after the drafted prefix $y = y_{<j}$, and $\nu_j$ the distribution of $y_{<j}$ given that $j$ is reached. A block-parallel drafter draws $y_j \sim q_j$ independently of $y_{<j}$; since reaching $j$ depends only on $y_{<j}$ and its verification draws, Eq. (3) gives its $T_d=1$ acceptance after $y$ as $\alpha_j(y) = 1 - \mathrm{TV}(P_j(\cdot \mid y), q_j)$. For independent $Y, Y' \sim \nu_j$, taking expectations in $\mathrm{TV}(P_j(\cdot \mid Y), P_j(\cdot \mid Y')) \le \mathrm{TV}(P_j(\cdot \mid Y), q_j) + \mathrm{TV}(q_j, P_j(\cdot \mid Y'))$ yields

$$\mathbb{E}_{Y \sim \nu_j}[1 - \alpha_j(Y)] \ge \frac{1}{2} D_j, \tag{7}$$

where $D_j = \mathbb{E}_{Y,Y'} \mathrm{TV}(P_j(\cdot \mid Y), P_j(\cdot \mid Y'))$ measures how much the target varies across prefixes that reach $j$. It binds every prefix-independent $q_j$, including loss-reweighted ones such as D-PACE (Wu et al., 2026b), but not semi-AR or AR drafters, whose $q_j$ can follow $P_j(\cdot \mid y)$. Under $T_d=0$, $\nu_j$ is a point mass on the greedy path and $D_j=0$.

At $j=0$ both settings share the prefix, and with $\hat{x} = \arg\max q$, $\alpha^{1|1} - \alpha^{1|0} = \sum_{x \neq \hat{x}} \min\{p(x), q(x)\} - (p(\hat{x}) - q(\hat{x}))_+$, which can take either sign. If the target picks $y_0 \in \{a, b\}$ w.p. (.6, .4) and then repeats it, the prefix-independent optimum $q_j = (.6, .4)$ gives $\tau^{1|0} = 1 + .6K$ but $\tau^{1|1} < 3.17$ for every $K$, whereas a semi-AR drafter attains $1 + K$.

### L.2 Measurement

We log per-token draft and target log-probabilities on Qwen3-8B at $T_t=1$ (top-$p$ 1, no top-$k$) under $1|0$ and $1|1$, both budgets, three repeats: 27 runs and $3.89 \times 10^7$ verification chains after dropping warmup and temperature-mismatched chains (5.5%). Each draft token is sampled from the $q$ passed to verification, unlike upstream SGLang DFlash's argmax proposal (Wu et al., 2026a). At each reached position, acceptance is the Rao–Blackwellized $\min\{1, p(\hat{x})/q(\hat{x})\}$ under $1|1$ and $p(\hat{x})$ under $1|0$; per-run means match realized acceptance within $8.9 \times 10^{-4}$. KL$(q \| p)$ is the mean of $\log q(\hat{x}) - \log p(\hat{x})$ over drafted tokens. Deeper positions are reached mostly on easy tokens, so rates over a position set $J$ are entropy-standardized,

$$\bar{\alpha}^{\text{std}} = \frac{\sum_{j \in J} \sum_b w_{jb} \hat{\alpha}_{jb}}{\sum_{j \in J} \sum_b w_{jb}}, \tag{8}$$

where $\hat{\alpha}_{jb}$ is the mean acceptance at $j$ in target-entropy bin $b$ (edges 0.05, 0.2, 0.5, 1, 1.5, 2, 3 nats) and $w_{jb}$ counts reached tokens in that cell, pooled over drafters under $1|0$. At $j \ge 1$ the predecessor (previous accepted token) is argmax (A) if it is the target's argmax and non-argmax (N) otherwise; $f$ is the raw N share. With $S_k = \Pr[\text{at least } k \text{ drafts accepted}]$, so that $\tau = 1 + \sum_{k=1}^K S_k$, and realized $a_j = S_{j+1}/S_j$,

$$\tau = 1 + a_0 G, \quad G = 1 + \sum_{k=2}^{K} \prod_{j=1}^{k-1} a_j, \tag{9}$$

so $\Delta\tau$ splits exactly into $\Delta a_0 \bar{G}$ ($j=0$) and $\bar{a}_0 \Delta G$ ($j \ge 1$), bars averaging the two settings. Likewise the $j \ge 1$ mean $\bar{\alpha} = (1 - f)\alpha_A + f\alpha_N$ splits as $(1 - \bar{f})\Delta\alpha_A + \bar{f}\Delta\alpha_N + \Delta f \bar{g}$ with $g = \alpha_N - \alpha_A$: the argmax, non-argmax, and share terms. 95% intervals use 1000 bootstrap replicates over 256 prompt clusters, shared across drafters and settings so contrasts are paired; half-widths are $\le 0.024$ ($\tau$ terms), 0.006 ($\Delta\alpha_j$), 0.005 (predecessor terms), and 0.10 nats (KL).

### L.3 Per-method results

**Position and prefix state.** Non-AR recipes gain 0.056–0.071 at $j=0$; block-parallel $\Delta\alpha_j$ turns negative from $j=1$ or 2 (Tab. 13, Fig. 11), and the $j \ge 1$ term accounts for 76–94% of each semi-AR versus block-parallel difference in $\Delta\tau$. Block-parallel versus semi-AR, $g$ is −0.38 to −0.43 versus −0.08 to −0.09 under $1|1$ and −0.14 to −0.20 versus −0.04 to −0.05 under $1|0$, where $f \approx 2.5\%$ rather than 7–9%. Non-argmax predecessors raise KL$(q \| p)$ by 9.0–10.1 vs. 0.9–1.0 nats (cf. Eq. (7)).

Table 13: **Sampled-draft decomposition on Qwen3-8B** ( _Tt_ =1). _τ_ columns and the Shapley terms (Eq. (9)) use realized chains; ∆ _α_ 0 and the prefix-state columns are entropy-standardized (Eq. (8)) and pool _j ≥_ 1. A/N: 1|1 acceptance after an argmax or non-argmax predecessor; gap is N minus A. _f_ : raw N share at _j ≥_ 1 (%). ∆KL: N minus A KL( _q∥p_ ) under 1|1, in nats. Eagle-3 has no _B_ =16, 1|1 dump.

| Drafter | τ 1\|0 | τ 1\|1 | Δτ | j=0 | j≥1 | Δα0 | A | N | gap | gap | f (%) 1\|0 | f (%) 1\|1 | ΔKL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Budget B=8** | | | | | | | | | | | | | |
| Eagle-3 | 3.18 | 3.27 | 0.095 | 0.138 | −0.043 | 0.035 | 0.738 | 0.643 | −0.095 | −0.043 | 2.9 | 9.6 | 1.16 |
| DFlash | 3.57 | 3.60 | 0.026 | 0.246 | −0.220 | 0.064 | 0.758 | 0.333 | −0.425 | −0.196 | 2.5 | 8.7 | 9.94 |
| DFlare | 3.63 | 3.71 | 0.076 | 0.271 | −0.195 | 0.070 | 0.768 | 0.337 | −0.430 | −0.198 | 2.5 | 8.5 | 10.08 |
| D-PACE | 3.69 | 3.86 | 0.170 | 0.248 | −0.078 | 0.058 | 0.796 | 0.396 | −0.400 | −0.159 | 2.5 | 7.3 | 9.38 |
| DCore | 3.72 | 3.92 | 0.199 | 0.257 | −0.058 | 0.060 | 0.801 | 0.396 | −0.405 | −0.166 | 2.5 | 7.2 | 9.48 |
| Domino | 3.84 | 4.27 | 0.436 | 0.295 | 0.141 | 0.061 | 0.827 | 0.739 | −0.087 | −0.039 | 2.6 | 8.5 | 0.99 |
| DSpark | 3.84 | 4.38 | 0.534 | 0.332 | 0.202 | 0.070 | 0.834 | 0.755 | −0.079 | −0.047 | 2.6 | 8.1 | 0.96 |
| **Budget B=16** | | | | | | | | | | | | | |
| DFlash | 3.76 | 3.59 | −0.171 | 0.244 | −0.415 | 0.056 | 0.742 | 0.324 | −0.418 | −0.196 | 2.4 | 8.6 | 9.98 |
| DFlare | 3.89 | 3.88 | −0.014 | 0.312 | −0.326 | 0.070 | 0.762 | 0.343 | −0.418 | −0.192 | 2.4 | 8.2 | 9.99 |
| D-PACE | 3.97 | 4.13 | 0.162 | 0.287 | −0.124 | 0.057 | 0.792 | 0.411 | −0.381 | −0.144 | 2.5 | 6.9 | 9.01 |
| DCore | 4.03 | 4.19 | 0.161 | 0.299 | −0.139 | 0.058 | 0.795 | 0.413 | −0.382 | −0.143 | 2.4 | 6.9 | 9.00 |
| Domino | 4.26 | 4.78 | 0.526 | 0.356 | 0.170 | 0.058 | 0.822 | 0.740 | −0.082 | −0.038 | 2.6 | 8.3 | 0.90 |
| DSpark | 4.26 | 4.92 | 0.657 | 0.407 | 0.250 | 0.071 | 0.824 | 0.748 | −0.076 | −0.051 | 2.5 | 7.7 | 0.91 |

Figure 11: **Per-position change from** 1|0 **to** 1|1 **(Qwen3-8B).** Top: acceptance change ∆ _αj_ at each reached draft position, standardized to a common target-entropy mix (Eq. (8)). Bottom: change in the survival probability ∆ _Sk_ = ∆Pr[at least _k_ drafts accepted]; each curve sums over _k_ to that method's ∆ _τ_ (Eq. (9)). Every recipe gains at _j_ =0; block-parallel curves turn negative from _j_ =1 or 2, semi-AR curves stay positive through _j_ =5 ( _B_ =8) and _j_ =7 ( _B_ =16). Eagle-3 has no _B_ =16 sampled-draft dump.

**Position-weighted training.** D-PACE's $1|1$ gain at $j \ge 1$ over DFlash is 77% argmax term (DCore over DFlare: 74–76%), while N acceptance reaches only 0.40–0.41: $q$ sharpens on the greedy path, but the mismatch remains (Domino over DFlash: non-argmax term 32–36%). Eagle-3 is semi-AR-like in $g$ and ∆KL, but its $j=0$ KL is 2.53 vs. 0.77–0.95 nats and $\Delta\alpha_0$ only 0.035: prefix conditioning is necessary, not sufficient.

## M Loss Ablation Details

Fig. 12 sweeps two orthogonal axes of the drafter objective: the token-level term (CE, KL, and TV) and the per-position weight $w_k$ ($0.8^k$, $e^{-k/\gamma}$, or D-PACE). All runs use Qwen3-8B at BGT.=16, $T=1$ with rejection sampling, draft temperature 0. The paired comparisons below hold one axis fixed to isolate the other, and quote mean acceptance length $\tau$ averaged over all ten benchmarks; the figure resolves the same configurations onto the two entropy halves.

**Ablated terms.** For target distribution $p_k$, draft distribution $q_k$, and regenerated token $x_k^\star$ at position $k$, the sweep uses

$$\ell_{\text{CE},k} = -\log q_k(x_k^\star), \quad \ell_{\text{KL},k} = \mathrm{KL}(p_k \| q_k), \quad \ell_{\text{TV},k} = \|p_k - q_k\|_1. \tag{10}$$

The TV term follows DSpark's L1 convention (twice total variation). Position weights multiply the selected token-level terms before summing over offsets; D-PACE weights follow Wu et al. (2026b).

**Token-level objectives.** In paired comparisons with $e^{-k/\gamma}$ weights, replacing CE by KL adds 0.135 on DFlash but only 0.024 on DSpark, so KL offers no clear advantage over CE as target supervision. Adding TV on top of KL adds a further 0.094 and 0.119.

**Position weights expose the interaction.** With CE fixed, D-PACE adds 0.267 of average $\tau$ on DFlash but only 0.046 on DSpark. Its effect depends on the token-level objective: adding D-PACE to KL+TV changes average $\tau$ by only +0.013 and −0.146. The D-PACE gain over fixed-decay CE is concentrated in the low-entropy half: +7.9% versus +3.3% on DFlash, and +1.7% versus −0.3% on DSpark.

Figure 12: **Training objective ablation.** Mean _τ_ over each entropy half for every loss configuration, on one drafter from each family; rings mark each drafter's shipped configuration.

## N Acceptance During Training

Fig. 14 evaluates seven checkpoints per recipe on six representative benchmarks.

Figure 13: **Target entropy along accepted paths.** Rows show Qwen3-4B at $0|0$ and $1|1$, followed by Qwen3-8B at $0|0$ and $1|0$; the last row reproduces Fig. 3. Each panel contains the _B_ =16 grid and a framed _B_ =8 inset. Cells show raw-$T$ =1 target entropy at draft position _j_ ; grid rows index committed tokens _nc_ + 1, with _nc_ accepted drafts. Black borders mark rejected endpoints; the all-accepted bottom row has none. Grey bars show step shares (full strip 32% for Qwen3-4B and 36% for Qwen3-8B; gridlines every 10%). All panels share one colour scale.

Figure 14: **Acceptance during training.** Checkpoints from 0.2 to 3.0 epochs on a fixed Open-PerfectBlend corpus, Qwen3-8B, _B_ = 16, 1|0, _C_ = 1, along one training trajectory per recipe.

## O Answer-Accuracy Sanity Check

Tab. 14 reports answer accuracy at all three temperature pairs. With a greedy target ($0|0$), every drafter stays within 0.5 points of the greedy target-only reference on GSM8K and 0.4 on MATH-500. With a sampled target ($1|0$ and $1|1$), accuracy remains close to the shared target-only reference without a consistent directional shift, providing a sanity check of the evaluation pipeline. Losslessness follows from the verification rule in App. B.

Table 14: **Answer accuracy (Qwen3-8B).** Exact-match accuracy (%) on GSM8K (GSM; 1,319 examples) and MATH-500 (MATH; 500) at each temperature pair _Tt|Td_ and verification budget.

| Bgt. | Method | 0\|0 GSM | 0\|0 MATH | 1\|0 GSM | 1\|0 MATH | 1\|1 GSM | 1\|1 MATH |
|---|---|---|---|---|---|---|---|
| – | Baseline | 84.3 | 59.4 | 85.4 | 58.2 | 85.4 | 58.2 |
| 8 | Eagle-3 | 84.8 | 59.8 | 85.4 | 59.0 | 84.7 | 57.2 |
| 8 | DFlash | 84.4 | 59.4 | 84.4 | 56.2 | 85.5 | 57.0 |
| 8 | DFlare | 84.3 | 59.2 | 85.4 | 56.6 | 85.9 | 57.6 |
| 8 | D-PACE | 84.4 | 59.2 | 84.8 | 57.4 | 83.9 | 57.8 |
| 8 | Domino | 84.3 | 59.4 | 85.2 | 57.2 | 84.4 | 57.2 |
| 8 | DSpark | 84.3 | 59.4 | 85.4 | 58.8 | 84.5 | 58.8 |
| 8 | DCore | 84.3 | 59.4 | 85.4 | 58.2 | 84.3 | 57.8 |
| 16 | Eagle-3 | 84.8 | 59.6 | 85.3 | 55.0 | 84.5 | 58.0 |
| 16 | DFlash | 84.4 | 59.2 | 85.4 | 56.6 | 85.1 | 58.2 |
| 16 | DFlare | 84.3 | 59.4 | 84.7 | 57.4 | 85.9 | 58.0 |
| 16 | D-PACE | 84.3 | 59.4 | 85.3 | 57.6 | 85.6 | 59.4 |
| 16 | Domino | 84.4 | 59.2 | 85.8 | 57.6 | 85.1 | 58.8 |
| 16 | DSpark | 84.4 | 59.4 | 85.1 | 58.6 | 85.7 | 59.4 |
| 16 | DCore | 84.4 | 59.4 | 84.5 | 58.6 | 85.0 | 58.0 |
