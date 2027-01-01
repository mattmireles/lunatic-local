# Your Research Loop Is Measuring Noise: Accept Rules for Autonomous Experimentation

> **Paper metadata**
>
> - **Authors:** Brian Jalaian, Venkat R. Dasari
> - **Published:** 2026-12-10
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.15967v1`
> - **Source URL:** https://arxiv.org/abs/2612.15967v1
> - **Edition:** arxiv:2612.15967v1
> - **Ingest source:** `README/Papers/pdfs/2026-jalaian-your-research-loop-is-measuring-noise.pdf`
> - **PDF SHA-256:** `63ac3b3d820c812fb842a59acc55a293b2449675546e505a11ce2109f4fcb7e3`
> - **Evidence Digest:** `f49e7482a731ba7c2ba77d6aa826461c4285beea5313bf7dc21a0d98b310c3a0`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# Your Research Loop Is Measuring Noise: Accept Rules for Autonomous Experimentation

**Brian Jalaian Venkat R. Dasari** University of West Florida DEVCOM Army Research Laboratory `bjalaian@uwf.edu venkateswara.r.dasari.civ@army.mil`

## Abstract

Autonomous research loops now run unattended: an agent proposes a change, trains, compares against the incumbent, and keeps the change if the number improved. Deployed loops such as Karpathy’s `autoresearch` decide on a _single_ run. Whether that is sound depends on one ratio, _ρ_ , between the effect the loop is hunting and the standard deviation of re-executing the same code. We measure it for a published LLM distillation-and-quantization pipeline, re-executing each of 16 conditions 30 times under a pinned evaluation environment (480 runs, 7680 logged hyperparameter trials). Before 4-bit quantization the replicate SD is 0.09–0.32 accuracy points; after it, the metric the pipeline reports varies by 0.21–0.89. Quantizing the same trained model again varies about as much as a fresh re-execution does (pooled variance ratio 1.13, 95% interval 0.87–1.48): the quantizer adds noise of its own. GPTQ’s output depends on its calibration order, which the library’s default shuffle redraws on every call. A fixed order makes each model’s quantization reproducible but leaves an error that differs between models: the variance between models does not detectably change. The optimizer effect the pipeline was built to find is not detected (0 _._ 00 _±_ 0 _._ 07 points, inverse-variance pooled), so _ρ ≤_ 0 _._ 13 for the pooled effect, and the validation loss its search minimises does not track accuracy ( _r_ = +0 _._ 08, from _−_ 0.64 to +0.62 across tasks). Replaying accept rules over the real runs, best-of-one keeps 45.8% of exactly neutral candidates and peeking after every run 11.4%, against a nominal 5%. A Robbins normal-mixture e-process that plugs in the incumbent’s estimated mean is not anytime-valid; a valid version on the information clock has 1.9% power at a half-SD effect against 18.0% for a fixed five-run Welch test, and needs _σ_ : the smallest calibration budget tested without detectable inflation is 9 runs (8 on the post-quantization metric). Finally, we examine a manuscript on which we are co-authors and whose full revision history we hold: its headline claim compares the maximum of five search replicates with one baseline run, and holds on 3 of 8 tasks when the same runs are summarised by their mean. The column that carries it entered the paper at revision, in answer to a reviewer asking for better statistics.

## 1 Introduction

An autonomous research loop is a simple object: propose a change, evaluate, compare against the incumbent, keep or discard, repeat. Systems of this shape now write and run their own experiments at scale [Lu et al., 2024, Yamada et al., 2025, Chan et al., 2025, Jiang et al., 2025, Novikov et al., 2025]. Their correctness rests entirely on the comparison step, which is performed by a program that never gets suspicious. A human who sees a 0.3-point gain hesitates. A loop accepts it, commits it, and proposes the next change on top of it.

The concrete case is worth stating precisely, because any reader can check it. Karpathy’s `autoresearch` [Karpathy, 2026] hands an agent a real LLM training setup and lets it run overnight:

Accepted at the AI for Science workshop (NeurIPS 2026).

“it modifies the code, trains for 5 minutes, checks if the result improved, keeps or discards, and repeats.” The metric is validation bits-per-byte, the budget is a fixed five minutes of wall clock, and the agent’s instruction file states the rule in two lines: advance the branch if `val_bpb` improved, `git reset` if it did not, while treating differences of order 0.001 bpb as decision-relevant. The words _seed_, _variance_, _noise_ and _significance_ appear nowhere in either document. This is not an oversight peculiar to one repository; it is the default across the class, and it is a defensible default _if and only if_ the effects being hunted are large relative to the noise of re-execution. Write that ratio

$$\rho = \frac{\text{typical true effect of a proposed change}}{\text{standard deviation of re-executing the same code}}.$$

(For a seeded loop, read “across seeds”.) When _ρ_ ≫ 1 the cheap rule is fine and statistics are a tax. When _ρ_ ≲ 1 a single run cannot separate an improvement from luck: the loop performs a random walk that ratchets on noise while its log shows a rising curve. We are not aware of a published measurement of _ρ_, because measuring it costs exactly the replicates everyone skips.

We measure it for a published LLM pipeline, re-executed 30 times in each of 16 conditions, and trace where the noise comes from.

### Contributions.

1. **A measured noise floor, and its source** (§4): 480 re-executions and 7680 logged trials. Replicate SD is 0.09–0.32 points before 4-bit quantization and 0.21–0.89 after. Quantizing one trained model three more times reproduces most of the post-quantization spread; that re-quantization noise comes from the quantizer’s unseeded calibration shuffle, while the variance between models is not detectably changed by a fixed order. Before quantization, in the four conditions tested, neither the search’s draw nor GPU nondeterminism detectably dominates, except on HS/adam (singled out post hoc), where the search’s draw dominates. The optimizer effect the pipeline was built to detect is not detected (ρ ≤ 0.13 pooled, and ρ ≤ 1.2 for every task).

2. **A proxy a loop cannot gate on** (§4.1): validation loss does not track accuracy, and its sign differs by task.

3. **Accept rules replayed over the real runs** (§5): best-of-one accepts 45.8% of identical candidates and peeking 11.4%; a plug-in e-process is not anytime-valid, and the valid one costs power (1.9% against 18.0% for Welch) and needs a calibrated σ (no detectable inflation from 9 runs).

4. **A documented failure in the wild, with provenance** (§6): our own manuscript, whose complete revision history we hold, so the column carrying the claim can be traced to the revision that added it.

## 2 Positioning

**Variance in ML benchmarking is old news; accept rules are not.** That single-run comparisons are unreliable has been shown repeatedly: in language modelling [Melis et al., 2018, Reimers and Gurevych, 2017, Dodge et al., 2019], GANs [Lucic et al., 2018], reinforcement learning [Henderson et al., 2018, Agarwal et al., 2021] and benchmark pipelines generally [Bouthillier et al., 2021]; the field has been warned about the resulting winner’s curse for years [Sculley et al., 2018], and the argument now extends to LLM evaluation [Miller, 2024, Biderman et al., 2024]. That literature addresses a human author: report distributions, not maxima. A loop cannot act on advice. It needs a _decision rule_ with a stated error guarantee, and that guarantee needs a number (σ) we could not find published for a modern compression pipeline. Supplying it, and the rule that consumes it, is what this paper does.

**Two axes of unreliability.** Ning et al. [2026] show concurrently that an _idea_ admits many plausible implementations, so scoring one and crediting the idea is an “implementation lottery” whose winner flips in a quarter to nearly half of decisions. Their axis is which implementation was sampled; ours is re-execution of one fixed implementation, which they treat as a small baseline. Here it reaches 0.9 points on the reported metric, most of it added by quantization rather than by the search. If the two are independent they add. And where their remedy is an audit after the fact, a loop needs a rule that runs inside it.

**Accept rules and sequential testing.** An early margin rule is the Ladder of Blum and Hardt [2015], which updates a leaderboard only when an improvement exceeds a noise threshold. The nearest existing accept rule in machine learning is AdaStop [Mathieu et al., 2024], a group-sequential test that adapts how many executions are needed to compare deep RL agents. Group-sequential designs, like the sequential probability ratio test they descend from [Wald, 1945], fix a schedule of looks in advance, whereas an autonomous loop decides when to stop on its own. We therefore study an e-process, valid at _every_ stopping time by Ville’s inequality [Ville, 1939] applied to Robbins’ normal mixture [Robbins, 1970], in the modern form developed by Howard et al. [2021], Vovk and Wang [2021], Ramdas et al. [2023] and Grünwald et al. [2024], and we measure both what a loop pays for peeking without that guarantee and what the guarantee costs in power. Sargsyan [2025] enforces an error budget over a stream of AI-generated discoveries with online false discovery rate control [Benjamini and Hochberg, 1995]: that controls the stream while we control the individual decision, and the two compose. Hsu and Shekhar [2026] apply confidence sequences to evaluating a _static_ model on a fixed question set: precedent for the machinery, but a different decision, since our alternative hypothesis is a code change rather than a model. Outside ML, loops that propose or run physical experiments face the same question [Boiko et al., 2023, Gottweis et al., 2026], and there it has already gone wrong in public: the A-Lab autonomous materials laboratory [Szymanski et al., 2023] required an author correction [Szymanski et al., 2026] after re-analysis found 4 of 40 automatically accepted syntheses inconclusive.

## 3 Setup

**The pipeline.** Task-specific training data (about 600 instructions per task) were synthesised once in a Self-Instruct style [Wang et al., 2023] by the original study, whose manifests record Llama 4 Scout [Meta AI, 2025] as the generator; a vocabulary-aligned 70B teacher (Llama 3.3-70B-Instruct [Grattafiori et al., 2024]) supplies logits for KL distillation [Hinton et al., 2015] into a Llama 3.2-3B student under LoRA [Hu et al., 2021]; a 16-trial Optuna Tree-structured Parzen Estimator (TPE) search [Bergstra et al., 2011, Akiba et al., 2019] selects the distillation weight _λ_, LoRA rank and scale, learning rate, temperature and weight decay _by validation loss_ (ranges in Appendix A); the merged student is quantized to 4-bit weights with GPTQ [Frantar et al., 2023] through `llmcompressor` 0.7.1 [vLLM Project, 2025], whose default draws the order of its calibration rows at random on every call; and the result is evaluated on its task’s benchmark (one of 8 [Clark et al., 2018, Talmor et al., 2019, Zellers et al., 2019, Hendrycks et al., 2021, Mihaylov et al., 2018, Bisk et al., 2020, Sap et al., 2019, Sakaguchi et al., 2020]) with `lm-eval-harness` [Gao et al., 2024]. The comparison the pipeline exists to make is Adam [Kingma and Ba, 2015] against Muon [Jordan et al., 2024], testing whether the pretraining-era observation that an outlier-safe recipe built around Muon quantizes more gracefully [Park et al., 2025] extends to fine-tuning.

**The replication.** We re-executed this pipeline in each of 16 conditions (8 tasks _×_ two optimizers) to _n_ = 30 replicates: 480 runs, 960 benchmark evaluations and 7680 hyperparameter trials, every run completing and every trial logged. Every run carries a matched pre- and post-quantization evaluation on NVIDIA B200 GPUs under one pinned harness (`lm-eval` 0.4.9.1 under vLLM [Kwon et al., 2023], identical `model_args`), and every run used the same code, data, search space and budget. The pipeline does not seed its search, so replicates differ in the Optuna draw, in nondeterministic GPU kernels during training, and in the quantizer’s random calibration order (data split, data order and the Trainer’s seed are fixed). That is the point: it is precisely how a loop re-runs a proposal it has already written. The data-synthesis stage was not re-executed; one frozen synthetic dataset is shared by all 480 runs, so the _σ_ we report is that of training, quantization and evaluation with the data held fixed.

## 4 The noise floor

Figure 1 is the central measurement, and four things follow.

**The reported metric is several times noisier than the model.** Before quantization, replicate SD runs from 0.09 points (MMLU/adam) to 0.32 (WG/adam), median 0.12: training is close to reproducible (though it also moves the model little: condition means lie within 0.35 points of the untuned student, median 0.16; Appendix A), and a 0.5-point improvement is a 1.6–5.8σ effect everywhere. The pipeline does not report that model. It reports the 4-bit one, and after quantization

Figure 1: **Quantization, not training, sets the noise floor.** Per-condition replicate standard deviation at _n_ = 30 (log axis) with 10k-bootstrap 95% CIs, before (filled) and after (hollow) 4-bit GPTQ quantization. The dashed line is the fixed 0.5-point improvement used throughout the paper; in the shaded region the replicate SD exceeds it, so a single run cannot separate it from luck. Before quantization no condition is there; after it, 9 of 16 are. Values are tabulated in Appendix A.

the SD runs from 0.21 (HS/adam) to 0.89 points (ARC-e/adam), median 0.55: 1.5–9.7× larger (median 3.8×), in every one of the 16 conditions, so the same proposal is a 2.4σ effect on HS/adam and 0.56σ on ARC-e/adam. The extra noise is not training noise scaled up: within a condition, a run’s accuracy before and after quantization barely correlate (pooled _r_ = +0.09, from −0.32 to +0.38), and the controls below trace it to the quantizer. A loop that budgets replicates from the noise of the model it trains, rather than of the artifact it scores, under-spends by roughly the square of that factor.

**The effect is smaller than the instrument can resolve.** The finding the pipeline exists to establish is the optimizer difference in quantization loss (accuracy after GPTQ minus before, Muon against Adam). Over all 480 runs it is not detected: pooled over tasks by inverse variance it is 0.00 ± 0.07 points (95%), and no task’s difference is significant (smallest Welch _p_ = 0.06, uncorrected). Against a median replicate SD of 0.55 points on the same quantity, the pooled effect is at most 0.13σ, so _ρ ≤_ 0.13 for it; per task the 95% bound reaches 0.67 points (1.2σ, WG), and the tasks do not detectably disagree (Cochran’s _Q_ = 9.6, _p_ = 0.21, a test with little power across eight tasks), so there is no evidence that the pooled null hides opposite-sign effects. At 0.13σ a single-run comparison is a coin flip. Measured against the pre-quantization SD instead (median 0.12), the pooled bound is 0.6σ, still too small for one run to resolve, so the conclusion would hold even if quantization added no noise.

**Where the noise comes from.** Five controls, each a hypothesis whose test and implications we fixed before running it, separate the sources (details, robustness checks and the two predictions that failed are in Appendix B). **Quantizer.** Quantizing the trained models of each condition’s first three replicates three more times each, with the pipeline’s own GPTQ call and identical inputs, gives a within-model SD of 0.15–1.15 points against 0.21–0.89 across 30 re-executions: pooled, the within-model variance is 1.13 times the across-replicate variance (F interval 0.87–1.48), so training differences account for little of the post-quantization noise. **Calibration order.** The quantizer’s randomness is its calibration order, which the library draws at random on every call (§3): with that shuffle off, three quantizations of the same model gave byte-identical weights in 16 of 16 models and 0.5% of the within-model score variance with the shuffle on. Switching it off does not detectably change the variance a loop compares: quantizing all 30 replicates of ARC-e/adam, CQA/muon, HS/adam, WG/adam once each with the shuffle off gives 1.07 times the shuffled variance (an SD ratio of 1.04; F interval 0.75–1.55, paired bootstrap 0.62–1.92). Each model’s weights become reproducible, but the error still differs between models. **Search.** With every hyperparameter fixed and only the training seed varied, the pre-quantization variance is 0.67 times the searched one (0.40–1.18;

Table 1: **The validation loss the search minimises does not predict benchmark accuracy, and its sign depends on the task.** Pearson _r_ between best-trial validation loss and pre-quantization accuracy, both standardised within (task, optimizer) condition, _n_ = 30 × 2 per task; _r|λ_ partials out the searched distillation weight _λ_; _p_ is Holm-adjusted over the 8 tasks (for _r_; the partial counts in the text use the same correction). A working proxy would give negative _r_.

|         | ARC-e | CQA   | HS     | MMLU   | OBQA  | PIQA  | SIQA  | WG    |
| ------- | ----- | ----- | ------ | ------ | ----- | ----- | ----- | ----- |
| _r_     | +0.46 | −0.11 | +0.62  | −0.64  | +0.25 | −0.01 | −0.25 | +0.27 |
| _r      | λ_    | +0.37 | −0.05  | +0.62  | −0.64 | +0.14 | −0.19 | −0.38 | +0.23 |
| _p_Holm | 0.001 | 0.832 | <0.001 | <0.001 | 0.208 | 0.958 | 0.208 | 0.195 |

SD ratio 0.82); since that also varies initialisation and data order, a further control seeds only the search’s sampler, so that replicates differ by GPU nondeterminism (in training and evaluation) alone: 0.61 times (0.37–1.08), so neither the search’s draw nor GPU nondeterminism detectably dominates, except on HS/adam, where the search’s draw is most of it (0.09, 0.03–0.32; the smallest of four, but far below 0.5 and singled out by both search controls, which share its denominator).

**What best-of-one sees when nothing has changed.** Take every ordered pair of replicates _within_ the same condition, over all 16 conditions at _n_ = 30; both came from identical code, so the true effect is exactly zero. Across those 13920 pairs, an apparent improvement of at least 0.5 points occurs 1.8% of the time before quantization and 21.6% after it, where a full point appears 9.2% of the time and the 95th percentile of the spurious gain is 1.31 points. On our runs, that covers 6 of the 8 gains claimed in §6 (0.3–2.4 points); only the 2 largest exceed it, and 0.5% of null pairs still reach the largest; a maximum of five against one run, as there, is more permissive still.

### 4.1 The optimized proxy does not track the reported metric

A loop accepts on whatever is cheap. Here that is validation loss; what gets reported is benchmark accuracy. If the proxy worked, lower loss would go with higher accuracy: a _negative_ correlation. Because Adam and Muon sit on different loss scales, we standardise both quantities within each (task, optimizer) condition and pool: _r_ = +0.08 over 480 runs, permutation _p_ = 0.11 (shuffling accuracy within each of the 16 conditions), and _r_ = −0.03 against post-quantization accuracy. Pooling hides a split rather than a null (Table 1): the correlation runs from −0.64 on MMLU to +0.62 on HS, significantly the wrong way on 2 tasks and the right way on 1 after Holm correction. The searched distillation weight is not the explanation: validation loss rises with _λ_ (_r_ = +0.47 within condition), so a search that minimises it is pushed toward _λ_ = 0, but partialling _λ_ out leaves the split intact (−0.64 to +0.62; 2 tasks significantly the wrong way and 2 the right way), and so does keeping only the 219 replicates with _λ_ = 0, whose validation loss is plain cross-entropy (pooled _r_ = −0.01; HS +0.81, MMLU −0.57). Stated as the decision a loop makes, keeping the replicate with the lowest validation loss, the chosen replicate’s median accuracy rank is 19.5 of 30 (rank 1 best, ties counted in its favour), at the upper edge of the central 95% range a random pick ranked the same way would give ([7.5, 19.5]; _p_ = 0.03 for worse than chance, a direction we did not fix in advance): no better than chance, and if anything worse. A proxy whose sign depends on the task cannot carry an accept decision, and on the tasks where the sign is significant, more replicates would not reverse it.

## 5 Accept rules

We race candidate accept rules by resampling the real runs. Pools are the 16 conditions at _n_ = 30 of Figure 1. The incumbent is 5 runs drawn from a condition’s pool; a candidate is drawn from the same pool (a true null) or from that pool shifted by ∆ times the condition’s own SD _σ_ (a true effect), and may use up to 8 runs. Draws are with replacement, so incumbent and candidate can share runs. A valid rule accepts at most _α_ = 0.05 under the null. Each cell is 60,000 replays, a condition drawn at random each time (Monte Carlo SE ≈ 0.002), with _σ_ known; §5.1 drops that. Because effects are measured in each pool’s own _σ_, the race tests the rules on real, discrete, skewed data rather than on the size of the floor: run on the post-quantization pools, every rate in Table 2 moves by at most a few points (best-of-one 48.7%, Welch 4.5%, peeking 11.4%, information-clock e-process 0.2%).

Table 2: **Rules that decide on one run have no error control; a plug-in e-process lacks it too; on the information clock it is valid but nearly powerless at this horizon.** False-accept rate under a true null and power at two effect sizes ∆, replaying real pre-quantization runs, _α_ = 0.05, oracle _σ_ for the rules that use one (Welch estimates its own), 60,000 replays per cell. “Runs” is candidate executions consumed; Runs<sup>0.5σ</sup> is the same at ∆= 0.5_σ_.

| Accept rule                             | False acc. | Runs | pw@0.5σ | pw@1σ | Runs<sup>0.5σ</sup> |
| --------------------------------------- | ---------- | ---- | ------- | ----- | ------------------- |
| best-of-1 (one run vs. incumbent mean)  | 0.458      | 1.0  | 0.672   | 0.833 | 1.0                 |
| fixed-sample Welch [Welch, 1947], _k_=5 | 0.046      | 5.0  | 0.180   | 0.422 | 5.0                 |
| naive sequential peeking                | 0.114      | 3.2  | 0.319   | 0.594 | 4.0                 |
| e-process, plug-in incumbent mean       | 0.038      | 7.9  | 0.181   | 0.487 | 7.5                 |
| e-process, information clock            | 0.002      | 8.0  | 0.019   | 0.108 | 7.9                 |

Two readings. First, the shipped default accepts 45.8% of worthless changes, close to the one half symmetry gives any noisy metric; its apparent power advantage (0.67 at 0.5_σ_ against 0.18 for Welch) is not power at all, since a rule that accepts nearly half of everything will of course accept most true effects. Second, running a one-sided Welch test after every run from the second, accepting at _p < α_ and giving up at _p >_ 0.40, inflates the false-accept rate to 11.4%, more than double its nominal 5%. That is exactly what an engineer writes to save GPU time, and it fails for the classical reason: the loop gets many chances to cross a threshold on noise alone.

**A plug-in e-process is not anytime-valid.** The natural gate applies Robbins’ normal mixture [Robbins, 1970] over $S_t = \sum_{i \le t} (x_i - \bar{y}_m)/\sigma$, the candidate’s runs against the incumbent’s _m_ = 5-run mean, as if that mean were known. It is not: its error is shared by every term, so the variance of $S_t$ grows as $t + t^2/m$ rather than $t$, and the mixture under-covers more the longer the loop runs. Its false-accept rate is 3.8% at our horizon of 8 runs, which looks valid, but 14.9% at 32 and 28.0% at 128, tending to 1/2 (for large $t$, $S_t/t$ converges to minus the incumbent’s error, which is positive half the time, and the mixture then crosses its threshold). An autonomous loop that runs long is exactly the case it fails. The fix runs the same mixture, with scale $\tau = 1$ and acceptance only for $B_t > 0$, on the information clock $I_t = tm/(m + t)$ with $B_t = S_t m/(m + t)$,

$$E_t = \frac{1}{\sqrt{1 + I_t \tau^2}} \exp\left(\frac{\tau^2 B_t^2}{2(1 + I_t \tau^2)}\right),$$

under which the score is Brownian motion in $I_t$, $E_t$ is a nonnegative martingale with $\mathrm{E}[E_t] = 1$ under the null, and Ville’s inequality [Ville, 1939] gives $\Pr(\exists t : E_t \ge 1/\alpha) \le \alpha$ at every horizon: false-accept 0.2%, 0.3% and 0.4% at 8, 32 and 128 runs. Since $I_t < m$, its evidence is capped by the incumbent’s own runs, a cap any test against a fixed incumbent shares.

**The guarantee is expensive.** The valid gate holds _α_ with room to spare and has little power left: 0.019 at 0.5_σ_ after 7.9 candidate runs, against 0.180 for a fixed-sample Welch test on five. At 0.5_σ_ its power is below _α_ itself, below even a test that ignores the data and accepts with probability _α_, and at 1_σ_ Welch needs only 3 runs per arm to match the power the gate reaches (0.11) in 7.7. The two-sided mixture spends part of _α_ on the wrong direction, but the best one-sided half-normal mixture we tried (_τ_ ∈ {0.5, 1, 2, 4}; best _τ_ = 2) still reaches only 0.058 at 0.5_σ_, false-accept 0.9%. This is the price of this mixture at this horizon and incumbent size. A loop that knows its horizon should not pay it and should gate with a fixed-sample test; the e-process earns its place only when the stopping time genuinely cannot be fixed in advance, and then the loop should expect it to confirm only large effects.

### 5.1 Validity is bought with a measured σ

The e-process standardises by σ, and where σ comes from is not a detail. We resample the gate’s inputs from the real runs of all 16 conditions at n = 30, 200,000 null replays per condition and source, and count a condition as inflated when its false-accept rate exceeds α at a Bonferroni-corrected one-sided 5% level (16 conditions per source). An oracle σ gives 0.18% on average. On a discrete metric a small calibration often returns σ̂ = 0 (all runs tied: 13% of five-run draws on OBQA/adam), and a gate that divides by it accepts almost anything, so we floor σ̂ at one test item; making no

Table 3: The same runs, summarised two ways: the claim depends on the summary statistic. Baseline is a single run; the pipeline columns are the mean and the maximum over the same five replicates, each taken from the better of the manuscript’s two arms, labelled Adam and Muon (a second selection, which flatters the mean column too). On maxima the claim holds on 8/8 tasks (+0.97 points on average); on means, 3/8 (−0.70). The gap between the two (the selection bias of a best-of-five) is 0.73 points over the 7 tasks other than MMLU, comparable to the claimed effect, and 1.67 with MMLU’s collapsed replicates included.

| Task  | Baseline (n=1) | Pipeline mean | Pipeline max | mean − base | max − base |
| ----- | -------------- | ------------- | ------------ | ----------- | ---------- |
| ARC-e | 69.32          | 70.04         | 70.71        | +0.72       | +1.39      |
| CQA   | 72.65          | 72.65         | 73.14        | +0.00       | +0.49      |
| HS    | 70.64          | 70.37         | 70.95        | −0.27       | +0.31      |
| MMLU  | 57.87          | 50.59         | 58.86        | −7.28       | +0.99      |
| OBQA  | 38.00          | 39.16         | 40.40        | +1.16       | +2.40      |
| PIQA  | 76.22          | 76.40         | 77.04        | +0.18       | +0.82      |
| SIQA  | 47.65          | 47.52         | 48.11        | −0.13       | +0.46      |
| WG    | 67.48          | 67.47         | 68.35        | −0.01       | +0.87      |

decision on a tied draw instead gives the same counts. Estimating σ from three calibration runs then inflates the rate in 11 of 16 conditions, because an unluckily small σ̂ inflates every z-score, and four runs in 7; reusing the incumbent’s own five runs, the shortcut a loop would reach for, inflates it in 5 (worst 9.2%). The smallest budget with no detectable inflation, at it and at every larger budget tested (3–10 and 20 runs), is 9 runs (mean 1.7%, worst 4.9%, ARC-e/muon, with no margin to spare); below it, 5 runs inflate 3 conditions, and 6, 7 and 8 runs one each (worst ARC-e/muon). Calibration runs are drawn with replacement, as fresh runs would be (from a 30-run pool this shrinks E σ̂² by 29/30, erring slightly towards more inflation); drawing them without replacement understates it. The plug-in gate needs far more and still fails: at 10 runs it is inflated in 14 conditions, and at 20 in 9. On the post-quantization pools the same gate shows no detectable inflation from 8 runs (three runs inflate 16 conditions, five runs 6).

**Five runs cannot describe the floor.** Taking each condition’s first five replicates, the five-run SD lands between 0.48 and 1.52 times the n = 30 value. That is what sampling alone predicts: for Gaussian runs, 95% of five-run SDs fall between 0.35 and 1.67 times the true value. A loop that sizes its σ from five runs can be low by a factor of nearly three, which is why Figure 1 is measured at n = 30.

## 6 The same failure in a claim of our own

The pipeline studied here is our own, described in an earlier preprint of ours [Sander et al., 2026]. In that preprint both arms’ final training used the same optimizer, so its arms differ in search configuration rather than in optimizer; the point below concerns how its runs are summarised and does not depend on that. We use it as a worked example because the failure this paper is about (an accept decision driven by the wrong summary statistic) appears there in a concrete, checkable form: its headline accuracy claim fails when the same runs are summarised by their mean instead of their maximum.

Its headline claim is that the maximum accuracy achieved by the pipeline exceeds the pretrained GPTQ baseline across all eight benchmarks, with gains of 0.3–2.4 points, “an improvement of the same order of magnitude as the total quantization-induced accuracy decay.” That comparison takes the _maximum_ over five search replicates and sets it against a single baseline run. The maximum column has a traceable origin: a reviewer of an earlier submission asked for multi-seed results and confidence intervals, and the revision answered with five replicates per condition, reported as mean, standard deviation and the maximum over replicates. Table 3 recomputes the claim from both columns.

No data was withheld: the per-replicate means appear in the same table as the maxima, and the claim simply reads off the wrong column. Every number in Table 3 is the manuscript’s own published figure, so the arithmetic does not depend on our re-execution. Its MMLU mean is pulled far below its maximum by replicates that collapsed, which is why the caption also gives the bias without MMLU.

Outside MMLU the mean gain is +0.24 points (3 tasks up, 1 level, 3 down), and the 0.73-point gap between maximum and mean is about what selection alone would produce: the maximum of five Gaussian draws exceeds their mean by 1.16σ, more when the better arm is also chosen, or 0.64 points at the median post-quantization SD of our runs. Its baseline is itself one quantization draw, and on our runs one draw of a fixed model has a median SD of 0.48 points (Appendix B).

The point is not that anyone was careless. Reading the wrong column is precisely the decision an autonomous loop makes when it accepts on the best of a few runs, and it makes that decision automatically, around a hundred times a night, with no table to read across.

## 7 Recommendations

1. **Re-execute before you search, and measure the artifact you score.** Run one fixed configuration enough times to see the floor of the metric the loop will compare, after every post-processing step: here the quantized model is 3.8 _×_ noisier than the trained one (median), and since replicates scale with _σ_<sup>2</sup> , a budget set from the trained model is about 15 _×_ too small. A fixed calibration order did not detectably change the variance between models. Re-quantizing one model varies about as much as re-executing the pipeline, so scoring each candidate as the mean of several quantizations, shuffle on, should shrink the floor a loop compares (inferred, not measured); the shipped model is still one draw. If the gate needs _σ_ , 9 runs (8 on the post-quantization metric) of calibration showed no detectable inflation in any of the 16 conditions; five broke it in 3 before quantization and in 6 after ( _§_ 5.1).

2. **Choose where to search using that floor.** On the reported metric the same 0 _._ 5-point target is 2 _._ 4 _σ_ on HS/adam and 0 _._ 56 _σ_ on ARC-e/adam. Searching on the second spends GPU-hours to sample noise; raise the target, raise the budget, or pick a different benchmark.

3. **Gate with a test whose guarantee matches how the loop stops.** If the loop can fix its horizon, use a fixed-sample test: a five-run Welch test holds _α_ (4.6%) with far more power than the anytime-valid gates we tried at that horizon (Table 2). Never peek at a fixed-sample test. If the stopping time cannot be fixed, use an e-process on the information clock, not the plug-in one, and expect it to confirm only large effects.

4. **Never gate on a proxy you have not correlated with the reported metric.** Here its sign depends on the task ( _§_ 4.1), and on the tasks where it is significant, more replicates would not reverse it.

5. **Report the statistic you gated on.** If a loop accepts on maxima, its log must report maxima for the incumbent too. Asymmetric summarisation is where the claim of _§_ 6 came from.

## 8 Limitations

One pipeline, one model family, one student scale (3B), one quantization method, one GPU type, one frozen synthetic dataset and 8 benchmarks: the mechanism does not depend on the value of the noise floor, but the numbers in Figure 1 should not be transplanted. Our 30 replicates per condition bound each condition’s SD within the bootstrap intervals of Table 5 (up to 2.9× wide, ARC-e/muon, before quantization), but one pipeline cannot establish what the floor will be for another, and in particular how much noise a different quantizer adds; `autoresearch` motivates the question, but we did not measure its σ. Our ρ is measured for the one proposal this pipeline was built to test, which turned out null; the effects an agent proposes elsewhere may be larger. Here fine-tuning moves accuracy little, so the floor is that of a pipeline whose training changes the model modestly. The decomposition controls of §4 use three models × four quantizations and one model × three unshuffled ones per condition, four conditions × 30 unshuffled ones, and four conditions × ten runs per arm, each at one configuration per condition: enough to rank the sources, not to estimate each precisely. The accept-rule race treats proposals as independent, which a real agent’s are not: an agent conditioning each proposal on the accepted history faces a compounding error problem that per-decision control does not solve, and composing our gate with online FDR over the stream [Sargsyan, 2025] is the obvious next step. The e-process assumes an approximately Gaussian standardised increment; the replay in Table 2 uses real, discrete runs and the gate still holds α with σ known or estimated from 9 or more runs, but that is evidence, not a guarantee.

## Acknowledgments and Disclosure of Funding

We thank Jacob Sander, who built the original pipeline, for its manifests and for consenting to the re-analysis in Section 6. This work was supported by the DEVCOM Army Research Laboratory under Cooperative Agreement No. W911NF2420176.

## References

- Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron C. Courville, and Marc G. Bellemare. Deep reinforcement learning at the edge of the statistical precipice. In _Advances in Neural Information Processing Systems 34 (NeurIPS)_ , pages 29304–29320, 2021. URL `https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html` .

- Takuya Akiba, Shotaro Sano, Toshihiko Yanase, Takeru Ohta, and Masanori Koyama. Optuna: A next-generation hyperparameter optimization framework, 2019. URL `https://arxiv.org/abs/1907.10902` .

- Yoav Benjamini and Yosef Hochberg. Controlling the false discovery rate: A practical and powerful approach to multiple testing. _Journal of the Royal Statistical Society: Series B (Methodological)_ , 57(1):289–300, 1995. doi: 10.1111/j.2517-6161.1995.tb02031.x.

- James Bergstra, Rémi Bardenet, Yoshua Bengio, and Balázs Kégl. Algorithms for hyper-parameter optimization. In _Advances in Neural Information Processing Systems 24 (NeurIPS)_ , 2011.

- Stella Biderman, Hailey Schoelkopf, Lintang Sutawika, Leo Gao, Jonathan Tow, Baber Abbasi, Alham Fikri Aji, Pawan Sasanka Ammanamanchi, Sidney Black, Jordan Clive, Anthony DiPofi, Julen Etxaniz, Benjamin Fattori, Jessica Zosa Forde, Charles Foster, Jeffrey Hsu, Mimansa Jaiswal, Wilson Y. Lee, Haonan Li, Charles Lovering, Niklas Muennighoff, Ellie Pavlick, Jason Phang, Aviya Skowron, Samson Tan, Xiangru Tang, Kevin A. Wang, Genta Indra Winata, François Yvon, and Andy Zou. Lessons from the trenches on reproducible evaluation of language models, 2024. URL `https://arxiv.org/abs/2405.14782` .

- Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. PIQA: Reasoning about physical commonsense in natural language. In _Proceedings of AAAI_ , 2020.

- Avrim Blum and Moritz Hardt. The ladder: A reliable leaderboard for machine learning competitions. In _Proceedings of the 32nd International Conference on Machine Learning (ICML)_ , volume 37 of _Proceedings of Machine Learning Research_ , pages 1006–1014. PMLR, 2015. URL `https://proceedings.mlr.press/v37/blum15.html` .

- Daniil A. Boiko, Robert MacKnight, Ben Kline, and Gabe Gomes. Autonomous chemical research with large language models. _Nature_ , 624(7992):570–578, 2023. doi: 10.1038/s41586-023-06792-0.

- Xavier Bouthillier, Pierre Delaunay, Mirko Bronzi, Assya Trofimov, Brennan Nichyporuk, Justin Szeto, Nazanin Mohammadi Sepahvand, Edward Raff, Kanika Madan, Vikram Voleti, Samira Ebrahimi Kahou, Vincent Michalski, Tal Arbel, Chris Pal, Gaël Varoquaux, and Pascal Vincent. Accounting for variance in machine learning benchmarks. In _Proceedings of Machine Learning and Systems 3 (MLSys)_ , 2021. URL `https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html` .

- Jun Shern Chan, Neil Chowdhury, Oliver Jaffe, James Aung, Dane Sherburn, Evan Mays, Giulio Starace, Kevin Liu, Leon Maksin, Tejal Patwardhan, Lilian Weng, and Aleksander M ˛adry. MLE-bench: Evaluating machine learning agents on machine learning engineering. In _International Conference on Learning Representations (ICLR)_ , 2025. URL `https://openreview.net/forum?id=6s5uXNWGIh` .

- Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? Try ARC, the AI2 reasoning challenge, 2018.

- Jesse Dodge, Suchin Gururangan, Dallas Card, Roy Schwartz, and Noah A. Smith. Show your work: Improved reporting of experimental results. In _Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP-IJCNLP)_ , pages 2185–2194, 2019. doi: 10.18653/v1/D19-1224.

- Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. GPTQ: Accurate post-training quantization for generative pre-trained transformers, 2023. URL `https://arxiv.org/abs/2210.17323` .

- Leo Gao, Jonathan Tow, Baber Abbasi, Stella Biderman, Sid Black, Anthony DiPofi, Charles Foster, Laurence Golding, Jeffrey Hsu, Alain Le Noac’h, Haonan Li, Kyle McDonell, Niklas Muennighoff, Chris Ociepa, Jason Phang, Laria Reynolds, Hailey Schoelkopf, Aviya Skowron, Lintang Sutawika, Eric Tang, Anish Thite, Ben Wang, Kevin Wang, and Andy Zou. The language model evaluation harness, 2024. URL `https://zenodo.org/records/12608602` .

- Juraj Gottweis, Wei-Hung Weng, Alexander Daryin, et al. Accelerating scientific discovery with Co-Scientist. _Nature_ , 655(8122):487–496, 2026. doi: 10.1038/s41586-026-10644-y.

- Aaron Grattafiori et al. The Llama 3 herd of models, 2024. URL `https://arxiv.org/abs/2407.21783` .

- Peter Grünwald, Rianne de Heide, and Wouter M. Koolen. Safe testing. _Journal of the Royal Statistical Society Series B: Statistical Methodology_ , 86(5):1091–1128, 2024. doi: 10.1093/jrsssb/qkae011.

- Peter Henderson, Riashat Islam, Philip Bachman, Joelle Pineau, Doina Precup, and David Meger. Deep reinforcement learning that matters. In _Proceedings of the Thirty-Second AAAI Conference on Artificial Intelligence (AAAI)_ , pages 3207–3214, 2018. doi: 10.1609/aaai.v32i1.11694.

- Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In _International Conference on Learning Representations (ICLR)_ , 2021.

- Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. Distilling the knowledge in a neural network, 2015. URL `https://arxiv.org/abs/1503.02531` .

- Steven R. Howard, Aaditya Ramdas, Jon McAuliffe, and Jasjeet Sekhon. Time-uniform, nonparametric, nonasymptotic confidence sequences. _The Annals of Statistics_ , 49(2):1055–1080, 2021. doi: 10.1214/20-AOS1991.

- Chia-Yu Hsu and Shubhanshu Shekhar. Efficient sequential evaluation of large language models, 2026. URL `https://arxiv.org/abs/2607.17409` .

- Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-rank adaptation of large language models, 2021. URL `https://arxiv.org/abs/2106.09685` .

- Zhengyao Jiang, Dominik Schmidt, Dhruv Srikanth, Dixing Xu, Ian Kaplan, Deniss Jacenko, and Yuxiang Wu. AIDE: AI-driven exploration in the space of code, 2025. URL `https://arxiv.org/abs/2502.13138` .

- Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, and Jeremy Bernstein. Muon: An optimizer for hidden layers in neural networks, 2024. URL `https://kellerjordan.github.io/posts/muon/` .

- Andrej Karpathy. autoresearch: AI agents running research on single-GPU nanochat training automatically. GitHub repository, 2026. URL `https://github.com/karpathy/autoresearch` . Created 6 March 2026; quoted at commit 228791f (26 March 2026), checked October 2026.

- Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization, 2015. URL `https://arxiv.org/abs/1412.6980` .

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles (SOSP)_ , pages 611–626, 2023. doi: 10.1145/3600006.3613165.

- Chris Lu, Cong Lu, Robert Tjarko Lange, Jakob Foerster, Jeff Clune, and David Ha. The AI scientist: Towards fully automated open-ended scientific discovery, 2024. URL `https://arxiv.org/abs/2408.06292` .

- Mario Lucic, Karol Kurach, Marcin Michalski, Sylvain Gelly, and Olivier Bousquet. Are GANs created equal? a large-scale study. In _Advances in Neural Information Processing Systems 31 (NeurIPS)_, pages 698–707, 2018. URL `https://proceedings.neurips.cc/paper/2018/hash/e46de7e1bcaaced9a54f1e9d0d2f800d-Abstract.html`.

- Timothée Mathieu, Riccardo Della Vecchia, Alena Shilova, Matheus Medeiros Centa, Hector Kohler, Odalric-Ambrym Maillard, and Philippe Preux. AdaStop: Adaptive statistical testing for sound comparisons of deep RL agents. _Transactions on Machine Learning Research_, 2024. URL `https://openreview.net/forum?id=lXyZr9TLEU`.

- Gábor Melis, Chris Dyer, and Phil Blunsom. On the state of the art of evaluation in neural language models. In _International Conference on Learning Representations (ICLR)_, 2018. URL `https://openreview.net/forum?id=ByJHuTgA-`.

- Meta AI. The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation. Blog post, 2025. URL `https://ai.meta.com/blog/llama-4-multimodal-intelligence/`.

- Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a suit of armor conduct electricity? A new dataset for open book question answering. In _Proceedings of EMNLP_, 2018.

- Evan Miller. Adding error bars to evals: A statistical approach to language model evaluations, 2024. URL `https://arxiv.org/abs/2411.00640`.

- Jingjie Ning, Shanshan Zhong, Xiaochuan Li, Ji Zeng, and Chenyan Xiong. One run is not an idea: The implementation lottery in automated research, 2026. URL `https://arxiv.org/abs/2607.26587v1`. Version 1, 29 July 2026.

- Alexander Novikov, Ngân V˜u, Marvin Eisenberger, Emilien Dupont, Po-Sen Huang, Adam Zsolt Wagner, Sergey Shirobokov, Borislav Kozlovskii, Francisco J. R. Ruiz, Abbas Mehrabian, M. Pawan Kumar, Abigail See, Swarat Chaudhuri, George Holland, Alex Davies, Sebastian Nowozin, Pushmeet Kohli, and Matej Balog. AlphaEvolve: A coding agent for scientific and algorithmic discovery, 2025. URL `https://arxiv.org/abs/2506.13131`.

- Jungwoo Park, Taewhoo Lee, Chanwoong Yoon, Hyeon Hwang, and Jaewoo Kang. Outlier-safe pre-training for robust 4-bit quantization of large language models, 2025. URL `https://arxiv.org/abs/2506.19697`.

- Aaditya Ramdas, Peter Grünwald, Vladimir Vovk, and Glenn Shafer. Game-theoretic statistics and safe anytime-valid inference. _Statistical Science_, 38(4):576–601, 2023. doi: 10.1214/23-STS894.

- Nils Reimers and Iryna Gurevych. Reporting score distributions makes a difference: Performance study of LSTM-networks for sequence tagging. In _Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, pages 338–348, 2017. doi: 10.18653/v1/D17-1035.

- Herbert Robbins. Statistical methods related to the law of the iterated logarithm. _The Annals of Mathematical Statistics_, 41(5):1397–1409, 1970. doi: 10.1214/aoms/1177696786.

- Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. WinoGrande: An adversarial Winograd schema challenge at scale. In _Proceedings of AAAI_, 2020.

- Jacob Sander, Brian Jalaian, and Venkat R. Dasari. Advancing model refinement: Muon-optimized distillation and quantization for llm deployment. _arXiv preprint arXiv:2601.09865_, 2026.

- Maarten Sap, Hannah Rashkin, Derek Chen, Ronan Le Bras, and Yejin Choi. Social IQa: Commonsense reasoning about social interactions. In _Proceedings of EMNLP-IJCNLP_, 2019.

- Karen Sargsyan. Structural enforcement of statistical rigor in AI-driven discovery: A functional architecture, 2025. URL `https://arxiv.org/abs/2511.06701`.

- D. Sculley, Jasper Snoek, Alexander B. Wiltschko, and Ali Rahimi. Winner’s curse? on pace, progress, and empirical rigor. In _International Conference on Learning Representations (ICLR), Workshop Track_, 2018. URL `https://openreview.net/forum?id=rJWF0Fywf`.

- Nathan J. Szymanski, Bernardus Rendy, Yuxing Fei, Rishi E. Kumar, Tanjin He, David Milsted, Matthew J. McDermott, Max Gallant, Ekin Dogus Cubuk, Amil Merchant, Haegyeom Kim, Anubhav Jain, Christopher J. Bartel, Kristin Persson, Yan Zeng, and Gerbrand Ceder. An autonomous laboratory for the accelerated synthesis of inorganic materials. _Nature_, 624(7990):86–91, 2023. doi: 10.1038/s41586-023-06734-w.

- Nathan J. Szymanski, Bernardus Rendy, Yuxing Fei, Rishi E. Kumar, Tanjin He, David Milsted, Matthew J. McDermott, Max Gallant, Ekin Dogus Cubuk, Amil Merchant, Haegyeom Kim, Anubhav Jain, Christopher J. Bartel, Kristin Persson, Yan Zeng, and Gerbrand Ceder. Author correction: An autonomous laboratory for the accelerated synthesis of inorganic materials. _Nature_, 650(8100):E1, 2026. doi: 10.1038/s41586-025-09992-y.

- Alon Talmor, Jonathan Herzig, Nicholas Lourie, and Jonathan Berant. CommonsenseQA: A question answering challenge targeting commonsense knowledge. In _Proceedings of NAACL-HLT_, 2019.

- Jean Ville. _Étude critique de la notion de collectif_. Gauthier-Villars, Paris, 1939. URL `http://www.numdam.org/item/THESE_1939__218__1_0/`. Thèse de doctorat, Faculté des Sciences de Paris.

- vLLM Project. LLM Compressor. GitHub repository, version 0.7.1, 2025. URL `https://github.com/vllm-project/llm-compressor`.

- Vladimir Vovk and Ruodu Wang. E-values: Calibration, combination and applications. _The Annals of Statistics_, 49(3):1736–1754, 2021. doi: 10.1214/20-AOS2020.

- Abraham Wald. Sequential tests of statistical hypotheses. _The Annals of Mathematical Statistics_, 16(2):117–186, 1945. doi: 10.1214/aoms/1177731118.

- Yizhong Wang, Yeganeh Kordi, Swaroop Mishra, Alisa Liu, Noah A. Smith, Daniel Khashabi, and Hannaneh Hajishirzi. Self-instruct: Aligning language models with self-generated instructions, 2023. URL `https://arxiv.org/abs/2212.10560`.

- B. L. Welch. The generalization of ‘Student’s’ problem when several different population variances are involved. _Biometrika_, 34(1–2):28–35, 1947. doi: 10.1093/biomet/34.1-2.28.

- Yutaro Yamada, Robert Tjarko Lange, Cong Lu, Shengran Hu, Chris Lu, Jakob Foerster, Jeff Clune, and David Ha. The AI scientist-v2: Workshop-level automated scientific discovery via agentic tree search, 2025. URL `https://arxiv.org/abs/2504.08066`.

- Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. HellaSwag: Can a machine really finish your sentence? In _Proceedings of ACL_, 2019.

## A Pipeline details and per-condition noise floor at _n_ = 30

**Pipeline.** Training data: about 600 synthetic instructions per task (1,643 for MMLU, its truncated set). Search space: _λ ∈{_ 0 _,_ 0 _._ 1 _, . . . ,_ 1 _}_ , LoRA rank 8–64 and scale 0 _._ 5–2, learning rate 5 _·_ 10<sup>_−*6</sup> – 5 *·* 10<sup>*−_4</sup> , temperature 0 _._ 51–8 _._ 01, weight decay 0–0 _._ 1, scored by validation loss on a held-out 10%. Quantization: W4A16, 128 calibration rows from the task’s own synthetic set.

Figure 1 in the main text plots the per-condition standard deviation before and after quantization. Table 4 gives the underlying means and standard deviations, and Table 5 adds the 10k-bootstrap 95% confidence interval on each standard deviation.

Table 4: **The noise floor per condition, before and after quantization.** Mean and SD of accuracy before (fp) and after (G) quantization over 30 re-executions per condition, in accuracy points, beside the untuned student (its GPTQ score is the mean of three quantizations; CQA, one).

| Task  | Untuned fp | Untuned G | Adam Mean | Adam SD | Adam MeanG | Adam SDG | Muon Mean | Muon SD | Muon MeanG | Muon SDG |
| ----- | ---------- | --------- | --------- | ------- | ---------- | -------- | --------- | ------- | ---------- | -------- |
| ARC-e | 71.00      | 69.25     | 71.04     | 0.092   | 69.47      | 0.894    | 71.08     | 0.106   | 69.54      | 0.622    |
| CQA   | 73.71      | 71.66     | 73.83     | 0.129   | 71.84      | 0.748    | 73.78     | 0.243   | 71.79      | 0.694    |
| HS    | 71.62      | 70.47     | 71.44     | 0.119   | 70.30      | 0.205    | 71.57     | 0.107   | 70.35      | 0.230    |
| MMLU  | 62.28      | 59.42     | 62.36     | 0.086   | 59.45      | 0.464    | 62.34     | 0.095   | 59.46      | 0.440    |
| OBQA  | 39.40      | 39.20     | 39.05     | 0.104   | 38.37      | 0.743    | 39.20     | 0.174   | 38.69      | 0.662    |
| PIQA  | 76.82      | 76.50     | 77.03     | 0.148   | 76.53      | 0.229    | 76.97     | 0.142   | 76.58      | 0.328    |
| SIQA  | 47.44      | 47.65     | 47.20     | 0.114   | 47.17      | 0.489    | 47.19     | 0.132   | 47.30      | 0.512    |
| WG    | 68.75      | 67.48     | 68.52     | 0.318   | 67.95      | 0.590    | 68.56     | 0.233   | 67.66      | 0.592    |

Table 5: Replicate standard deviation per condition at _n_ = 30, before and after quantization, with 10k-bootstrap 95% CIs, sorted by the pre-quantization SD.

| Condition  | _n_ | SD    | 95% CI         | SDGPTQ | 95% CI         |
| ---------- | --- | ----- | -------------- | ------ | -------------- |
| MMLU/adam  | 30  | 0.086 | [0.066, 0.101] | 0.464  | [0.341, 0.560] |
| ARC-e/adam | 30  | 0.092 | [0.069, 0.112] | 0.894  | [0.530, 1.242] |
| MMLU/muon  | 30  | 0.095 | [0.068, 0.119] | 0.440  | [0.325, 0.541] |
| OBQA/adam  | 30  | 0.104 | [0.076, 0.125] | 0.743  | [0.460, 0.960] |
| ARC-e/muon | 30  | 0.106 | [0.053, 0.155] | 0.622  | [0.451, 0.753] |
| HS/muon    | 30  | 0.107 | [0.085, 0.123] | 0.230  | [0.182, 0.266] |
| SIQA/adam  | 30  | 0.114 | [0.085, 0.139] | 0.489  | [0.357, 0.594] |
| HS/adam    | 30  | 0.119 | [0.084, 0.144] | 0.205  | [0.139, 0.265] |
| CQA/adam   | 30  | 0.129 | [0.097, 0.152] | 0.748  | [0.530, 0.921] |
| SIQA/muon  | 30  | 0.132 | [0.094, 0.163] | 0.512  | [0.368, 0.626] |
| PIQA/muon  | 30  | 0.142 | [0.103, 0.176] | 0.328  | [0.238, 0.402] |
| PIQA/adam  | 30  | 0.148 | [0.096, 0.197] | 0.229  | [0.171, 0.275] |
| OBQA/muon  | 30  | 0.174 | [0.129, 0.213] | 0.662  | [0.442, 0.820] |
| WG/muon    | 30  | 0.233 | [0.168, 0.285] | 0.592  | [0.435, 0.710] |
| CQA/muon   | 30  | 0.243 | [0.177, 0.295] | 0.694  | [0.481, 0.834] |
| WG/adam    | 30  | 0.318 | [0.219, 0.395] | 0.590  | [0.386, 0.764] |

## B The noise-source controls in detail

For each control we fixed the hypothesis, the test and what each outcome would mean for this paper before running it (the plan and results are released with the analysis); every run used the tree, data and harness of the main campaign.

**Quantizer (192 jobs).** The first three replicates of each condition, each trained model quantized three more times on one GPU with the pipeline’s own call, plus the original quantization (two GPUs). The within-model SD has median 0.48 points; as we predicted, it is at least half the across-replicate SD in 16 of 16 conditions. The pooled ratio 1.13 has F interval 0.87–1.48 and, bootstrapping conditions (the F interval assumes equal variances across them), 0.86–1.37; a ratio above one is sampling error plus the two-GPU offset below. Using only the three one-GPU repeats gives 1.08 (0.80–1.50), leaving training differences at most about 20% of the post-quantization variance. The original two-GPU quantizations sit +0.15 points above the repeats (paired _t p_ = 0 _._ 14, signed-rank _p_ = 0 _._ 04), a shift in the mean that leaves spreads unchanged. _One prediction failed:_ re-scoring the same quantized weights is not bit-exact; it reproduced the score in 21 of 48 cases and moved it by at most 7 questions.

**Calibration order (48 + 120 jobs).** With `shuffle_calibration_samples=False` , the condition’s first replicate was quantized three times: weights byte-identical in 16 of 16 models (a weight-hash check we added after the runs) and 0.5% of the within-model score variance with the shuffle on, below the 20% threshold we fixed in advance. _A second prediction failed:_ we expected the same score in at least 14 of 16 models and found it in 4 (at most 5 questions apart), because scoring fixed weights is itself nondeterministic. All 30 replicates of ARC-e/adam, CQA/muon, HS/adam, WG/adam were then quantized once each with the shuffle off: post-quantization variance 1.07 times the shuffled one (F interval 0.75–1.55; resampling replicates jointly, since the same models are quantized both ways, 0.62–1.92), SD 0.15–0.82 points; per-condition ratios 0.55–1.38. The F interval’s lower bound lies above one half; had a fixed order removed the quantization error, the ratio would fall towards the pre-quantization share (about 1/15). A fixed order instead freezes one error per model. A model’s shuffle-off score barely predicts its shuffled one (within-condition _r_ = +0 _._ 12, _p_ = 0 _._ 19), so a fixed order’s error behaves like one fresh draw per model; the shuffle-off SD is still 2.8 _×_ the pre-quantization SD (median). The arms also differ in GPU count (one against two; the quantizer control found a +0.15-point mean offset between them and no detectable effect on spreads: its one-GPU-only ratio is 1.08). We read the result from the paired interval, which matches the design; the F interval gives the same reading.

**Search (40 + 40 training runs).** In ARC-e/adam, CQA/muon, HS/adam, WG/adam, ten replicates each with every hyperparameter fixed to one replicate’s selected values and the training seed varied: pre-quantization variance 0.67 times the searched one (0.40–1.18), 0.17 on HS/adam (0.07–0.61); post-quantization 0.89. Then ten replicates with the full search and its sampler seeded identically (every condition’s ten replicates selected identical hyperparameters): pre-quantization 0.61 (0.37–1.08), per condition 0.62–0.71 in three conditions (each interval includes 0.5) and 0.09 (0.03–0.32) on HS/adam; post-quantization 0.93 (0.57–1.66), as the quantizer control predicts. Its residual also contains evaluation noise.
