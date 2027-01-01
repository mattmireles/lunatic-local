# When Budget Forcing Fails: Forced "Wait" Extensions Add Little Beyond the Token Cap and Run-to-Run Noise

> **Paper metadata**
>
> - **Authors:** Luis Leal
> - **Published:** 2026-12-01
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.02436v1`
> - **Source URL:** https://arxiv.org/abs/2612.02436v1
> - **Edition:** arxiv:2612.02436v1
> - **Ingest source:** `README/Papers/pdfs/2026-leal-when-budget-forcing-fails-forced-wait.pdf`
> - **PDF SHA-256:** `ca4a41c3863344d8d2653bdf821b37fd0faa1c072bd0479d1a740d4cedfbcf73`
> - **HTML SHA-256:** `02453e6a7724ed5a915e3ae204cd43c368e0dd92946a776603707bc6b8948022`
> - **Evidence Digest:** `6336ca4aa75dde56e9752cb7002cd6dabfdea3a9891a387a92aaf98ca6705d18`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [A Sober Look at Progress in Language Model Reasoning: Pitfalls and Paths to Reproducibility](./2025-hochlehnert-sober-look-progress-language-model-reasoning.md) — cited in references (arXiv:2504.07086)
- **Papers:** [AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](./awq-activation-aware-weight-quantization-for-on-device-llm-compression.md) — cited in references (arXiv:2306.00978)
- **Papers:** [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](./understanding-and-mitigating-numerical-sources-of-nondeterminism-in-llm-inference.md) — cited in references (arXiv:2506.09501)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Budget forcing, introduced with s1, controls a reasoning model’s thinking in two ways: it _caps_ thinking at a token budget, and it _extends_ thinking by suppressing the end-of-thinking delimiter and appending “Wait”. The extension is credited with raising AIME 2024 accuracy of s1-32B from 50.0% to 56.7%. Prior work has already reported that most of the scaling comes from the cap and that forced extension is unreliable; we do not claim that as new. We measure _how large_ the extension effect is and how much of what single runs show is noise, using about 410,000 generated answers from ten open models and a paired re-analysis of the s1 authors’ released outputs. (i) With s1-32B on 150 competition problems and four runs, where each forcing level continues the same trace, four forced Waits change accuracy by $+0.67$ points (95% CI $[-0.67,\,+2.00]$) for 28% more thinking tokens: equivalent to zero within a pre-specified $\pm 5$-point margin, and excluding a gain of the published size. (ii) On the same traces, cutting thinking at 2,000 tokens costs 10.8 points $[7.3,\,14.7]$: the scaling curve is a truncation curve. (iii) In the authors’ own files the headline gain is two problems of 30 (exact $p=0.50$), and none of 42 forcing comparisons is significant. (iv) Across six reasoning models at an 8,192-token budget the effect is small and positive ($+1.24$ points $[+0.62,\,+1.89]$), comes from two models, and changes sign with how capped traces are scored. (v) Identical greedy requests flip the grade of 3–7% of reasoning-model answers, and a simulated 30-problem study reports a gain of at least 6.7 points 6% of the time with paired traces and 23% with separate runs when the true effect is $+0.67$. Forcing fails clearly in one case, a small distilled model driven to loop until the cap; elsewhere it mostly does little, at a cost. Our pipeline does not reproduce the published s1-32B baseline, a limit we discuss.

## 1 Introduction

Test-time scaling spends more computation at inference to obtain better answers [38]. For reasoning models, the simplest proposal is _budget forcing_ from s1 [30]. It has two halves. The _cap_ ends the thinking phase once a token budget is reached and asks for the final answer. The _extension_ acts when the model tries to stop early: the end-of-thinking delimiter is suppressed and the string “Wait” is appended, so the model keeps reasoning. The headline result attributed to the extension is a rise from 50.0% to 56.7% on the 30 problems of AIME 2024 for the s1-32B model.

Follow-up studies have questioned this. Wu [45] examined the s1 authors’ released AIME 2024 outputs and four other models and concluded that the scaling behaviour is “largely attributed to scaling down by enforcing a maximum length”, while appending “Wait” gives inconsistent results because the model oscillates between answers. Ghosal et al. [15] find, for three distilled reasoning models, that forced thinking first raises and then lowers accuracy, and that a majority vote over parallel samples uses the same tokens better. Zhou et al. [48] sweep the budget for s1-32B and a second 32B model and report diminishing and then negative returns. We therefore do not present “the cap matters, the extension does little” as a discovery: Wu [45] published it first. What these studies leave open is quantitative. None of them reports an interval for the extension effect on s1-32B, repeats the forced and unforced runs, or compares the answer changes it observes with those between two identical runs (Table 1). We ask how large the extension effect is, how tightly it can be bounded, and how much of the difference between a forced and an unforced run is the difference between any two runs.

The question matters because the evidence base is thin. A 6.7-point gain on 30 problems is two problems, measured in single greedy runs. The s1 authors themselves note in an appendix that, even with the same random seeds and greedy sampling, their evaluation scores “can change significantly across runs” [30, Appendix B]. Greedy decoding on current serving stacks is not deterministic [46, 2], and reasoning benchmarks are sensitive to implementation details [19]. A claim of this size needs intervals, repeated runs and a noise floor.

**Contributions**

1. **A tight, paired bound on the extension effect for the model it was reported on.** Nested forcing levels on 150 problems and four runs give $+0.67$ points $[-0.67,\,+2.00]$ for s1-32B, with an equivalence test at a margin set before the run (Section 4.2). 2. **A cap-versus-extension decomposition on the same traces**, which shows a 10.8-point cap effect next to the null extension effect (Section 4.3). 3. **A paired, per-problem re-analysis of the s1 authors’ released outputs** that extends the AIME 2024 analysis of Wu [45] to three benchmarks, two models and eight forcing levels, with tests: 0 of 42 comparisons significant (Section 4.1). 4. **A noise calibration for this kind of claim**: re-run flip rates, per-run spread on AIME 2024, and the probability that a single 30-problem study reports the published gain when the true effect is near zero (Section 4.4). 5. **A cross-model estimate with never-forced control models**, and a demonstration that its sign depends on how capped traces are scored, including a 512-token answer limit in our own engine that a separate blinded re-scoring by an AI agent exposed (Sections 4.5–4.6). 6. **Tests of the alternatives and of the failure hypotheses**: other strings, mid-trace insertion, majority voting at matched tokens, looping, problem difficulty and predictability, with a placebo for each where one exists (Section 4.8).

Figure 1 summarises the paper. Every estimate of the extension effect that has enough data to be informative lies within about two points of zero, and the only ones that reach the published gain are 30-problem estimates whose intervals also contain zero. Estimates of the cap effect are several times larger wherever the cap binds.

Figure 1: **Extension versus cap.** Each row is a paired estimate with a 95% bootstrap interval over problems. Top: effect of forced Waits past the model’s natural stop. Bottom: effect of giving the model more thinking room. The dashed line marks the published AIME 2024 gain of 6.7 points. Rows labelled “s1 authors’ files” are our re-analysis of their released per-problem outputs.

## 2 Related work

##### Budget forcing and the closest prior work.

s1 [30] introduced budget forcing together with a 32B model fine-tuned on 1,000 reasoning traces. Three studies come closest to ours; Table 1 compares the designs.

Wu [45] separates the same two halves that we do. For the cap, he truncates s1 (using the authors’ released outputs) and three API models at decreasing lengths and finds the scaling curve in all of them, including models never trained on reasoning traces. For the extension, he appends “Wait” up to seven times for s1 and twice for four other models on AIME 2024 and observes that accuracy rises at the fourth Wait and falls at the fifth because single problems alternate between right and wrong, and that most answers do not change. His evidence is one greedy run per setting on 30 problems, with three sampled runs used only to measure how often answers repeat; no intervals or tests are reported. Our Sections 4.1 and 4.3 confirm his two conclusions and add what his design could not: an interval for the extension effect, a repeated and nested test on new problems, and the same analysis on the larger benchmarks in the release.

Ghosal et al. [15] force “Wait” on DeepSeek-R1-Distill-Qwen-1.5B, 7B and R1-Distill-Llama-8B, three of the six reasoning models in our sweep, on GSM8K, MATH500 and AIME 2024, without a cap other than the context limit and up to about 16,000 thinking tokens. They report an initial rise in accuracy followed by a steady decline (for the 1.5B model on GSM8K, from 82.2% to 87.3% and then to 70.3%), attribute the initial rise to higher variance of the answer distribution, not to better reasoning, and show that a majority vote over parallel traces is better at the same token budget. They do not study s1-32B and name larger models as future work.

Zhou et al. [48] apply budget forcing to s1-32B and a DeepSeek-R1 32B model at budgets from 500 to 16,000 tokens in steps of 500 on AIME 2024 and 2025, MATH500 and GPQA-Diamond, at temperature 0. They report marginal utility that turns negative beyond about 12,000 tokens and count “flips” of answers between consecutive budgets, with bootstrap intervals on the ratio of negative to positive flips. At each budget their intervention both appends “Wait” when the model stops early and cuts it off when it runs long, so the cap and the extension are not separated, and flips are not compared with a repeated run.

More broadly, Zeng et al. [47] and Hassid et al. [17] find that longer reasoning chains are not consistently more accurate and that shorter chains are often the correct ones, and Gema et al. [14] construct tasks on which longer reasoning lowers accuracy.

Table 1: The three closest studies and this one. “Separated” asks whether the effect of the cap and of forced extension are estimated separately. Entries for prior work are taken from the main text of each paper.

| Study              | Models                                             | Problems                                                           | Separated                                        | Runs per setting                                 | Intervals, tests                                 | Re-run baseline |
| ------------------ | -------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------ | ------------------------------------------------ | ------------------------------------------------ | --------------- |
| Wu [45]            | s1-32B (authors’ files) and 4 others               | AIME 2024 (30)                                                     | yes                                              | 1 greedy; 3 sampled for answer repetition        | none                                             | no              |
| Ghosal et al. [15] | 3 R1 distills (1.5B–8B)                            | GSM8K, MATH500, AIME 2024                                          | partly (extension-only and exact-budget regimes) | not stated                                       | none                                             | no              |
| Zhou et al. [48]   | s1-32B, R1 32B                                     | AIME 2024+25 (60), MATH500, GPQA                                   | no (joint budget sweep)                          | 1 greedy                                         | bootstrap CIs on flip ratios                     | no              |
| This work          | s1-32B, s1.1, 5 other reasoning models, 3 controls | 150 competition problems; 492 math; authors’ files on 3 benchmarks | yes, on the same traces                          | 4 sampled (nested); 2 per condition in the sweep | paired bootstrap, permutation, Holm, equivalence | yes             |

##### Variants and alternatives.

Ringel et al. [35] learn a dedicated continue-thinking token in place of the fixed string. Metel et al. [28] propose a sequential method intended to stabilise accuracy as induced thinking grows. Wang et al. [40] suppress tokens such as “Wait” and “Hmm” to shorten reasoning. Length can also be controlled by training [1] or by guidance at decoding time [22], and thinking can be bypassed altogether [25]. Parallel alternatives sample several answers and vote [42, 6]; Sharma and Chopra [37] argue for sequential refinement at matched compute. Over- and under-thinking in reasoning models are documented by Chen et al. [8], Wang et al. [44] and surveyed by Sui et al. [39].

##### Evaluation noise and statistics.

Yuan et al. [46] show that batch size, GPU count and GPU type change the outputs of reasoning models under greedy decoding, and Atil et al. [2] document run-to-run variation under nominally deterministic settings. Hochlehnert et al. [19] find mathematical reasoning benchmarks highly sensitive to implementation choices. On the statistical side we follow recommendations for paired comparisons, clustered uncertainty, small-sample caution and power analysis [12, 7, 4, 29, 26, 5, 41].

## 3 Experimental setup

##### Intervention.

Generation proceeds in thinking segments. When the model emits its end-of-thinking delimiter and fewer than $k$ extensions have been applied, the delimiter is dropped, a newline and the string “Wait” are appended, and generation continues. After the last allowed extension the delimiter is let through and the answer is generated. We call $k$ the _forcing level_; $k=0$ is no forcing. A trace that reaches the token budget while still thinking is _capped_. Under the _s1 protocol_ a capped trace receives the end-of-thinking delimiter and a “Final Answer:” cue and is allowed to answer. Under _cut-off_ scoring the truncated text is graded as it is. We verified for every reasoning model that forcing fires: at nominal $k=6$ the mean number of extensions actually applied is 3.6–5.1, because some traces reach the cap first.

##### Models.

Six reasoning models: DeepSeek-R1-Distill-Qwen 1.5B, 7B and 14B and R1-Distill-Llama-8B [11], QwQ-32B [33], and s1.1-32B; the two 32B models are AWQ-quantized [24] in the cross-model experiments. Three instruction-tuned models without a thinking delimiter serve as _controls_: Qwen2.5 1.5B and 7B [32] and Llama-3.1-8B [16]. Forcing cannot fire on a control, so any change across its nominal levels is noise. The replication and follow-up use the unquantized s1-32B checkpoint in bfloat16. All generation uses vLLM [21].

##### Experiments.

Table 2 lists the six experiments. Benchmarks are GSM8K [10], MATH500 [18, 23], AIME, ARC-Challenge [9], MMLU-Pro [43], and for the follow-up AIME 2025 and HMMT February 2025 [3]. The s1 authors’ files additionally cover GPQA-Diamond [34].

Table 2: Experiments. $k$ is the number of forced Waits. “Nested” means level $k$ continues the stored level $k-1$ trace, so levels are paired on a common prefix.

| Experiment           | Models                       | Problems                                                     | Design                                                                               | Answers |
| -------------------- | ---------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------ | ------- |
| E1 Main sweep        | 6 reasoning, 3 controls      | 920 items in 6 sets (492 distinct math, 400 multiple choice) | $k\in\{0,1,2,4,6\}$; 3 strings; $T\in\{0,0.6\}$; 2 runs; cap 8,192                   | 386,400 |
| E2 Budget sweep      | same 9                       | AIME 2024 (30), MATH500 (first 100)                          | $k\in\{0,2,4,6\}$; caps 8,192 and 28,672; one greedy run                             | 9,360   |
| E3 Exact replication | s1-32B, bf16                 | AIME 2024 (30)                                               | $k\in\{0,6\}$; cap 32,000; 1 greedy and 4 sampled runs                               | 300     |
| E4 Released outputs  | s1-32B, s1.1 (authors’ runs) | AIME 2024 (30), MATH500 (500), GPQA-Diamond (198)            | 0–8 Waits; caps 500–32k; other strings                                               | public  |
| E5 Nested follow-up  | s1-32B, bf16                 | AIME 2022–2025, HMMT Feb 2025 (150)                          | $k=0..4$ nested; $T=0.6$; 4 runs; cuts at 2k/4k/8k/16k; two placebo strings          | 6,180   |
| E6 Ablations         | R1-Qwen-7B, QwQ-32B, s1-32B  | MATH500-100 + AIME 2024 (130); the E5 set                    | nested $k=0..4$; insertion every 600 tokens; cuts; extra unforced samples for voting | 8,780   |

##### Scoring.

Math answers are extracted from the answer section and compared after normalisation; a second, span-based scorer with symbolic equivalence is used as a sensitivity check. Multiple-choice answers are extracted by a staged extractor validated against an LLM judge on 144 stratified answers (letter agreement 92.4%, $\kappa=0.91$). In E1 and E2 the engine produced no answer for capped traces, so the s1-protocol scores for those traces come from a separate answer-only pass (62,146 forced answers in E1). Section 4.6 shows how much these choices matter.

##### Statistics.

The unit of analysis is the problem. With several runs per condition, each problem’s accuracy is its mean over runs. Intervals are percentile bootstraps over problems [13]; $p$-values are paired sign-flip permutation tests or exact McNemar tests [27]; families of tests are corrected with Holm’s procedure [20]. Equivalence is assessed with two one-sided tests [36] on the 90% interval.

##### What was fixed in advance.

The hypotheses come from the project’s research plan. For E5, the forcing levels ($k=0$ to $4$) and the $\pm 5$-point equivalence margin were set in the run notebook’s configuration before the run; we take the highest level against none, runs pooled, as its primary contrast. The $\pm 2$-point margin used for sets of several hundred problems was chosen at analysis time, after the main sweep had been seen. Nothing was registered externally. The primary contrast of E1 (s1 protocol, $T=0$) was chosen _after_ we had seen the temperature split and the cut-off results; we report the alternatives beside it and do not describe it as pre-registered.

## 4 Results

### 4.1 The authors’ released outputs: two problems

The s1 authors released per-problem outputs for their evaluation runs [31]. We re-graded them and compared every forced run with the unforced run on the same problems (Figure 2).

The paper reports s1-32B at 50.0% without and 56.7% with budget forcing on AIME 2024, 92.6% and 93.0% on MATH500, and 56.6% and 59.6% on GPQA-Diamond, and states that the AIME gain flattens out at six Waits. In the released files, on AIME 2024, s1-32B solves 15 of 30 problems without forcing and 16, 16, 16, 17, 16, 17, 16 and 15 with one to eight Waits. The published gain is the four-Wait run: two problems fixed, none broken, exact $p=0.50$, interval $[0.0,\,+16.7]$. At eight Waits accuracy is back at 50.0%. Wu [45] analysed the same AIME files up to seven Waits and already observed that the changes come from single problems whose answers alternate; we confirm this and add the paired test. Because the best of several levels is reported, we also computed a selection-adjusted null: a gain of 6.7 points is at the 95th percentile of what choosing the best of eight levels yields by chance ($p=0.245$).

The same release contains larger benchmarks, which to our knowledge have not been analysed per problem. On MATH500, s1-32B moves from 93.0% to between 91.6% and 93.0%, and broken answers outnumber fixed ones at every level above two Waits. On GPQA-Diamond it gains 1.0 to 2.5 points with intervals that include zero. For the successor model s1.1 no AIME grade changes at any of six levels, and MATH500 rises by 0.6 to 0.8 points. Across all 42 forced-versus-unforced comparisons, none is significant even without multiplicity correction; in total 132 answers are fixed and 94 broken.

The cap side of the same files is large. Caps of 500, 1,000, 2,000 and 4,000 thinking tokens give 0.0%, 13.3%, 30.0% and 43.3%; from 8,000 tokens upward accuracy is 50.0% (Figure 4b). Raising the cap from 2,000 to 32,000 tokens fixes six problems and breaks none ($+20.0$ points $[6.7,\,33.3]$).

Figure 2: **Re-analysis of the s1 authors’ released outputs for s1-32B.** Paired change in accuracy against the unforced run at each number of Waits, with 95% intervals. Labels give problems fixed and broken. No comparison is significant.

### 4.2 A nested, repeated test on s1-32B

E5 was designed to give the extension a fair and well-powered test: the unquantized s1-32B checkpoint, s1’s thinking budget of 32,000 tokens with a forced answer at the budget, 150 competition problems of which 60 post-date the model, and four sampled runs. Each forcing level continues the stored trace of the previous level, so the comparison between levels differs only in the forced continuation.

Accuracy is 28.17% without forcing and 28.83%, 28.83%, 29.00% and 28.83% with one to four Waits (Figure 3a). The primary contrast, four Waits against none, is $+0.67$ points $[-0.67,\,+2.00]$, $p=0.46$. The 90% interval is $[-0.33,\,+1.83]$, inside the pre-specified $\pm 5$ margin, so equivalence is established at that margin; the smallest margin the data would support is 1.83 points, and the minimum detectable effect at 80% power is 1.9 points. The 95% interval ends exactly at $+2.00$, so we describe the effect as bounded at about two points and do not claim more. A gain of 6.7 points is excluded. Thinking grows from 7,292 to 9,302 tokens ($+28\%$).

Of 600 problem–run pairs, 8 are fixed and 4 broken by four Waits; only 10 of the 150 problems change at all. Per added Wait, 14 answers are fixed and 10 broken in 2,400 steps. The final _answer_ is less stable than the final _grade_: it is identical to the unforced answer in 71.8% of the nested sequences, but most of the changes are from one wrong answer to another (32.8% of sequences), and 97% of sequences never change grade. By source (Figure 3b), only AIME 2022 shows an interval above zero ($+4.2$ $[0.8,\,8.3]$; Holm-adjusted $p=0.75$). On the 60 problems from 2025 the effect is $-0.42$ $[-2.92,\,+1.67]$.

Figure 3: **Nested follow-up on s1-32B (E5).** (a) Accuracy change against no forcing at each level; labels give the extra thinking tokens. The shaded band is the pre-specified equivalence margin. (b) Effect of four Waits by problem source. The dashed line is the published gain.

### 4.3 The cap on the same traces

Because E5 stores full traces, the cap can be applied to the same generations: each unforced trace is cut at a budget and given the forced answer. A sampled run capped at $B$ tokens has the same distribution as an uncapped run cut at $B$, so this costs only answer tokens. Cutting at 2,000 tokens lowers accuracy from 28.2% to 17.3%, a cap effect of 10.83 points $[7.33,\,14.67]$. Cutting at 4,000 tokens costs 2.83 points $[1.00,\,5.00]$. Cutting at 8,000 or 16,000 tokens changes no grade, although 11% and 7% of traces are still thinking at those points.

Figure 4 puts both halves on one token axis. The curve rises steeply while the cap binds and is flat afterwards, and the forced-extension points continue the flat part. The authors’ own files have the same shape, as Wu [45] first showed for the cap side. Two other models agree (Appendix Figure 13): raising the budget from 2,048 to 16,384 tokens adds 18.5 points for QwQ-32B and 12.7 for R1-Distill-Qwen-7B, while four Waits at a fixed budget change accuracy by between $-0.4$ and $+1.2$ points, except $-2.7$ for R1-Distill-Qwen-7B at the full budget (Section 4.9).

In E2, across the six reasoning models, raising the budget from 8,192 to 28,672 tokens adds 7.2 points $[2.2,\,13.3]$ on AIME 2024 and nothing on MATH500 ($-0.7$ $[-2.8,\,+1.3]$), where few traces are capped. The benchmark-balanced average is $+3.3$ $[0.5,\,6.5]$; weighted by problem it is $+1.2$ $[-0.9,\,+3.3]$. The budget effect is therefore specific to where the cap binds, and we do not summarise it with a single range.

Figure 4: **The scaling curve is a truncation curve.** (a) E5: accuracy against mean thinking tokens when the same traces are cut at a cap (orange) and when Waits are forced (blue). (b) The s1 authors’ files on AIME 2024: accuracy by cap, then by number of Waits.

### 4.4 The replication on AIME 2024 and the noise floor

##### Exact replication (E3).

With s1’s prompt, delimiters, data file, budget and forced answer, s1-32B scores 36.7% without forcing and 33.3% with six Waits in a greedy run ($-3.3$ $[-23.3,\,+16.7]$; four problems better, five worse). Four sampled runs per arm give 37.5% and 37.5% ($0.0$ $[-8.3,\,+7.5]$; eight problems better, five worse). This experiment cannot exclude a 6.7-point effect; its value is in what it shows about variability. The four unforced runs score 36.7, 36.7, 43.3 and 33.3%, and the four forced runs 36.7, 33.3, 36.7 and 43.3% (Figure 5b). Pairing any forced run with any unforced run gives reported “gains” from $-10.0$ to $+10.0$ points; 3 of the 16 pairings show a gain of at least 6.7 and 3 a loss of at least 6.7. Only 4 of 30 problems are solved in every unforced run and 13 in none; the other 13 depend on the run.

##### The baseline gap.

Our unforced accuracy (35–37% across E3 and the AIME 2024 slice of E5) is below the published 50.0%. On the 29 problems that could be matched to the authors’ greedy run, they solve five that we miss and we solve two that they miss (exact $p=0.45$). The gap is therefore suggestive rather than established on 30 problems, but it is consistent across our runs, and our traces are longer (mean 8,942 thinking tokens against 6,110). We checked prompt, grading, delimiters and answer format and found no difference; the remaining differences are numerical: the authors state that they ran their final evaluations in full precision, and report that batch size and tensor parallelism change their results, whereas we ran in bfloat16 on a single GPU with a different serving-stack version. In the authors’ own files, switching s1.1 from float32 to bfloat16 leaves AIME accuracy unchanged at 56.7% but changes the final answer on 47% of AIME problems, 28% of GPQA problems and 6% of MATH500 problems. We cannot say what causes the gap. For reference, Zhou et al. [48] report s1-32B at 33% to 48% on AIME 2024 and 2025 combined, at budgets from 2,000 to 16,000 tokens, in a third pipeline; our unforced accuracy on those two years is 32%. The settings differ, so this neither explains nor resolves the gap, but it shows that the level of this model’s AIME accuracy varies across implementations. All our forcing comparisons are paired within our own pipeline, so they do not depend on the baseline level, but a test under the authors’ exact numerical setting remains to be run.

##### Greedy decoding is not a fixed point.

In E1, each condition was run twice. At $T=0$ the two runs return byte-identical text for only 14–57% of answers from reasoning models, and the grade flips for 2.7–6.6% of them (Figure 5a). For control models the figures are 85–88% and 0.7–1.6%. Within one session a repeated greedy run of R1-Distill-Qwen-14B was identical on 60 of 60 traces, while switching the same model from bfloat16 to float32 left no trace identical and flipped 9 of 60 grades. These observations agree with Yuan et al. [46] and with the s1 authors’ own description of traces that are identical for thousands of tokens and then diverge.

##### How often does one small study show the published gain?

We drew 20,000 simulated 30-problem studies from the E5 data, where the true effect is $+0.67$ points (Figure 5c). With paired traces, 5.8% of studies report a gain of at least 6.7 points, and 6.9% if the best forcing level is reported. If the forced and unforced arms are separate sampled runs, the figures are 22.8% and 26.8%, and 39.8% of such studies report a gain _or loss_ of at least 6.7. Which design describes a given greedy comparison depends on how much of the trace the two runs share; given the non-determinism above, a real greedy comparison lies between the two.

Figure 5: **Noise floor.** (a) Share of answers whose grade flips between two runs of the same greedy request in E1 (controls marked *), with the share of byte-identical outputs. (b) Accuracy of each sampled run in the exact replication; bars are means, dashed lines the published values. (c) Share of simulated 30-problem studies reporting a gain $\geq 6.7$ points (dark) or a gain or loss that large (light), when the true effect is $+0.67$. P = paired traces, S = separate runs; 4 = four Waits, best = best level reported.

### 4.5 Six reasoning models at a fixed budget

E1 asks whether the null on s1-32B generalises. On 492 distinct math problems, at $T=0$ and under the s1 protocol, six Waits raise the accuracy of the six reasoning models by $+1.24$ points $[+0.62,\,+1.89]$ ($p<0.001$). At $T=0.6$ the estimate is $+1.71$ $[+1.13,\,+2.30]$. This is a real, small, positive effect, and it has three qualifications.

First, two models carry it (Figure 6a): R1-Distill-Llama-8B ($+4.17$ $[1.97,\,6.32]$, Holm $p=0.001$) and QwQ-32B ($+2.95$ $[1.39,\,4.59]$, Holm $p=0.003$). The other four lie between $-0.42$ and $+0.64$ with intervals that include zero, and without the two the pooled estimate is $+0.08$ $[-0.58,\,+0.78]$. Second, it is located on the easier benchmarks: GSM8K $+2.08$ $[0.82,\,3.31]$ and MATH500 $+0.75$ $[0.03,\,1.44]$, against $+0.37$ $[-0.96,\,+1.82]$ on AIME 2022–2024 and $-0.46$ $[-1.39,\,+0.37]$ on AIME 2024. Third, the never-forced controls are flat at $T=0$ ($+0.03$ $[-0.25,\,+0.34]$) but drift by $-2.37$ points $[-3.71,\,-1.08]$ across nominal levels at $T=0.6$, which we cannot explain; we therefore do not use a difference-in-differences at that temperature and treat the $T=0.6$ estimate with caution.

The price is consistent. Generated tokens rise by 41–103% at six Waits depending on the model, and the share of answers that end at the cap rises for every reasoning model, to 70–81% for three of them (Figure 7a). Among answers that forcing breaks, the share whose forced trace was cut at the cap grows from 35% at one Wait to 52% at six (Figure 7b).

On multiple choice the pooled effect is larger, $+5.5$ points $[4.5,\,6.6]$ over both temperatures, but it falls to $+2.1$ $[1.3,\,2.9]$ among answers that had already stated a letter without forcing. Much of the gain is the model being made to commit to an answer.

Figure 6: **Main sweep (E1).** (a) Effect of six Waits per reasoning model on 492 math problems. (b) Pooled estimates, and the three control models on which forcing cannot fire.

Figure 7: **What forcing costs at a fixed 8,192-token budget (E1).** (a) Share of answers that end at the cap, by model. (b) Composition of the answers that forcing turns from right to wrong.

### 4.6 The measured effect depends on how capped traces are scored

Because forcing pushes traces into the cap, the treatment of capped traces enters the estimate directly. With our scorers (Figure 8a), the $T=0$ effect is $+1.24$ under the s1 protocol, $+1.50$ $[0.87,\,2.14]$ with the span scorer, $-0.15$ $[-0.86,\,+0.60]$ when capped traces are scored as cut off, and $-3.36$ $[-4.12,\,-2.55]$ when they are scored as cut off with the span scorer. A reader could report “forcing helps” or “forcing hurts” from the same generations.

As a check on our own scoring, we had a separate AI coding agent, given the raw generations but no access to our analysis or results, re-score them with a separately written and hand-validated extractor under a plan it committed before opening any data file (Figure 8b). Counting every capped trace as wrong gives $-17.4$ points $[-19.4,\,-15.5]$. Its planned scoring, which takes the answer only from the answer region, gives $+8.9$ $[7.3,\,10.6]$. That audit traced the size of the second number to our engine: in E1 and E2 the answer phase is limited to 512 tokens, 12% of unforced traces have an answer phase with no final answer in it, and forcing moves such traces into the capped state where the answer-only pass rescues them. With the last committed answer graded instead, which removes that artefact, its estimate is $+1.6$ $[0.7,\,2.5]$, close to our both-temperature estimate of $+1.47$ $[1.01,\,1.96]$. The $+1.6$ scoring was chosen after seeing results and should be read as a sensitivity analysis. E3, E5 and E6 use an engine with a 4,096- or 1,024-token answer limit and a forced answer at the budget, and are not affected.

Figure 8: **Scoring sensitivity of the main-sweep effect.** (a) Our scorers at $T=0$. (b) The separate blinded re-scoring of the same generations by an AI agent, pooling both temperatures and the “Wait” string only; its populations and weighting differ from (a), so compare within panels.

### 4.7 Forcing compared with simply running again

Does forcing change answers more than a re-run does? Figure 9 compares, for the reasoning models on math, the share of answers fixed and broken by forcing with the share “fixed” and “broken” by repeating the unforced run. At $T=0.6$ a plain re-run fixes 6.0% and breaks 5.6% of answers; six Waits fix 7.1% and break 5.3%. At $T=0$ a re-run fixes 2.4% and breaks 2.1%; six Waits fix 4.3% and break 3.2%.

Two statements follow, and both halves of each matter. Most of the flips seen between a forced and an unforced run would also be seen between two unforced runs. But forcing is not only a re-draw: it fixes more than a re-run at both temperatures, which is the source of the small positive effect of Section 4.5, and at $T=0$ it also breaks more. Among answers that were correct without forcing, 4.65% are broken by six Waits against 2.90% by a re-run at $T=0$ (excess $+1.72$ points $[0.65,\,2.79]$); at $T=0.6$ the excess is $-0.47$ $[-1.71,\,+0.73]$. The original hypothesis that forcing makes models abandon correct answers thus has weak support under greedy decoding and none under sampling. This bears on how flip counts should be read. Zhou et al. [48] count answer flips between consecutive budgets in single greedy runs and interpret right-to-wrong flips as overthinking. In our data two runs of the _same_ greedy request already flip 2.7–6.6% of grades for reasoning models (Section 4.4), so a flip count needs the re-run rate beside it before it can be attributed to the extra thinking.

Figure 9: **Flips under forcing against flips under a plain re-run** (six reasoning models, 492 math problems, s1 protocol). The leftmost pair in each panel is the same unforced request run twice.

### 4.8 Alternatives: other strings, other positions, voting

Figure 10 collects the comparisons.

##### “Wait” is not special.

In E1, replacing “Wait” by “Hmm” changes the effect by $-0.33$ points $[-1.20,\,+0.56]$ and by “Actually” by $-0.98$ $[-1.92,\,-0.03]$; both pairs are equivalent within $\pm 2$ points, although the second interval excludes zero before correction (Holm $p=0.12$). In E5, on one run and one or two insertions, “Hmm” and an empty continuation (suppression only) each differ from “Wait” by $-0.33$ points and are equivalent within $\pm 5$. The two tests use different models, margins and strings, and the E5 arm rests on a run in which “Wait” itself had no effect; together they give no sign of a string-specific benefit. The s1 paper concludes that “Wait” generally gives the best performance; in the authors’ files that conclusion rests, on AIME 2024, on one problem: two suppressions with no string, “Hmm” or “Alternatively” each give 15 of 30 correct against 16 for “Wait”.

##### Insertion position.

Inserting “Wait” every 600 thinking tokens, without suppressing the model’s own stop, is not better than inserting it at the natural stop: the difference is $-1.5$ points $[-4.6,\,+1.2]$ for QwQ-32B and $+1.2$ $[-3.1,\,+5.4]$ for R1-Distill-Qwen-7B. For s1-32B it is $-4.3$ $[-8.7,\,0.0]$ ($p=0.07$, Holm $p=0.62$). This last result is borderline and under-powered (minimum detectable effect about 6 points) and should be re-tested rather than read as a null.

##### Majority voting at matched tokens.

We compared four Waits with a majority vote over unforced samples that uses at least as many thinking tokens. For R1-Distill-Qwen-7B the vote is better by 4.3 points $[1.1,\,7.7]$ (Holm $p=0.04$). For QwQ-32B and s1-32B the two are indistinguishable ($+0.3$ in favour of forcing, intervals $[-1.9,\,+2.8]$ and $[-1.0,\,+1.6]$). Our result for R1-Distill-Qwen-7B agrees with Ghosal et al. [15], who report that parallel traces with a majority vote beat forced thinking for the R1 distillations. It does not extend to the two 32B models, which they did not test. We therefore do not claim that voting beats forcing in general; forcing is not shown to be the better use of tokens for any model we tested. The s1 paper argues that sequential scaling is more effective than parallel scaling, but its voting baseline is the base model (Qwen2.5-32B-Instruct), not s1-32B. The authors’ released voting runs of s1-32B are sampled at temperature 1 and are not token-matched to their forced runs, so we do not use them for this comparison.

Figure 10: **Alternatives to appending “Wait” at the natural stop.** Paired differences with 95% intervals. Groups, top to bottom: other strings; insertion every 600 tokens; four Waits against a token-matched majority vote; and stopping the forcing at the first detected loop (exploratory).

### 4.9 Where forcing clearly fails: a small model driven into the cap

One failure is unambiguous in its mechanism, if not in its size. For R1-Distill-Qwen-7B at a 16,384-token budget (E6), accuracy is 84.2, 84.2, 83.1, 82.7 and 81.5% at zero to four Waits, mean thinking grows from 4,594 to 13,563 tokens, and the share of traces ending at the cap grows from 9% to 60% (Figure 11). The mean 4-gram repetition score of its traces rises from 0.12 to 0.45; with the same number of mid-trace insertions it stays at 0.13. The accuracy change, $-2.7$ points $[-5.8,\,+0.4]$, does not exclude zero, so the loss is suggestive; the tripling of cost is not in doubt. QwQ-32B under the same protocol lengthens by 16% and does not loop. The decline is consistent with the steady loss of accuracy that Ghosal et al. [15] report for the same model family under prolonged forcing; our traces add that the loss coincides with repetition and with running into the cap. An exploratory rule that stops forcing at the first detected loop recovers the loss for R1-Distill-Qwen-7B ($+3.8$ points over plain forcing, $[1.5,\,6.5]$, with 32% fewer tokens); the rule was devised after seeing these traces and needs confirmation on new data.

Figure 11: **Forced extension pushes a small distilled model into the cap** (E6; 130 problems, two runs, 16,384-token budget). QwQ-32B is shown for contrast.

### 4.10 The remaining hypotheses of the original plan

##### Difficulty.

The plan predicted that forcing helps most on problems of medium difficulty. With difficulty defined on one run and the effect measured on the other (Figure 12a), the inverted-U contrast, medium minus the mean of hard and easy, is $+1.56$ points $[0.33,\,2.76]$ ($p=0.010$) at $T=0.6$ and $+1.10$ $[-0.11,\,+2.42]$ ($p=0.084$) at $T=0$. Medium does not differ from hard ($+0.65$ $[-0.99,\,+2.22]$); the contrast is driven by the easy tercile, where there is little room to improve and, at $T=0$, a loss of 1.2 points. We read this as partial and fragile support that is hard to separate from a ceiling effect.

##### Model size.

Across six models the rank correlation between size and effect is $0.55$ ($p=0.26$). Six points, confounded with model family and quantization, do not support a conclusion.

##### Predictability.

Gradient-boosted classifiers on features of the unforced trace predict which answers forcing will fix (AUC 0.76) and break (AUC 0.74) under problem-grouped cross-validation (Figure 12b). The same features predict which answers a plain re-run will “fix” and “break” _better_ (AUC 0.81 and 0.80). The classifiers mostly detect unstable answers, not answers that forcing in particular will change, and on a held-out model the AUC falls to 0.68 and 0.72.

Figure 12: **Difficulty and predictability (E1).** (a) Effect of six Waits by difficulty tercile. (b) AUC for predicting which answers change, for forcing, for a re-run placebo, and for forcing on a held-out model.

## 5 Discussion

##### What the evidence supports.

For s1-32B on competition mathematics, forced extension changes accuracy by about two-thirds of a point with an interval that ends at two points, at a cost of 28% more thinking. The published gain is two problems in a single run and is not distinguishable, in the authors’ own files or in ours, from run-to-run variation. Across other reasoning models there is a real effect of about one point at a tight budget, carried by two models and located on easier benchmarks. The cap is the part of budget forcing with large and repeatable consequences: where it binds, removing it is worth several to tens of points.

##### What it does not support.

It does not show that forcing never helps: two models gain three to four points, and we do not know why. It does not show that forcing generally harms correct answers: the excess breakage is confined to greedy decoding and is small. It does not show that voting is generally better. And it does not test the published system under its original numerical setting.

##### Relation to the earlier findings.

Our results agree with Wu [45] on both halves and turn his qualitative observation into a bound. They agree with Ghosal et al. [15] that forcing can degrade small distilled models and that its apparent gains are hard to tell from added variance: in our data forcing mostly re-draws answers, and what it adds beyond a re-run is about one point. They differ from Ghosal et al. [15] and Zhou et al. [48] in one respect. Both report that accuracy eventually _falls_ under heavy forcing; for s1-32B we see no fall, but we forced at most four Waits (about 2,000 extra tokens), far short of the fixed 12,000–16,000-token budgets at which they observe the decline, so our data neither confirm nor contradict it. The decline we do see, on MATH500 in the authors’ files and for R1-Distill-Qwen-7B, appears where forcing lengthens traces most.

##### Recommendations.

For claims about sequential test-time scaling we suggest five practices, each of which changed a conclusion in this study. (1) Separate the cap from the extension and report them on the same traces. (2) State the rule for capped traces and the answer-phase limit. (3) Use paired designs with repeated runs and report intervals and, for nulls, an equivalence margin fixed in advance. (4) Report a re-run baseline next to every flip count. (5) Include a model on which the intervention cannot fire.

## 6 Limitations

- •

**Baseline not reproduced.** Our s1-32B scores 35–37% on AIME 2024 against the published 50.0% (Section 4.4). Conclusions are about paired differences within our pipeline.

- •

**Post hoc primary analysis in E1.** The $T=0$, s1-protocol contrast was chosen after seeing results. For E5 the forcing levels and the $\pm 5$ margin were set in the run configuration before the run; the $\pm 2$ margin was chosen at analysis time; nothing was registered externally.

- •

**Engine artefact in E1 and E2.** The 512-token answer limit and the absence of an answer at the cap make the main-sweep estimate depend on scoring (Section 4.6).

- •

**Unexplained control drift** of $-2.4$ points at $T=0.6$ in E1, and of about $-1$ point in E2.

- •

**Scope.** The well-powered results are on mathematics, one model family for the nested design, English only. Two of the six reasoning models in E1 are quantized, including one of the two that gain, and the s1.1 quantization is our own.

- •

**Data quality.** Outputs of R1-Distill-Llama-8B contained byte-level tokenizer markers that were repaired before scoring. The MMLU-Pro subset contains only business and law questions. All 30 AIME 2024 problems are inside the 90-problem AIME set but only 28 were merged by text matching, so two problems are counted twice among the 492; the effect on any estimate is negligible.

- •

**Range of forcing.** We forced at most four Waits in the nested design and six in the sweep. We did not force thinking to a fixed large budget, the regime in which Ghosal et al. [15] and Zhou et al. [48] report declining accuracy.

- •

**Small or single-run arms.** The string comparison in E5 uses one run; the position result for s1-32B is under-powered; the loop-aware rule is exploratory.

- •

**Contamination.** Older AIME problems may be in training data; the 2025-only subset (60 problems) is the check, with a wider interval.

## 7 Conclusion

Budget forcing bundles a cap and an extension. In the authors’ released outputs and in repeated, paired runs of the same model, the cap accounts for the scaling curve, and the extension adds tokens and no accuracy that we can measure beyond about two points. Across other reasoning models a gain of about one point exists, comes from two models, and can be made to appear larger, vanish or reverse by the scoring of capped traces. A two-problem difference on a 30-problem benchmark was weak evidence when it was reported, and single runs can neither confirm nor refute it. The direct test on the published system under its original numerical setting, and an explanation of why two models benefit, are the natural next steps.

##### Reproducibility.

The run and analysis notebooks with their saved outputs, the figure script with the source cell of every plotted number, and per-answer tables (condition, token counts and grades for each generated answer) are available at `https://github.com/llealgt/budget-forcing-fails`; the full generated texts are several gigabytes and are available on request. The s1 authors’ outputs are public [31].

## References

[1] Pranjal Aggarwal and Sean Welleck. L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning. In _Conference on Language Modeling (COLM)_. arXiv:2503.04697, 2025.
[2] Berk Atil, Sarp Aykent, Alexa Chittams, Lisheng Fu, Rebecca J. Passonneau, Evan Radcliffe, Guru Rajan Rajagopal, Adam Sloan, Tomasz Tudrej, Ferhan Ture, Zhe Wu, Lixinyu Xu, and Breck Baldwin. Non-Determinism of "Deterministic" LLM Settings. arXiv:2408.04667, 2024.
[3] Mislav Balunović, Jasper Dekoninck, Ivo Petrov, Nikola Jovanović, and Martin Vechev. MathArena: Evaluating LLMs on Uncontaminated Math Competitions. arXiv:2505.23281, 2025.
[4] Xavier Bouthillier, Pierre Delaunay, Mirko Bronzi, Assya Trofimov, Brennan Nichyporuk, Justin Szeto, Naz Sepah, Edward Raff, Kanika Madan, Vikram Voleti, Samira Ebrahimi Kahou, Vincent Michalski, Dmitriy Serdyuk, Tal Arbel, Chris Pal, Gaël Varoquaux, and Pascal Vincent. Accounting for Variance in Machine Learning Benchmarks. arXiv:2103.03098, 2021.
[5] Sam Bowyer, Laurence Aitchison, and Desi R. Ivanova. Position: Don’t Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints. In _International Conference on Machine Learning (ICML)_, position paper. arXiv:2503.01747, 2025.
[6] Bradley Brown, Jordan Juravsky, Ryan Ehrlich, Ronald Clark, Quoc V. Le, Christopher Ré, and Azalia Mirhoseini. Large Language Monkeys: Scaling Inference Compute with Repeated Sampling. arXiv:2407.21787, 2024.
[7] Dallas Card, Peter Henderson, Urvashi Khandelwal, Robin Jia, Kyle Mahowald, and Dan Jurafsky. With Little Power Comes Great Responsibility. In _Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, pages 9263–9274. arXiv:2010.06595, 2020.
[8] Xingyu Chen, Jiahao Xu, Tian Liang, Zhiwei He, Jianhui Pang, Dian Yu, Linfeng Song, Qiuzhi Liu, Mengfei Zhou, Zhuosheng Zhang, Rui Wang, Zhaopeng Tu, Haitao Mi, and Dong Yu. Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs. arXiv:2412.21187, 2024.
[9] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. arXiv:1803.05457, 2018.
[10] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168, 2021.
[11] DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. _Nature_, 645:633–638. arXiv:2501.12948, 2025.
[12] Rotem Dror, Gili Baumer, Segev Shlomov, and Roi Reichart. The Hitchhiker’s Guide to Testing Statistical Significance in Natural Language Processing. In _Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 1383–1392, 2018.
[13] Bradley Efron. Bootstrap methods: another look at the jackknife. _The Annals of Statistics_, 7(1):1–26, 1979.
[14] Aryo Pradipta Gema, Alexander Hägele, Runjin Chen, Andy Arditi, Jacob Goldman-Wetzler, Kit Fraser-Taliente, Henry Sleight, Linda Petrini, Julian Michael, Beatrice Alex, Pasquale Minervini, Yanda Chen, Joe Benton, and Ethan Perez. Inverse Scaling in Test-Time Compute. _Transactions on Machine Learning Research_. arXiv:2507.14417, 2025.
[15] Soumya Suvra Ghosal, Souradip Chakraborty, Avinash Reddy, Yifu Lu, Mengdi Wang, Dinesh Manocha, Furong Huang, Mohammad Ghavamzadeh, and Amrit Singh Bedi. Does Thinking More always Help? Mirage of Test-Time Scaling in Reasoning Models. In _Advances in Neural Information Processing Systems 38 (NeurIPS)_. arXiv:2506.04210, 2025.
[16] Aaron Grattafiori et al. The Llama 3 Herd of Models. arXiv:2407.21783, 2024.
[17] Michael Hassid, Gabriel Synnaeve, Yossi Adi, and Roy Schwartz. Don’t Overthink it. Preferring Shorter Thinking Chains for Improved LLM Reasoning. arXiv:2505.17813, 2025.
[18] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring Mathematical Problem Solving With the MATH Dataset. In _NeurIPS 2021_. arXiv:2103.03874, 2021.
[19] Andreas Hochlehnert, Hardik Bhatnagar, Vishaal Udandarao, Samuel Albanie, Ameya Prabhu, and Matthias Bethge. A Sober Look at Progress in Language Model Reasoning: Pitfalls and Paths to Reproducibility. In _Conference on Language Modeling (COLM)_. arXiv:2504.07086, 2025.
[20] Sture Holm. A simple sequentially rejective multiple test procedure. _Scandinavian Journal of Statistics_, 6(2):65–70, 1979.
[21] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient Memory Management for Large Language Model Serving with PagedAttention. In _Symposium on Operating Systems Principles (SOSP)_. arXiv:2309.06180, 2023.
[22] Junyan Li, Wenshuo Zhao, Yang Zhang, and Chuang Gan. Steering LLM Thinking with Budget Guidance. arXiv:2506.13752, 2025.
[23] Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let’s Verify Step by Step. arXiv:2305.20050, 2023.
[24] Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. In _Proceedings of Machine Learning and Systems (MLSys)_. arXiv:2306.00978, 2024.
[25] Wenjie Ma, Jingxuan He, Charlie Snell, Tyler Griggs, Sewon Min, and Matei Zaharia. Reasoning Models Can Be Effective Without Thinking. arXiv:2504.09858, 2025.
[26] Lovish Madaan, Aaditya K. Singh, Rylan Schaeffer, Andrew Poulton, Sanmi Koyejo, Pontus Stenetorp, Sharan Narang, and Dieuwke Hupkes. Quantifying Variance in Evaluation Benchmarks. arXiv:2406.10229, 2024.
[27] Quinn McNemar. Note on the sampling error of the difference between correlated proportions or percentages. _Psychometrika_, 12(2):153–157, 1947.
[28] Michael R. Metel, Yufei Cui, Boxing Chen, and Prasanna Parthasarathi. Thinking Long, but Short: Stable Sequential Test-Time Scaling for Large Reasoning Models. In _Findings of the Association for Computational Linguistics: EACL 2026_, pages 2942–2951. arXiv:2601.09855, 2026.
[29] Evan Miller. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. arXiv:2411.00640, 2024.
[30] Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, Emmanuel Candès, and Tatsunori Hashimoto. s1: Simple test-time scaling. In _Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, pages 20286–20332. arXiv:2501.19393, 2025a.
[31] Niklas Muennighoff et al. Released evaluation outputs for s1 (`simplescaling/results`). `https://huggingface.co/datasets/simplescaling/results`, 2025b.
[32] Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115, 2024.
[33] Qwen Team. QwQ-32B (model card). `https://huggingface.co/Qwen/QwQ-32B`, 2025.
[34] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. GPQA: A Graduate-Level Google-Proof Q&A Benchmark. arXiv:2311.12022, 2023.
[35] Liran Ringel, Elad Tolochinsky, and Yaniv Romano. Learning a Continue-Thinking Token for Enhanced Test-Time Scaling. In _Proceedings of IJCNLP-AACL 2025_, pages 3324–3345. arXiv:2506.11274, 2025.
[36] Donald J. Schuirmann. A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. _Journal of Pharmacokinetics and Biopharmaceutics_, 15(6):657–680, 1987.
[37] Aman Sharma and Paras Chopra. The Sequential Edge: Inverse-Entropy Voting Beats Parallel Self-Consistency at Matched Compute. arXiv:2511.02309, 2025.
[38] Charlie Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar. Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters. arXiv:2408.03314, 2024.
[39] Yang Sui, Yu-Neng Chuang, Guanchu Wang, Jiamu Zhang, Tianyi Zhang, Jiayi Yuan, Hongyi Liu, Andrew Wen, Shaochen Zhong, Na Zou, Hanjie Chen, and Xia Hu. Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models. _Transactions on Machine Learning Research_. arXiv:2503.16419, 2025.
[40] Chenlong Wang, Yuanning Feng, Dongping Chen, Zhaoyang Chu, Ranjay Krishna, and Tianyi Zhou. Wait, We Don’t Need to "Wait"! Removing Thinking Tokens Improves Reasoning Efficiency. arXiv:2506.08343, 2025a.
[41] Sida I. Wang. Measuring all the noises of LLM Evals. arXiv:2512.21326, 2025.
[42] Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc Le, Ed Chi, Sharan Narang, Aakanksha Chowdhery, and Denny Zhou. Self-Consistency Improves Chain of Thought Reasoning in Language Models. In _International Conference on Learning Representations (ICLR)_. arXiv:2203.11171, 2023.
[43] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark. In _Advances in Neural Information Processing Systems 37 (NeurIPS)_. arXiv:2406.01574, 2024.
[44] Yue Wang, Qiuzhi Liu, Jiahao Xu, Tian Liang, Xingyu Chen, Zhiwei He, Linfeng Song, Dian Yu, Juntao Li, Zhuosheng Zhang, Rui Wang, Zhaopeng Tu, Haitao Mi, and Dong Yu. Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs. arXiv:2501.18585, 2025b.
[45] Guojun Wu. It’s Not That Simple. An Analysis of Simple Test-Time Scaling. arXiv:2507.14419, 2025.
[46] Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference. arXiv:2506.09501, 2025.
[47] Zhiyuan Zeng, Qinyuan Cheng, Zhangyue Yin, Yunhua Zhou, and Xipeng Qiu. Revisiting the Test-Time Scaling of o1-like Models: Do they Truly Possess Test-Time Scaling Capabilities? arXiv:2502.12215, 2025.
[48] Shu Zhou, Rui Ling, Junan Chen, Xin Wang, Tao Fan, and Hao Wang. When More Thinking Hurts: Overthinking in LLM Test-Time Compute Scaling. arXiv:2604.10739, 2026.

## Appendix A Additional results

Figure 13: **Forcing at each budget (E5, E6).** Top: accuracy without forcing when the same traces are cut at each budget. Bottom: effect of four Waits at that budget with 95% intervals.

Table 3: Budget sweep (E2), six reasoning models, s1 protocol; cut-off scoring in parentheses where it differs in sign or by more than two points. Balanced = equal weight per benchmark.

| Contrast                               | AIME 2024 ($n=30$)       | MATH500 ($n=100$)       | Balanced                |
| -------------------------------------- | ------------------------ | ----------------------- | ----------------------- |
| Budget, 8,192 $\to$ 28,672, no forcing | $+7.2$ $[2.2,\,13.3]$    | $-0.7$ $[-2.8,\,1.3]$   | $+3.3$ $[0.5,\,6.5]$    |
| (cut-off scoring)                      | ($+12.2$ $[6.7,\,19.4]$) | ($+2.3$ $[0.0,\,4.7]$)  | ($+7.3$ $[4.3,\,10.9]$) |
| Six Waits at 28,672                    | $-2.8$ $[-8.3,\,2.2]$    | $-0.3$ $[-3.2,\,2.7]$   | $-1.6$ $[-4.6,\,1.3]$   |
| Six Waits at 8,192                     | $-1.1$ $[-5.0,\,2.8]$    | $+2.5$ $[1.0,\,4.2]$    | $+0.7$ $[-1.6,\,2.8]$   |
| (cut-off scoring)                      | ($-3.9$ $[-8.9,\,1.1]$)  | ($-0.2$ $[-2.3,\,1.8]$) | ($-2.0$ $[-4.8,\,0.7]$) |

Table 4: Smallest equivalence margin supported by each estimate ($\delta^{*}$, the larger absolute end of the 90% interval), the margin used in the analysis (5 set before the E5 run; 2 chosen at analysis time), and whether a 6.7-point gain is excluded by the 95% interval.

| Estimate                               | $n$ | Effect [95% CI]          | $\delta^{*}$ | Margin | $+6.7$ excl. |
| -------------------------------------- | --- | ------------------------ | ------------ | ------ | ------------ |
| E5, s1-32B, 0$\to$4, all problems      | 150 | $+0.67$ $[-0.67,\,2.00]$ | 1.83         | 5      | yes          |
| E5, 2025-only problems                 | 60  | $-0.42$ $[-2.92,\,1.67]$ | 2.50         | 5      | yes          |
| E3, s1-32B, AIME 2024, 4 runs, 0$\to$6 | 30  | $0.00$ $[-8.33,\,7.50]$  | 6.67         | 5      | no           |
| E1, six models, math, $T=0$, 0$\to$6   | 492 | $+1.24$ $[0.62,\,1.89]$  | 1.78         | 2      | –            |
| E1, six models, math, $T=0.6$          | 492 | $+1.71$ $[1.13,\,2.30]$  | 2.19         | 2      | –            |
| E1, AIME 2024, $T=0$                   | 30  | $-0.46$ $[-1.39,\,0.37]$ | 1.30         | 5      | yes          |
| E4, s1-32B, AIME 2024, 0$\to$4 Waits   | 30  | $+6.67$ $[0.00,\,16.67]$ | 13.50        | 5      | no           |

Table 5: Per-Wait accounting in the nested follow-up (E5): 600 problem–run pairs per step.

| Step     | Accuracy before | after | Fixed | Broken | Extra thinking tokens |
| -------- | --------------- | ----- | ----- | ------ | --------------------- |
| $0\to 1$ | 28.17           | 28.83 | 7     | 3      | 842                   |
| $1\to 2$ | 28.83           | 28.83 | 4     | 4      | 524                   |
| $2\to 3$ | 28.83           | 29.00 | 3     | 2      | 344                   |
| $3\to 4$ | 29.00           | 28.83 | 0     | 1      | 300                   |
