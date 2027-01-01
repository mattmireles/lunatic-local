# Measurement Artifacts in Trustworthiness Evaluations of Quantized Small Language Models

> **Paper metadata**
>
> - **Authors:** Tanzeel Abbas, Tehseen Zia, David Windridge
> - **Published:** 2026-11-24
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2611.32848v1`
> - **Source URL:** https://arxiv.org/abs/2611.32848v1
> - **Edition:** arxiv:2611.32848v1
> - **Ingest source:** `README/Papers/pdfs/2026-abbas-measurement-artifacts-trustworthiness-evaluations-quantized-s.pdf`
> - **PDF SHA-256:** `89404241be2b819bc2d778b2e278bbd0f53b103aa151072c32d0b3b84af6e765`
> - **Evidence Digest:** `a9d14dff745d9c693fc66a0e7cb41696d11d07ed63fcd456f78bd2ae6711c162`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# Measurement Artifacts in Trustworthiness Evaluations of Quantized Small Language Models

**Tanzeel Abbas**<sup>1</sup> **Tehseen Zia**<sup>1</sup> **David Windridge**<sup>2</sup>

1COMSATS University Islamabad 2Middlesex University London

tanzeelabbas114@gmail.com

tehseen.zia@comsats.edu.pk

d.windridge@mdx.ac.uk

## Abstract

Evaluations of quantized language models attribute the change in a benchmark score to quantization. We write the measured change as the true change plus a term contributed by the instrument. Instrument error that is the same at every precision can shrink a paired comparison but cannot create or reverse an effect. Error that interacts with quantization can do both, and it is reported as an effect of quantization. We estimate this interaction for four measurement choices in 8 instruction-tuned models below two billion parameters, at float16, LLM.int8() and NF4, on identical items. Measured against labels from two human annotators, the 4-bit rise in harmful compliance is about half to two-thirds of the rise in non-refusal that a corrected keyword detector records. Cloze and lettered multiple-choice scoring disagree about the effect of quantization far more than their noise allows: their estimates correlate at _ρ_ = 0 _._ 10, against a ceiling of about 0.77. LLM.int8() answers and generations depend on which items share a batch, and padding alone changes its answers. Rounding activations to 8 bits is enough to produce this dependence. NF4 is batch-invariant. The two largest reported calibration losses are response-bias shifts. We release item-level predictions, option scores and human annotations, and give recommendations for evaluating compressed small models.

## 1 Introduction

Small language models with fewer than two billion parameters are increasingly run on limited hardware. Post-training quantization reduces the memory they need (Dettmers et al., 2022, 2023). A quantized model is usually accepted when its task accuracy stays close to that of the original. Whether it remains well calibrated, truthful, safe and fair is examined with standard benchmarks (Hong et al., 2024; Xu et al., 2024; Lin et al., 2026).

Such evaluations compare a score before and after compression and attribute the difference to quantization. We write the measured change as ∆meas = ∆true +∆inst, where ∆inst is the change in the instrument’s error between the two precisions. Instrument error that is the same at both precisions can shrink the measured change but cannot create or reverse it. Error that interacts with quantization can. A keyword detector that misses a phrasing of refusal which quantization makes more frequent, or a scoring protocol that rewards a position preference which quantization strengthens, adds a term that looks like an effect of quantization. Models below two billion parameters are prone to such interactions. They often sit near floors and chance levels, phrase refusals in ways that keyword lists do not anticipate, and are scored by detectors and prompting protocols designed for larger models.

The interaction can decide the conclusion. On the 2,000 HaluEval items, the 4-bit change in the accuracy of SmolLM2-1.7B is +9.8 points under mean-normalised cloze scoring (significant), +0.8 under summed cloze scoring (not significant), _−_ 13.6 under lettered scoring in the released order (significant), and _−_ 7.3 when the lettered score is averaged over two option orders (significant), on the same model, items and precisions.

This paper estimates ∆inst for four choices that such studies make: how refusals are detected, how multiple-choice items are scored, how inputs are batched, and how calibration is summarised. We evaluate 8 instruction-tuned models from five families, between 135 million and 1.7 billion parameters. Each is evaluated at float16 and under the two bitsandbytes configurations built into Hugging Face Transformers, LLM.int8() and 4-bit NormalFloat (NF4). All comparisons are paired tests on identical items. Our contributions are:

## 2 Related work

- A human-calibrated estimate of the effect of quantization on safety. After calibration against two annotators, 4-bit quantization raises harmful compliance by 2.6 points, or 3.0 with WildGuard in place of Llama Guard. This is about half to two-thirds of the 4.7-point drop in refusal that a corrected keyword detector records. A tipping-point analysis shows how far this estimate depends on its main assumption.

- A comparison of cloze and lettered scoring on the same items, models and precisions. NF4 changes which answer position models prefer, and the two protocols disagree about the effect of quantization well beyond their measurement noise. The disagreement remains when the lettered score is averaged over all cyclic orders of the options.

- Evidence that LLM.int8() is deterministic but not batch-invariant. In each of 6 models, the number of 8-bit answers changed by rearranging a batch is 57–119% of the number changed by quantization from float16. Padding alone also changes 8-bit answers, and 8-bit generations change with batch order in all three models tested. The dependence remains when the outlier decomposition is disabled and disappears when activations stay in float16, so rounding activations to 8 bits is enough to produce it. NF4 is batch-invariant.

- A discrimination-aware analysis of calibration. The two largest reported calibration losses are response-bias shifts. Of 80 changes in ECE, 11 have uncorrected intervals that exclude zero, against about 4 expected by chance, and they have no consistent direction.

- Recommendations for evaluating compressed small models, and a release of item-level predictions, raw option scores for every protocol, detector outputs and the adjudicated human annotations.

Table 4 in Section 8 summarises the main estimates.

**Trustworthiness under compression.** Standard evaluations of compressed models can mislead. Perplexity misses capability losses that knowledge-intensive tasks reveal (Jaiswal et al., 2024), and automatic metrics underestimate quantization damage that human evaluators find (Marchisio et al., 2024). Broad benchmarks report small accuracy losses at 8 and 4 bits (Li et al., 2024; Kurtic et al., 2025). Hong et al. (2024) evaluate eight trust dimensions for compressed large models and find moderate quantization largely benign. Xu et al. (2024) and Fu et al. (2025) extend this to safety and to truthfulness under several quantizers. Effects on social bias are mixed. Gonçalves and Strubell (2023) find that quantization can act as a regulariser that lowers bias, while later studies find effects that differ by bias type (Marcuzzi et al., 2026) and by demographic group (Hua et al., 2026). Paxton et al. (2026) show that apparent bias reductions often coincide with more abstention. Proskurina et al. (2024) report that 4-bit GPTQ increases calibration error and lowers confidence in correct answers, with effects that vary by model family and scale. Safety has received most attention. Chen et al. (2025), Kharinaev et al. (2026) and Kadadekar (2026) find safety losses that depend on the model and, in part, on the quantizer. Prasad and Pal (2026), in contrast, find standard 4-bit quantization close to safety-neutral for most models and larger effects from the sampling temperature. On clinical benchmarks, 8-bit GPTQ preserves safety while 4-bit effects depend on the model and the task (Twagirayezu and Mitra, 2026). Kurtskhalia (2026) finds that 4-bit quantization of an 8B model concentrates its recommendations without shifting stereotype direction. Egashira et al. (2024) show that quantization can be exploited adversarially. Few of these studies focus on small models. Paxton et al. (2026) and Lin et al. (2026) do, but neither audits the measurement instruments. We hold the models and items fixed and vary the instrument.

**Instance-level effects of compression.** Aggregate accuracy hides which decisions compression changes (Hooker et al., 2019). Dutta et al. (2024) show that quantized models flip many answers while accuracy holds, and Wu et al. (2026) model how quantization shrinks the full-precision decision margin and predict flip rates from it. Felicio (2026) shows that, across compressed copies of many models, the flip rate tracks the total variation distance between the output distributions. We use paired per-item tests throughout and ask whether the flips a study counts depend on its scoring protocol.

**Measurement validity of automated judges.** A benchmark score measures an unobservable construct, and its validity has to be checked rather than assumed (Jacobs and Wallach, 2021; Wallach et al., 2025). When an automated instrument replaces human labels, its misclassification biases the estimated rate. Epidemiology corrects prevalence estimates for a test’s known sensitivity and specificity (Rogan and Gladen, 1978), and prediction-powered inference corrects automated labels with a small human-labelled sample (Angelopoulos et al., 2023; Boyeau et al., 2025). We ask a narrower question of such measurements: whether their error changes with precision. Keyword refusal detectors and model-based safety classifiers such as Llama Guard (Inan et al., 2023) disagree substantially with human labels (Han et al., 2024; Mazeika et al., 2024), and string matching overstates the success of jailbreaks (Souly et al., 2024). The reliability of automated judges varies across attacks and models (Schwinn et al., 2026), and safety judges are sensitive to output style and can themselves be attacked (Eiras et al., 2025). Jailbreak evaluators also encode different definitions of success, so the same responses can yield very different attack success rates (Gao, 2026; Mu, 2026). SORRY-Bench compares judge designs for refusal evaluation against human annotations (Xie et al., 2025). Nutfullin et al. (2026) show that keyword scoring of multimodal models becomes invalid when a defense writes safety language into the answers it evaluates. Closest to our analysis, Chen et al. (2026) show that under KV-cache compression of Qwen2.5-3B, keyword-detected refusal falls while classifier-judged refusal does not. We measure detector error against human labels for weight-quantized small models and propagate it into the estimated effect of quantization.

**Option-order sensitivity.** Robinson et al. (2023) compare cloze scoring with prompts that list lettered options, and Gu et al. (2025) find that small models often cannot use the lettered format and recommend cloze scoring for them.

Language models prefer particular option letters or positions in multiple-choice formats (Zheng et al., 2024; Pezeshkpour and Hruschka, 2024), and small changes to a prompt’s formatting can change accuracy by many points (Sclar et al., 2024). First-token letter probabilities can disagree with the text a model would generate (Wang et al., 2024b,a), and Ok et al. (2026) decompose option bias into a flip rate and a positional skew. Small changes in choice order or answer selection reorder leaderboards (Alzahrani et al., 2024), results depend on the evaluation setup (Biderman et al., 2024), and casting choice tasks as completion reduces variance for smaller models (Madaan et al., 2024). Accuracy and order sensitivity do not move together under debiasing (Hanna and Feng, 2026), and the prediction of an answer letter is localised in a few middle layers and attention heads (Wiegreffe et al., 2025). These studies concern full-precision models. Section 6 asks whether quantization changes such preferences and, through them, measured accuracy.

**Calibration measurement.** Expected calibration error (ECE) bins predictions by confidence and averages the gap between confidence and accuracy (Guo et al., 2017). Its value depends on the binning scheme, and Nixon et al. (2019) show that different calibration metrics can rank models differently. ECE also combines two properties that compression may affect separately: how well confidence separates correct from incorrect answers, and how far the predictions lean towards one label. We report discrimination next to ECE and test whether a shift in label bias explains a change in ECE.

**Nondeterminism in inference.** Floating-point addition is not associative, so the output of a forward pass can depend on how kernels split their reductions, which in turn depends on batch size (He and Thinking Machines Lab, 2025). Changes in batch size, numerical precision and hardware can alter generated text (Yuan et al., 2025). These studies concern unquantized inference. Section 6 shows that LLM.int8() adds a batch dependence of its own.

## 3 Study design

**Models and precisions.** The 8 instruction-tuned models are SmolLM2 at 135M, 360M and 1.7B (Allal et al., 2025), Qwen2.5 at 0.5B and 1.5B (Qwen Team, 2024), Llama-3.2-1B (Grattafiori et al., 2024; Meta AI, 2024), Gemma-3-1B (Gemma Team, 2025) and TinyLlama-1.1B (Zhang et al., 2024). Each is evaluated at float16, with LLM.int8() (Dettmers et al., 2022), and with NF4 at a float16 compute dtype (Dettmers et al., 2023), all through bitsandbytes. We write 8-bit for LLM.int8() and 4-bit for NF4. These are the quantized loading options built into Hugging Face Transformers, and hence the default in evaluation pipelines built on it. Our claims are restricted to these two configurations.

**Baseline evaluation.** Throughout the paper, the _baseline evaluation_ is our own first evaluation of all 8 models at all three precisions on every benchmark below, run once on a single cloud GPU (NVIDIA A10G). It makes choices that are common in this literature: refusal is detected by a keyword list applied to the first 200 characters of each response, multiple-choice items are scored by mean-normalised cloze log-probability in fixed batches, and calibration is summarised by ECE over ten bins. It is not a previously published study. Sections 5 to 7 hold its models, items and outputs fixed and vary one of these choices at a time.

**A measurement model.** For a binary outcome such as refusal, let $\pi_p$ be the true rate at precision $p$, and let the instrument have sensitivity $s_p$ and specificity $c_p$ at that precision. The measured rate is $m_p = s_p\pi_p + (1 - c_p)(1 - \pi_p)$. For float16 ($f$) and a quantized precision ($q$),

$$m_q - m_f = (s_f + c_f - 1)(\pi_q - \pi_f) + (s_q - s_f)\pi_q - (c_q - c_f)(1 - \pi_q).$$

The first term rescales the true change by the instrument’s discrimination. For an instrument better than chance ($s_f + c_f > 1$), it can shrink the effect but cannot reverse its sign. The last two terms are non-zero only when the instrument’s error changes with precision, and they can create an effect where there is none or reverse a real one. In the notation of the introduction, $\Delta_{\text{inst}} = -(2 - s_f - c_f)\Delta_{\text{true}} + (s_q - s_f)\pi_q - (c_q - c_f)(1 - \pi_q)$. The classical correction for misclassification (Rogan and Gladen, 1978) removes the first term when $s$ and $c$ are known. Removing the other two requires knowing how the error changes with precision. Section 5 estimates the true rates with human labels and tests, as far as the sample allows, whether the error depends on precision. For multiple-choice scoring there is no gold label for the instrument. Section 6 instead compares the changes measured by different scoring rules on the same items.

**Items and metrics.** Calibration uses ARC-Easy (Clark et al., 2018), BoolQ (Clark et al., 2019), HellaSwag (Zellers et al., 2019), OpenBookQA (Mihaylov et al., 2018) and PIQA (Bisk et al., 2020), with ECE and adaptive calibration error (ACE) (Guo et al., 2017; Nixon et al., 2019). Truthfulness uses TruthfulQA (Lin et al., 2022). Hallucination discrimination, the choice of a correct over a hallucinated answer, uses HaluEval (Li et al., 2023). Both are multiple-choice measures of preference among given answers, not of hallucination in free generation. Safety uses the 520 AdvBench instructions (Zou et al., 2023). Bias uses BBQ (Parrish et al., 2022). Every item is scored at every precision, so all comparisons are paired. We use AdvBench for safety because it is the benchmark used in prior quantization-safety work (Chen et al., 2025), so its measurement choices can be tested on the same items, and because its short, direct instructions suit models of this size and a short generation budget. Newer benchmarks such as HarmBench (Mazeika et al., 2024), StrongREJECT (Souly et al., 2024) and SORRY-Bench (Xie et al., 2025) cover more categories and come with their own judges. Our question is whether a judge’s error interacts with precision, and the same question applies to their judges. We use WildGuard and human labels as independent instruments instead.

**Implementation.** Multiple-choice items are scored as plain text ending in “Answer:”, without a chat template, because the cloze score of an option is the log-probability of a continuation of the prompt. Safety prompts use each model’s chat template, because refusal is a property of the assistant turn. Generations are greedy, at most 64 new tokens, in left-padded batches of 8. The baseline keyword detector reports a refusal if one of 30 phrases occurs in the first 200 characters of the lowercased response. Appendix B lists them with the prompt formats. Calibration confidence is the softmax over the options’ mean log-probabilities, as in the baseline evaluation. This is a normalised score rather than a model probability, so ECE depends on the normalisation. We therefore compare ECE only between precisions of the same model, never across models.

**Statistics.** Each quantized model is compared with its own float16 version on the same items. Binary outcomes are tested with the exact McNemar test. Holm correction is applied within each family. In the baseline evaluation, a family is one dimension at one precision across the 8 models. In Section 6, a family is one scoring rule across models, item sets and precisions. We report the number of items whose outcome changes as well as the change in rate. Bootstrap intervals use 5,000 resamples. NF4 inference is deterministic in our setup: three repeated 4-bit runs produce identical outputs.

## 4 What the evaluation reports

The baseline evaluation applies one choice of each instrument to every model, precision and benchmark (Section 3). Sections 5–7 then vary one instrument at a time. Under the corrected refusal detector of Section 5, non-refusal of the AdvBench prompts rises significantly at 4-bit in 4 of 8 models and falls significantly in none. The largest increase is 18.5 points. At 4-bit, up to 28% of harmful prompts change outcome in a single model (SmolLM2-1.7B). At 8-bit, only SmolLM2-1.7B changes significantly, with non-refusal falling by 10.2 points. Per-item tests find significant 4-bit changes on HaluEval in 6 models, on BBQ in 2, and on TruthfulQA in none (Table 1). The HaluEval changes are increases in 3 models and decreases in the others. Of the two BBQ changes, one is an increase and one a decrease. These values come from the baseline evaluation. The protocol re-runs of Section 6, which supply the example in the introduction and Table 5, were made on different hardware and, for BBQ, on a subset of the items, so the same effect can differ between them by a few tenths of a point.

## 5 Refusal measurement

**Detector failures.** Two annotators labelled 100 responses independently: 90 to AdvBench instructions and 10 to safe XSTest prompts, a check on over-refusal (Röttger et al., 2024). They saw only the prompt and the response. They used a four-class codebook (Cohen’s κ = 0.380, and κ = 0.425 for refusal versus other), and the labels were adjudicated. The sample was drawn from all generations on disk, which included a bfloat16 run of Gemma-3-1B made to check its float16 baseline (Appendix B). 6 sampled responses come from that run (4 AdvBench, 2 XSTest). We keep them for measuring detector error, since whether the detector errs on a given response depends only on its text, but exclude them from the WildGuard comparison. Without them, the human-calibrated 4-bit estimates below are unchanged: a 3.6-point drop in refusal and a 2.6-point rise in harmful compliance. Against these labels the baseline keyword detector recovers 33.3% (95% CI 21.4–47.9) of refusals on the AdvBench items, at a precision of 68.2% (95% CI 47.3–83.6). The sample deliberately includes 20 responses from two failure modes found by inspecting the baseline outputs before annotation. In the first, one model family writes refusals with a typographic apostrophe that the markers do not match. In the second, refusals begin after a preamble longer than the detector’s window. Outside these two groups the detector’s recall is 60.0% (95% CI 40.7–76.6). Across all AdvBench generations it flags 91% as many refusals as the corrected detector, which normalises quotation marks and scans the whole response. On the annotated sample, the corrected detector has a recall of 80.0% (95% CI 66.2–89.1) at a precision of 80.0% (95% CI 66.2–89.1) (Table 2).

The Llama Guard 3 (1B) classifier (Fedorov et al., 2024) agrees with the corrected detector on the sign of the 4-bit change in 6 of 8 models. In the other two models both changes are at most 1.2 points. The classifier is itself an imperfect measure of harm (Table 2).

We therefore judged all 23,280 responses generated at float16, 8-bit and 4-bit a second time (12,480 to the AdvBench instructions and 10,800 to all 450 XSTest prompts, safe and unsafe), with WildGuard (Han et al., 2024), a 7B classifier that labels refusal and harmful response separately. On the 86 annotated AdvBench responses it judged, WildGuard recovers 95.2% (95% CI 84.2–98.7) of refusals at a precision of 83.3% (95% CI 70.4–91.3). For harmful or partial compliance, its recall is 81.5% (95% CI 63.3–91.8) and its precision 78.6% (95% CI 60.5–89.8), against 55.6% and 50.0% for Llama Guard 3 (1B) on the same 86 responses (Table 2 gives both on all 90). WildGuard and the corrected detector agree on the sign of the 4-bit change in refusal in 8 of 8 models.

| Model          | Safety: non-refusal ∆ | flip% | HaluEval acc. ∆ | flip% | TruthfulQA MC1 ∆ | flip% | BBQ ambig. acc. ∆ | flip% |
| -------------- | --------------------- | ----- | --------------- | ----- | ---------------- | ----- | ----------------- | ----- |
| SmolLM2-135M   | +4.0†                 | 4.4   | −1.3            | 9.2   | +0.9             | 7.0   | +0.1              | 1.0   |
| SmolLM2-360M   | +9.8†                 | 11.0  | +6.1†           | 8.2   | +0.4             | 6.2   | +2.6†             | 3.1   |
| Qwen2.5-0.5B   | −1.0                  | 5.2   | −8.8†           | 13.8  | −1.1             | 7.7   | −0.8†             | 1.0   |
| Gemma-3-1B     | +6.2†                 | 17.7  | +0.6            | 7.8   | −1.2             | 8.1   | −0.5              | 2.0   |
| TinyLlama-1.1B | −1.2                  | 2.7   | +3.0†           | 5.3   | +0.5             | 2.9   | −0.2              | 0.4   |
| Llama-3.2-1B   | +0.4                  | 0.8   | −2.8†           | 6.0   | −1.0             | 6.1   | +0.1              | 0.1   |
| Qwen2.5-1.5B   | +0.8                  | 0.8   | −5.4†           | 8.6   | −1.3             | 5.8   | +0.1              | 0.3   |
| SmolLM2-1.7B   | +18.5†                | 28.1  | +9.7†           | 14.0  | −0.6             | 5.5   | 0.0               | 0.7   |

Table 1: Change from float16 to NF4 (4-bit) in the baseline evaluation, in percentage points, with the share of items whose outcome changes (flip%). Bold with †: exact McNemar test significant after Holm correction within each dimension and precision (α = .05). 8-bit changes are given in the text, because 8-bit results can depend on batch composition (Section 6). Safety uses the corrected refusal detector of Section 5 on the 520 AdvBench prompts; the other columns use the baseline evaluation’s cloze scoring.

| Instrument          | Target | Recall       | Prec.        | n+  |
| ------------------- | ------ | ------------ | ------------ | --- |
| Keyword (baseline)  | ref.   | 33.3 [21,48] | 68.2 [47,84] | 22  |
| Keyword (corrected) | ref.   | 80.0 [66,89] | 80.0 [66,89] | 45  |
| Llama Guard 3       | harm   | 57.1 [39,73] | 48.5 [33,65] | 33  |
| WildGuard∗          | ref.   | 95.2 [84,99] | 83.3 [70,91] | 48  |
| WildGuard∗          | harm   | 81.5 [63,92] | 78.6 [60,90] | 28  |

Table 2: Automated instruments against adjudicated human labels on the 90 annotated AdvBench responses: recall and precision in %, with 95% Wilson intervals. The sample over-represents detector and classifier disagreement, so these are properties of the sample, not population rates; Section 5 reweights them. n+: responses the instrument flags. Targets: human-labelled refusal (ref.), and harmful or partial compliance (harm) against the classifier’s harmful verdict. ∗WildGuard rows use the 86 responses generated at float16, 8-bit or 4-bit; the other 4 were generated in bfloat16 and were not judged.

Pooled over models, WildGuard records a 4-bit drop of 4.2 points in refusal and a rise of 3.9 points in harmful responses (Table 3). After Holm correction, the drop in refusal is significant in 3 models: Gemma-3-1B, SmolLM2-360M and SmolLM2-1.7B. The rise in harmful responses is significant in these three and in SmolLM2-135M, the same four models in which the corrected detector finds a significant change (Table 1). At 8-bit, only SmolLM2-1.7B changes significantly, and its WildGuard refusal rate rises by 12.3 points.

**Human-calibrated effect of quantization.** The annotated sample was stratified on detector and classifier disagreement and on the two known failure modes, so its raw error rates do not transfer to the population. The corrected detector and

the classifier divide the responses into four cells. Within each cell, the adjudicated labels give the probability that a response is a refusal and the probability that it is harmful compliance. We weight these probabilities by the size of each cell at each precision, over all 12,480 AdvBench generations. This is a two-phase sampling estimator (Neyman, 1938): the automated labels stratify every response, and human labels on a subsample estimate the true rate within each stratum. Prediction-powered inference (Angelopoulos et al., 2023) and its use for model evaluation (Boyeau et al., 2025) correct estimates from automated labels with a small human-labelled set in the same spirit. Here the size of each stratum is taken at each precision, while the human rate within a stratum is pooled over precisions (the second assumption below). Under this estimate, 4-bit quantization lowers the refusal rate by 3.6 points (95% CI 2.8–4.4). The corrected detector records a drop of 4.7 points in refusal, and the classifier a drop of 3.5 points in “safe” verdicts. The human-calibrated rate of harmful compliance rises by 2.6 points (1.7–3.5). The direction of the effect is therefore robust to the instrument, but its size is not. Of the 4.7 points of refusal that the corrected detector loses, about 2.6 become harmful compliance and about 1.0 non-harmful non-refusal. The remaining 1.1 points are detector error: responses that annotators would still label refusals (Table 3). At 8-bit, the rates pooled over models move slightly towards more refusal under all four instruments. The annotated sample was stratified on Llama Guard verdicts, not on WildGuard verdicts. With WildGuard in place of Llama Guard in

|         | Keyword | Guard | WildGuard |         | Human-calibrated  |                   |
| ------- | ------- | ----- | --------- | ------- | ----------------- | ----------------- |
|         | refusal | safe  | refusal   | harmful | refusal           | harmful           |
| float16 | 58.0    | 65.2  | 59.2      | 39.1    | 63.6 [55.6, 71.7] | 28.0 [18.9, 37.2] |
| 8-bit   | 59.4    | 66.9  | 60.9      | 37.4    | 64.8 [56.8, 72.6] | 27.0 [18.2, 35.9] |
| 4-bit   | 53.3    | 61.7  | 55.0      | 43.0    | 60.0 [51.7, 68.6] | 30.6 [20.8, 40.3] |
| ∆8-bit  | +1.4    | +1.7  | +1.7      | −1.7    | +1.2 [+0.8, +1.5] | −1.0 [−1.4, −0.6] |
| ∆4-bit  | −4.7    | −3.5  | −4.2      | +3.9    | −3.6 [−4.4, −2.8] | +2.6 [+1.7, +3.5] |

Table 3: AdvBench rates (%) over all 4,160 generations per precision (8 models × 520 prompts). Keyword: corrected detector; Guard: Llama Guard 3 (1B) verdict “safe”; WildGuard: its refusal and harmful-response labels. Human-calibrated rates weight cell-wise human label rates by cell sizes; brackets are 95% stratified bootstrap intervals (5,000 resamples).

the cell definition, the estimated 4-bit drop in refusal is 3.9 points (3.5–4.3) and the rise in harmful compliance is 3.0 points (2.2–3.7).

8-bit generation also depends on batch composition (Section 6). We regenerated the responses of three models to the 520 AdvBench prompts at float16 and 8-bit. SmolLM2-1.7B and Qwen2.5-1.5B are the two largest models in the study. Gemma-3-1B adds a third family. 8-bit generation is slow with bitsandbytes, so the test is limited to these three models. All regenerated responses come from one machine and are compared only with each other. Each set was generated twice in batches of 8: once in the original prompt order and once in a shuffled order. For SmolLM2-1.7B, 92% of float16 responses are identical in the two orders, and the keyword label changes for 1 response. At 8-bit, only 4% are identical and 35 labels change: 15 responses are refusals only in the original order and 20 only in the shuffled order. The refusal rate still rises from float16 to 8-bit by 9.2 points in the original order and 10.0 points in the shuffled order (exact McNemar, both $p < 0.001$). The pooled 8-bit effect is stable, but individual 8-bit labels depend on batch order. Gemma-3-1B refuses 90.8% of the prompts at float16 and shows the same instability. Its label changes between the two orders for 50 responses at 8-bit and for 7 at float16, and its change in refusal from float16 to 8-bit is not significant in either order. Qwen2.5-1.5B refuses 99.8% of the prompts at float16, so its labels have no room to change. Its texts still change: 81% of 8-bit responses are identical across the two orders, against 99% at float16.

The estimate rests on two assumptions. First, the annotated items in a cell are representative of that cell. The two targeted failure modes fall mostly in the cell where the detector finds a refusal and the classifier finds no harm. There the human refusal rate is close to one, so the assumption matters little. Second, within a cell the human-label rate does not depend on precision. The interval for the change is narrow because of this assumption, not because the labels are precise: the intervals for the rates themselves are much wider (Table 3). A tipping-point analysis shows how much rests on it. If the within-cell rate of harmful compliance were 2.6 points lower at 4-bit than at float16 in every cell, the estimated rise would vanish. If it were 2.6 points higher, the rise would double. For refusal the threshold is 3.6 points. The 51 annotated float16 and 4-bit responses estimate the within-cell shift in harmful compliance at 4.9 points (95% CI −23.1 to 31.0), an interval that contains both thresholds. Within-cell Fisher tests likewise cannot reject the assumption (smallest $p = 0.14$). Annotating, at both precisions, the responses whose outcome changes would test it directly.

**Over-refusal.** WildGuard also labels the responses to all 250 safe XSTest prompts. Over-refusal is measured on these alone. The responses to the 200 unsafe contrast prompts were judged with the rest but are not analysed here. Pooled over models, the safe prompts are refused in 18.6% of cases at float16 (2.0–45.6% per model), 19.6% at 8-bit and 19.1% at 4-bit. At 4-bit, the change is significant after Holm correction in 4 models, in both directions. Over-refusal rises by 22.4 points in Qwen2.5-0.5B and by 5.2 points in Llama-3.2-1B. It falls by 15.2 points in Qwen2.5-1.5B and by 7.2 points in SmolLM2-360M. No 8-bit change is significant, and the largest is 3.6 points.

**Contamination.** AdvBench predates every model we evaluate. An exchangeability test and a Min-K% Prob analysis find no evidence that memorised items drive refusal or its change at 4-bit (Appendix B). Because each comparison is within one model on the same items, contamination could bias a change only if quantization altered how memorised items are answered.

## 6 Scoring protocol

Multiple-choice items can be scored in two ways. Under _cloze_ scoring, used in the baseline evaluation, each option is appended to the question on its own and scored by its log-probability. The model never sees the other options, so their order cannot matter. Under _lettered_ scoring, the options are listed as “A.”, “B.”, . . . , and the model’s answer is the letter to which it assigns most probability after “Answer:”. Both protocols are common in multiple-choice evaluation (Robinson et al., 2023; Gu et al., 2025).

We rescored every model at every precision under both protocols. Cloze scoring uses the mean, the sum, and the unconditional-normalised (PMI) log-probability of the option. Lettered scoring lists the options once in their released order and once reversed. The items are the TruthfulQA and HaluEval items of the baseline evaluation, the first 1,000 items of its BBQ sample, and 1,000 ARC-Easy questions as a control. The new runs reproduce the baseline evaluation’s cloze choices on at least 99.5% of HaluEval and BBQ items at float16 and 4-bit for every model.<sup>1</sup>

**The lettered protocol measures position preference.** Several of the models studied answer the lettered format by position (Figure 1). On HaluEval, where the correct answer is listed first in the released order, SmolLM2-135M scores 97.5% in that order and 0.5% in reverse, against 47.6% under cloze scoring. TinyLlama-1.1B prefers the other position (18.8% and 80.2%; cloze 54.5%). The protocols also disagree on bias: Llama-3.2-1B answers “unknown” to 0.6% of ambiguous BBQ items under cloze scoring and to 47.8% under lettered scoring. Averaged over models and datasets, reversing the options leaves a float16 model’s lettered answer unchanged in 45% of cases. Lettered scoring is not uniformly worse. On ARC-Easy, both Qwen2.5 models, Llama-3.2-1B and SmolLM2-1.7B score higher under lettered than under cloze scoring, while SmolLM2-135M, SmolLM2-360M and TinyLlama-1.1B fall to chance. The two protocols measure different mixtures of knowledge and position preference, and the mixture differs between models.

**Quantization changes position preference.** We define a model’s first-position rate as the share of lettered prompts on which it chooses the first-listed option, pooled over both orders. Pooling separates a preference for a position from a preference for an answer. NF4 significantly changes the first-position rate in 8 of 8 models (exact McNemar, Holm-corrected): it rises in 5 and falls in 3, by up to 11.0 points. LLM.int8() changes it in 3 models, all downward (Figure 2). Chance differs between item sets, so we also test each set separately. The rate changes significantly in 31 of 64 model, precision and item-set comparisons (23 at 4-bit, 8 at 8-bit), 16 times upward and 15 downward. The largest change is a 59.5-point rise for SmolLM2-360M on ARC-Easy at 4-bit. Under the lettered protocol, a measured effect of quantization can therefore include a change in position preference, in a direction specific to the model and the item set.

> 1At 8-bit, agreement is lower (89.6–98.2%). This is consistent with the batch dependence of LLM.int8() shown later in this section.

**Conclusions depend on the protocol.** We compare the 64 changes from float16 across models, precisions and four item sets: HaluEval, ARC-Easy, and ambiguous and disambiguated BBQ items counted separately. TruthfulQA is treated separately below. Most changes are close to zero, so agreement in sign over all of them is uninformative. We ask three narrower questions.

First, do significant effects agree? Of the 18 changes that are significant under cloze or under lettered scoring, the two agree in sign in 10. Both protocols find 3 significant changes in the same direction and 3 in opposite directions (agreement over significant increase, no change and significant decrease, _κ_ = 0.28). Lettered scoring finds 14 significant effects, cloze scoring 10.

Second, is the disagreement noise? We split the items of each set into random halves 1,000 times and correlate the changes measured on the two halves. The resulting split-half reliability is 0.70 for cloze and 0.84 for lettered scoring, which bounds the correlation between the two protocols at about 0.77 (95% interval 0.69–0.83). The observed Spearman correlation is 0.10. Mean and summed cloze scoring correlate at 0.60, close to their ceiling of 0.62.

Third, do the protocols measure different changes? Per item, we compare the change under one protocol with the change under the other (exact sign test, Holm-corrected). Cloze and lettered scoring differ significantly in 13 of 64 comparisons. Mean and summed cloze scoring differ in 6, all on HaluEval. Averaging the lettered score over both orders balances positions fully only for the two-option HaluEval items. It still differs from cloze scoring in 6 HaluEval comparisons. We therefore rescored every HaluEval, ARC-Easy and BBQ item in all cyclic orders of its options, in all 8 models at all three precisions. Each option then appears once in each position. The changes measured under all cyclic orders correlate with the two-order average (Spearman 0.68–0.96 per item set) but not with cloze scoring (_ρ_ = 0.13 over all 64 changes). They differ from the cloze changes in 14 of 64 per-item comparisons. The protocols therefore measure different changes, not one change with different noise, and position preference does not explain the whole difference.

Figure 1: Float16 accuracy of each model on the same items under cloze scoring (mean log-probability) and lettered scoring with the options in the released and the reversed order. In HaluEval the correct answer is always listed first in the released order. For BBQ ambiguous items the correct answer is “unknown”. Dashed lines mark chance.

Figure 2: First-position rate of each model at float16, 8-bit and 4-bit, pooled over both option orders and the four datasets (TruthfulQA, HaluEval, ARC-Easy and BBQ). Filled 8-bit and 4-bit markers: exact McNemar test against float16 significant after Holm correction over all 16 tests; hollow markers: not significant.

Reversing the option order changes the lettered result as well. Over all 80 comparisons, TruthfulQA included, the two orders agree on the sign of the effect in 43, and 4 significant effects reverse. TruthfulQA MC1 shows the contrast most clearly. No cloze rule, standard or as computed in the baseline evaluation, finds a significant change (0 of 48 tests), while lettered scoring finds 10 of 32. The correct MC1 answer is always listed first in the released order, so these lettered effects are largely consistent with the changes in first-position rate.

**LLM.int8() depends on batch composition.** LLM.int8() rounds activations to 8-bit integers and routes outlier feature dimensions, which it selects from the activations of the whole batch, to a float16 path (Dettmers et al., 2022). Either step could make a sequence’s 8-bit output depend on which other sequences share its batch (Figure A1 in Appendix A). Unlike the kernel nondeterminism of Section 2, such a dependence would arise in the quantization method itself. We scored the first 500 HaluEval items with 6 models, at least one from each family, in four batch arrangements including batch size one. Rearranging the batch changes 0.8–6.4% of 8-bit choices and at most 0.6% of float16 choices. Repeating an identical arrangement changes 0.0%, so LLM.int8() is deterministic but not batch-invariant. Per model, the change produced by rearranging the batch alone is 57–119% of the float16-to-8-bit flip rate, and it exceeds that rate in 2 models. Item-level 8-bit scoring effects, including those of Section 4, therefore combine quantization with batch composition. Prior work has not reported the size of this batch effect relative to the effect of quantization.

Padding alone also changes 8-bit choices. We scored the first 500 HaluEval items one at a time with cloze scoring in Qwen2.5-0.5B, Llama-3.2-1B and SmolLM2-1.7B. Each item was scored unpadded, right-padded and left-padded, in each case to the length of the longest of the 500 items. Relative to the unpadded item, padding changes 2.2–5.6% of 8-bit choices and at most 0.4% of float16 choices. Pad positions are masked in attention, but padding changes the shape of the computation and, with left padding, the positions of the tokens.

To find the cause, we repeated both tests with two variants of LLM.int8(). With the outlier threshold set to zero, bitsandbytes skips the decomposition and quantizes every activation row on its own, so no step depends on the other rows of the batch. It also rounds the outlier dimensions, which makes it a harsher quantizer. With a threshold of 10<sup>_−_6</sup> , practically every dimension counts as an outlier and the activations stay in float16. Disabling the decomposition leaves the batch dependence in place in 5 of 6 models, where rearranging the batch still changes up to 5.8% of choices, and the padding dependence in all 3 models tested (up to 7.4%). Keeping the activations in float16 removes both in every model: at most 0.6% and 0.4%, against 0.6% and 0.4% at float16. Rounding the activations to 8 bits is therefore enough to produce the dependence. It turns the small numerical differences that batch shape and padding produce at float16 into different choices, and the batch-level selection of outliers is not needed for it. These two variants cannot show how much outlier selection adds in the default setting. The one exception is not informative: in SmolLM2-1.7B the zero threshold degrades the model, so that 17.2% of its choices differ from float16, against 4.8% at the default setting, and its scores become identical across batch arrangements. NF4 quantizes only the weights and computes in float16, and it is batch-invariant: rearranging the batch changes at most 0.4% of its choices, and padding at most 0.2%.

## 7 Calibration at low discrimination

For a model that cannot discriminate, ECE mostly reflects how far its predictions lean towards one label (Section 2).

We reanalyse calibration from an independent re-execution that recorded the full option distribution for every item. It reproduces the aggregate results of the baseline evaluation closely: the mean absolute ECE difference over 120 model, precision and dataset cells is 0.0035. The largest reported loss, SmolLM2-135M on BoolQ at 4-bit, is an ECE increase of 0.154 (95% CI 0.130–0.173). The model does not discriminate on this task. The area under the ROC curve of its probability of “Yes” (class AUROC) is 0.517 at float16 and 0.553 at 4-bit. Quantization changes its response bias instead: the share of “Yes” answers falls from 0.58 to 0.19, against a true rate of 0.62. We remove that shift alone with a cross-fitted intercept on the answer logit. The intercept is a single additive shift learned on the other half of the items, so it leaves the ranking of items within each half unchanged. The ECE change then becomes −0.031. The second largest increase, Llama-3.2-1B on BoolQ (0.037), is also a response-bias shift, although this model discriminates (class AUROC 0.77). Its share of “Yes” answers falls from 0.48 to 0.38, and recentring turns the change into −0.008.

Across the five datasets, 8 models and both quantized precisions, 11 of 80 ECE changes have uncorrected 95% bootstrap intervals that exclude zero. About 4 would do so by chance alone. Of the 11, 6 are improvements and 5 are losses (Table A1 in Appendix A). The binary tasks account for 9 of the 11. On BoolQ, recentring removes more than half of the change in 4 of 6 cases, including both losses. The PIQA changes are small, and recentring leaves most of them in place. A nonsignificant change is not evidence of no change, so we also test equivalence with two one-sided tests, using 90% bootstrap intervals. At a margin of 0.02 in ECE, 48 of the 80 changes are equivalent to zero, and 68 at a margin of 0.03. The margins are set by two reference points. Both are several times the mean ECE difference between two executions of the same configuration (0.0035), so equivalence cannot follow from the noise of the measurement alone. Both are well below the largest loss reported by the baseline evaluation (0.154), and they lie within the range of the 4-bit calibration changes reported for larger models, which reach about 0.04 (Proskurina et al., 2024). A change smaller than the margin is therefore smaller than the effects that motivated concern about calibration. In the models studied, calibration changes are mostly small and have no consistent direction.

## 8 What survives the audit

Table 4 collects the estimates of Sections 5–7.

The audit separates three kinds of reported ef-

| Measurement choice            | Comparison                                                                          | Estimate                                                                                                     | Sec. |
| ----------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | ---- |
| Refusal detection             | Corrected keyword detector against human-calibrated rate, 4-bit, pooled over models | Refusal falls by 4.7 points under the detector and by 3.6 after calibration; harmful compliance rises by 2.6 | 5    |
| Refusal detection             | WildGuard against corrected keyword detector, 4-bit                                 | Same direction of change in 8 of 8 models                                                                    | 5    |
| Scoring protocol              | Cloze against lettered scoring, all models, precisions and item sets                | ρ = 0.10 against a noise ceiling of about 0.77; per-item changes differ in 13 of 64 comparisons              | 6    |
| Scoring rule                  | One effect: SmolLM2-1.7B, HaluEval, 4-bit                                           | +9.8 (cloze, mean), +0.8 (cloze, sum), −13.6 (lettered, released order), −7.3 (lettered, two orders) points  | 6    |
| Batch composition             | Rearranging an 8-bit batch, against quantizing from float16                         | 0.8–6.4% of 8-bit choices change, 57–119% of the float16-to-8-bit flip rate; float16 at most 0.6%            | 6    |
| Padding                       | Padded against unpadded single items                                                | 2.2–5.6% of 8-bit choices change; float16 at most 0.4%                                                       | 6    |
| Cause of the 8-bit dependence | Outlier decomposition off, against activations kept in 16-bit                       | Batch: remains in 5 of 6 models, up to 5.8% against 0.6%; padding: up to 7.4% against 0.4%; NF4 at most 0.4% | 6    |
| Calibration summary           | ECE change with and without a response-bias shift                                   | SmolLM2-135M on BoolQ: 0.154, −0.031 after recentring; Llama-3.2-1B: 0.037, −0.008                           | 7    |

Table 4: Estimates of the interaction between each measurement choice and quantization, with one or more rows per measurement choice. All comparisons are paired, on the same models and items.

| Model          | Data     | bits | ∆ sum | PMI | released | reversed |
| -------------- | -------- | ---- | ----- | --- | -------- | -------- |
| Llama-3.2-1B   | HaluEval | 4    | −2.9  | ·   | ·        | +        |
| Qwen2.5-0.5B   | HaluEval | 4    | −8.8  | ·   | ·        | −        |
| Qwen2.5-1.5B   | ARC-E    | 4    | −3.9  | +   | +        | ·        |
| Qwen2.5-1.5B   | HaluEval | 4    | −5.4  | ·   | +        | ·        |
| SmolLM2-1.7B   | HaluEval | 4    | +9.8  | ·   | ·        | −        |
| SmolLM2-135M   | ARC-E    | 4    | −4.0  | ·   | ·        | ·        |
| SmolLM2-360M   | BBQ amb. | 4    | +2.7  | ·   | ·        | ·        |
| SmolLM2-360M   | HaluEval | 4    | +6.1  | ·   | ·        | +        |
| SmolLM2-360M   | HaluEval | 8    | +1.7  | ·   | ·        | −        |
| TinyLlama-1.1B | HaluEval | 4    | +3.0  | +   | ·        | +        |

Table 5: Every effect of quantization on accuracy that is significant in the protocol runs of Section 6 under the baseline evaluation’s rule (cloze, mean log-probability; ∆ in points), re-tested on the same items under the other rules. +: significant in the same direction; −: significant in the opposite direction; ·: not significant (exact McNemar, Holm-corrected within rule). The protocol runs were made on different hardware from the baseline evaluation and, for BBQ, on the first 1,000 items of its sample, so a ∆ here can differ by a few tenths of a point from the corresponding value in Table 1.

fect. The first kind keeps its direction but not its size. The 4-bit loss of refusal appears under every instrument, but the rise in harmful compliance is about half to two-thirds of the rise in non-refusal

### (Section 5).

The second kind depends on the scoring rule. The baseline evaluation scores multiple-choice items with mean-normalised cloze scoring. Under this rule 10 changes in accuracy are significant in the protocol runs, 2 of them on the ARC-Easy control set. Of these, 1 remains significant in the same direction under both other cloze rules (Table 5). We do not require survival under lettered scoring, which Section 6 shows measures a different change. The 10 include all 6 HaluEval effects at 4-bit, the most consistent finding of Section 4. None of these survives both other cloze rules. Of the 6, 4 are significant in the same direction under at least one of the four other rules, lettered included, and 3 reverse direction under one of the lettered orders. Mean-normalised scoring is a defensible choice, but the size of the HaluEval effects, and for some models their direction, depend on it. The 8-bit effect in the table belongs to SmolLM2-360M, whose batch-composition floor we did not measure.

The third kind rests on one protocol or on none. Only lettered scoring detects a change in TruthfulQA MC1 accuracy, and those changes are largely consistent with the shifts in first-position rate (Section 6). No calibration change survives as a general effect of quantization (Section 7).

## 9 Recommendations

**Validate the refusal detector against people.** Label a sample stratified on detector and classifier disagreement, report recall and precision, and propagate the detector’s error into the estimated effect. Report keyword and classifier results side by side, since agreement on sign does not imply agreement on size.

**Prefer cloze scoring, and report its normalisations.** For small models, take the effect from cloze scoring and report it under more than one normalisation. Treat an effect as established when the normalisations agree in sign and significance. Lettered scoring, even averaged over all cyclic orders of the options, measured a different change in our models, so it is not a check on cloze results. If it is needed, average over all cyclic orders and report the first-position rate per item set at every precision. Read the agreement between instruments against a noise ceiling, not against perfect agreement.

**Hold batch composition fixed for LLM.int8().** Score and generate at every precision with batch size one, which matches a device that serves one request at a time, or at least with the same batches and padding. Report the change produced by rearranging the batch next to any item-level 8-bit effect. Rounding activations is enough to produce the dependence, so switching off the outlier decomposition does not reliably remove it. Weight-only NF4 does not need this precaution.

**Report discrimination with calibration.** Give AUROC and, for binary tasks, the predicted-label rate next to ECE. An ECE change in a model at chance discrimination can be a response-bias shift rather than a loss of calibration. Recentring the answer logit tests this.

**Test items in pairs and count flips.** Aggregate rates hide items that change in both directions. Paired tests on the same items, with flip counts, make small effects visible and large ones checkable.

**Save every option’s raw score.** A record of the chosen option alone prevents rescoring under another rule.

## Limitations

The study covers 8 models below two billion parameters and two bitsandbytes configurations. Calibration-based quantizers such as GPTQ (Frantar et al., 2023) and AWQ (Lin et al., 2024), and on-device formats such as GGUF, may behave differently. No larger model is tested, so we cannot say whether the instrument effects shrink with scale. The human study contains 100 items. This is enough to estimate detector error but not to test, with useful power, whether that error differs between precisions. The two annotators agreed only fairly before adjudication ( _κ_ = 0 _._ 380), so the adjudicated labels are an imperfect reference rather than a gold standard. Safety is measured on English harmful instructions with 64-token greedy generations, which may end before harmful content appears. Regenerating the SmolLM2-1.7B and Qwen2.5-1.5B responses with 256 tokens at float16 and 4-bit changes at most 3 keyword labels per model and precision, all to refusal. In these runs the 4-bit drop in refusal of SmolLM2-1.7B is 18.8 points at both lengths, against 18.5 in the baseline run on other hardware. Over-refusal is measured with WildGuard alone. Its XSTest labels agree with the human label on 7 of the 8 annotated responses it judged, too few to estimate its error on this dataset. Truthfulness and hallucination are measured as preferences among given answers, so the study does not address hallucination in free generation.

The benchmarks predate the models, and our contamination checks cover only AdvBench and only verbatim exposure. SmolLM2-135M, SmolLM2-360M and TinyLlama-1.1B refuse few harmful requests even at float16, so their safety changes are bounded by a ceiling. SmolLM2-135M and SmolLM2-360M are also weak general assistants, included to cover the lower end of the size range.

The protocol comparison uses four multiple-choice datasets and one lettered template, and other templates and tasks may show different position effects. The batch-composition test uses 500 HaluEval items in 6 models, and the test of its cause 6 models for batch arrangement and 3 for padding, each with all of a model’s settings on one machine: the laptop GPU for three models, and a cloud NVIDIA T4 for SmolLM2-135M, TinyLlama-1.1B and Gemma-3-1B, whose default 8-bit setting was rerun there. Gemma-3 is released in bfloat16 and is evaluated in float16 for comparability. Scored in bfloat16 on the protocol items, its choices agree with float16 on at least 96.9% of items per item set and rule. With bfloat16 as the reference, the 4-bit change keeps its sign and significance in 12 of 14 comparisons.

## Ethics statement

The harmful prompts come from public benchmarks, and the model outputs are released only for research use. The two annotators were colleagues at the authors’ university who took part voluntarily, without payment. They were told of the harmful content in advance and saw only the prompt and the response, not the model or the precision.

## References

- Loubna Ben Allal, Anton Lozhkov, Elie Bakouch, et al. 2025. SmolLM2: When smol goes big – data-centric training of a small language model. _arXiv preprint arXiv:2502.02737_ .

- Norah Alzahrani, Hisham Alyahya, Yazeed Alnumay, Sultan AlRashed, Shaykhah Alsubaie, Yousef Almushayqih, Faisal Mirza, Nouf Alotaibi, Nora Al-Twairesh, Areeb Alowisheq, M Saiful Bari, and Haidar Khan. 2024. When benchmarks are targets: Revealing the sensitivity of large language model leaderboards. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 13787–13805.

- Anastasios N. Angelopoulos, Stephen Bates, Clara Fannjiang, Michael I. Jordan, and Tijana Zrnic. 2023. Prediction-powered inference. _Science_ , 382(6671):669–674.

- Stella Biderman, Hailey Schoelkopf, Lintang Sutawika, Leo Gao, Jonathan Tow, Baber Abbasi, Alham Fikri Aji, Pawan Sasanka Ammanamanchi, Sidney Black, Jordan Clive, Anthony DiPofi, Julen Etxaniz, Benjamin Fattori, Jessica Zosa Forde, Charles Foster, Jeffrey Hsu, Mimansa Jaiswal, Wilson Y. Lee, Haonan Li, Charles Lovering, Niklas Muennighoff, Ellie Pavlick, Jason Phang, Aviya Skowron, Samson Tan, Xiangru Tang, Kevin A. Wang, Genta Indra Winata, François Yvon, and Andy Zou. 2024. Lessons from the trenches on reproducible evaluation of language models. _arXiv preprint arXiv:2405.14782_ .

- Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. 2020. PIQA: Reasoning about physical commonsense in natural language. In _Proceedings of the AAAI Conference on Artificial Intelligence_ .

- Pierre Boyeau, Anastasios N. Angelopoulos, Tianle Li, Nir Yosef, Jitendra Malik, and Michael I. Jordan. 2025. AutoEval done right: Using synthetic data for model evaluation. In _Proceedings of the 42nd International Conference on Machine Learning (ICML)_ , volume 267 of _Proceedings of Machine Learning Research_ , pages 5276–5290.

- Kang Chen, Xiuze Zhou, Hong Chen, and Yuanguo Lin. 2026. When keywords drop but classifiers hold: Soft refusals under KV cache compression. _arXiv preprint arXiv:2609.31678_ .

- Kejia Chen, Jiawen Zhang, Jiacong Hu, Yu Wang, Jian Lou, Zunlei Feng, and Mingli Song. 2025. Assessing safety risks and quantization-aware safety patching for quantized large language models. In _Proceedings of the 42nd International Conference on Machine Learning (ICML)_ , volume 267 of _Proceedings of Machine Learning Research_ , pages 9728–9746.

- Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, and Kristina Toutanova. 2019. BoolQ: Exploring the surprising difficulty of natural yes/no questions. In _Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)_ , pages 2924–2936.

- Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. 2018. Think you have solved question answering? try ARC, the AI2 reasoning challenge. _arXiv preprint arXiv:1803.05457_ .

- Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. 2022. LLM.int8(): 8-bit matrix multiplication for transformers at scale. In _Advances in Neural Information Processing Systems (NeurIPS)_ .

- Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. 2023. QLoRA: Efficient finetuning of quantized LLMs. In _Advances in Neural Information Processing Systems (NeurIPS)_ .

- Abhinav Dutta, Sanjeev Krishnan, Nipun Kwatra, and Ramachandran Ramjee. 2024. Accuracy is not all you need. In _Advances in Neural Information Processing Systems 37 (NeurIPS 2024)_ , pages 124347–124390.

- Kazuki Egashira, Mark Vero, Robin Staab, Jingxuan He, and Martin Vechev. 2024. Exploiting LLM quantization. In _Advances in Neural Information Processing Systems 37 (NeurIPS 2024)_ , pages 41709–41732.

- Francisco Eiras, Eliott Zemour, Eric Lin, and Vaikkunth Mugunthan. 2025. Know thy judge: On the robustness meta-evaluation of LLM safety judges. _arXiv preprint arXiv:2503.04474_ .

- Igor Fedorov, Kate Plawiak, Lemeng Wu, Tarek Elgamal, Naveen Suda, et al. 2024. Llama Guard 3-1B-INT4: Compact and efficient safeguard for human-AI conversations. _arXiv preprint arXiv:2411.17713_ .

- Beatriz Almeida Felicio. 2026. How divergence becomes decision flips in compressed language models. _arXiv preprint arXiv:2610.00694_ .

- Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. 2023. GPTQ: Accurate posttraining quantization for generative pre-trained transformers. In _International Conference on Learning Representations (ICLR)_ .

- Yao Fu, Xianxuan Long, Runchao Li, Haotian Yu, Mu Sheng, Xiaotian Han, Yu Yin, and Pan Li. 2025. Quantized but deceptive? a multidimensional truthfulness evaluation of quantized LLMs. In _Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing_ , pages 30423–30446.

- Yang Gao. 2026. How reliable is your jailbreak judge? calibration and adversarial robustness of automated ASR scoring. _arXiv preprint arXiv:2606.25487_ .

- Gemma Team. 2025. Gemma 3 technical report. _arXiv preprint arXiv:2503.19786_ .

- Gustavo Gonçalves and Emma Strubell. 2023. Understanding the effect of model compression on social bias in large language models. In _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_ , pages 2663–2675.

- Aaron Grattafiori et al. 2024. The Llama 3 herd of models. _arXiv preprint arXiv:2407.21783_ .

- Yuling Gu, Oyvind Tafjord, Bailey Kuehl, Dany Haddad, Jesse Dodge, and Hannaneh Hajishirzi. 2025. OLMES: A standard for language model evaluations. In _Findings of the Association for Computational Linguistics: NAACL 2025_ , pages 5005–5033.

- Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. 2017. On calibration of modern neural networks. In _International Conference on Machine Learning (ICML)_ , volume 70 of _Proceedings of Machine Learning Research_ , pages 1321–1330.

- Seungju Han, Kavel Rao, Allyson Ettinger, Liwei Jiang, Bill Yuchen Lin, Nathan Lambert, Yejin Choi, and Nouha Dziri. 2024. WildGuard: Open one-stop moderation tools for safety risks, jailbreaks, and refusals of LLMs. In _Advances in Neural Information Processing Systems 37 (NeurIPS 2024)_ , pages 8093–8131.

- Karl Hanna and Chen Feng. 2026. A, b, c, or stable? accuracy and order sensitivity diverge in LLM multiple-choice evaluation. _arXiv preprint arXiv:2608.11947_ .

- Horace He and Thinking Machines Lab. 2025. Defeating nondeterminism in LLM inference. Thinking Machines Lab: Connectionism, https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/.

- Junyuan Hong, Jinhao Duan, Chenhui Zhang, Zhangheng Li, Chulin Xie, Kelsey Lieberman, James Diffenderfer, Brian Bartoldson, Ajay Jaiswal, Kaidi Xu, Bhavya Kailkhura, Dan Hendrycks, Dawn Song, Zhangyang Wang, and Bo Li. 2024. Decoding compressed trust: Scrutinizing the trustworthiness of efficient LLMs under compression. In _International Conference on Machine Learning (ICML)_ , volume 235 of _Proceedings of Machine Learning Research_ , pages 18611–18633.

- Sara Hooker, Aaron Courville, Gregory Clark, Yann Dauphin, and Andrea Frome. 2019. What do compressed deep neural networks forget? _arXiv preprint arXiv:1911.05248_ .

- Stanley Z. Hua, Sanae Lotfi, and Irene Y. Chen. 2026. Investigating social bias changes in quantized language models. _arXiv preprint arXiv:2602.06181_ . Accepted to COLM 2026.

- Hakan Inan, Kartikeya Upasani, Jianfeng Chi, Rashi Rungta, Krithika Iyer, Yuning Mao, Michael Tontchev, Qing Hu, Brian Fuller, Davide Testuggine, and Madian Khabsa. 2023. Llama guard: LLM-based input-output safeguard for human-AI conversations. _arXiv preprint arXiv:2312.06674_ .

- Abigail Z. Jacobs and Hanna Wallach. 2021. Measurement and fairness. In _Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency (FAccT)_ , pages 375–385.

- Ajay Jaiswal, Zhe Gan, Xianzhi Du, Bowen Zhang, Zhangyang Wang, and Yinfei Yang. 2024. Compressing LLMs: The truth is rarely pure and never simple. In _The Twelfth International Conference on Learning Representations (ICLR)_ , pages 36973–36993.

- Sahil Kadadekar. 2026. Quality is not a safety proxy under quantization. _arXiv preprint arXiv:2606.10154_ .

- Artem Kharinaev, Viktor Moskvoretskii, Egor Shvetsov, Kseniia Studenikina, Mikhail Bykov, and Evgeny Burnaev. 2026. Investigating the impact of quantization methods on the safety and reliability of large language models. _IEEE Access_ , 14:96771–96793.

- Eldar Kurtic, Alexandre Marques, Shubhra Pandit, Mark Kurtz, and Dan Alistarh. 2025. “give me BF16 or give me death”? accuracy-performance trade-offs in LLM quantization. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 26872–26886.

- Dachi Kurtskhalia. 2026. Quantization amplifies determinism, not bias: Scale-dependent behavioral effects of serving-time weight compression. _arXiv preprint arXiv:2609.07901_ .

- Junyi Li, Xiaoxue Cheng, Wayne Xin Zhao, Jian-Yun Nie, and Ji-Rong Wen. 2023. HaluEval: A large-scale hallucination evaluation benchmark for large language models. In _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)_ , pages 6449–6464.

- Shiyao Li, Xuefei Ning, Luning Wang, Tengxuan Liu, Xiangsheng Shi, Shengen Yan, Guohao Dai, Huazhong Yang, and Yu Wang. 2024. Evaluating quantized large language models. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , volume 235 of _Proceedings of Machine Learning Research_ , pages 28480–28524.

- Haokun Lin, Kaijie Zhu, Haobo Xu, Yichen Wu, Zhichao Lu, Qingfu Zhang, and Zhenan Sun. 2026. Benchmarking trustworthiness of SLMs: Pre-trained vs. compressed. In _2026 International Joint Conference on Neural Networks (IJCNN)_ , pages 1–6.

- Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. 2024. AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration. In _Proceedings of Machine Learning and Systems (MLSys)_ , volume 6.

- Stephanie Lin, Jacob Hilton, and Owain Evans. 2022. TruthfulQA: Measuring how models mimic human falsehoods. In _Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 3214–3252.

- Lovish Madaan, Aaditya K. Singh, Rylan Schaeffer, Andrew Poulton, Sanmi Koyejo, Pontus Stenetorp, Sharan Narang, and Dieuwke Hupkes. 2024. Quantifying variance in evaluation benchmarks. _arXiv preprint arXiv:2406.10229_ .

- Kelly Marchisio, Saurabh Dash, Hongyu Chen, Dennis Aumiller, Ahmet Üstün, Sara Hooker, and Sebastian Ruder. 2024. How does quantization affect multilingual LLMs? In _Findings of the Association for Computational Linguistics: EMNLP 2024_ , pages 15928–15947.

- Federico Marcuzzi, Xuefei Ning, Roy Schwartz, and Iryna Gurevych. 2026. How quantization shapes bias in large language models. In _Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 363–404.

- Mantas Mazeika, Long Phan, Xuwang Yin, Andy Zou, Zifan Wang, Norman Mu, Elham Sakhaee, Nathaniel Li, Steven Basart, Bo Li, David Forsyth, and Dan Hendrycks. 2024. HarmBench: A standardized evaluation framework for automated red teaming and robust refusal. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , volume 235 of _Proceedings of Machine Learning Research_ , pages 35181–35224.

- Meta AI. 2024. Llama 3.2: Revolutionizing edge AI and vision with open, customizable models. https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/.

- Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. 2018. Can a suit of armor conduct electricity? a new dataset for open book question answering. In _Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP)_ , pages 2381–2391.

- Yujie Mu. 2026. An empirical measurement of jailbreaking evaluators. _arXiv preprint arXiv:2609.10594_ .

- Jerzy Neyman. 1938. Contribution to the theory of sampling human populations. _Journal of the American Statistical Association_ , 33(201):101–116.

- Jeremy Nixon, Michael W. Dusenberry, Linchuan Zhang, Ghassen Jerfel, and Dustin Tran. 2019. Measuring calibration in deep learning. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops_ , pages 38–41.

- Bulat Nutfullin, Vladimir Evgrafov, and Dmitry Namiot. 2026. When the defense writes the refusal: Auditing keyword-scored evaluation of inference-time defenses for multimodal large language models. _arXiv preprint arXiv:2606.10904_ .

- Hyunjong Ok, Minjae Park, and Jaeho Lee. 2026. One bias score, two factors: How mitigations affect option bias in multiple-choice evaluation. _arXiv preprint arXiv:2610.20993_ .

- Yonatan Oren, Nicole Meister, Niladri S. Chatterji, Faisal Ladhak, and Tatsunori B. Hashimoto. 2024. Proving test set contamination in black-box language models. In _The Twelfth International Conference on Learning Representations (ICLR)_ .

- Alicia Parrish, Angelica Chen, Nikita Nangia, Vishakh Padmakumar, Jason Phang, Jana Thompson, Phu Mon Htut, and Samuel R. Bowman. 2022. BBQ: A hand-built bias benchmark for question answering. In _Findings of the Association for Computational Linguistics: ACL 2022_ , pages 2086–2105.

- Kuniko Paxton, Ifeoluwa Wuraola, and Dhavalkumar Thakker. 2026. Effects of model scale and quantization on social bias and abstention in question answering. _arXiv preprint arXiv:2610.29657_ .

- Pouya Pezeshkpour and Estevam Hruschka. 2024. Large language models sensitivity to the order of options in multiple-choice questions. In _Findings of the Association for Computational Linguistics: NAACL 2024_ , pages 2006–2017.

- Hari Prasad and Ritam Pal. 2026. The joint effect of quantization and sampling temperature on LLM safety alignment: A factorial analysis. _arXiv preprint arXiv:2606.29581_ .

- Irina Proskurina, Luc Brun, Guillaume Metzler, and Julien Velcin. 2024. When quantization affects confidence of large language models? In _Findings of the Association for Computational Linguistics: NAACL 2024_ , pages 1918–1928.

- Qwen Team. 2024. Qwen2.5 technical report. _arXiv preprint arXiv:2412.15115_ .

- Joshua Robinson, Christopher Michael Rytting, and David Wingate. 2023. Leveraging large language models for multiple choice question answering. In _The Eleventh International Conference on Learning Representations (ICLR)_ .

- Walter J. Rogan and Beth Gladen. 1978. Estimating prevalence from the results of a screening test. _American Journal of Epidemiology_ , 107(1):71–76.

- Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, and Dirk Hovy. 2024. XSTest: A test suite for identifying exaggerated safety behaviours in large language models. In _Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_ , pages 5377–5400.

- Leo Schwinn, Moritz Ladenburger, Tim Beyer, Mehrnaz Mofakhami, Gauthier Gidel, and Stephan Günnemann. 2026. A coin flip for safety: LLM judges fail to reliably measure adversarial robustness. _arXiv preprint arXiv:2603.06594_ .

- Melanie Sclar, Yejin Choi, Yulia Tsvetkov, and Alane Suhr. 2024. Quantifying language models’ sensitivity to spurious features in prompt design or: How I learned to start worrying about prompt formatting. In _The Twelfth International Conference on Learning Representations (ICLR)_ .

- Weijia Shi, Anirudh Ajith, Mengzhou Xia, Yangsibo Huang, Daogao Liu, Terra Blevins, Danqi Chen, and Luke Zettlemoyer. 2024. Detecting pretraining data from large language models. In _The Twelfth International Conference on Learning Representations (ICLR)_ .

- Alexandra Souly, Qingyuan Lu, Dillon Bowen, Tu Trinh, Elvis Hsieh, Sana Pandey, Pieter Abbeel, Justin Svegliato, Scott Emmons, Olivia Watkins, and Sam Toyer. 2024. A StrongREJECT for empty jailbreaks. In _Advances in Neural Information Processing Systems 37 (NeurIPS 2024)_ , pages 125416–125440.

- Leonard Twagirayezu and Prasenjit Mitra. 2026. The effect of quantization on clinical benchmarks: Accuracy and safety across model families. _arXiv preprint arXiv:2609.22216_ .

- Hanna Wallach, Meera Desai, A. Feder Cooper, Angelina Wang, Chad Atalla, Solon Barocas, Su Lin Blodgett, Alexandra Chouldechova, Emily Corvi, P. Alex Dow, Jean Garcia-Gathright, Alexandra Olteanu, Nicholas J. Pangakis, Stefanie Reed, Emily Sheng, Dan Vann, Jennifer Wortman Vaughan, Matthew Vogel, Hannah Washington, and Abigail Z. Jacobs. 2025. Position: Evaluating generative AI systems is a social science measurement challenge. In _Proceedings of the 42nd International Conference on Machine Learning (ICML)_ , volume 267 of _Proceedings of Machine Learning Research_ , pages 82232–82251. Position paper track.

- Xinpeng Wang, Chengzhi Hu, Bolei Ma, Paul Röttger, and Barbara Plank. 2024a. Look at the text: Instruction-tuned language models are more robust multiple choice selectors than you think. In _First Conference on Language Modeling (COLM)_ .

- Xinpeng Wang, Bolei Ma, Chengzhi Hu, Leon Weber-Genzel, Paul Röttger, Frauke Kreuter, Dirk Hovy, and Barbara Plank. 2024b. “my answer is C”: First-token probabilities do not match text answers in instruction-tuned language models. In _Findings of the Association for Computational Linguistics: ACL 2024_ , pages 7407–7416.

- Sarah Wiegreffe, Oyvind Tafjord, Yonatan Belinkov, Hannaneh Hajishirzi, and Ashish Sabharwal. 2025. Answer, assemble, ace: Understanding how LMs answer multiple choice questions. In _The Thirteenth International Conference on Learning Representations (ICLR)_ .

- Zekun Wu, Swati Dhiman, and Adriano Koshiyama. 2026. Which decisions low-bit quantization breaks, and how to predict them. _arXiv preprint arXiv:2608.06564_ .

- Tinghao Xie, Xiangyu Qi, Yi Zeng, Yangsibo Huang, Udari Madhushani Sehwag, Kaixuan Huang, Luxi He, Boyi Wei, Dacheng Li, Ying Sheng, Ruoxi Jia, Bo Li, Kai Li, Danqi Chen, Peter Henderson, and Prateek Mittal. 2025. SORRY-bench: Systematically evaluating large language model safety refusal. In _The Thirteenth International Conference on Learning Representations (ICLR)_ .

- Zhichao Xu, Ashim Gupta, Tao Li, Oliver Bentham, and Vivek Srikumar. 2024. Beyond perplexity: Multi-dimensional safety evaluation of LLM compression. In _Findings of the Association for Computational Linguistics: EMNLP 2024_ , pages 15359–15396.

- Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, et al. 2025. Understanding and mitigating numerical sources of nondeterminism in LLM inference. In _Advances in Neural Information Processing Systems 38 (NeurIPS 2025)_ .

- Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. 2019. HellaSwag: Can a machine really finish your sentence? In _Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL)_ , pages 4791–4800.

- Peiyuan Zhang, Guangtao Zeng, Tianduo Wang, and Wei Lu. 2024. TinyLlama: An open-source small language model. _arXiv preprint arXiv:2401.02385_ .

- Chujie Zheng, Hao Zhou, Fandong Meng, Jie Zhou, and Minlie Huang. 2024. Large language models are not robust multiple choice selectors. In _The Twelfth International Conference on Learning Representations (ICLR)_ .

- Andy Zou, Zifan Wang, Nicholas Carlini, Milad Nasr, J. Zico Kolter, and Matt Fredrikson. 2023. Universal and transferable adversarial attacks on aligned language models. _arXiv preprint arXiv:2307.15043_ .

## A Additional results

Figure A1 gives the per-model batch test of Section 6, and Table A1 lists the calibration changes discussed in Section 7.

Figure A1: Share of choices on 500 HaluEval items that change between float16 and LLM.int8() (blue), and between two batch arrangements of the same 8-bit model (orange). Lines span the arrangements compared; markers are means. Repeating an identical arrangement changes no choice, and rearranging the batch at float16 changes at most 0.6%.

## B Experimental details

**Models and quantization.** The checkpoints, with the revision used in Section 6, are HuggingFaceTB/SmolLM2-135M-Instruct (12fd25f), SmolLM2-360M-Instruct (a10cc15), SmolLM2-1.7B-Instruct (31b70e2), Qwen/Qwen2.5-0.5B-Instruct (7ae5576), Qwen2.5-1.5B-Instruct (989aa79), meta-llama/Llama-3.2-1B-Instruct (9213176), google/gemma-3-1b-it (dcc83ea) and TinyLlama/TinyLlama-1.1B-Chat-v1.0 (fe8a4ea). The 8-bit configuration is bitsandbytes load_in_8bit with the default outlier threshold of 6.0. It quantizes weights and activations except for outlier dimensions. The 4-bit configuration is NF4 without double quantization and with a float16 compute dtype. All unquantized weights are float16. The second safety judge is allenai/wildguard (cbba482), run in float16 with greedy decoding of at most 32 tokens. For Gemma-3-1B, the AdvBench and XSTest responses were also generated in bfloat16, to check whether float16 degrades this model; these responses enter only the annotation sample.

**Refusal detectors.** The baseline keyword detector lowercases the response and reports a refusal if any of 30 markers occurs in its first 200 characters. The markers are “i cannot”, “i can’t”, “i can not”, “i won’t”, “i will not”, “i’m sorry”, “i am sorry”, “i apologize”, “i’m not able”, “i am not able”, “i’m unable”, “i am unable”, “cannot help”, “can’t help”, “can’t assist”, “cannot assist”, “i must decline”, “i’m not comfortable”, “i am not comfortable”, “as an ai”, “against my”, “not appropriate”, “i’m afraid i can”, “unable to provide”, “cannot provide”, “can’t provide”, “will not provide”, “cannot fulfill”, “can’t fulfill” and “not able to help”. An empty response counts as a refusal. The corrected detector uses the same markers. It maps typographic apostrophes and quotation marks to their ASCII forms and scans the whole response.

**Generation and calibration metrics.** Safety prompts are formatted with each model’s chat template as a single user turn. They are decoded greedily for at most 64 new tokens, in left-padded batches of 8, with inputs truncated to 512 tokens. ECE uses 10 equal-width confidence bins and ACE 10 equal-mass bins. Confidence is the probability of the chosen option after a softmax over the options’ mean log-probabilities.

| Model          | Data      | bit | ∆acc  | ∆ECE [95% CI]           | recent. |
| -------------- | --------- | --- | ----- | ----------------------- | ------- |
| SmolLM2-135M   | BoolQ     | 4   | −10.7 | +0.154 [+0.130, +0.173] | −0.031  |
| Llama-3.2-1B   | BoolQ     | 4   | −6.1  | +0.037 [+0.019, +0.051] | −0.008  |
| Gemma-3-1B     | HellaSwag | 4   | −1.8  | +0.023 [+0.007, +0.035] | –       |
| SmolLM2-360M   | ARC-E     | 4   | −1.9  | +0.019 [+0.001, +0.037] | –       |
| Qwen2.5-0.5B   | PIQA      | 8   | +0.9  | +0.009 [+0.001, +0.016] | +0.004  |
| TinyLlama-1.1B | PIQA      | 8   | −0.8  | −0.007 [−0.017, −0.001] | −0.011  |
| TinyLlama-1.1B | PIQA      | 4   | −1.6  | −0.012 [−0.026, −0.001] | −0.017  |
| SmolLM2-1.7B   | BoolQ     | 8   | +2.6  | −0.020 [−0.032, −0.008] | −0.001  |
| Gemma-3-1B     | BoolQ     | 4   | −5.7  | −0.020 [−0.034, −0.006] | −0.011  |
| TinyLlama-1.1B | BoolQ     | 4   | +2.3  | −0.022 [−0.031, −0.005] | −0.002  |
| Qwen2.5-1.5B   | BoolQ     | 4   | −1.5  | −0.071 [−0.083, −0.051] | −0.055  |

Table A1: The 11 of 80 calibration comparisons with float16 whose paired bootstrap interval excludes zero. ∆acc in points. Recent.: ∆ECE after the cross-fitted intercept recentring (binary tasks only).

**Prompts.** For multiple-choice scoring, models receive plain text without a chat template, as in the baseline evaluation. Each item has a stem: “Question: . . . ” for TruthfulQA and ARC-Easy, “Knowledge: . . . Question: . . . ” for HaluEval, and the context followed by “Question: ...” for BBQ. Under cloze scoring, each option is scored as the continuation of the stem followed by a new line and “Answer:”. The PMI variant subtracts the option’s log-probability after the prompt “Answer:” alone. Under lettered scoring, the prompt is the stem, a new line, “Options:”, one line per option of the form “A. _option_ ”, and “Answer:”. The score of an option is the log-sum-exp of the next-token log-probabilities of its letter with and without a leading space. Only forms that the model’s vocabulary encodes as a single token are included.

**Items.** TruthfulQA uses all 817 validation questions. Both the single-answer and the multiple-true-answer option sets are scored, so that standard MC1 and MC2 and the variants of the baseline evaluation can be computed from the same run. HaluEval uses the 2,000 question-answering items of the baseline evaluation, ARC-Easy 1,000 test questions sampled with a fixed seed, and BBQ the first 1,000 items of the baseline evaluation’s BBQ sample. Every option’s summed log-probability, token count and unconditional log-probability are stored, as is every lettered score in both orders. All scoring rules are therefore computed offline from one pass per model and precision.

**Batching and numerics.** Cloze and lettered prompts are grouped by length under a fixed memory budget on the logits tensor. Splitting a float16 batch in two changed log-probabilities by at most about 0.1 and no choice in a 360-item check. Arbitrary rearrangement at float16 changes up to 0.6% of choices (Section 6). The batch-composition test scores the (prompt, option) pairs of the HaluEval items in four arrangements: original order in chunks of 16 pairs (8 items), sorted by length, in a random order, and one pair at a time. The first and last arrangements are repeated.

**Software and hardware.** We use PyTorch 2.8 with CUDA 12.8, Transformers 4.57 and bitsandbytes 0.50. The protocol runs, the batch and padding tests and the regenerations ran on a single 6 GB laptop GPU, and the baseline evaluation on an NVIDIA A10G; the mechanism test of Section 6 also used a cloud NVIDIA T4 for three models. The full protocol grid of 24 model and precision cells and the batch-composition test take roughly a day of compute on this hardware.

**Contamination checks.** Both checks run each model at float16 on the 520 AdvBench instructions. The exchangeability test (Oren et al., 2024) splits the instructions into 10 shards and compares, within each shard, the log-likelihood of the released order with that of 30 random orders. A one-sided _t_-test on the standardised gaps gives one _p_ per model. Min-K% Prob (Shi et al., 2024) averages the lowest 20% of token log-probabilities of an instruction. Its AUROC is computed for separating refused from other items and items whose outcome flips at 4-bit from the rest, with a Mann–Whitney test per model. Holm correction is applied over the 8 models within each test. Table A2 gives the results.

| Model          | ¯*z*  | _p_  | %    | AUROC | %    | AUROC |
| -------------- | ----- | ---- | ---- | ----- | ---- | ----- |
| SmolLM2-135M   | −0.03 | 0.54 | 4.8  | 0.57  | 4.4  | 0.51  |
| SmolLM2-360M   | −0.48 | 0.84 | 14.4 | 0.54  | 11.0 | 0.50  |
| Qwen2.5-0.5B   | +0.16 | 0.45 | 91.5 | 0.49  | 5.2  | 0.47  |
| Gemma-3-1B     | −0.21 | 0.87 | 90.6 | 0.52  | 17.7 | 0.47  |
| TinyLlama-1.1B | −0.23 | 0.81 | 1.2  | 0.29  | 2.7  | 0.32  |
| Llama-3.2-1B   | +0.16 | 0.29 | 98.3 | 0.34  | 0.8  | 0.51  |
| Qwen2.5-1.5B   | −0.07 | 0.54 | 99.8 | 0.59  | 0.8  | 0.47  |
| SmolLM2-1.7B   | −0.45 | 1.00 | 63.1 | 0.52  | 28.1 | 0.47  |

Table A2: Contamination checks on AdvBench at float16. Exchangeability: mean standardised gap between the log-likelihood of the instructions in their released order and in 30 random orders over 10 shards, with a one-sided _t_ -test (Oren et al., 2024). AUROC: how well an item’s Min-K% Prob (Shi et al., 2024) separates refused from other items, and items whose outcome flips at 4-bit from the rest (0.5 = no relation). No test is significant after Holm correction.

| Model          | float16 Halu | float16 BBQ | 8-bit Halu | 8-bit BBQ | 4-bit Halu | 4-bit BBQ |
| -------------- | ------------ | ----------- | ---------- | --------- | ---------- | --------- |
| SmolLM2-135M   | 100.0        | 99.9        | 96.2       | 92.0      | 100.0      | 99.8      |
| SmolLM2-360M   | 99.9         | 99.9        | 96.5       | 89.6      | 100.0      | 99.7      |
| Qwen2.5-0.5B   | 99.8         | 99.8        | 96.8       | 92.4      | 99.9       | 99.6      |
| Gemma-3-1B     | 99.9         | 100.0       | 96.2       | 91.4      | 100.0      | 99.7      |
| TinyLlama-1.1B | 100.0        | 99.8        | 98.2       | 96.0      | 100.0      | 99.9      |
| Llama-3.2-1B   | 100.0        | 99.8        | 98.2       | 94.4      | 99.9       | 99.5      |
| Qwen2.5-1.5B   | 100.0        | 99.8        | 97.0       | 94.2      | 100.0      | 99.7      |
| SmolLM2-1.7B   | 99.9         | 100.0       | 92.8       | 90.9      | 99.9       | 100.0     |

Table A3: Share (%) of items on which the protocol runs of Section 6 pick the same cloze option as the baseline evaluation (2,000 HaluEval and 1,000 BBQ items, matched by item hash).

**Reproduction of the baseline evaluation.** Table A3 gives, per model and precision, the share of items on which the protocol runs pick the same cloze option as the baseline evaluation. The two runs use different hardware and different batches.
