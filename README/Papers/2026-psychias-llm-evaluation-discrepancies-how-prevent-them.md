# LLM Evaluation Discrepancies and How to Prevent Them

> **Paper metadata**
>
> - **Authors:** Stylianos Psychias, Hanna Hubarava, Juri Opitz, Pius von Däniken, Andrianos Michail
> - **Published:** 2026-12-07
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.11906v1`
> - **Source URL:** https://arxiv.org/abs/2612.11906v1
> - **Edition:** arxiv:2612.11906v1
> - **Ingest source:** `README/Papers/pdfs/2026-psychias-llm-evaluation-discrepancies-how-prevent-them.pdf`
> - **PDF SHA-256:** `53d56a043a799c6420c57acd0b0892374ae4ae6476c05c651534d562aabbf853`
> - **Evidence Digest:** `99d8ec60cc6d86ec569cdda0ee9a6822502bcdcbf46e8f180fc9527e0fd8e7fc`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# LLM Evaluation Discrepancies and How to Prevent Them

## Stylianos Psychias<sup>†</sup> Hanna Hubarava<sup>‡</sup> Juri Opitz<sup>†</sup> Pius von Däniken<sup>†,§</sup> Andrianos Michail<sup>†</sup>

† University of Zurich ‡ University of Bern, Department of Clinical Research

§ Zurich University of Applied Sciences

## Abstract

A benchmark score means little without the procedure that produced it. Yet as scores are reproduced, republished, and cited across public sources, the procedures behind them are often lost. We harmonize 46,559 evaluation records from 12 public sources, covering 7,398 models and 1,954 benchmarks, and audit what procedural information they retain. The most consequential fields are also among the least documented: no source records the scoring mode as a field, and none of the ten leaderboard interfaces identifies the evaluation harness. This missing information makes score discrepancies across sources difficult to interpret. Only 0.69% of model–benchmark pairs are reported by more than one source, and most of those disagree, in some cases by over 30 percentage points, without enough information to explain why. In one such case, a leaderboard ranks fixed answer choices, while the model report scores answers generated with step-by-step reasoning. Both scores are reproducible, but do not measure the same thing. A further issue is that some evaluation reports reuse scores, creating the appearance of independent measurement. Controlled experiments show the influence of deviating protocols: on the math-reasoning benchmark GSM8K, prompt format alone explained 27% of score variance, whereas sampling temperature accounted for less than 1%. Based on these gaps, we introduce EVALSPEC, a minimum reporting specification of the fields needed to interpret and compare benchmark scores.

Data Code Website

## 1 Introduction

Benchmark scores influence model adoption, research priorities, and scientific claims, with implications extending to procurement and policy. Their value depends on the comparability of the results reported under the same benchmark name. Yet scores can vary substantially with the evaluation software, the prompt format, and the way answers are extracted from model output (Alzahrani et al., 2024; Biderman et al., 2026). As results move beyond the original study into leaderboards and comparative summaries, these evaluation details are often lost, resulting in scores detached from the procedures that generated them.

Figure 1 provides a concrete example: the Open LLM Leaderboard v2 (OLv2; Hugging Face, 2024) lists Gemma-2-9B at 34.10 on BIG-Bench Hard (BBH; Suzgun et al., 2023), whereas the Gemma 2 technical report (Gemma Team et al., 2024b) lists 68.20. The scores are 34.1 percentage points (pp) apart, yet neither record contains a field that would explain the gap. OLv2 ranks fixed answer choices by log-likelihood and rescales the resulting score, whereas the technical report scores answers generated with chain-of-thought (CoT) reasoning. Rerunning the leaderboard’s configuration reproduces its raw score to within 0.11 pp (§5.1); the discrepancy is not a reproducibility failure. Both scores are reproducible under their respective procedures, but they cannot be meaningfully compared.

To assess how widespread the problem is, we harmonize 46,559 evaluation records from 12 public sources and audit their evaluation metadata (§3). No source records the scoring mode (whether an answer was ranked by likelihood, generated and parsed, judged, or executed), and none of the ten leaderboard interfaces identifies the evaluation harness. Only 0.69% of model–benchmark pairs appear in more than one source, and 58% of those differ by more than 5 pp. For 98% of the disagreements above 1 pp, the harness is unknown, so their cause cannot be traced from the records (§3.3).

Not every evaluation choice matters equally. On GSM8K (Cobbe et al., 2021), prompt format explains 27% of score variance, largely because generated reasoning can omit the delimiter expected by the answer parser, whereas temperature accounts for less than 1% (§4). Our case studies (§5) trace divergences to three mechanisms: undocumented differences in benchmark implementation, one benchmark name covering several legitimate protocols, and reused scores passing as independent agreement. These findings suggest that comparability depends on a small set of consequential but rarely reported fields.

Figure 1: One cell, two protocols, an uninterpretable gap. Gemma-2-9B on BBH is published as 34.10 by OLv2 (3-shot log-likelihood, leaderboard-normalized) and as 68.20/69.00 by the Gemma 2 and Gemma 3 reports (CoT generation, raw scale). Neither the scoring mode nor the harness is recorded, so the gap is untraceable.

Although missing metadata can sometimes be recovered from documentation, reconstructing evaluation procedures is difficult at scale. We introduce EVALSPEC, a conformance profile that extends the Every Eval Ever (EEE) schema (Batzner et al., 2026) and specifies the minimum fields needed to interpret and compare benchmark scores (§6). Public records in our audit often omit these fields, even though they can be captured during evaluation. We release EVALSPEC under the MIT license, together with the harmonized dataset, the extraction and analysis pipeline, and the experiment records.

## 2 Related Work

### 2.1 Evaluation Variability

One line of work reviews whether benchmarks measure the constructs that their names imply (Bean et al., 2025). A second line shows that LLM benchmark scores can affect scores and even alter model rankings (Mizrahi et al., 2024). Further variation arises from model aliases and evaluator expectations (Singh et al., 2026), as well as from data contamination and other questionable evaluation practices (Sainz et al., 2023; Leech et al., 2024). In judge-based evaluations, reliability also depends on the choice and configuration of the judge model (Chehbouni et al., 2025).

These concerns build upon a broader literature on reproducibility in machine learning and NLP. Prior reviews identify incomplete reporting of experimental settings as a barrier to reproducing and comparing results (Gundersen and Kjensmo, 2018; Belz et al., 2021; Pineau et al., 2021). Recent studies examine specific sources of uncertainty, including prompt variation (Mizrahi et al., 2024) and variability across random seeds and repeated runs (Miller, 2024). Our work instead asks whether public evaluation records document these choices well enough to explain cross-source score differences.

## 2 Related Work

### 2.1 Evaluation Variability

One line of work reviews whether benchmarks measure the constructs that their names imply (Bean et al., 2025). A second line shows that LLM benchmark scores are highly sensitive to choices often treated as implementation details and omitted from evaluation metadata. Evaluation harnesses (Alzahrani et al., 2024), prompt formats, tokenization, decoding configurations (Biderman et al., 2026), and output constraints (Tam et al., 2024) can affect scores and even alter model rankings (Mizrahi et al., 2024). Further variation arises from model aliases and evaluator expectations (Singh et al., 2026), as well as from data contamination and other questionable evaluation practices (Sainz et al., 2023; Leech et al., 2024). In judge-based evaluations, reliability also depends on the choice and configuration of the judge model (Chehbouni et al., 2025).

These concerns build upon a broader literature on reproducibility in machine learning and NLP. Prior reviews identify incomplete reporting of experimental settings as a barrier to reproducing and comparing results (Gundersen and Kjensmo, 2018; Belz et al., 2021; Pineau et al., 2021). Recent studies examine specific sources of uncertainty, including prompt variation (Mizrahi et al., 2024) and variability across random seeds and repeated runs (Miller, 2024). Our work instead asks whether public evaluation records document these choices well enough to explain cross-source score differences.

### 2.2 Evaluation Documentation

Structured documentation was developed for models and datasets through Model Cards (Mitchell et al., 2019) and Datasheets for Datasets (Gebru et al., 2021). This approach was later extended to benchmarks and evaluations, including BenchmarkCards (Sokol et al., 2025), EvalCards (Dhar et al., 2025), Evaluation Cards (Ghosh et al., 2026), and Eval Factsheets (Bordes et al., 2025). These proposals broaden the information associated with an evaluation and provide useful guidance for documenting its design, intended use, and limitations. However, they primarily function as documentation frameworks rather than as a minimal, machine-checkable interchange format for individual evaluation results collected from heterogeneous sources.

Evaluation frameworks and platforms address complementary parts of the problem. HELM (Liang et al., 2023) conducts evaluations under a standardized framework and records detailed execution metadata. The EleutherAI LM Evaluation Harness (Gao et al., 2024), LightEval (Habib et al., 2023), and OpenCompass (Contributors, 2023) similarly standardize evaluation execution and expose different subsets of task, model, and configuration metadata. Other systems focus on evaluation execution, monitoring, result management, or benchmark security (Lee et al., 2026; Peng et al., 2026). These systems can provide rich metadata for evaluations performed within their own infrastructure, but they do not establish a shared reporting format that would consistently expose the same procedure-level fields for every score reported across platforms, leaderboards, and individual model publications.

Dataset-oriented standards address another part of the evaluation record. Croissant (Akhtar et al., 2024) provides a machine-readable format for describing datasets and their resources, while Croissant Tasks (Benjelloun et al., 2026) extends structured description to benchmark tasks. Such standards can identify benchmark artifacts and task structure, but are not intended to capture the full execution configuration that produced a model score.

### 2.3 The EEE Schema

Our work inherits and extends the Every Eval Ever schema (EEE, Batzner et al., 2026). EEE represents a model's result on a benchmark together with information about its source and evaluation

### 2.3 The EEE Schema

Our work inherits and extends the Every Eval Ever schema (EEE, Batzner et al., 2026). EEE represents a model’s result on a benchmark together with information about its source and evaluation library, providing a common interchange structure for results collected from different locations. This structure makes conflicting measurements and missing metadata explicit instead of silently collapsing them into a single score. Our released records use EEE v0.2.1 with eight additional fields covering evaluation protocol, model identity, and dataset details (App. A11); we refer to this as the extended EEE schema throughout. The protocol fields are those whose coverage is audited in §3.3; filled record pairs for the case studies of §5 are shown in App. A9.

Our contribution beyond this schema is empirical: we audit what public evaluation records contain and relate the observed gaps to cross-source score discrepancies (§3). From that audit we derive EVALSPEC (§6), which turns the documented gaps into reporting requirements within EEE.

| Source                        | Records    | Models    | Benchmarks |
| ----------------------------- | ---------- | --------- | ---------- |
| Open LLM Leaderboard v2       | 26,790     | 4,465     | 6          |
| AlpacaEval 2                  | 446        | 223       | 2          |
| BFCL                          | 327        | 109       | 3          |
| BigCodeBench                  | 280        | 156       | 2          |
| Chatbot Arena                 | 218        | 218       | 1          |
| EvalPlus                      | 214        | 125       | 2          |
| HF Model Card                 | 207        | 11        | 156        |
| WildBench                     | 122        | 61        | 2          |
| SWE-bench                     | 117        | 117       | 1          |
| MT-Bench                      | 34         | 34        | 1          |
| _Leaderboard subtotal_        | _28,755_   | _5,301_   | _174_      |
| arXiv papers (LLM extraction) | 17,228     | 1,726     | 1,806      |
| Papers With Code              | 576        | 383       | 16         |
| **Total**                     | **46,559** | **7,398** | **1,954**  |

Table 1: Per-source record, model, and benchmark counts. The leaderboard subtotal defines the 10-source subset used for metadata coverage analysis. Model and benchmark totals are lower than the column sums because some models and benchmarks appear in more than one source.

## 3 How Public Records Report Evaluations

A score is interpretable only if its record documents how it was produced. We harmonize results from leaderboards, comparative summaries, and model publications, and assess what procedural metadata their records retain or let us recover.

### 3.1 Corpus Construction

An evaluation record comprises one score reported by one source for one model–benchmark pair. Each record contains the source, model, benchmark, metric, and score, plus any available execution metadata, such as evaluation harness, shot count, prompt template, temperature, decoding strategy, or scoring mode. We represented records using our extended EEE schema (§2.3), normalizing model and benchmark identifiers while retaining their original labels. Each metadata value carries one of five provenance tags: _source-reported_ (stated by the producer), _API-exposed_ (returned by the source’s interface), _documentation-inferred_ (established from platform documentation), _pipeline-default_ (filled by our pipeline where the source is silent), and _LLM-extracted_ (read from a publication). This distinction is essential because a populated field may have been inferred or supplied by our pipeline rather than reported by the source.

We collected 46,559 records from 12 sources, covering 7,398 models and 1,954 benchmarks (Table 1). Ten were leaderboards or structured repositories: Open LLM Leaderboard v2 (Hugging Face, 2024; Myrzakhan et al., 2024), AlpacaEval 2 (Dubois et al., 2024), BFCL (Patil et al., 2025), BigCodeBench (Zhuo et al., 2025), Chatbot Arena (Chiang et al., 2024), EvalPlus (Liu et al., 2023), Hugging Face model cards (Face, 2026), WildBench (Lin et al., 2025), SWE-bench (Jimenez et al., 2024), and MT-Bench (Zheng et al., 2023). Protocol-level metadata was attached from documentation when it could be established for the platform or task. Hugging Face model card results were parsed from model-index metadata.

Leaderboards alone did not support discrepancy analysis (§3.3, §5), as few normalized model–benchmark pairs appeared in multiple leaderboards. We therefore collected 100 arXiv model papers and technical reports published between 2022 and 2026 that contain original evaluation tables.<sup>1</sup> While scores often appear in tables, procedural details such as the harness or temperature usually appear in prose, if at all. Using Claude Haiku 4.5,<sup>2</sup> we extracted 17,228 records and validated the extracted values separately (§3.2).

The remaining 576 records come from Papers With Code (Code, 2025). We parsed these from result tables using regular expressions. They contain the model, benchmark, and score, with no procedural metadata.

### 3.2 Extraction Validation

**Score extraction** We manually compared 2,027 extracted (model, benchmark, score) triples against the source tables in ten papers. Of these, 1,977 matched, yielding 97.5% precision. The 50 nonmatches comprised 35 duplicated base/chat variants, one mislabeled duplicate, and 14 incorrect values. Excluding the duplicated and mislabeled cases, precision was 99.3%. Overall recall was 81.4%, ranging from 52% to 100% across papers; most omissions occurred in secondary tables and in rows for baseline (comparison) models. Table 4 (App. A3) provides the full breakdown.

> 1We selected the papers manually by prominence and publication year, keeping only those with at least one extractable benchmark score. We favored prominent recent releases because their scores are more likely to reappear in leaderboards, surveys, and model comparisons.

> 2Accessed through OpenRouter; the exact settings are given in App. A2.

**Harness extraction** We audited harness extraction on ten papers (App. A4): five name an evaluation harness (WITH-HARNESS, 817 audit rows) and five never do (WITHOUT-HARNESS, 869 rows). Name variants of the same library were counted as equivalent, whereas separately released forks required a verbatim match. A row was scored as correct if the extractor returned the harness that the paper attributes to that (model, benchmark) cell, or unknown where the paper attributes none. In the WITH-HARNESS pool, 368 rows are attributable and 449 are not. The extractor named the harness correctly on 263 of the 368 (71.5%) and never named one incorrectly; the other 105 were missed and returned as unknown. It also abstained correctly on all 449 non-attributable rows. In the WITHOUT-HARNESS pool, every row requires abstention, and the extractor abstained on all 869.

**Metadata extraction** Finally, we audited all 6,093 populated metadata values in six papers disjoint from the previous samples (Lozhkov et al., 2024; DeepSeek-AI et al., 2024; Mishra et al., 2024; Gemma Team et al., 2025; Yang et al., 2025; Mehta et al., 2024). Gemini 3.5 Flash (DeepMind, 2026) independently re-read each paper and classified each value as matching, contradicting, or unstated. Because the comparison used another model rather than human annotation, we report inter-extractor agreement rather than precision. Agreement on values the papers state was 98.7% for shot count (1,308/1,325), 100% for temperature (442/442), 85.9% for prompt template (431/502), and 97.9% for decoding strategy (1,221/1,247), or 96.8% overall (3,402/3,516). Of the 6,093 audited values, 3,516 are stated in the papers; the remaining 2,577 (42.3%) are not stated and therefore reflect pipeline defaults or extractor guesses. The _LLMextracted_ tag thus marks a value as paper-derived but does not guarantee that the paper states it. Perpaper results are given in Table 5 (App. A4); the per-row verdicts are released with the annotation sets.

### 3.3 Metadata Analysis

These audits support analyzing the automatically collected records at corpus scale: extracted scores are precise (97.5%), no harness attribution in the audited sample was invented, and provenance tags mark the values supplied by documentation or defaults. Recall is lower (81.4% for scores and 71.5% for attributable harness rows), so a missing value in a paper-derived record can also be an extraction miss.

Figure 2: Coverage of five evaluation-configuration fields. The 93.2% harness figure is documentation-inferred, not source-reported (§3.1). Exact values are given in Table 6 (App. A5).

**Evaluation procedures are omitted** The metadata most important for interpreting a score is also among the least available. Across the full corpus, coverage ranges from 80.5% for shot count down to 3.1% for temperature (Figure 2). A field counts as populated if it holds a non-unknown value under any of the five provenance tags (§3.1). Coverage therefore includes inferred and defaulted values and describes what our corpus contains, not what the sources themselves report. App. A6 shows a raw OLv2 API record for comparison.

Among leaderboard records (the 10-source subset of Table 1), shot count and CoT status are populated mostly from fixed platform protocols, whereas prompt template and temperature are entirely absent. Harness coverage appears to reach 93.2%, but that figure comes entirely from assigning lm_eval to OLv2 records on the basis of documentation. None of the ten APIs exposes a harness field, making strict harness coverage 0%. The CoT status of OLv2 records is assigned in the same way, from the task type the platform documents, and no API exposes it either. Outside OLv2, only the protocol-fixed shot count survives (App. A5).

**Cross-source verification is rare** We next consider _colliding records_: normalized model–benchmark pairs reported by multiple sources, with base and instruction-tuned checkpoints kept distinct. Across all 12 sources, including arXiv and Papers With Code, the 46,559 records correspond to 41,999 distinct model–benchmark pairs, of which only 291 (0.69%) occur in at least two sources. Cross-source comparison points are therefore scarce. Among these 291 collisions, 214 (74%) differ by more than 1 pp and 169 (58%) by more than 5 pp. Some gaps exceed 30 pp; we trace several of them in §5.

The harness is unknown for 98% of the 214 disagreements above 1 pp, and no source records the scoring mode. The direction of the gaps is nevertheless consistent: OLv2 scores are lower than those reported by other sources (model papers in all but four cases) in 37 of 42 BBH comparisons (median gap 25.6 pp) and in 19 of 24 MMLU-Pro (Wang et al., 2024) comparisons (median gap 8.0 pp; App. A7). However, because each comparison contrasts OLv2 with results that other sources selected to report, these gaps reflect heterogeneous protocols and reporting choices rather than a clean effect size.

## 4 Impact of Evaluation Choices

A missing field matters only insofar as it conceals a consequential choice. We therefore measured how individual configuration choices affect a score while holding the model and the benchmark fixed.

We varied three factors that public records document unevenly: prompt format, sampling temperature, and shot count. We evaluated four instruction-tuned models (Qwen2.5-7B and Qwen2.5-14B, Qwen Team et al., 2025; Llama-3.1-8B, Grattafiori et al., 2024; Mistral-7B-v0.3, Jiang et al., 2023) on GSM8K (Cobbe et al., 2021), BBH (Suzgun et al., 2023), and MMLU (Hendrycks et al., 2021a), using 200-item subsets. GSM8K and BBH received the full grid of three prompt formats, two temperatures, two shot counts, and three random seeds (144 runs each); MMLU used a single temperature and seed (24 runs), for 312 evaluations in total. On three-shot BBH, prompt format explained 15.6% of score variance ( _F_ = 6 _._ 40, _p_ = 0 _._ 003) and temperature 2.7% ( _p_ = 0 _._ 17), the same ordering as on GSM8K; zero-shot BBH scores were near 0. Prompt templates appear in App. A14.2, and samples, configurations, and results in App. A14. The pipeline stores an EVALSPEC record for each run (Figure 9, App. A11).

For five-shot GSM8K, we tested prompt-format and temperature effects with separate one-way ANOVAs and report _η_<sup>2</sup> ; for the log-likelihood benchmarks, prompt format was a within-subject factor, tested with a repeated-measures ANOVA and confirmed by Friedman tests. Further controls isolate answer parsing, scoring mode, harness version, judge model, and temperature (App. A14). Figures 3 and 4 show the results.

Figure 3: Share of score variance explained by each factor in the controlled factorial grid (one-way _η_<sup>2</sup> ; five-shot stratum for prompt format and temperature, pooled zero- vs. five-shot for shot count), with bootstrap 95% confidence intervals. Markers: significant in the between-groups (*) and repeated-measures (†) ANOVAs (§4). Among the benchmarks shown, temperature was varied only for GSM8K.

**Prompt format and answer parsing** On five-shot GSM8K, prompt format explained approximately 27% of score variance ( _F_ = 13 _._ 0, _p <_ 0 _._ 001; bootstrap 95% CI [14.4%, 44.9%]). The effect does not reflect weaker reasoning under one format. For Qwen2.5-14B at temperature 0, accuracy was 58.5% with the plain prompt and 57.0% with the instruction prompt, but 2.5% with the CoT prompt: the responses often contained correct solutions but omitted the delimiter that the answer parser expects, so they were scored as incorrect (Figure 10, App. A14.3).

A full-test-set replication on the hf backend instead of vLLM (App. A14.1) reproduced the same model-specific pattern. From plain to CoT prompting, the two Qwen2.5 models fell from 37.0% to 7.0% and from 38.2% to 0.1%, while Mistral-7B-v0.3 stayed flat across the three formats (38.4%, 41.0%, and 40.4%). The pooled three-model test was underpowered ( _η_<sup>2</sup> _≈_ 37 _._ 8%, _F_ (2 _,_ 6) = 1 _._ 83), and a second hf run reversed the Qwen2.5-7B ordering (App. A14.1).

Prompt format also affected ARC-Challenge (Clark et al., 2018), WinoGrande (Sakaguchi et al., 2021), MMLU, and OpenBookQA (Mihaylov et al., 2018) (all _p ≤_ 0 _._ 01; Friedman _p ≤_ 0 _._ 03). The plain–CoT difference is below 5 pp on three of them (Figure 4) but reaches 13.7 pp on MMLU. Differences were not significant on GPQA (Rein et al., 2024) ( _F_ (2 _,_ 12) = 1 _._ 98, _p_ = 0 _._ 18), where scores stayed near chance. In a matched MMLU control, log-likelihood and generation scoring differed by at most 0.21 pp (App. A14.4), so scoring mode alone does not produce large gaps on this benchmark. Format effects are largest where the output must pass through a format-sensitive parser.

| GSM8K      | 21.1 | 6.6 | 30.7 | 3.0 | 2.1 |
| ---------- | ---- | --- | ---- | --- | --- |
| MMLU       | 13.7 | 1.9 | 6.3  |     |     |
| GPQA       | 6.8  | 5.2 | 5.7  |     |     |
| ARC-C      | 4.9  | 2.1 | 6.8  |     | 0.7 |
| WinoGrande | 1.9  | 1.3 | 3.3  |     | 1.0 |
| OBQA       | 1.7  | 1.4 | 3.9  |     | 1.0 |

Figure 4: Mean absolute score change (pp) when exactly one configuration factor differs and all others are held fixed. The seed column gives the run-to-run noise floor; gray cells mark factors not varied in that arm.

**Temperature** Temperature explained less than 1% of GSM8K score variance in the main grid. In a separate panel at temperatures 0.0, 0.7, and 1.0 (App. A14.7), it explained 2.2% of GSM8K accuracy variance and 0.66% of MT-Bench judged-score variance, the latter corresponding to a spread of 0.05 between mean ratings on a ten-point scale.

**Shot count** Shot-count effects were benchmark-dependent. On MMLU, shot count had no detectable effect on the pooled mean: zero- and five-shot scores averaged 60.17% and 61.16% ( _η_<sup>2</sup> _≈_ 0 _._ 1%, _F_ = 0 _._ 03, _p_ = 0 _._ 87). On GSM8K, every zero-shot run scored 0.0: without few-shot exemplars, the models did not emit the #### delimiter that the answer parser requires (App. A14.1). The apparent shot-count effect on GSM8K ( _η_<sup>2</sup> _≈_ 65%) is therefore a parser-compatibility effect and not a change in capability.

## 5 Case Studies

Section 3.3 identified 291 cross-source collisions, most of them discrepant. We trace a subset of them to their origins by hand and group the cases by mechanism; Figure 5 gives an overview.

Figure 5: Three mechanisms of score incomparability, each shown as two protocol variants under one benchmark label (∆ in pp). Left: GSM8K, plain vs. CoT (§4). Centre: Belebele, Reka Team et al. (2024) vs. Malartic et al. (2024) (§5.2). Right: BBH, OLv2 and SEA-LION vs. the Gemma reports (§5.3).

### 5.1 Undocumented Scoring and Parsing

BBH (Suzgun et al., 2023) specifies three-shot CoT generation with answer extraction from freeform reasoning. OLv2 instead ranks fixed answer choices by log-likelihood and displays a normalized score (Hugging Face, 2024), while its API records neither scoring mode nor harness. Gemma-7B scores 21.12 on OLv2 but 55.10–59.60 in model papers (per-source scores in Table 8, App. A8); Gemma-2-2B scores 11.76 versus 40.80 (Liu et al., 2025); and MAmmoTH2-7B-Plus (Yue et al., 2024) scores 18.93 versus 63.10. The raw OLv2 values are 43.62, 36.56, and 42.35, so 4–21 pp of each gap remain between the raw log-likelihood scores and the CoT scores; the rest is due to OLv2’s display normalization, which rescales each raw score against the benchmark’s random baseline (App. A6). Re-running OLv2’s configuration on Gemma-2-9B reproduced its raw score to within 0.11 pp (53.88 versus 53.77). The leaderboard score is therefore _reproducible but not comparable_ to the CoT score.

When the same leaderboard replaced its parser for MATH Level 5 (Hendrycks et al., 2021b) in February 2025, scores rose by 4.66 pp on average across 3,751 models and by about 90 pp in extreme cases (App. A10.1). The records carry neither an evaluation timestamp nor a parser version, so a given score cannot be assigned to the parser that produced it.

### 5.2 Different Specifications Under One Benchmark Name

A benchmark name can cover several legitimate protocols. When it does, a difference in shot count, language coverage, or judge model appears as a difference between models. App. A12 lists common scoring modes and variants per benchmark.

On TruthfulQA (Lin et al., 2022), Llama-2-Chat-7B (Touvron et al., 2023) scores 57.04 under a GPT-3-based judge (Brown et al., 2020) and 26.30 under a fine-tuned Llama-2-7B judge, both with six in-context examples (record pair in Table 14, App. A9). A judge change alone measurably shifts scores: in a controlled MT-Bench experiment with 275 fixed responses and eight judges, the spread between a model’s highest and lowest judge mean averaged 1.66 points (maximum 1.80) on a ten-point scale, and the model ranking changed (Friedman _χ_<sup>2</sup> (7) = 506 _._ 7, _p <_ 10<sup>_−_100</sup> ; Kendall’s _W_ = 0 _._ 26; App. A14.6). Without a record of the judge model, the two scores cannot be compared.

| Tier        | Field                               | Description                                                                             |
| ----------- | ----------------------------------- | --------------------------------------------------------------------------------------- |
| Required    | model_id                            | Model identifier                                                                        |
|             | benchmark_id                        | Benchmark name and release version                                                      |
|             | benchmark_variant                   | Sub-task or configuration key                                                           |
|             | scoring_mode                        | One of log-likelihood, generation, preference, or execution                             |
|             | harness_name                        | Software or evaluation framework used to run the benchmark                              |
|             | harness_version                     | Exact immutable harness version                                                         |
|             | n_shot                              | Number of in-context examples                                                           |
|             | prompt_template_hash                | SHA-256 of the fully rendered prompt (task template, system instruction, chat template) |
|             | evaluation_timestamp                | Date and time at which the evaluation was run (ISO 8601)                                |
|             | judge_model                         | Scorer model (null if not applicable)                                                   |
|             | answer_parser_version<sup>_g_</sup> | Answer-extractor or parser identifier and version                                       |
|             | judge_prompt_hash<sup>_j_</sup>     | SHA-256 of the canonicalized judge prompt and rubric                                    |
|             | judge_score_rule<sup>_j_</sup>      | Procedure for converting the judge response into a score                                |
| Recommended | temperature                         | Sampling temperature                                                                    |
|             | top_p                               | Cumulative-probability threshold for nucleus sampling                                   |
|             | random_seed                         | Random number generator seed                                                            |
|             | quantization                        | Weight-quantization method used for inference                                           |
|             | hardware                            | GPU type and count                                                                      |
| Full        | provenance_url                      | Link to raw outputs, logs, or evaluation artifacts                                      |
|             | contamination_check                 | Decontamination method and execution date                                               |
|             | compute_hours                       | Total GPU time, measured in device-hours                                                |

Table 2: EVALSPEC fields by tier: Required for comparability, Recommended for reproducibility, and Full for audit. _g_ Required for generation-scored results only. _j_ Required for judge-scored results only.

On Belebele (Bandarkar et al., 2024), Mistral-7B (Jiang et al., 2023) scores 32.80 as a zero-shot average over the 150 languages that the Reka report lists (Reka Team et al., 2024) and 79.42 under a five-shot English-only evaluation (Malartic et al., 2024). The latter study’s zero-shot English score is 32.48, so shot count explains much of the 46.6 pp gap. On HellaSwag (Zellers et al., 2019), Gemma-7B scores 49.80 under a five-shot evaluation in the Phi-3 report (Abdin et al., 2024) and 81.20 under the Gemma report’s own zero-shot pipeline (Gemma Team et al., 2024a). Shot count alone is unlikely to explain 31 pp, and neither source reports its scoring mode, so the mechanism responsible cannot be identified (record pair in Table 13, App. A9).

### 5.3 Non-Independent Results

Two sources that report the same number provide independent evidence only if they measured independently. OLv2 lists Gemma-2-9B on BBH at 34.10, derived from a raw score of 53.77 under its three-shot log-likelihood configuration (App. A6). SEA-LION (Ng et al., 2025) reports the same 34.10 and states that its English results are taken from that leaderboard. Whether the score was copied or the same deterministic pipeline was re-run, the two values are one measurement, and the records lack the run ID, evaluation timestamp, harness, and prompt hash that would distinguish the two cases.

CoT evaluations in the Gemma 2 and Gemma 3 reports (Gemma Team et al., 2024b, 2025) yield 68.20, 69.00, and 69.40, a second cluster 34–35 pp higher (Table 9, App. A8).

## 6 EVALSPEC: A Minimum Comparability Specification

EVALSPEC defines the metadata that a reported result must include for a reader to determine what was measured. Table 2 lists its fields in three tiers. The Required tier (EVALSPEC-R) contains the protocol dimensions that our audit and case studies identify as separating evaluation regimes; it establishes a comparability floor, letting a reader decide whether two scores share a regime without reconstructing the procedure from scattered mentions in a paper. The Recommended tier adds what is needed to re-run an evaluation, and the Full tier adds what is needed to audit it. Judge-scored results require three fields together: the judge model, its prompt and rubric (judge_prompt_hash), and the rule mapping free-form judge output to a number (judge_score_rule); a judge name alone does not fix the measurement (App. A14.6).

EVALSPEC is a conformance profile over the extended EEE schema (§2.3), not a competing format. Most fields name existing EEE paths and declare them mandatory; for example, judge_model maps to metric_config.llm_scoring.judges. Every value carries one of the provenance tags defined in §3.1, distinguishing a field populated by the pipeline from one reported by the source. Only scoring_mode is added: no EEE path carries it, leaving it implicit in the metric name at best (acc_norm vs. accuracy; Table 11, App. A9). App. A11 gives the field definitions and the scoring_mode vocabulary, with a worked example in Table 16. Table 18 (App. A13) maps the Required fields to their equivalents in HELM, LightEval, and OpenCompass. No collected record satisfies the Required tier, because it requires the fields that public sources most often omit.

### 6.1 Adoption

The lowest-cost point of adoption is the evaluation producer. An evaluation harness holds the full configuration in memory when it computes a score, so emitting a record alongside the result requires no additional measurement effort. Large or sensitive artifacts, such as prompt templates, can be recorded as hashes (Figure 9). Model developers can publish these records alongside model cards and technical reports. For leaderboards, the scoring contract matters as much as the score: the Required fields should be exposed as API fields rather than left implicit in the platform protocol, and records should retain source and run provenance so that imported results are not counted as independent replications. Even partial adoption allows incompatible protocols to be detected before scores are averaged or ranked.

## 7 Discussion

Reproducibility and comparability are distinct. Reproducibility asks whether re-running an evaluation returns the same result; comparability asks whether two results were produced under conditions similar enough for their difference to indicate model performance. A score can have the former without the latter: OLv2’s BBH score for Gemma-2-9B reproduces to within 0.11 pp (§5.1) yet cannot be compared with a CoT score reported under the same benchmark name. Our corpus contains both ways in which a naive comparison fails: identical values that share a pipeline (§5.3) and divergent values that reflect the protocol rather than the model (§5.2).

Incomplete records make these cases difficult to distinguish from genuine agreement or evaluation noise. Noise can be estimated from repeated runs; an unrecorded protocol difference cannot. Where we recovered the mechanism in §5, it was only because documentation survived outside the record: in a leaderboard’s documentation page, a paper’s methods section, or a stated source for a reused score. This manual route does not scale to 46,559 records.

## 8 Conclusions

A benchmark score is interpretable only alongside the procedure that produced it. Auditing 46,559 evaluation records from 12 public sources, we find that this procedure usually cannot be recovered from the records, so differences between models cannot be separated from differences between evaluation procedures. The causes are ordinary (implicit scoring modes, several protocols under one benchmark name, and reused scores presented as independent results), but their effects can be large: changing only the prompt format lowered one model’s GSM8K score by 56 pp because its output no longer matched the format expected by the answer parser.

EVALSPEC defines the minimum fields needed to preserve this context, based on the gaps identified by our audit. Because these fields already exist when a score is computed, adoption requires a reporting convention, not new technical capabilities.

## Limitations

**Metadata coverage** Our coverage estimates do not measure source-reported metadata alone. We count a field as populated whenever it contains a non-unknown value under any of the five provenance tags defined in §3.1, including values inferred from platform documentation or filled by pipeline defaults. The 93.2% harness coverage in the leaderboard subset, for example, consists entirely of such supplemented values. At the same time, extraction errors can make reported metadata appear missing. The harness audit identified 105 rows for which a paper assigned one harness to a broader benchmark group but the extractor did not propagate that assignment to the individual records (§3.2). Our estimates may therefore _overstate_ metadata availability in leaderboards and _understate_ it in papers. Because each audit covers only six to ten papers, it estimates these error rates but does not establish the accuracy of every remaining record.

**Name normalization** Record matching depends on heuristic name normalization. All collision counts in §3.3 and all case studies in §5 rely on this mapping from source-specific model and benchmark names to normalized identifiers (§3.1). Under-merging causes genuine matches to be missed, making the observed 0.69% cross-source collision rate a lower bound. Over-merging is more consequential: if distinct model checkpoints are collapsed into one identifier, their score difference becomes a normalization artifact rather than evidence of variation in evaluation. These uncertainties affect collision counts and discrepancy shares, although not the controlled experiments. More generally, the same missing metadata examined in this paper also limits our ability to reconstruct individual collisions. In the SEA-LION case (§5.3), the absent run and job identifiers prevent us from distinguishing a re-imported result from an independent re-run of the same deterministic pipeline.

**Representativeness** Our descriptive results are dominated by one source and a small number of diagnostic cases. With OLv2 contributing 93% of records in the leaderboard subset, aggregate statistics largely describe one dominant platform. Removing it does not resolve the broader documentation problem: among the remaining sources, none reports the harness, prompt template, temperature, or CoT fields examined here, while only the largely protocol-fixed shot count is commonly available. The case studies were selected for their diagnostic value rather than sampled to estimate the prevalence of particular mechanisms. The comparison of OLv2 with other sources in §3.3 is likewise confounded by which results the other sources chose to report. Because the fields essential for interpreting collisions are often omitted, we cannot attribute each observed discrepancy to a specific mechanism. A mechanism-level census will become possible only when sufficiently many records expose the fields required by EVALSPEC.

**Experimental scope** The controlled experiments cover a limited set of models, benchmarks, and inference conditions. The main grid evaluates four instruction-tuned models in the 7B–14B size range on English-language benchmarks with subsampled test sets. For each log-likelihood benchmark, we use the replication unit that its protocol admits (App. A14.1): few-shot sampling seeds for ARC-Challenge, WinoGrande, and OpenBookQA, and models for MMLU and GPQA, which are deterministic across seeds. Consequently, each per-benchmark test depends on few independent units, limiting statistical power and generalizability. Absolute scores also vary with inference backends (hf vs. vLLM), making the backend itself a potentially undocumented configuration choice and preventing the direct transfer of our effect estimates across backends. Finally, our temperature result concerns benchmark scores, not the generated outputs themselves. Sampling still changes which text the model produces, so the result does not extend to diversity-sensitive settings such as creativity evaluation or safety probing.

**EVALSPEC validation** EVALSPEC remains a proposal rather than an empirically validated standard. None of the records we collected satisfies the Required tier. Our claim that emitting an EVALSPEC record requires no additional measurement follows from the fact that the relevant configuration is available when a harness computes the score (§6); we do not directly measure the implementation cost. The proposal also has two structural limits. First, EVALSPEC makes protocols visible, not uniform: scores produced under two documented but different protocols remain incomparable. Second, it applies prospectively and cannot recover the information needed to resolve the historical discrepancies documented here.

## Acknowledgements

This research was supported by:

- **JO, AM:** Swiss National Science Foundation (SNSF grant 213585) and Luxembourg National Research Fund (FNR grant 17498891) under the _Impresso II_ project.
- **JO:** _CREST-AI_ project—SNSF grant 245634.
- **PvD:** Swiss National Science Foundation (SNSF grant 200020_219819) under the _UniVal_ project.

## References

- Marah Abdin, Jyoti Aneja, Hany Awadalla, Ahmed Awadallah, Ammar Ahmad Awan, Nguyen Bach, Amit Bahree, Arash Bakhtiari, Jianmin Bao, Harkirat Behl, Alon Benhaim, Misha Bilenko, Johan Bjorck, Sébastien Bubeck, Martin Cai, Qin Cai, Vishrav Chaudhary, Dong Chen, Dongdong Chen, and 110 others. 2024. Phi-3 technical report: A highly capable language model locally on your phone. _Preprint_ , arXiv:2404.14219.
- Mubashara Akhtar, Omar Benjelloun, Costanza Conforti, Luca Foschini, Pieter Gijsbers, Joan Giner-Miguelez, Sujata Goswami, Nitisha Jain, Michalis Karamousadakis, Satyapriya Krishna, Michael Kuchnik, Sylvain Lesage, Quentin Lhoest, Pierre Marcenac, Manil Maskey, Peter Mattson, Luis Oala, Hamidah Oderinwale, Pierre Ruyssen, and 12 others. 2024. Croissant: A metadata format for ML-Ready datasets. In _Advances in Neural Information Processing Systems_ , volume 37, pages 82133–82148. Curran Associates, Inc.
- Norah Alzahrani, Hisham Alyahya, Yazeed Alnumay, Sultan AlRashed, Shaykhah Alsubaie, Yousef Almushayqih, Faisal Mirza, Nouf Alotaibi, Nora AlTwairesh, Areeb Alowisheq, M Saiful Bari, and Haidar Khan. 2024. When benchmarks are targets: Revealing the sensitivity of large language model leaderboards. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 13787–13805, Bangkok, Thailand. Association for Computational Linguistics.
- Jyoti Aneja, Michael Harrison, Neel Joshi, Tyler LaBonte, John Langford, and Eduardo Salinas. 2026. Phi-4-reasoning-vision-15b technical report. _Preprint_ , arXiv:2603.03975.
- Yauhen Babakhin, Radek Osmulski, Ronay Ak, Gabriel Moreira, Mengyao Xu, Benedikt Schifferer, Bo Liu, and Even Oldridge. 2025. Llama-embed-nemotron-8b: A universal text embedding model for multilingual and cross-lingual tasks. _Preprint_ , arXiv:2511.07025.
- Lucas Bandarkar, Davis Liang, Benjamin Muller, Mikel Artetxe, Satya Narayan Shukla, Donald Husa, Naman Goyal, Abhinandan Krishnan, Luke Zettlemoyer, and Madian Khabsa. 2024. The belebele benchmark: A parallel reading comprehension dataset in 122 language variants. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 749–775, Bangkok, Thailand. Association for Computational Linguistics.
- Jan Batzner, Leshem Choshen, Avijit Ghosh, Sree Harsha Nelaturu, Anastassia Kornilova, Damian Stachura, Yifan Mai, Asaf Yehudai, Anka Reuel, Irene Solaiman, and Stella Biderman. 2026. Every eval ever: Toward a common language for AI eval reporting. Blog Post, EvalEval Coalition.
- Andrew M. Bean, Ryan Othniel Kearns, Angelika Romanou, Franziska Sofia Hafner, Harry Mayne, Jan Batzner, Negar Foroutan, Chris Schmitz, Karolina Korgul, Hunar Batra, Oishi Deb, Emma Beharry, Cornelius Emde, Thomas Foster, Anna Gausen, María Grandury, Simeng Han, Valentin Hofmann, Lujain Ibrahim, and 23 others. 2025. Measuring what matters: Construct validity in large language model benchmarks. In _The Thirty-ninth Annual Conference on Neural Information Processing Systems Datasets and Benchmarks Track_ .
- Anya Belz, Shubham Agarwal, Anastasia Shimorina, and Ehud Reiter. 2021. A systematic review of reproducibility research in natural language processing. In _Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume_ , pages 381–393, Online. Association for Computational Linguistics.
- Omar Benjelloun, Leonardo Martins Bianco, Isabelle Guyon, Thanh Gia Hieu Khuong, Jonathan Lebensold, Sebastian Lobentanzer, Luis Oala, Benedictus Kent Rachmat, Ihsan Ullah, Peyman Vahidi, and Joaquin Vanschoren. 2026. Croissant tasks: A metadata format for reproducible machine learning evaluations. _Preprint_ , arXiv:2605.29786.
- Stella Biderman, Hailey Schoelkopf, Lintang Sutawika, Leo Gao, Jonathan Tow, Baber Abbasi, Alham Fikri Aji, Pawan Sasanka Ammanamanchi, Sidney Black, Jordan Clive, Anthony DiPofi, Julen Etxaniz, Benjamin Fattori, Jessica Zosa Forde, Charles Foster, Jeffrey Hsu, Mimansa Jaiswal, Wilson Y. Lee, Haonan Li, and 11 others. 2026. Lessons from the trenches on reproducible evaluation of language models. _Preprint_ , arXiv:2405.14782.
- Florian Bordes, Candace Ross, Justine T Kao, Evangelia Spiliopoulou, and Adina Williams. 2025. Eval factsheets: A structured framework for documenting AI evaluations. _Preprint_ , arXiv:2512.04062.
- Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel Ziegler, Jeffrey Wu, Clemens Winter, and 12 others. 2020. Language models are few-shot learners. In _Advances in Neural Information Processing Systems_ , volume 33, pages 1877–1901. Curran Associates, Inc.
- Khaoula Chehbouni, Mohammed Haddou, Jackie CK Cheung, and Golnoosh Farnadi. 2025. Neither valid nor reliable? investigating the use of LLMs as judges. In _The Thirty-Ninth Annual Conference on Neural Information Processing Systems Position Paper Track_ .
- Wei-Lin Chiang, Lianmin Zheng, Ying Sheng, Anastasios N. Angelopoulos, Tianle Li, Dacheng Li, Banghua Zhu, Hao Zhang, Michael I. Jordan, Joseph E. Gonzalez, and Ion Stoica. 2024. Chatbot arena: An open platform for evaluating LLMs by human preference. In _Proceedings of the 41st International Conference on Machine Learning_ , ICML’24. JMLR.org.
- Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. 2018. Think you have solved question answering? try ARC, the AI2 reasoning challenge. _Preprint_ , arXiv:1803.05457.
- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training verifiers to solve math word problems. _Preprint_ , arXiv:2110.14168.
- Papers With Code. 2025. Papers with code: The latest in machine learning. https://paperswithcode.com. Site decommissioned July 2025; now redirects to https://huggingface.co/papers/trending.
- OpenCompass Contributors. 2023. OpenCompass: A universal evaluation platform for foundation models. https://github.com/open-compass/opencompass.
- Google DeepMind. 2026. Gemini 3.5: Frontier intelligence with action. https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-5/.
- DeepSeek-AI, Qihao Zhu, Daya Guo, Zhihong Shao, Dejian Yang, Peiyi Wang, Runxin Xu, Y. Wu, Yukun Li, Huazuo Gao, Shirong Ma, Wangding Zeng, Xiao Bi, Zihui Gu, Hanwei Xu, Damai Dai, Kai Dong, Liyue Zhang, Yishi Piao, and 21 others. 2024. Deepseek-coder-v2: Breaking the barrier of closed-source models in code intelligence. _Preprint_ , arXiv:2406.11931.

- Ruchira Dhar, Danae Sanchez Villegas, Antonia Karamolegkou, Alice Schiavone, Yifei Yuan, Xinyi Chen, Jiaang Li, Stella Frank, Laura De Grazia, Monorama Swain, Stephanie Brandl, Daniel Hershcovich, Anders Søgaard, and Desmond Elliott. 2025. Evalcards: A framework for standardized evaluation reporting. _Preprint_ , arXiv:2511.21695.

- Longxu Dou, Qian Liu, Guangtao Zeng, Jia Guo, Jiahui Zhou, Xin Mao, Ziqi Jin, Wei Lu, and Min Lin. 2024. Sailor: Open language models for south-East Asia. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: System Demonstrations_ , pages 424–435, Miami, Florida, USA. Association for Computational Linguistics.

- Yann Dubois, Percy Liang, and Tatsunori Hashimoto. 2024. Length-controlled alpacaeval: A simple debiasing of automatic evaluators. In _First Conference on Language Modeling_ .

- Hugging Face. 2026. Model cards — hugging face hub documentation. https://huggingface.co/docs/hub/model-cards.

- Leo Gao, Jonathan Tow, Baber Abbasi, Stella Biderman, Sid Black, Anthony DiPofi, Charles Foster, Laurence Golding, Jeffrey Hsu, Alain Le Noac’h, Haonan Li, Kyle McDonell, Niklas Muennighoff, Chris Ociepa, Jason Phang, Laria Reynolds, Hailey Schoelkopf, Aviya Skowron, Lintang Sutawika, and 5 others. 2024. The language model evaluation harness.

- Timnit Gebru, Jamie Morgenstern, Briana Vecchione, Jennifer Wortman Vaughan, Hanna Wallach, Hal Daumé III, and Kate Crawford. 2021. Datasheets for datasets. _Communications of the ACM_ , 64(12):86–92.

- Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, Nino Vieillard, Ramona Merhej, Sarah Perrin, Tatiana Matejovicova, Alexandre Ramé, Morgane Rivière, Louis Rouillard, Thomas Mesnard, Geoffrey Cideron, Jean bastien Grill, Sabela Ramos, Edouard Yvinec, Michelle Casbon, Etienne Pot, Ivo Penchev, and 197 others. 2025. Gemma 3 technical report. _Preprint_ , arXiv:2503.19786.

- Gemma Team, Thomas Mesnard, Cassidy Hardin, Robert Dadashi, Surya Bhupatiraju, Shreya Pathak, Laurent Sifre, Morgane Rivière, Mihir Sanjay Kale, Juliette Love, Pouya Tafti, Léonard Hussenot, Pier Giuseppe Sessa, Aakanksha Chowdhery, Adam Roberts, Aditya Barua, Alex Botev, Alex Castro-Ros, Ambrose Slone, and 89 others. 2024a. Gemma: Open models based on gemini research and technology. _Preprint_ , arXiv:2403.08295.

- Gemma Team, Morgane Riviere, Shreya Pathak, Pier Giuseppe Sessa, Cassidy Hardin, Surya Bhupatiraju, Léonard Hussenot, Thomas Mesnard, Bobak Shahriari, Alexandre Ramé, Johan Ferret, Peter Liu, Pouya Tafti, Abe Friesen, Michelle Casbon, Sabela Ramos, Ravin Kumar, Charline Le Lan, Sammy Jerome, and 179 others. 2024b. Gemma 2: Improving open language models at a practical size. _Preprint_ , arXiv:2408.00118.

- Avijit Ghosh, Anka Reuel, Jenny Chim, Wm. Matthew Kennedy, Srishti Yadav, Jennifer Mickel, Yanan Long, Andrew Tran, Anastassia Kornilova, Damian Stachura, Kevin Klyman, Felix Friedrich, Jeba Sania, Jan Batzner, Anoop Mishra, Eliya Habba, Yixiong Hao, Nathan Heath, Shalaleh Rismani, and 29 others. 2026. Evaluation cards: An interpretive layer for AI evaluation reporting. _Preprint_ , arXiv:2606.09809.

- Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, Amy Yang, Angela Fan, Anirudh Goyal, Anthony Hartshorn, Aobo Yang, Archi Mitra, Archie Sravankumar, Artem Korenev, Arthur Hinsvark, and 542 others. 2024. The llama 3 herd of models. _Preprint_ , arXiv:2407.21783.

- Dirk Groeneveld, Iz Beltagy, Evan Walsh, Akshita Bhagia, Rodney Kinney, Oyvind Tafjord, Ananya Jha, Hamish Ivison, Ian Magnusson, Yizhong Wang, Shane Arora, David Atkinson, Russell Authur, Khyathi Chandu, Arman Cohan, Jennifer Dumas, Yanai Elazar, Yuling Gu, Jack Hessel, and 24 others. 2024. OLMo: Accelerating the science of language models. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 15789–15809, Bangkok, Thailand. Association for Computational Linguistics.

- Odd Erik Gundersen and Sigbjørn Kjensmo. 2018. State of the art: Reproducibility in artificial intelligence. In _Proceedings of the Thirty-Second AAAI Conference on Artificial Intelligence_ .

- Nathan Habib, Clémentine Fourrier, Hynek Kydlíˇcek, Thomas Wolf, and Lewis Tunstall. 2023. LightEval: A lightweight framework for LLM evaluation. https://github.com/huggingface/lighteval.

- Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. 2021a. Measuring massive multitask language understanding. In _International Conference on Learning Representations_ .

- Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. 2021b. Measuring mathematical problem solving with the MATH dataset. In _Thirtyfifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 2)_ .

- Hugging Face. 2024. Open LLM leaderboard v2 — about. https://huggingface.co/docs/leaderboards/en/open_llm_leaderboard/about. Evaluations run on a fork of the EleutherAI Language Model Evaluation Harness; BBH scored 3-shot, acc_norm. Accessed 2026-07-02.

- Hamish Ivison, Yizhong Wang, Valentina Pyatkin, Nathan Lambert, Matthew Peters, Pradeep Dasigi, Joel Jang, David Wadden, Noah A. Smith, Iz Beltagy, and Hannaneh Hajishirzi. 2023. Camels in a changing climate: Enhancing LM adaptation with tulu 2. _Preprint_ , arXiv:2311.10702.

- Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, Lélio Renard Lavaud, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Thibaut Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. 2023. Mistral 7b. _Preprint_ , arXiv:2310.06825.

- Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik R Narasimhan. 2024. SWE-bench: Can language models resolve real-world github issues? In _The Twelfth International Conference on Learning Representations_ .

- Sanghoon Kim, Dahyun Kim, Chanjun Park, Wonsung Lee, Wonho Song, Yunsu Kim, Hyeonwoo Kim, Yungi Kim, Hyeonju Lee, Jihoo Kim, Changbae Ahn, Seonghoon Yang, Sukyung Lee, Hyunbyung Park, Gyoungjin Gim, Mikyoung Cha, Hwalsuk Lee, and Sunghun Kim. 2024. SOLAR 10.7B: Scaling large language models with simple yet effective depth upscaling. In _Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 6: Industry Track)_ , pages 23–35, Mexico City, Mexico. Association for Computational Linguistics.

- KimiTeam, Ding Ding, Zeqian Ju, Yichong Leng, Songxiang Liu, Tong Liu, Zeyu Shang, Kai Shen, Wei Song, Xu Tan, Heyi Tang, Zhengtao Wang, Chu Wei, Yifei Xin, Xinran Xu, Jianwei Yu, Yutao Zhang, Xinyu Zhou, Y. Charles, and 21 others. 2025. Kimiaudio technical report. _Preprint_ , arXiv:2504.18425.

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles_ , pages 611–626.

- Hynek Kydlíˇcek, Alina Lozovskaya, Nathan Habib, and Clémentine Fourrier. 2025. Fixing Open LLM Leaderboard with Math-Verify. https://huggingface.co/blog/math_verify_leaderboard. HuggingFace Blog, February 2025.

- Hanwool Lee, Dasol Choi, Sooyong Kim, Ilgyun Jung, Sangwon Baek, Guijin Son, Inseong Hwang, Naeun Lee, and Seunghyeok Hong. 2026. Redefining evaluation standards: A unified framework for evaluating the Korean capabilities of language models. In _Proceedings of the Fifteenth Language Resources and Evaluation Conference_ , pages 4414–4422, Palma de Mallorca, Spain. ELRA Language Resource Association.

- Gavin Leech, Juan J. Vazquez, Niclas Kupper, Misha Yagudin, and Laurence Aitchison. 2024. Questionable practices in machine learning. _Preprint_ , arXiv:2407.12220.

- Percy Liang, Rishi Bommasani, Tony Lee, Dimitris Tsipras, Dilara Soylu, Michihiro Yasunaga, Yian Zhang, Deepak Narayanan, Yuhuai Wu, Ananya Kumar, Benjamin Newman, Binhang Yuan, Bobby Yan, Ce Zhang, Christian Cosgrove, Christopher D Manning, Christopher Re, Diana Acosta-Navas, Drew A. Hudson, and 31 others. 2023. Holistic evaluation of language models. _Transactions on Machine Learning Research_ . Featured Certification, Expert Certification, Outstanding Certification.

- Bill Yuchen Lin, Yuntian Deng, Khyathi Chandu, Abhilasha Ravichander, Valentina Pyatkin, Nouha Dziri, Ronan Le Bras, and Yejin Choi. 2025. Wildbench: Benchmarking LLMs with challenging tasks from real users in the wild. In _The Thirteenth International Conference on Learning Representations_ .

- Stephanie Lin, Jacob Hilton, and Owain Evans. 2022. TruthfulQA: Measuring how models mimic human falsehoods. In _Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 3214–3252, Dublin, Ireland. Association for Computational Linguistics.

- Jiang Liu, Jialian Wu, Xiaodong Yu, Yusheng Su, Prakamya Mishra, Gowtham Ramesh, Sudhanshu Ranjan, Chaitanya Manem, Ximeng Sun, Ze Wang, Pratik Prabhanjan Brahma, Zicheng Liu, and Emad Barsoum. 2025. Instella: Fully open language models with stellar performance. _Preprint_ , arXiv:2511.10628.

- Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. 2023. Is your code generated by ChatGPT really correct? rigorous evaluation of large language models for code generation. In _Proceedings of the 37th International Conference on Neural Information Processing Systems_ , NIPS ’23, Red Hook, NY, USA. Curran Associates Inc.

- Anton Lozhkov, Raymond Li, Loubna Ben Allal, Federico Cassano, Joel Lamy-Poirier, Nouamane Tazi, Ao Tang, Dmytro Pykhtar, Jiawei Liu, Yuxiang Wei, Tianyang Liu, Max Tian, Denis Kocetkov, Arthur Zucker, Younes Belkada, Zijian Wang, Qian Liu, Dmitry Abulkhanov, Indraneil Paul, and 47 others. 2024. Starcoder 2 and the stack v2: The next generation. _Preprint_ , arXiv:2402.19173.

- Quentin Malartic, Nilabhra Roy Chowdhury, Ruxandra Cojocaru, Mugariya Farooq, Giulia Campesan, Yasser Abdelaziz Dahou Djilali, Sanath Narayan, Ankit Singh, Maksim Velikanov, Basma El Amel Boussaha, Mohammed Al-Yafeai, Hamza Alobeidli, Leen Al Qadi, Mohamed El Amine Seddik, Kirill Fedyanin, Reda Alami, and Hakim Hacid. 2024. Falcon2-11b technical report. _Preprint_ , arXiv:2407.14885.

- Sachin Mehta, Mohammad Hossein Sekhavat, Qingqing Cao, Maxwell Horton, Yanzi Jin, Chenfan Sun, Iman Mirzadeh, Mahyar Najibi, Dmitry Belenko, Peter Zatloukal, and Mohammad Rastegari. 2024. OpenELM: An efficient language model family with open training and inference framework. _Preprint_ , arXiv:2404.14619.

- Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. 2018. Can a suit of armor conduct electricity? a new dataset for open book question answering. In _Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing_ , pages 2381–2391, Brussels, Belgium. Association for Computational Linguistics.

- Evan Miller. 2024. Adding error bars to evals: A statistical approach to language model evaluations. _arXiv preprint arXiv:2411.00640_ .

- Mayank Mishra, Matt Stallone, Gaoyuan Zhang, Yikang Shen, Aditya Prasad, Adriana Meza Soria, Michele Merler, Parameswaran Selvam, Saptha Surendran, Shivdeep Singh, Manish Sethi, Xuan-Hong Dang, Pengyuan Li, Kun-Lung Wu, Syed Zawad, Andrew Coleman, Matthew White, Mark Lewis, Raju Pavuluri, and 27 others. 2024. Granite code models: A family of open foundation models for code intelligence. _Preprint_ , arXiv:2405.04324.

- Margaret Mitchell, Simone Wu, Andrew Zaldivar, Parker Barnes, Lucy Vasserman, Ben Hutchinson, Elena Spitzer, Inioluwa Deborah Raji, and Timnit Gebru. 2019. Model cards for model reporting. In _Proceedings of the Conference on Fairness, Accountability, and Transparency_ , FAT* ’19, page 220–229, New York, NY, USA. Association for Computing Machinery.

- Moran Mizrahi, Guy Kaplan, Dan Malkin, Rotem Dror, Dafna Shahaf, and Gabriel Stanovsky. 2024. State of what art? a call for multi-prompt LLM evaluation. _Transactions of the Association for Computational Linguistics_ , 12:933–949.

- Aidar Myrzakhan, Sondos Mahmoud Bsharat, and Zhiqiang Shen. 2024. Open-LLM-Leaderboard: From multi-choice to open-style questions for LLMs evaluation, benchmark, and arena. _Preprint_ , arXiv:2406.07545.

- Raymond Ng, Thanh Ngan Nguyen, Huang Yuli, Tai Ngee Chia, Leong Wai Yi, Wei Qi Leong, Xianbin Yong, Jian Gang Ngui, Yosephine Susanto, Nicholas Cheng, Hamsawardhini Rengarajan, Peerat Limkonchotiwat, Adithya Venkatadri Hulagadri, Kok Wai Teng, Yeo Yeow Tong, Bryan Siow, Wei Yi Teo, Tan Choon Meng, Brandon Ong, and 11 others. 2025. SEA-LION: Southeast Asian languages in one network. In _Proceedings of the 14th International Joint Conference on Natural Language Processing and the 4th Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics_ , pages 512–526, Mumbai, India. The Asian Federation of Natural Language Processing and The Association for Computational Linguistics.

- Shishir G. Patil, Huanzhi Mao, Fanjia Yan, Charlie Cheng-Jie Ji, Vishnu Suresh, Ion Stoica, and Joseph E. Gonzalez. 2025. The Berkeley function calling leaderboard (BFCL): From tool use to agentic evaluation of large language models. In _Proceedings of the 42nd International Conference on Machine Learning (ICML)_ .

- Jianxiang Peng, Junhao Li, Hongxiang Wang, Haocheng Lyu, Hui Guo, Siyi Hao, Shaowei Zhang, Bojian Xiong, Chuang Liu, Yuqi Ren, and Deyi Xiong. 2026. DEP: A decentralized evaluation protocol and toolkit for large language models. In _Proceedings of the 35th ACM International Conference on Information and Knowledge Management_ , CIKM ’26, page 9223–9228, New York, NY, USA. Association for Computing Machinery.

- Joelle Pineau, Philippe Vincent-Lamarre, Koustuv Sinha, Vincent Lariviere, Alina Beygelzimer, Florence d’Alche Buc, Emily Fox, and Hugo Larochelle. 2021. Improving reproducibility in machine learning research(a report from the neurips 2019 reproducibility program). _Journal of Machine Learning Research_ , 22(164):1–20.

- Qwen Team, An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jingren Zhou, Junyang Lin, and 24 others. 2025. Qwen2.5 technical report. _Preprint_ , arXiv:2412.15115.

- David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. 2024. GPQA: A graduate-level google-proof q&a benchmark. In _First Conference on Language Modeling_ .

- Reka Team, Aitor Ormazabal, Che Zheng, Cyprien de Masson d’Autume, Dani Yogatama, Deyu Fu, Donovan Ong, Eric Chen, Eugenie Lamprecht, Hai Pham, Isaac Ong, Kaloyan Aleksiev, Lei Li, Matthew Henderson, Max Bain, Mikel Artetxe, Nishant Relan, Piotr Padlewski, Qi Liu, and 7 others. 2024. Reka core, flash, and edge: A series of powerful multimodal language models. _Preprint_ , arXiv:2404.12387.

- Baptiste Rozière, Jonas Gehring, Fabian Gloeckle, Sten Sootla, Itai Gat, Xiaoqing Ellen Tan, Yossi Adi, Jingyu Liu, Romain Sauvestre, Tal Remez, Jérémy Rapin, Artyom Kozhevnikov, Ivan Evtimov, Joanna Bitton, Manish Bhatt, Cristian Canton Ferrer, Aaron Grattafiori, Wenhan Xiong, Alexandre Défossez, and 7 others. 2024. Code llama: Open foundation models for code. _Preprint_ , arXiv:2308.12950.

- Oscar Sainz, Jon Campos, Iker García-Ferrero, Julen Etxaniz, Oier Lopez de Lacalle, and Eneko Agirre. 2023. NLP evaluation in trouble: On the need to measure LLM data contamination for each benchmark. In _Findings of the Association for Computational Linguistics: EMNLP 2023_ , pages 10776–10787, Singapore. Association for Computational Linguistics.

- Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. 2021. Winogrande: An adversarial winograd schema challenge at scale. _Commun. ACM_ , 64(9):99–106.

- Shivalika Singh, Yiyang Nan, Alex Wang, Daniel D’souza, Sayash Kapoor, Ahmet Üstün, Sanmi Koyejo, Yuntian Deng, Shayne Longpre, Noah A. Smith, Beyza Ermis, Marzieh Fadaee, and Sara Hooker. 2026. The leaderboard illusion. In _The Thirty-ninth Annual Conference on Neural Information Processing Systems Datasets and Benchmarks Track_ .

- Anna Sokol, Elizabeth Daly, Michael Hind, David Piorkowski, Xiangliang Zhang, Nuno Moniz, and Nitesh Chawla. 2025. Benchmarkcards: Standardized documentation for large language model benchmarks. In _Advances in Neural Information Processing Systems_ , volume 38. Curran Associates, Inc.

- Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc Le, Ed Chi, Denny Zhou, and Jason Wei. 2023. Challenging BIG-bench tasks and whether chain-of-thought can solve them. In _Findings of the Association for Computational Linguistics: ACL 2023_ , pages 13003–13051, Toronto, Canada. Association for Computational Linguistics.

- Zhi Rui Tam, Cheng-Kuang Wu, Yi-Lin Tsai, Chieh-Yen Lin, Hung-yi Lee, and Yun-Nung Chen. 2024. Let me speak freely? a study on the impact of format restrictions on large language model performance. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: Industry Track_ , pages 1218–1236, Miami, Florida, US. Association for Computational Linguistics.

- Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, Dan Bikel, Lukas Blecher, Cristian Canton Ferrer, Moya Chen, Guillem Cucurull, David Esiobu, Jude Fernandes, Jeremy Fu, Wenyin Fu, and 49 others. 2023. Llama 2: Open foundation and fine-tuned chat models. _Preprint_ , arXiv:2307.09288.

- Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. 2024. MMLU-Pro: A more robust and challenging multi-task language understanding benchmark. In _Advances in Neural Information Processing Systems (Datasets and Benchmarks Track)_ , volume 37.

- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, and 41 others. 2025. Qwen3 technical report. _Preprint_ , arXiv:2505.09388.

- Xiang Yue, Tuney Zheng, Ge Zhang, and Wenhu Chen. 2024. MAmmoTH2: Scaling instructions from the web. In _Advances in Neural Information Processing Systems_ , volume 37, pages 90629–90660. Curran Associates, Inc.

- Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. 2019. HellaSwag: Can a machine really finish your sentence? In _Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics_ , pages 4791–4800, Florence, Italy. Association for Computational Linguistics.

- Peiyuan Zhang, Guangtao Zeng, Tianduo Wang, and Wei Lu. 2024. Tinyllama: An open-source small language model. _Preprint_ , arXiv:2401.02385.

- Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric Xing, Hao Zhang, Joseph Gonzalez, and Ion Stoica. 2023. Judging LLM-as-a-Judge with MT-Bench and chatbot arena. In _Advances in Neural Information Processing Systems_ , volume 36, pages 46595–46623. Curran Associates, Inc.

- Terry Yue Zhuo, Minh Chien Vu, Jenny Chim, Han Hu, Wenhao Yu, Ratnadira Widyasari, Imam Nur Bani Yusuf, Haolan Zhan, Junda He, Indraneil Paul, Simon Brunner, Chen GONG, James Hoang, Armel Zebaze, Xiaoheng Hong, Wen-Ding Li, Jean Kaddour, Ming Xu, Zhihan Zhang, and 14 others. 2025. Bigcodebench: Benchmarking code generation with diverse function calls and complex instructions. In _International Conference on Learning Representations_ , volume 2025, pages 66602–66656.

## A1 Code and Data Availability

The code, reproduction scripts, and saved experiment outputs accompanying this paper are available in the EvalSpec GitHub release v1.0.0. The evaluation records and the annotations used in the extraction audits are available in the EvalSpec dataset on Hugging Face. The release README explains how to download the dataset, recompute the statistics, audit the results, and verify the case-study scores.

## A2 LLM Extraction Configuration

Table 3 lists the configuration used for all arXiv-paper extraction. Each paper was processed in one chat-completion request that carried the same extraction instruction (App. A2.1) followed by the paper’s full text, fetched as arXiv HTML. The resulting records are audited in §3.2, with per-paper detail in App. A3.

### A2.1 Extraction Prompt

The extraction instruction is reproduced below in full, as sent to the model. It is split into six parts for readability; the model receives them concatenated as a single user message, in this order. The two runtime placeholders (Table 3) are kept symbolic. Long lines are wrapped for typesetting; no other changes were made.

#### Extraction prompt (part 1 of 6): role, task, and global configuration fields

You are an expert at reading ML papers. Extract evaluation results and configuration for ALL models evaluated in this paper.

The paper's primary model(s): {own_model} Mark these (and their variants/sizes) as is_baseline=false.

Mark ALL other models as is_baseline=true.

| Parameter         | Value                                                                          |
| ----------------- | ------------------------------------------------------------------------------ |
| Extraction model  | anthropic/claude-haiku-4.5                                                     |
| API               | OpenRouter chat completions                                                    |
| Requests          | one per paper (single call)                                                    |
| Temperature       | 0.0                                                                            |
| Max output tokens | not set (provider default)                                                     |
| Request timeout   | 120 s                                                                          |
| Input             | arXiv HTML rendered to plain text                                              |
| Input budget      | 100,000 characters, with section-aware truncation for longer papers            |
| Placeholders      | {own_model}: the paper’s primary model name(s); {text}: the paper’s plain text |
| Extraction dates  | 44 papers on 2026-05-24; 54 on 2026-06-25; 2 in April 2026                     |

Table 3: Configuration of the LLM extraction pipeline. Extraction dates are recorded per record (retrieved_timestamp); the two April-2026 extractions are arXiv:2404.00934 and arXiv:2506.05176.

1. "global_config" -- shared evaluation settings across all models/benchmarks:

- eval_harness: string or null. The named evaluation framework, ONLY if the paper explicitly names one. Use the EXACT VERBATIM name the paper gives the tool -- INCLUDING when the paper renames its own fork or extension. Do NOT canonicalize a custom-named fork to its parent library. Examples: if the paper says "We release our Prompted Language Model Evaluation Harness", the value is "Prompted Language Model Evaluation Harness" (the fork's name), NOT "lm-evaluation-harness" (the parent). If the paper says "we use lm-evaluation-harness package (Gao et al., 2021)", the value is "lm-evaluation-harness" (the paper's actual wording). If the paper says "eval-harness [Gao et al., 2023]", use "eval-harness". Common tools: "lm-evaluation-harness", "Evalverse", "HAI-LLM", "Catwalk", "bigcode-evaluation-harness", "lighteval", "mteb". For internal/proprietary tools without a public name, use "internal". Use null if the paper says nothing about evaluation infrastructure.
- eval_harness_applies_to_all: boolean. Set to true ONLY when the paper explicitly says the named harness was used for EVERY benchmark (e.g., "all evaluations were run with lm-eval-harness"). Set to false (the default) when the paper attributes the harness to only some benchmarks (e.g., "we used X for the commonsense reasoning suite") or when the paper names a harness in passing without specifying coverage. WHEN IN DOUBT, USE FALSE.
- eval_library_version: string or null (version of the evaluation framework)
- seed: integer or list (random seeds used)

#### Extraction prompt (part 2 of 6): per-model and per-benchmark fields

2. "models" -- an array of objects, one per model evaluated. Each model object has:

- model_name: string (e.g., "Llama-3-8B", "GPT-4", "Qwen2-72B-Instruct")
- model_family: string or null (e.g., "Llama 3", "GPT-4", "Qwen2")
- developer: string or null (organization that created the model, e.g., "Meta", "OpenAI", "DeepSeek")

Return a JSON object with:

- is_baseline: boolean (true=comparison model, false=paper's own model)
- benchmarks: array of objects, one per benchmark. Each benchmark has:
- benchmark_name: string (e.g., "MMLU", "GSM8K", "HumanEval")
- score: number or null (the reported score/accuracy)
- metric_name: string (e.g., "accuracy", "pass@1", "F1", "perplexity")
- lower_is_better: boolean or null (true for perplexity/loss, false for accuracy/F1)
- score_range: string or null (e.g., "0-100", "0-1", "1-inf")
- n_shot: integer or null
- temperature: float or null
- prompt_template: string or null (e.g., "chain-of-thought", "direct")
- decoding_strategy: string or null (e.g., "greedy", "nucleus sampling")

#### Extraction prompt (part 3 of 6): per-benchmark harness attribution rules

- eval_harness: string or null. Per-benchmark harness assignment. Set to the named harness ONLY if the paper EXPLICITLY attributes THIS specific benchmark to that harness (e.g., "we use lm-eval-harness for MMLU"). DO NOT set this just because the paper names a harness somewhere -- many papers use the named harness for some benchmarks but use different pipelines for others. **Use the EXACT VERBATIM fork name from the paper** -- if the paper says "Prompted Language Model Evaluation Harness", that is the value (not "lm-evaluation-harness"). The benchmark-level eval_harness MUST match the global_config.eval_harness string when the benchmark is in the group covered by the named tool. **Group attributions count**: if the paper attributes the named harness to a specific group of benchmarks (e.g., "our open-access models", "the commonsense reasoning suite", "for chain-of-thought results", "across all aforementioned tasks"), set this field for every benchmark that fits the described group -- not only the benchmarks named in the same sentence as the harness. Leave as null when the benchmark is run via any of:

* a generative-task pipeline (machine translation like FLORES, summarization like XLSum)

#### Extraction prompt (part 4 of 6): few-shot examples

Example 1 -- paper names a harness for ALL benchmarks (Sheared-LLaMA-style):

```json
{
  "global_config": {
    "eval_harness": "lm-evaluation-harness",
    "eval_harness_applies_to_all": true,
    "eval_library_version": null,
    "seed": null
  },
  "models": [
    {
      "model_name": "ExampleModel-7B",
      "model_family": "ExampleModel",
      "developer": "ExampleOrg",
      "is_baseline": false,
      "benchmarks": [
        {
          "benchmark_name": "MMLU",
          "score": 68.4,
          "metric_name": "accuracy",
          "lower_is_better": false,
          "score_range": "0-100",
          "n_shot": 5,
          "temperature": null,
          "prompt_template": "direct",
          "decoding_strategy": "greedy",
          "eval_harness": "lm-evaluation-harness"
        },
        {
          "benchmark_name": "HellaSwag",
          "score": 75.2,
          "metric_name": "accuracy",
          "lower_is_better": false,
          "score_range": "0-100",
          "n_shot": 0,
          "temperature": null,
          "prompt_template": "direct",
          "decoding_strategy": "greedy",
          "eval_harness": "lm-evaluation-harness"
        }
      ]
    }
  ]
}
```

#### Extraction prompt (part 5 of 6): few-shot examples, continued

- an LLM-as-judge evaluation (e.g., GPT-4 win-rates, dolly open-ended)

- a human-rater evaluation

- a code-execution sandbox (HumanEval, MBPP) when the paper does not name the harness

- a proof-assistant evaluation (Isabelle, Lean, Coq)

- a majority-voting / self-consistency aggregation beyond the harness's default

- a separate pipeline the paper describes (custom probes, MTEB embedding eval, HELM, etc.) that is distinct from the named harness

- any benchmark for which the paper does not explicitly say (directly or via a group attribution) which tool produced the score

Include ALL models mentioned in results tables -- both the paper's own models AND baselines/competitors.

Focus on EVALUATION SETUP, not training. Only extract what is EXPLICITLY stated. Use null for fields where no information is found.

Example 2 -- paper names a harness for SOME benchmarks but not others (Aya-23-style, Nemotron-4-style):

```json
{
"global_config": {
"eval_harness": "lm-evaluation-harness",
"eval_harness_applies_to_all": false,
"eval_library_version": null,
"seed": null
},
"models": [
{
"model_name": "ExampleModel-7B",
"model_family": "ExampleModel",
"developer": "ExampleOrg",
"is_baseline": false,
"benchmarks": [
{
"benchmark_name": "MMLU",
"score": 68.4,
"metric_name": "accuracy",
"n_shot": 5,
"prompt_template": "direct",
"decoding_strategy": "greedy",
```

#### Extraction prompt (part 6 of 6): few-shot examples (continued), closing instruction, and paper text

## A3 Score-Verification Audit Detail

Table 4 reports per-paper entry counts, precision, and recall for the score-extraction audit (§3.2).

| Paper                                          | arXiv ID   | Entries | Prec. | Rec.  |
| ---------------------------------------------- | ---------- | ------- | ----- | ----- |
| Kimi-Audio (KimiTeam et al.,2025)              | 2504.18425 | 249     | 86.7% | 100%  |
| Mistral 7B (Jiang et al.,2023)                 | 2310.06825 | 62      | 100%  | 96.9% |
| Llama-Embed-Nemotron-8B (Babakhin et al.,2025) | 2511.07025 | 280     | 100%  | 98.2% |
| Sailor (Dou et al.,2024)                       | 2404.03608 | 205     | 100%  | 83.3% |
| Phi-4-reasoning-vision (Aneja et al.,2026)     | 2603.03975 | 150     | 100%  | 100%  |
| Instella (Liu et al.,2025)                     | 2511.10628 | 322     | 99.7% | 79.7% |
| SOLAR 10.7B (Kim et al.,2024)                  | 2312.15166 | 168     | 100%  | 85.7% |
| TinyLlama (Zhang et al.,2024)                  | 2401.02385 | 105     | 92.4% | 100%  |
| Phi-3 (Abdin et al.,2024)                      | 2404.14219 | 276     | 100%  | 51.9% |
| Gemma 2 (Gemma Team et al.,2024b)              | 2408.00118 | 210     | 96.2% | 81.4% |
| Total                                          |            | 2,027   | 97.5% | 81.4% |

Table 4: Per-paper entries, precision, and recall in the score-extraction audit. Precision is the share of extracted triples that match the paper; recall is the share of the paper’s table entries that were recovered correctly.

## A4 Harness and Metadata Audit Methodology

For each of the ten audit papers, we retrieved the arXiv HTML and manually verified the extractor’s per-row eval_library.name value against the complete source paper, including its appendices. The audit operates at the (model, benchmark) row level rather than the paper level, because a single paper can use a named harness for some benchmarks and a separate pipeline (machine-translation suite, code sandbox, LLM-as-judge, proof assistant) for others.

**Strict-match rubric** A row is TRUE only if the extractor’s harness label names the tool that the paper attributes to that (model, benchmark) cell. Name variants of the same library are interchangeable: “eval-harness”, “lm-evaluation-harness”, “Language Model Evaluation Harness”, and “LM-Evaluation Harness” all refer to EleutherAI’s library. A separately released fork (e.g., BLOOM’s Prompted Language Model Evaluation Harness, a promptsource-extended fork) requires a verbatim match: the extractor must return the fork’s name, not the parent library’s, because the two tools can produce different scores on the same input.

**Sample composition** The WITH-HARNESS pool has five papers (BLOOM, Llemma, Sheared LLaMA, Aya 23, Nemotron-4 15B) covering 817 audit rows; the WITHOUT-HARNESS pool has five (Code Llama, Mamba, Reka, Jamba, a Llama-2-related survey paper) covering 869 abstention rows. The two pools are disjoint from the score-verification sample (App. A3).

**Metadata-field audit** The third audit (§3.2) covered every populated value of n_shot, temperature, prompt_template, and decoding_strategy in the records of six papers disjoint from both pools above (Table 5). Gemini 3.5 Flash (DeepMind, 2026) read each paper at temperature 0 and judged every value as _matching_ (the paper states the value), _contradicting_ (the paper states a different value), or _unstated_ (the paper is silent, so the value is a pipeline default or guess), using the prompt below.

| Paper                                        | arXiv ID   | Values    | Stated    | Agr.      | Def.      |
| -------------------------------------------- | ---------- | --------- | --------- | --------- | --------- |
| StarCoder 2 (Lozhkov et al., 2024)           | 2402.19173 | 1,595     | 800       | 98.8%     | 49.8%     |
| DeepSeek-Coder-V2 (DeepSeek-AI et al., 2024) | 2406.11931 | 1,113     | 401       | 100%      | 64.0%     |
| Granite Code (Mishra et al., 2024)           | 2405.04324 | 1,070     | 752       | 91.0%     | 29.7%     |
| Gemma 3 (Gemma Team et al., 2025)            | 2503.19786 | 989       | 829       | 95.7%     | 16.2%     |
| Qwen3 (Yang et al., 2025)                    | 2505.09388 | 750       | 550       | 100%      | 26.7%     |
| OpenELM (Mehta et al., 2024)                 | 2404.14619 | 576       | 184       | 100%      | 68.1%     |
| **Total**                                    |            | **6,093** | **3,516** | **96.8%** | **42.3%** |

Table 5: Metadata-field audit by paper. Values is the count of populated n_shot, temperature, prompt_template, and decoding_strategy entries; Stated counts values the paper explicitly states; Agr. (agreement) is the share of stated values matching the extraction; Def. (defaults) is the share of values the paper never states.

#### Metadata-audit judge prompt

You are auditing metadata extracted from an ML paper. For each row below, a pipeline extracted a value for a field describing how a benchmark was evaluated:

- n_shot: number of in-context examples
- temperature: sampling temperature
- prompt_template: e.g. "direct", "chain-of-thought"
- decoding_strategy: e.g. "greedy", "nucleus sampling"

Read the paper text and judge each row:

- "matching": the paper explicitly states this value (for this benchmark, or as a clearly applicable global statement) and it agrees with the extracted value.
- "contradicting": the paper explicitly states a different value.
- "unstated": the paper does not state any value for this field/benchmark, so the extracted value cannot come from the paper (it is a guess or a default).

Judge ONLY from the paper text. Return ONLY a JSON array, one object per row: {"row_id": <int>, "verdict": "matching"|"contradicting"|"unstated", "found": <value stated in the paper, or null>}

Rows to judge: {rows}

Paper text: {text}

| Field               | Full dataset | 10-source subset | 9-source (excl. OLv2) |
| ------------------- | ------------ | ---------------- | --------------------- |
| n_shot              | 80.5%        | 98.0%            | 71.0%                 |
| harness<sup>†</sup> | 63.2%        | 93.2%            | 0.0%                  |
| chain_of_thought    | 50.0%        | 77.6%            | 0.0%                  |
| prompt_template     | 14.1%        | 0.0%             | 0.0%                  |
| temperature         | 3.1%         | 0.0%             | 0.0%                  |

Table 6: Metadata coverage: share of records with a non-null, non-unknown value under any provenance tag (§3.1). Full dataset: 46,559 records from 12 sources. 10-source subset: 28,755 leaderboard records, excluding the arXiv extraction and Papers With Code sources. The 9-source column removes OLv2, leaving 1,965 leaderboard records.<sup>†</sup> The harness row includes documentation-inferred values (lm_eval assigned to every OLv2 record from platform documentation, not returned by the source API); no leaderboard API returns a harness field.

Table 7 breaks coverage down by source. Only OLv2 has harness or CoT coverage, both documentation-inferred; across the other nine sources, harness, prompt template, temperature, and CoT are uniformly 0.0%. Only the shot count survives, where the leaderboard’s protocol fixes it.

| Source        | _N_    | shot | harn<sup>†</sup> | prom. | temp | CoT  |
| ------------- | ------ | ---- | ---------------- | ----- | ---- | ---- |
| OLv2          | 26,790 | 100  | 100              | 0     | 0    | 83.3 |
| AlpacaEval 2  | 446    | 100  | 0                | 0     | 0    | 0    |
| BFCL          | 327    | 100  | 0                | 0     | 0    | 0    |
| BigCodeBench  | 280    | 100  | 0                | 0     | 0    | 0    |
| Chatbot Arena | 218    | 0    | 0                | 0     | 0    | 0    |
| EvalPlus      | 214    | 100  | 0                | 0     | 0    | 0    |
| HF Model Card | 207    | 5.8  | 0                | 0     | 0    | 0    |
| WildBench     | 122    | 0    | 0                | 0     | 0    | 0    |
| SWE-bench     | 117    | 100  | 0                | 0     | 0    | 0    |
| MT-Bench      | 34     | 0    | 0                | 0     | 0    | 0    |

Table 7: Per-source metadata coverage (%) for the ten leaderboard sources (§3.3); OLv2 (top) is separated from the other nine.<sup>†</sup> Harness is documentation-inferred, not source-reported (cf. Table 6).

## A5 Metadata Coverage Table

Table 6 reports the numerical values underlying the coverage bar chart in Figure 2 (§3.3).

## A6 Raw OLv2 API Record

A single record shows what a source API returns before harmonization (§3.3). The dataset behind the OLv2 leaderboard (open-llm-leaderboard/contents, which also serves its API (Hugging Face, 2024)) carries 36 columns per model. Figure 6 reproduces the complete row for google/gemma-2-9b as the JSON object returned by the dataset’s public API (retrieved 2026-07-30; identical to the snapshot from which our corpus was built). Emoji in field names are transliterated in brackets, and the HTML display anchor in the Model field is truncated; no other change was made.

{ "eval_name": "google_gemma-2-9b_bfloat16", "Precision": "bfloat16", "Type": "[green] pretrained", "T": "[green]", "Weight type": "Original", "Architecture": "Gemma2ForCausalLM", "Model": "<a target=\"_blank\" href=\"https://huggingface.co/google/gemma-2-9b\", "fullname": "google/gemma-2-9b", "Model sha": "beb0c08e9eeb0548f3aca2ac8707928", "Average [up]": 21.205286776100692, "Hub License": "gemma", "Hub [hearts]": 653, "#Params (B)": 9.0, "Available on the hub": true, "MoE": false, "Flagged": false, "Chat Template": false, "CO2 cost (kg)": 8.61623967949076, "IFEval Raw": 0.20398320899657355, "IFEval": 20.398320899657357, "BBH Raw": 0.5377373397621884, "BBH": 34.09681853589784, "MATH Lvl 5 Raw": 0.13444108761329304, "MATH Lvl 5": 13.444108761329304, "GPQA Raw": 0.3288590604026846, "GPQA": 10.514541387024611, "MUSR Raw": 0.4461145833333333, "MUSR": 14.297656250000001, "MMLU-PRO Raw": 0.4103224734042553, "MMLU-PRO": 34.48027482269504, "Merged": false, "Official Providers": true, "Upload To Hub Date": "2024-06-24", "Submission Date": "2024-07-11", "Generation": 0, "Base Model": "google/gemma-2-9b" }

Figure 6: The complete OLv2 API response for google/gemma-2-9b.

Three observations follow. First, the payload identifies the evaluated artifact precisely: the exact weight revision (Model sha), the numeric precision, and whether a chat template was applied. Second, every benchmark carries both a raw and a display value, and the two differ materially (BBH 53.77 vs. 34.10, the pair discussed in §5; GPQA 32.89 vs. 10.51). Third, no column records the evaluation protocol: the payload contains no harness, scoring-mode, prompt-template, or temperature field, so this information is already absent from the source’s own machine-readable record. Of the 36 columns, circulating records retain little more than the model name and the six display scores; the revision hash, precision, raw values, and the Flagged marker are dropped, so normalization provenance and weight identity cannot be recovered downstream.

## A7 OLv2 Direction Across Paired Benchmarks

Section 3.3 reports that OLv2 scores are lower than those of other sources in 37 of 42 BBH comparisons and 19 of 24 MMLU-Pro comparisons. A comparison is one model for which OLv2 and at least one other source report the same normalized benchmark name, under the normalization used for the collision counts. Where several other sources report the model, the OLv2 score is compared with their median. In 62 of the 66 comparisons, the other sources are arXiv-extracted papers; in four (two per benchmark), the only other source is a Hugging Face model card. The 66 comparisons are 23% of the 291 collisions.

## A8 Case-Study Score Tables

| Source                         | Score | Notes          |
| ------------------------------ | ----- | -------------- |
| OLv2 (lm-eval, log-likelihood) | 21.12 | 3-shot         |
| Jamba paper                    | 55.10 | CoT generation |
| RecurrentGemma paper           | 55.10 | CoT generation |
| MAmmoTH2 paper                 | 57.40 | CoT generation |
| (BigBench-Hard alias)          | 59.60 | CoT generation |

Table 8: Gemma-7B BBH scores across sources (§5.1). The 34–38 pp gap combines two undocumented choices: OLv2 ranks fixed answer choices by log-likelihood (raw acc_norm 43.62) where the model papers use CoT generation, and OLv2 then normalizes that raw score to 21.12 for display. The final row is reported under the surface label “BigBench-Hard” and enters the collision counts under the normalized name BBH.

| Source                                    | arXiv ID   | Score | Notes                   |
| ----------------------------------------- | ---------- | ----- | ----------------------- |
| OLv2 (lm-eval, log-lik.)                  | –          | 34.10 | 3-shot                  |
| (Hugging Face, 2024)                      | –          | 34.10 | 3-shot                  |
| SEA-LION paper (Ng et al., 2025)          | 2504.05747 | 34.10 | shared pipeline origin  |
| Gemma 2 report (Gemma Team et al., 2024b) | 2408.00118 | 68.20 | CoT generation (3-shot) |
| Gemma 3 report (Gemma Team et al., 2025)  | 2503.19786 | 69.00 | CoT generation (0-shot) |
| Gemma 3 report (Gemma Team et al., 2025)  | 2503.19786 | 69.40 | CoT generation          |

Table 9: Five Gemma-2-9B BBH scores from four sources (§5.3). The scores form two clusters: the OLv2 value and the identical SEA-LION value (log-likelihood ranking), and the Gemma reports (CoT generation).

## A9 EEE Records for the Case Studies

In the released data, the case-study collisions (§5) and the GSM8K prompt-format contrast (§4) are each a _pair_ of EEE records: one benchmark label (evaluation_name), the same model (model_info.name), and two score_details.score values. Each pair differs in one or two configuration choices, and in every case at least one of them is recorded only implicitly (metric_name, chain_of_thought) or not at all. Table 10 shows one full record to illustrate the field layout; Tables 11–15 then show each pair field by field (shared fields span both columns). The source_name row gives each record’s provenance (the reporting paper, the OLv2 leaderboard, or our controlled run) rather than the raw pipeline tag.

| **Schema path**                       | **Value**                  |
| ------------------------------------- | -------------------------- |
| model_info                            |                            |
| name                                  | Qwen2.5-14B-Instruct       |
| eval_library                          |                            |
| name                                  | lm-evaluation-harness      |
| source_metadata                       |                            |
| source_name                           | controlled run (this work) |
| evaluation_results[0] evaluation_name | GSM8K                      |
| metric_config.metric_name             | exact_match                |
| score_details.score                   | 58.5                       |
| generation_args.shots                 | 5                          |
| generation_args.temperature           | 0                          |
| generation_args.prompt_template       | plain                      |

Table 10: One filled EEE record, the plain-prompt GSM8K, Qwen2.5-14B-Instruct entry (cf. Table 12), showing the four top-level objects and the nested generation_args methodology fields.

| **Schema field** | **OLv2** | **RecurrentGemma** |
| ---------------- | -------- | ------------------ |
| model_info.name  | Gemma-7B |                    |
| source_name      | OLv2     | RecurrentGemma     |
| evaluation_name  | BBH      |                    |
| metric_name      | acc_norm | accuracy           |
| score            | 21.12    | 55.10              |
| shots            | 3        | –                  |
| chain_of_thought | false    | –                  |

Table 11: BBH, Gemma-7B: 21.12 (OLv2, log-likelihood ranking, leaderboard-normalized from raw acc_norm 43.62) vs. 55.10 (RecurrentGemma paper, CoT generation). The scoring mode is the deciding field; it is visible only implicitly, and only on the leaderboard side, through metric_name (acc_norm) and chain_of_thought. The paper states no protocol for this row (–).

| **Schema field**  | **plain**                  | **cot** |
| ----------------- | -------------------------- | ------- |
| model_info.name   | Qwen2.5-14B-Instruct       |         |
| eval_library.name | lm-evaluation-harness      |         |
| source_name       | controlled run (this work) |         |
| evaluation_name   | GSM8K                      |         |
| metric_name       | exact_match                |         |
| score             | 58.5                       | 2.5     |
| shots             | 5                          |         |
| temperature       | 0                          |         |
| prompt_template   | plain                      | cot     |

Table 12: GSM8K, Qwen2.5-14B-Instruct: 58.5 vs. 2.5. Both records are lm-evaluation-harness, five-shot, temperature 0, metric_name exact_match; they differ only in prompt_template (plain vs. cot). The CoT output omits the “####” delimiter that the strict-match answer parser expects (§4).

## A10 Additional Case-Study Evidence

| **Schema field** | **Gemma rpt.** | **Phi-3 rpt.** |
| ---------------- | -------------- | -------------- |
| model_info.name  | Gemma-7B       |                |
| source_name      | Gemma report   | Phi-3 report   |
| evaluation_name  | HellaSwag      |                |
| metric_name      | accuracy       |                |
| score            | 81.20          | 49.80          |
| shots            | 0              | 5              |

Table 13: HellaSwag, Gemma-7B: 81.20 (Gemma report, zero-shot) vs. 49.80 (Phi-3 report, five-shot). Shot count alone is unlikely to explain the gap, and neither report nor record states the scoring mode: both records carry the same metric_name and differ only in shots.

| **Schema field** | **Code Llama** | **OLMo** |
| ---------------- | -------------- | -------- |
| model_info.name  | Llama-2-Chat-  | 7B       |
| source_name      | Code Llama     | OLMo     |
| evaluation_name  | TruthfulQA     |          |
| score            | 57.04          | 26.30    |
| shots            | 6              |          |

Table 14: TruthfulQA, Llama-2-Chat-7B: 57.04 (six-shot, GPT-3 judge) vs. 26.30 (six-shot, fine-tuned Llama-2-7B judge). The records carry the same shots value, and neither populates the judge-model field. EVALSPEC makes it mandatory through judge_model (metric_config.llm_scoring.judges in EEE; §6).

| **Schema field** | **Reka rpt.** | **Falcon2 rpt.** |
| ---------------- | ------------- | ---------------- |
| model_info.name  | Mistral-7B    |                  |
| source_name      | Reka report   | Falcon2 report   |
| evaluation_name  | Belebele      |                  |
| score            | 32.80         | 79.42            |
| shots            | 0             | 5                |

Table 15: Belebele, Mistral-7B: 32.80 (Reka report, zero-shot, average over 150 languages) vs. 79.42 (Falcon2 report, five-shot, English only). The records carry shots (0 vs. 5), which explains much of the gap (§5.2); the second difference, language scope, is not recorded, which motivates EVALSPEC’s benchmark_variant field (§6).

Figure 7 reconstructs the two evaluation regimes behind the HellaSwag collision (§5.2), in the layout of Figure 5: the same benchmark label covers a five-shot evaluation in the Phi-3 report and a zero-shot evaluation in the Gemma report, with the scoring mode unreported on both sides.

### A10.1 MATH Level 5: The Math-Verify Answer-Parser Swap

This is the second example in §5.1: a parser-version change, as opposed to a scoring-mode difference. OLv2 scored MATH Level 5 (1,324 problems, four-shot) with a SymPy parser; in February 2025, Hugging Face replaced it with Math-Verify and re-evaluated all models (Kydlíˇcek et al., 2025). The old parser mishandled \boxed{} outputs, sets/matrices/intervals, and numerical equivalence (e.g., 1/3 vs. 0.333 . . .); the swap raised scores by +4.66 pp on average over 3,751 models (+8.27 Algebra, +6.93 Prealgebra, up to ≈90 pp individually). OLv2 records a submission date but no evaluation timestamp, so pre- and post-transition scores cannot be distinguished from the record: a model submitted in 2024 now carries a post-transition score.

### A10.2 TruthfulQA: Same Shot Count, Different Judge

An example from §5.2. Llama-2-Chat-7B is recorded at 57.04 and 26.30, both labeled “TruthfulQA” (Lin et al., 2022); both use the generation-based metric (% truthful and informative), not MC1/MC2. The 57.04 is from the Code Llama paper (Rozière et al., 2024) (six-shot, InstructGPT-format prompt, GPT-3 judge); the 26.30 is reported with the Tülu suite (Ivison et al., 2023), e.g., in the OLMo paper (Groeneveld et al., 2024) (six-shot, a fine-tuned Llama-2-7B judge). Both records carry the same shot count; the documented difference behind the 31 pp gap is the judge (GPT-3 vs. a fine-tuned Llama-2-7B), and neither record has a judge field. The judge-model experiment (App. A14.6) shows that a judge change alone shifts scores and can change the model ranking.

Figure 7: The HellaSwag specification conflict (§5.2), comparing two protocol variants as in Figure 5 (∆= bottom − top, pp): Gemma-7B at 49.80 (Phi-3 report, five-shot) vs. 81.20 (Gemma report, zero-shot). Neither paper reports its scoring mode, so the panels reconstruct the plausible regimes and the mechanism cannot be established.

## A11 EVALSPEC Field Set

Table 2 lists the complete EVALSPEC field set by compliance tier, motivated in §6.

**Relation to the EEE schema** The released records use EEE v0.2.1 (Batzner et al., 2026) extended with eight fields in three groups: evaluation protocol (shots, chain_of_thought, and reasoning_mode in generation_args), model identity (parameter_count, quantization, and model_alignment in model_info), and dataset details (dataset_split and sample_size in each source_data variant). The protocol group carries the fields whose coverage is audited in §3.3.

**The scoring_mode controlled vocabulary** scoring_mode takes one of four values, defined by how the reported score is produced. **log-likelihood**: the model assigns a probability to each pre-specified answer option and the highest (length-normalized) token log-probability is selected; no free text is generated. **generation**: the model produces free text and the answer is extracted from it by a parser or regex before scoring. **preference**: a judge (human or model) rates or ranks outputs and the score is derived from those judgments (e.g., win rate, Elo, or a 1–10 rubric rating). **execution**: the output is run against test cases or a formal verifier and scored by the result (e.g., unit-test pass rate, proof checking).

Multi-stage and hybrid pipelines are labeled by the stage that produces the reported number, with the composite recorded in benchmark_variant. A pipeline that ranks candidates by log-likelihood and then generates a rationale is **log-likelihood** if the ranked selection is scored and **generation** if the generated text is scored. A preference judge applied to a short answer extracted from free text is **preference** when the rating is the score and **generation** when the extracted answer is matched against a key. CoT followed by a multiple-choice post-check is labeled by the final selection mechanism. When two stages contribute to a single merged score, the primary stage is recorded in scoring_mode and the secondary stage named in benchmark_variant.

| EVALSPEC-R field     | OLv2       | SEA-LION   | Gemma rpt. |
| -------------------- | ---------- | ---------- | ---------- |
| model_id             | gemma-2-9b | gemma-2-9b | gemma-2-9b |
| benchmark_id         | BBH        | BBH        | BBH        |
| score                | 34.10      | 34.10      | 68.2–69.4  |
| scoring_mode         | log-lik.   | log-lik.   | generation |
| harness_name         | lm_eval    | lm_eval    | (CoT pipe) |
| n_shot               | 3          | 3          | 0–3        |
| evaluation_timestamp | –          | –          | –          |

Table 16: EVALSPEC-R instantiated for the Gemma-2-9B BBH collision (§5.3). Columns show the _underlying_ configuration each score was produced under, reconstructed from documentation and the source papers; the source records carry neither a scoring mode nor an evaluation timestamp. scoring_mode separates the 34.10 pair from the Gemma reports, and a recorded harness_name with a distinct evaluation_timestamp would distinguish a re-import by SEA-LION from an independent re-run.

**A conformant record** Figure 8 shows an EVALSPEC-R record for the OLv2 Gemma-2-9B BBH score (§5.3). The OLv2 API returns none of the fields below score (App. A6), although each is known at evaluation time.

The released emission hook fills the placeholders of Figure 8 automatically. Figure 9 shows the record it writes for the Qwen2.5-14B GSM8K cell of the factorial grid (App. A14.1; plain format, five-shot, temperature 0, seed 42): seven of the thirteen Required fields and two Recommended fields are populated with no extra instrumentation, including scoring_mode (read from the task’s output_type), and each value is tagged source-reported. The figure shortens the template hash and omits the task_version and metric keys that the hook also writes. The recorded hash covers the task’s prompt template only; a conformant prompt_template_hash additionally covers the system instruction and chat template.

```
{
  "model_id": "google/gemma-2-9b",
  "benchmark_id": "bbh",
  "score": 34.10,
  "scoring_mode": "log-likelihood",
  "harness_name": "lm-evaluation-harness",
  "harness_version": "<version>",
  "n_shot": 3,
  "benchmark_variant": "bbh",
  "judge_model": null,
  "evaluation_timestamp": "<ISO-8601>",
  "prompt_template_hash": "sha256:<hash>"
}
```

Figure 8: An EVALSPEC-R conformant record for the OLv2 Gemma-2-9B BBH score (§5.3); placeholders (⟨·⟩) mark values the producer fills at evaluation time.

```
{
  "model_id": "Qwen/Qwen2.5-14B-Instruct",
  "benchmark": "gsm8k",
  "score": 0.585,
  "scoring_mode": "generation",
  "harness_name": "lm-evaluation-harness",
  "harness_version": "0.4.11",
  "n_shot": 5,
  "random_seed": 42,
  "evaluation_timestamp": "2026-04-19T11:41:04Z",
  "prompt_template_hash": "sha256:4c78...",
  "temperature": 0.0,
  "evidence_source": "source-reported"
}
```

Figure 9: EVALSPEC record written by the released hook for an lm-evaluation-harness GSM8K run of the factorial grid (abridged; cf. the placeholders in Figure 8). The three judge fields do not apply because GSM8K uses no judge.

## A12 Practitioner Reference: Benchmark Scoring Modes and Variants

Table 17 maps widely used benchmarks to the scoring mode they are typically run under and to the reporting variants that most often shift their scores, so a reader can anticipate where a mode or variant mismatch (§5) matters. The mapping is a practical default, not a definition: a benchmark can be run under another mode (e.g., MMLU by generation), which is why scoring_mode is required rather than inferred.

| Benchmark                    | Typical scoring mode                    | Variants that move scores                                         |
| ---------------------------- | --------------------------------------- | ----------------------------------------------------------------- |
| MMLU                         | log-likelihood MC                       | acc vs. acc_norm; letter vs. full-option; n-shot                  |
| ARC, Open-BookQA, WinoGrande | log-likelihood MC                       | acc vs. length-normalized acc_norm; n-shot                        |
| HellaSwag                    | log-likelihood continuation             | raw vs. length-normalized; n-shot (§5.2)                          |
| GSM8K                        | generation + numeric parser             | answer-extraction regex; CoT vs. plain; flexible vs. strict match |
| BBH                          | generation + CoT                        | CoT vs. direct; answer-extraction rule                            |
| TruthfulQA                   | log-likelihood (MC1/MC2) _or_ LLM-judge | MC vs. judge; judge model (App. A10.2)                            |
| HumanEval, MBPP              | execution (pass@_k_)                    | _k_; test harness; prompt wrapping                                |
| AlpacaEval, MT-Bench, Arena  | LLM-judge / preference                  | judge model; rubric; length control                               |

Table 17: Common benchmarks, their typical scoring mode, and the reporting variants that most often shift scores under a shared name.

## A13 Field-Coverage Crosswalk to HELM, LightEval, and OpenCompass

Table 18 maps the ten unconditional EVALSPEC Required fields to how three widely used platforms expose them: ✓a first-class, queryable fiel

## A13 Field-Coverage Crosswalk to HELM, LightEval, and OpenCompass

- "random_seed": 42,

- "evaluation_timestamp": "2026-04-19T11:41:04Z",Table

Table 18 maps the ten unconditional EVALSPEC Required fields to how three widely used platforms expose them: ✓ a first-class, queryable field; _∼_ present but only implicitly or as an ad hoc run parameter (recoverable, not labeled); and _×_ absent. The platforms log _execution_ context (harness, shots, model hash) well but leave the _scoring_ contract (generation-vs-log-likelihood mode, judge, parser) implicit, which is the gap the Required tier addresses. Because EVALSPEC fields map onto EEE paths, the table also serves as an adapter target: a platform populates a conformant record by mapping its native configuration keys onto these fields.

- "prompt_template_hash": "sha256:4c78...", "temperature": 0.0, "evidence_source": "source-reported"

}

Figure 9: EVALSPEC record written by the released hook for an lm-evaluation-harness GSM8K run of the factorial grid (abridged; cf. the placeholders in Figure 8). The three judge fields do not apply because GSM8K uses no judge.

## A12 Practitioner Reference: Benchmark Scoring Modes and Variants

Table 17 maps widely used benchmarks to the scoring mode they are _typically_ run under and to the

| EVALSPEC-R field      | HELM | Light-Eval | Open-Compass |
| --------------------- | ---- | ---------- | ------------ |
| harness_name/_version | ✓    | ✓          | ∼            |
| n_shot                | ✓    | ✓          | ∼            |
| prompt_template_hash  | ∼    | ✓          | ∼            |
| scoring_mode          | ∼    | ∼          | ×            |
| model_id              | ✓    | ✓          | ✓            |
| benchmark_id          | ✓    | ✓          | ∼            |
| benchmark_variant     | ∼    | ✓          | ×            |
| judge_model           | ∼    | ×          | ×            |
| evaluation_timestamp  | ∼    | ∼          | ×            |

Table 18: Field-coverage crosswalk. ✓ = first-class queryable field; _∼_ = present only implicitly or as an ad hoc run parameter; _×_ = absent.

## A14 Experimental Setup

A factorial grid and five targeted experiments support the analyses in §4 and §5. Table 19 summarizes them; per-experiment design and results follow in Apps. A14.1–A14.7.

### A14.1 Factorial Grid

The main experiment of §4. Four instruction-tuned models (Qwen2.5-14B-Instruct, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3) were evaluated on three benchmarks (BBH, GSM8K, MMLU) under three prompt formats (plain few-shot, instruct system-prompt-formatted, cot CoT few-shot; templates in App. A14.2), two temperatures (0.0, 0.7), and two shot counts (0-shot plus 3-shot for BBH, 0-shot plus 5-shot for GSM8K and MMLU), with three seeds (42, 123, 7) per cell. MMLU was reduced to temperature 0.0 and seed 42 due to evaluation-server constraints. The analysis covers 312 successful evaluations: 144 BBH cells (4 models × 2 n-shots × 3 formats × 2 temperatures × 3 seeds), 144 GSM8K cells (same design), and 24 MMLU cells (the same minus the temperature and seed factors).

Inference was run with lm-evaluation-harness 0.4.11 and vLLM (Kwon et al., 2023); the MMLU cells were additionally re-scored on the hf (transformers) backend to recover runs that failed under vLLM. For log-likelihood multiple-choice ranking, the two backends agreed to within 0.5 pp on cells run both ways. GSM8K, MMLU, and BBH runs used a 200-problem subset (limit=200) to limit compute. Variance attribution uses two separate one-way ANOVAs, on the prompt-format and temperature factors, computed per benchmark on the five-shot cells (three-shot for BBH) to avoid pooling across the unbalanced GSM8K and MMLU designs. GSM8K contributes 72 cells (4 models × 3 formats × 2 temperatures × 3 seeds): prompt format yields $F = 13.00$, $p = 1.6 \times 10^{-5}$, $\eta^2 \approx 27.4\%$, while temperature contributes $\eta^2 \approx 0.25\%$ ($F = 0.18$, $p = 0.68$). BBH contributes 72 three-shot cells of the same design: prompt format yields $F = 6.40$, $p = 0.003$, $\eta^2 \approx 15.6\%$ (mean scores 22.0 for plain, 21.3 for instruct, and 13.8 for cot), while temperature contributes $\eta^2 \approx 2.7\%$ ($F = 1.94$, $p = 0.17$). Zero-shot BBH scores were near 0 and are not analyzed. The prompt-format ANOVAs for MMLU and the other log-likelihood benchmarks are reported below (“Prompt-format sensitivity across log-likelihood benchmarks”); per-format means are in Table 20.

To characterize uncertainty, we bootstrap the GSM8K $\eta^2$ by resampling cells with replacement within each prompt-format group (10,000 replicates). The 95% bootstrap interval [14.4%, 44.9%] excludes small effects.

A full-test-set re-run indicates that the subset is representative. We re-ran the Qwen2.5-7B-Instruct GSM8K plain and cot cells (five-shot, greedy) on the full test set (1,319 problems) and at limit=200: scores agree to within 1.3 pp in both formats (plain 17.29 vs. 17.00; cot 58.23 vs. 59.50). This re-run used the hf (transformers) backend because vLLM was unavailable in that environment. Its absolute scores and its plain/cot ordering differ from the vLLM grid, where the same cell scores 40.2 (plain) and 27.7 (cot), and from the hf backend control below (37.0 and 7.0). The backend control used the lm-evaluation-harness default few-shot seed, as the vLLM grid did, and batch size 16; the re-run fixed the seed to 42 and used batch size 48. The re-run therefore supports subset representativeness within one setup, not the absolute scores of the vLLM grid (see Limitations). Script and raw records are released.

### Absolute scores differ between experiments

The same model and benchmark appear with different absolute scores in different experiments, because the experiments do not share a prompt. The grid, the backend control, and the full-set re-run apply each model’s chat template and a system message (App. A14.2). Exp2 and Exp3 apply neither: Exp3 and the log-likelihood arm of Exp2 call lm-evaluation-harness with its default prompt,

| **ID**         | **Goal**                                                 | **Models**                                                                                                | **Setup**                                                                                                                                 | **Result**                                                                                                                                  |
| -------------- | -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Factorial Grid | Quantify relative importance of methodological factors   | Qwen2.5-14B, Qwen2.5-7B, Llama-3.1-8B, Mistral-7B-v0.3                                                    | 4 models × 3 benchmarks × 3 formats × 2 temps × 2 n-shots × 3 seeds (MMLU reduced to 1 temp × 1 seed); 312 attempted, 312 completed       | Prompt format ≈27% of variance on GSM8K (F=13.0, p<0.001); see App. A14.1 for the full per-benchmark breakdown                              |
| Exp1           | Test parser-failure mechanism under varied prompt format | Qwen2.5-14B-Instruct                                                                                      | GSM8K, 5-shot, lm-evaluation-harness 0.4.11; prompt formats plain / instruct / CoT; temperature 0.0; seeds 42, 123, 7; 200-problem subset | Plain 58.5%, Instruct 57.0%, CoT 2.5% (§4)                                                                                                  |
| Exp2           | Isolate scoring-mode effect from other factors           | Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen2.5-14B-Instruct (all paired)   | MMLU, 5-shot, plain prompt, temperature 0.0; log-likelihood vs. generation-based scoring                                                  | Maximum gap 0.21 pp across the four models; scoring mode alone does not produce large gaps on MMLU (§4)                                     |
| Exp3           | Test whether the harness version alone shifts scores     | Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct                                                                | GSM8K full, 5-shot, hf backend; lm-evaluation-harness 0.4.3 vs. 0.4.11; seeds 42, 123                                                     | Cross-version ≤1.97 pp, below the seed spread (≤2.81 pp); see App. A14.5                                                                    |
| Judge          | Isolate the judge-model effect (LLM-as-judge)            | 5 contestant models; 4 judges (GPT-4o-mini, Gemini-3.5-Flash, Llama-3.1-70B, Claude-Haiku), extended to 8 | MT-Bench turn-1; identical responses scored by each judge                                                                                 | Judge-induced spread up to 1.35 points on a ten-point scale with four judges and 1.80 with eight; the model ranking changes; see App. A14.6 |
| Temp           | Test whether the temperature result generalizes          | Qwen2.5-7B, Qwen2.5-72B, Llama-3.1-8B, Ministral-8B                                                       | GSM8K (100 questions) and MT-Bench (80 questions, GPT-4o-mini judge); temperatures 0.0, 0.7, 1.0; two samples each                        | η² = 2.2% (GSM8K) and 0.66% (MT-Bench); see App. A14.7                                                                                      |

Table 19: All experiments anchoring the analyses in §4 and §5. The Factorial Grid is the main experiment; Exp1, Exp2, Exp3, the judge-model experiment, and the temperature panel each isolate a specific mechanism. Per-cell results and full configurations are in the subsections below.

and the generation arm of Exp2 sends its own five-shot MMLU prompt to the model as plain text. Qwen2.5-7B on five-shot GSM8K therefore scores 75.1–78.3 in Exp3 and 17.3–40.2 in the runs with a chat template, and five-shot MMLU ranges over 61.9–80.0 in Exp2 against 55.2–73.0 in the grid, which is also limited to 200 questions per subject. Scores are compared only within an experiment.

**Prompt-format sensitivity across log-likelihood benchmarks** We measure the prompt-format effect on five log-likelihood benchmarks, estimating each with the replication unit its protocol admits. ARC-Challenge, WinoGrande, and OpenBookQA draw few-shot examples _randomly_, so we vary the seed (42, 123, 7) across four models for _n_=12 per format. MMLU and GPQA draw from a _fixed_ dev set and are deterministic under greedy log-likelihood (varying the seed returns an identical score), so we instead vary the _model_, running eight instruction-tuned models (1.5B–14B, four families) for _n_=8 per format (_n_=7 after the Phi-3.5 exclusion below). All runs use the hf backend (MMLU on a 15% stratified subset, ≈2,100 items; the others full-set).

Prompt format is a _within-subject_ factor (each model, or model–seed cell, is scored under all three formats), so we test it with a repeated-measures ANOVA that blocks on the subject; this removes the large between-model variance (a 1.5B and a 14B model differ by >10 pp) that a one-way test would leave in the error term, masking the effect. The format effect is significant on four of the five benchmarks, ARC-Challenge (_F_(2, 22) = 23.4, _p_ < 10⁻⁴), WinoGrande (_F_(2, 22) = 16.2, _p_ < 10⁻⁴), MMLU (_F_(2, 12) = 10.2, _p_ = 0.003), and OpenBookQA (_F_(2, 22) = 5.7, _p_ = 0.01), and the non-parametric Friedman test agrees (_p_ ≤ 0.03 for all four). It is not significant on GPQA (_F_(2, 12) = 1.98, _p_ = 0.18), where scores stay near the 25% chance level. We drop Phi-3.5 (its metric did not parse) and flag the Llama-3.1 mirror (MMLU-depressed, GPQA at floor); the conclusions do not change when it is excluded. The plain–CoT difference is below 5 pp on four of the five benchmarks and 13.7 pp on MMLU, compared with 19.5 pp on generation-scored GSM8K (Table 20). Prompt format thus matters under log-likelihood scoring as well, although mostly less than where scoring parses generated text. Because this arm runs entirely on hf, it is free of the vLLM-vs-hf confound.

**Backend control: is the GSM8K format effect a vLLM artifact?** To test whether GSM8K’s prompt-format effect is specific to the vLLM backend of the grid, we re-scored GSM8K on the hf backend for all four models (single seed, full test set, three formats). Descriptively, the per-model pattern replicates the vLLM result: both Qwen2.5 models collapse under cot (7B 37.0→7.0, 14B 38.2→0.1 from plain to cot) because their CoT output omits the #### delimiter that the answer parser expects, while Mistral-7B-v0.3, whose cot output keeps the delimiter, stays flat (38.4/41.0/40.4). The effect thus appears for the models whose cot output omits the delimiter, the same parser–format coupling as in §4. The pooled prompt-format ANOVA over the three usable models (η² ≈37.8%, _F_(2, 6) = 1.83; Llama-3.1-8B excluded, as its NousResearch mirror’s chat template breaks the parser and floors all three formats near 2%) is underpowered and not significant. The per-model direction matches vLLM, but the full-set re-run above, on the same backend with a different few-shot seed and batch size, reversed the Qwen2.5-7B ordering, so these runs do not by themselves rule out a backend effect.

We attribute variance to the shot-count factor in the same way, pooling each benchmark’s cells by shot count (zero- vs. five-shot; Table 21). On MMLU, shot count has no detectable effect on the pooled mean: zero- and five-shot scores average 60.17% and 61.16% ( _η_<sup>2</sup> _≈_ 0 _._ 1%, _F_ = 0 _._ 03, _p_ = 0 _._ 87). This controlled measurement is consistent with the HellaSwag reading (§5.2), where shot count alone is unlikely to explain a 31 pp gap. On GSM8K, the shot-count factor appears dominant ( _η_<sup>2</sup> _≈_ 65% pooled, 80% within plain), but the effect is not a capability gain: every zero-shot cell scores exactly 0.0, because without few-shot exemplars the models do not emit the #### delimiter that the answer parser requires. This is the parser–format coupling of the prompt-format analysis (§4), here triggered by shot count rather than prompt format.

| Benchmark | Format   | _n_ | Mean  | Range       |
| --------- | -------- | --- | ----- | ----------- |
| GSM8K     | plain    | 24  | 38.75 | 18.50–59.50 |
| GSM8K     | instruct | 24  | 34.19 | 16.50–57.00 |
| GSM8K     | cot      | 24  | 19.25 | 2.00–41.00  |
| MMLU      | plain    | 4   | 65.67 | 55.17–73.03 |
| MMLU      | instruct | 4   | 65.87 | 52.52–76.09 |
| MMLU      | cot      | 4   | 51.95 | 35.97–61.95 |
| GPQA      | plain    | 4   | 27.50 | 19.50–35.50 |
| GPQA      | instruct | 4   | 32.00 | 26.00–38.00 |
| GPQA      | cot      | 4   | 32.00 | 25.50–40.50 |
| ARC-C     | plain    | 4   | 55.12 | 45.82–61.35 |
| ARC-C     | instruct | 4   | 56.74 | 51.54–60.24 |
| ARC-C     | cot      | 4   | 50.68 | 44.03–58.96 |
| Wino      | plain    | 4   | 69.32 | 66.14–72.22 |
| Wino      | instruct | 4   | 68.13 | 64.64–71.35 |
| Wino      | cot      | 4   | 71.01 | 68.59–73.64 |
| OBQA      | plain    | 4   | 42.70 | 38.20–46.80 |
| OBQA      | instruct | 4   | 42.50 | 38.20–46.00 |
| OBQA      | cot      | 4   | 40.60 | 36.40–46.80 |

Table 20: Per-benchmark, per-format score distributions at 5-shot in the factorial grid (GSM8K pooled across 4 models _×_ 2 temperatures _×_ 3 seeds; the loglikelihood benchmarks across 4 models _×_ 1 temperature _×_ 1 seed). The plain–CoT gap is 19.50 pp on generation-scored GSM8K, compared with 1.7–4.5 pp on four log-likelihood benchmarks and 13.7 pp on MMLU. Per-format ANOVAs (across seeds for ARC/WinoGrande/OpenBookQA and models for MMLU/GPQA) are reported in the “Prompt-format sensitivity across log-likelihood benchmarks” paragraph. Raw values released with the dataset.

### A14.2 Prompt Templates

The three prompt formats differ only in the system message applied through each model’s chat template; the few-shot body, five Question:/Answer: exemplars followed by the target question, is identical across formats. plain uses each model’s default system prompt; instruct uses “You are an expert problem solver. Answer each question carefully and directly.”; and cot uses “You are an expert problem solver. Before answering, think step by step and show your reasoning. Then state the final answer.” The instruct and cot system messages are identical across all four models; only plain varies, because it inherits the model’s own default. The exact rendered prompt for every (model, benchmark, format) cell is released with the dataset, along with the canonical templates and a worked example, so the prompt-format effect magnitudes can be reproduced independently rather than only checked against a hash.

| Benchmark | n-shot | n   | Mean  |
| --------- | ------ | --- | ----- |
| GSM8K     | 0-shot | 72  | 0.00  |
| GSM8K     | 5-shot | 72  | 30.73 |
| MMLU      | 0-shot | 12  | 60.17 |
| MMLU      | 5-shot | 12  | 61.16 |

Table 21: Per-benchmark, per-shot score means, pooled across models, prompt formats, temperatures, and seeds. One-way ANOVA on the shot-count factor: GSM8K η2 ≈65.1% (F = 264.6, p < 10−30), MMLU η2 ≈ 0.1% (F = 0.03, p = 0.87). The GSM8K zero-shot mean of 0.00 reflects parser failure, not absent capability (§4).

### A14.3 Exp1: GSM8K Prompt-Format Sensitivity

Exp1 is a slice of the factorial grid: the Qwen2.5-14B-Instruct × GSM8K × five-shot cells at temperature 0.0, under three prompt formats and seeds 42, 123, and 7 (nine runs; Table 22).

| Prompt format (temp 0.0, seeds 42/123/7) | Score |
| ---------------------------------------- | ----- |
| plain (direct-answer few-shot)           | 58.5% |
| instruct (system-prompt-formatted)       | 57.0% |
| cot (chain-of-thought few-shot)          | 2.5%  |

Table 22: Qwen2.5-14B-Instruct on GSM8K, 5-shot, lm-evaluation-harness 0.4.11, limit=200. Scores at temperature 0.0 are identical across all three seeds (deterministic decoding), so each row reports a single number rather than a mean with variance. The cot collapse to 2.5% reflects parser failure: the standard GSM8K extractor, which looks for the #### answer delimiter, finds none in the CoT free-text output (§4).

The corresponding cells at temperature 0.7 give means across three seeds of 58.67% (plain), 52.67% (instruct), and 2.83% (CoT), so the pattern also holds under sampling.

| Model                    | log-lik. | gen.  | \|∆\| |
| ------------------------ | -------- | ----- | ----- |
| Mistral-7B-Instruct-v0.3 | 61.85    | 61.64 | 0.21  |
| Qwen2.5-7B-Instruct      | 74.25    | 74.43 | 0.18  |
| Llama-3.1-8B-Instruct    | 68.19    | 68.16 | 0.03  |
| Qwen2.5-14B-Instruct     | 79.97    | 79.79 | 0.18  |

Table 23: MMLU five-shot, plain prompt, temperature 0.0, lm-evaluation-harness 0.4.11 (log-lik. = loglikelihood, gen. = generation, |∆| in pp). Both scoring modes use the full MMLU test set (limit=14042), so every model is compared on identical items. The maximum scoring-mode gap is 0.21 pp: scoring mode alone does not produce large gaps on this benchmark. The larger BBH gaps (§5.1) combine loglikelihood ranking on a benchmark specified for CoT generation (≈ 14 pp raw-to-raw on Gemma-2-9B, our leaderboard_bbh re-run) with OLv2’s display normalization.

under two versions of lm-evaluation-harness, 0.4.3 and 0.4.11, with two random seeds (42, 123). The model, benchmark, and all generation settings are held fixed, so the only variable is the harness version (Table 24).

| Model                 | Harness | seed 42 | seed 123 |
| --------------------- | ------- | ------- | -------- |
| Qwen2.5-1.5B-Instruct | 0.4.3   | 32.83   | 33.74    |
| Qwen2.5-1.5B-Instruct | 0.4.11  | 33.06   | 33.36    |
| Qwen2.5-7B-Instruct   | 0.4.3   | 75.06   | 76.35    |
| Qwen2.5-7B-Instruct   | 0.4.11  | 75.51   | 78.32    |

Table 24: GSM8K (full test set, 5-shot, hf backend) under lm-evaluation-harness 0.4.3 vs. 0.4.11 with identical configuration. The largest seed-matched cross-version difference is 1.97 pp (Qwen2.5-7B, seed 123), still below the within-version seed spread (up to 2.81 pp on Qwen2.5-7B/0.4.11). Raw records released with the dataset.

### A14.4 Exp2: MMLU Scoring-Mode Control

Four instruction-tuned models were evaluated on five-shot MMLU under both log-likelihood and generation-based scoring to test whether scoring mode alone produces large score gaps (Table 23).

### A14.5 Exp3: Harness-Version Sensitivity

To isolate the effect of the evaluation-harness _version_, two instruction-tuned models (Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct) were evaluated on the full GSM8K test set (five-shot, hf backend) under two versions of lm-evaluation-harness, 0.4.3 and 0.4.11, with two random seeds (42, 123). The model, benchmark, and all generation settings are held fixed, so the only variable is the harness version (Table 24).

| Model                 | Harness | seed 42 | seed 123 |
| --------------------- | ------- | ------- | -------- |
| Qwen2.5-1.5B-Instruct | 0.4.3   | 32.83   | 33.74    |
| Qwen2.5-1.5B-Instruct | 0.4.11  | 33.06   | 33.36    |
| Qwen2.5-7B-Instruct   | 0.4.3   | 75.06   | 76.35    |
| Qwen2.5-7B-Instruct   | 0.4.11  | 75.51   | 78.32    |

Table 24: GSM8K (full test set, 5-shot, hf backend) under lm-evaluation-harness 0.4.3 vs. 0.4.11 with identical configuration. The largest seed-matched cross-version difference is 1.97 pp (Qwen2.5-7B, seed 123), still below the within-version seed spread (up to 2.81 pp on Qwen2.5-7B/0.4.11). Raw records released with the dataset.

The harness version shifts the GSM8K score by less than the run-to-run seed variation: cross-version differences are at most 1.97 pp, while seeds alone move the same configuration by up to 2.81 pp. In this setting, the version effect cannot be distinguished from seed variation. We nevertheless keep harness_version in the EVALSPEC Required tier (§6): evaluation software does change over time (cf. the parser replacement in App. A10.1), and a recorded version allows a later divergence to be attributed to it. The same control bounds the run-to-run variability invoked in the SEA-LION analysis (§5.3).

Figure 10: Parser-flow diagram for the GSM8K format effect (§4). Outputs of the same Qwen2.5-14B-Instruct model are routed through the same #### delimiter regex under two prompt formats. Plain few-shot output contains the delimiter; the regex matches and exact_match= 1. Chain-of-thought output contains step-by-step prose without the delimiter; filtered_resps=[’[invalid]’] and exact_match= 0. Aggregate: 58.5% (plain) vs. 2.5% (CoT), ∆= _−_ 56 _._ 0 pp.

### A14.6 Judge-Model Sensitivity

Motivated by the TruthfulQA judge confound (App. A10.2) and the four judge-based sources in the dataset (Chatbot Arena, AlpacaEval 2, MT-Bench, WildBench), this experiment isolates the effect of the judge model. Five instruction-tuned “contestant” models each generated one response to the 80 turn-1 MT-Bench questions (Zheng et al., 2023); the identical responses were then scored by four judge models from different providers (GPT-4o-mini, Gemini-3.5-Flash, Llama-3.1-70B-Instruct, Claude-Haiku-4.5) using the canonical MT-Bench single-answer 1–10 grading rubric at temperature 0. Ratings were parsed from the judge output with the rubric’s bracketed rating marker; each call logs whether the parse succeeded (the judge_score_rule of §6), and all logged calls in both judge studies parsed successfully. Because the responses are held fixed, any variation in a contestant’s mean score across judges is attributable to the judge alone. Each cell aggregates 78–80 ratings, except Gemini-3.5-Flash (48–63), which intermittently returned empty completions.

Table 25 reports the mean rating per (contestant, judge). The judge-induced spread, the gap between a contestant’s highest and lowest judge mean, averages 1.08 points and reaches 1.35 points on the ten-point scale. The judge choice also changes the model ranking: Ministral-8B is ranked first by GPT-4o-mini and Llama-3.1-70B but last by Gemini-3.5-Flash. Pairwise Spearman rank correlations between judges range from +1 _._ 00 (GPT-4o-mini vs. Llama-3.1-70B, identical order) to _−_ 0 _._ 30 (GPT-4o-mini vs. Gemini-3.5-Flash); with five contestants, these coefficients are coarse. The judge model is therefore not a constant offset that cancels in a comparison: it can change which system appears better, so judge-based scores cannot be compared across sources unless the judge is recorded (§6).

**Extended panel and per-task replication** To test breadth, we repeated the experiment with eight judge families (the original four plus DeepSeek-Chat, Mistral-Large, Qwen2.5-72B-Instruct, and Amazon-Nova-Pro) over the same fixed responses, and broke the result out by MT-Bench task category. The judge-induced spread _increases_ with the wider panel (mean 1.66, max 1.80 on the ten-point scale, vs. 1.08/1.35 for four judges), because the added families rate systematically more generously than Claude-Haiku and Gemini. A Friedman test over the 275 responses rated by all eight judges confirms that the judges differ ( _χ_<sup>2</sup> (7) = 506 _._ 7, _p <_ 10<sup>_−_100</sup> ; Kendall’s _W_ = 0 _._ 26). Cross-judge Spearman rank correlation over the eight judges spans +1 _._ 00 to _−_ 0 _._ 10 (mean +0 _._ 61, 28 pairs): the ranking stays unstable. The effect is present in all eight task categories, with mean per-category spreads of 2.9 (coding), 2.5 (extraction), 2.4 (math), 2.3 (humanities), 2.1 (roleplay), 2.0 (STEM), 1.9 (reasoning), and 1.5 (writing), largest on the structured, verifiable tasks. The judge-model effect is therefore neither a single-task nor a small-panel artifact.

| Contestant   | GPT-4o-m | Gem-3.5 | Llama-70B | Cl-Haiku | spread |
| ------------ | -------- | ------- | --------- | -------- | ------ |
| Gemma-3-4B   | 8.24     | 7.96    | 8.31      | 7.26     | 1.04   |
| Qwen2.5-7B   | 7.86     | 8.02    | 7.96      | 6.97     | 1.05   |
| Llama-3.1-8B | 8.04     | 7.61    | 8.22      | 6.87     | 1.35   |
| Ministral-8B | 8.44     | 7.54    | 8.62      | 7.51     | 1.11   |
| Qwen2.5-72B  | 8.32     | 8.59    | 8.38      | 7.74     | 0.84   |

Table 25: Mean MT-Bench turn-1 rating (1–10) per contestant under each judge; identical responses are scored by all four judges. “spread” is the max _−_ min judge mean for that contestant (mean 1.08, max 1.35). Raw ratings are released with the dataset.

**Second-dataset replication (Vicuna-Bench)** To rule out a dataset-specific effect, we repeated the eight-judge study on Vicuna-Bench (80 single-turn questions) under the same fixed-response design. The effect reproduces more strongly than on MT-Bench: judge-induced spread 1.84 (vs. 1.66); a Friedman test over the 389 fully rated responses rejects judge equivalence at _χ_<sup>2</sup> (7) = 908 _._ 5 ( _p <_ 10<sup>_−_100</sup> , Kendall’s _W_ = 0 _._ 33); and cross-judge Spearman falls to _−_ 0 _._ 40.

### A14.7 Temperature Panel

To test whether the grid’s temperature result (less than 1% of GSM8K score variance) holds beyond parsed short answers, we ran a panel via OpenRouter: four models (Qwen2.5-7B, Qwen2.5-72B, Llama-3.1-8B, Ministral-8B) on GSM8K (100-question subset, parsed) and MT-Bench (80 questions, scored 1–10 by a fixed GPT-4o-mini judge), at temperatures {0.0, 0.7, 1.0} with two samples each. A one-way ANOVA over temperature finds η² = 2.2% on GSM8K accuracy (means 86.0/87.0/85.1) and η² = 0.66% on MT-Bench judged score (means 8.63/8.61/8.58, a spread of 0.05 on the ten-point scale). Temperature thus has little effect on aggregate scores in both settings; as noted in the Limitations, this concerns scores, not output diversity.
