# How Are Multi-Adapter LLM Serving Systems Evaluated? An Empirical Study of Baselines, Workloads and Artifacts in 62 Multi-LoRA Serving Papers

> **Paper metadata**
>
> - **Authors:** Georgii Kliukovkin
> - **Published:** 2026-11-25
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2611.35270v2`
> - **Source URL:** https://arxiv.org/abs/2611.35270v2
> - **Edition:** arxiv:2611.35270v2
> - **Ingest source:** `README/Papers/pdfs/2026-kliukovkin-how-are-multi-adapter-llm-serving.pdf`
> - **PDF SHA-256:** `ac14e941fc2b563c24a53b8fa77abc84459edcd4cc70e04178278655c7ad9d36`
> - **HTML SHA-256:** `a288deb9ebdfdad21c29572ed02b87230536659db4141fd0f9b64f38125fed6c`
> - **Evidence Digest:** `a7a9e54308e4952e37af55d682548fe82cee41627ef9775f4eda64aa38591f98`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Etalon: Holistic Performance Evaluation Framework for LLM Inference Systems](./2024-agrawal-etalon-holistic-performance-evaluation-framework-llm.md) — cited in references (arXiv:2407.07000)
- **Papers:** [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](./taming-throughput-latency-tradeoff-in-llm-inference-with-sarathi-serve.md) — cited in references (arXiv:2403.02310)
- **Papers:** [A Controlled Experimental Evaluation of Configuration and Cache Architecture in LLM Serving Engines](./2026-anwar-controlled-experimental-evaluation-configuration-cache-archit.md) — cited in references (arXiv:2611.05991)
- **Papers:** [Identifying and Mitigating Systemic Measurement Bias in Production LLM Inference Benchmarks](./2026-chandrasekar-identifying-mitigating-systemic-measurement-bias-produ.md) — cited in references (arXiv:2605.24217)
- **Papers:** [The Silent Hyperparameter: Quantifying the Impact of Inference Backends on LLM Reproducibility](./2026-pape-silent-hyperparameter-quantifying-impact-inference-backends.md) — cited in references (arXiv:2605.19537)
- **Papers:** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](./splitwise-efficient-generative-llm-inference-using-phase-splitting.md) — cited in references (arXiv:2311.18677)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Low-rank adapters turn one base model into thousands of cheap task- or user-specific variants, and serving those variants concurrently on shared accelerators (multi-LoRA serving) has become its own systems problem. This paper is an empirical study of how the systems proposed for it since 2022 are evaluated. We code 62 systems against a fixed 25-field schema in two passes, audit their repositories, and ask what each was compared against, at what scale, on what workload, and whether it can be obtained. Four findings stand out. First, the baseline called “vLLM” in 27 papers is at least five different things: the engine’s native multi-adapter path (17 papers), adapter weights merged into the model (6), the bare backbone (3), an inference engine beside a separate fine-tuning framework (3), and the authors’ own model-swapping baseline (1); three papers run two of these. Throughput gains reported over “vLLM” range from a few percent to 57.9$\times$ and, because the baselines differ, cannot be ordered. Second, among the 47 systems that state it, the median main experiment uses 20 adapters; ten report some run with 1,000 or more. Third, we found no public request trace of language-model serving that carries adapter identifiers; the one public production dataset we found that records adapter use is for an image-generation service and gives only the number of adapters per request. Fourth, we could inspect a repository or artifact for 24 of 62 systems; the most-used research baseline has not changed since January 2024 and is archived. A census of 7,051 public LoRA adapters of seven base models gives a median rank of 16 and shows 1% of adapters receiving 30% of downloads. We release the coded corpus and the census and close with what a shared benchmark for this area must fix.

## 1 Introduction

Low-Rank Adaptation (LoRA) [29] freezes a base model and trains a pair of small matrices per layer, so a fine-tuned variant costs megabytes instead of gigabytes. The consequence for inference is structural: an operator no longer serves a handful of models but one base model with hundreds to millions of variants attached to it. Per-user personalization [90], per-task adapter collections [119], adapters generated on demand from a task description or a document [17, 18], and reinforcement-learning loops that continuously produce new adapter revisions [69, 111] all push the number of variants up while the traffic per variant goes down.

Serving one model well does not solve this. A merged adapter runs at base-model cost but pins a full copy of the weights; an unmerged adapter shares the base but adds work to every token and breaks the assumption that all requests in a batch execute the same weights. Adapters must be located, loaded, kept resident or evicted; requests for different adapters and ranks compete inside one batch; KV caches computed under one adapter are, in general, invalid under another. Punica [21] and S-LoRA [86] framed the problem in late 2023. By November 2026 our corpus holds 62 systems, 31 of them with a 2026 publication or preprint date.

Existing surveys do not cover this area in depth. General surveys of LLM serving [68, 45, 121, 75, 77, 71, 104] and surveys of LoRA and parameter-efficient fine-tuning [66, 108, 27, 46] give adapter serving between nothing and roughly a thousand words and name a handful of systems each (Section 9). Meanwhile each new system compares itself with one or two predecessors on its own workload, so the field has no shared picture of what has been built, what composes with what, or which results can be compared.

##### Research questions and contributions.

The unit of analysis is the evaluation section and the artifact of each paper, and the results are counts over a coded corpus of 62 systems, each described by the same 25 fields, 52 of them checked in a second pass. We ask: (RQ1) what is each system compared against, and in which configuration; (RQ2) at what scale and on what workload is it evaluated; (RQ3) can it be obtained; (RQ4) what has been built, and for which adapters does it work.

- •

A **baseline analysis**: what each baseline called “vLLM” or “S-LoRA” actually was, which papers state a version, and why headline gains cannot be ordered (Section 5, Table 1, Figure 1).

- •

A **scale and workload analysis**: adapter counts, trained versus synthetic adapters, the sources of request workloads, and what is publicly known about adapter popularity (Section 5).

- •

A **reproducibility audit**: which systems publish code, in what state, and what they are built on (Section 4).

- •

A **census of public adapters**: ranks, target modules, file sizes and download skew of 7,051 adapters of seven base models (Section 5).

- •

A **lifecycle index** of the corpus used to organize the counts, with compatibility and exactness tags (Section 6, Table 2).

We measure no system ourselves. The question here is what the literature claims and whether those claims can be compared or checked; measuring current engines against each other is separate work.

## 2 Background

##### Adapter arithmetic.

For a frozen weight $W\in\mathbb{R}^{d\times k}$, LoRA learns $B\in\mathbb{R}^{d\times r}$ and $A\in\mathbb{R}^{r\times k}$ with $r\ll\min(d,k)$ and computes $h=Wx+BAx$. _Merged_ serving folds $BA$ into $W$ and costs nothing extra per token, but one copy of $W$ then serves one adapter. _Unmerged_ serving keeps $W$ shared and evaluates $BAx$ on the side, which costs $O(r(d+k))$ extra operations per adapted matrix per token and lets requests for different adapters share a batch. Almost every design decision in this area is a way to move along the line between these two points, or to make the unmerged side cheaper.

##### Why the base-model serving stack is not enough.

Modern engines batch continuously, manage KV cache in pages [41] and split work between prefill and decode [4, 78]. Adapters interact with each of these. (i) A batch now contains rows that need different $(A,B)$ pairs of different ranks, so the adapter path needs gather-style kernels. (ii) Adapter weights and KV cache compete for the same accelerator memory, and adapter load time appears in time-to-first-token. (iii) A prefix cached under adapter $i$ cannot be reused under adapter $j$, which defeats prefix caching in multi-agent pipelines. (iv) Popularity over adapters is skewed and shifts, so placement and routing have to be adapter-aware.

##### Other variant formats.

Prefix and prompt tuning [57] add virtual tokens and therefore pay in KV cache instead of weights; (IA)^3 [60], DoRA [64] and VeRA [38] change the per-token arithmetic; full fine-tunes can be stored as compressed deltas against the base [109, 62]. We treat all of these as _variants of a shared base_ and include systems that serve them.

## 3 Methodology

##### Search and selection.

The corpus was assembled in two steps. We first collected candidates by keyword search over arXiv, USENIX, ACM, IEEE, MLSys, NeurIPS, ICML, ICLR and IJCAI proceedings and OpenAlex, and by following references forward and backward from Punica, S-LoRA and dLoRA. We then ran nine fixed queries against the arXiv API (_multi-LoRA_ with _serving_ or _inference_; _LoRA adapters_ with _serving_ and _latency_ or _throughput_; _multi-tenant LoRA serving_; _adapter serving_; _LoRA serving_; _LoRA_ with _cold start_; _delta_, _fine-tuned_, _serving_, _compression_; _KV cache_ with _LoRA_ and _agents_ or _sharing_; _co-serving_, _fine-tuning_, _inference_), restricted to submissions since January 2022. The queries returned 153 hits, 120 unique. Thirty-seven had already been coded (34 in scope, three training-only), seven more were judged in scope, and 76 were excluded on title and abstract. Of the seven, four entered the corpus; the other three are a delta format without a multi-variant experiment [40], an evaluation of an existing server [119] and a workload characterization [115], which we cite but do not count as systems. The fixed queries recover 34 of the in-scope papers that reference chasing had already found (55 of the 62 systems in the final table come from reference chasing), so they are a check on the corpus and not a census. We included a paper if it addresses a systems problem of executing, placing, loading, caching or managing _many variants_ of a shared base model at inference time and reports a systems metric. We excluded training-only methods and purely algorithmic quality work.

##### Coding.

Each paper was coded against a fixed schema of 25 fields (problem, mechanism, lifecycle stage, compatibility, exactness and reported quality cost, base models, number and rank of adapters, whether adapters are trained or synthetic, workload generation, trace availability, baselines with their configuration and version, hardware, metrics, headline claim, implementation substrate, code link). A second pass re-read the latest version of 52 of the 62 papers and checked every field (of the other ten, seven were coded in a single pass and three were added later, as described below). It changed at least one field in about nine records in ten, most often the headline claim, the adapter count and the baseline list, which is why we report only fields that survived the second pass; the corrections are part of the data release. Three records had been coded from a superseded version of the paper and were re-coded. Two records (Rock, Dop) were read through a tool that summarizes pages. Three records (MixLoRA, DyMerge-LoRA, CLIMB) were added on 24 November 2026, after the second pass, and were coded once by the author from the publisher or OpenReview pages; DyMerge-LoRA was coded from four of its eleven pages (pages 1, 4, 6 and 7: setup, baselines and main results) and CLIMB from its OpenReview forum page, pages 5–6 of the PDF and its repository README. Extraction in both passes was assisted by a large language model; the final table was curated and checked by the author. _Main_ adapter count means the count in the paper’s primary end-to-end comparison; where a paper sweeps the count we take the default it names, or the largest point of the main figure if it names none. We code a system as _exact_ if its outputs are unchanged relative to serving the same adapters unmerged, and as _drop-in_ if it serves existing adapters or existing full-model deltas without retraining.

##### Corpus.

The result is **62 systems** (Table 2): 38 peer-reviewed (36 at conferences and 2 in journals), 2 at workshops and 22 available only as preprints, some of them weeks old. Throughout, “peer-reviewed” means a conference or journal paper, and the two strata we compare are peer-reviewed papers and preprints together with workshop papers. The year we give is that of the version we coded. Pairs of preprint and published versions are counted once and coded from the published version: CaraServe/Toppings, FastLibra/ELORA, and LoRA-Switch/AdaFuse, whose AAAI version arXiv marks as having substantial text overlap with the LoRA-Switch preprint and which shares its authors and mechanism [37, 49]. Seven papers that address only multi-adapter _training_ [110, 107, 125, 48, 126, 58, 106] are outside the corpus. Eleven systems are boundary cases that concern a single model with internal adapter experts or routing among its own adapters, a few adapters on a device, hardware, or co-serving of one adapter with training (AdaFuse [49, 37], MoLoRA, PRIMAL, CacheReforge, QUAD, OneForAll-LLM, SHiRA, FlexLLM, LayerLoom, MARLaaS, DeltaServe); we keep them because they change what a multi-variant server must do. Three coded papers were excluded as not serving systems (CA-LoRA, a foundation-model technical report, and a single-adapter confidential-computing study). Seven further papers were identified but not coded: six were behind a paywall or bot protection when we tried (Cannikin [124], IEEE TPDS; AuLoRA, ICCD; UniLoRA and LoRATEE, ICASSP; LoRA-PIM, ISOCC; CoLoRA, ASP-DAC), and one non-peer-reviewed preprint (FlashServe) we read only in summarized form. All six are IEEE or ACM publications, so the corpus under-represents those venues.

##### Sensitivity.

We recomputed the findings under alternative choices. Counting the two artifacts that are linked but that we did not open as available raises 24 of 62 to 26. Counting Symbiosis’s single vLLM run and MinT’s own compatibility test as vLLM baselines would raise the vLLM count by two, from 27 papers to 29. The median main adapter count is 20 over all 47 systems that state one, 32 over the 38 that remain without the eleven boundary cases, 20 among the 25 peer-reviewed papers (conference or journal) and 15 among the 22 preprints and workshop papers; we report the overall figure.

##### Limits.

We report what papers state. We did not run any system; how far the five baseline configurations differ on one workload is a measurement this study does not provide. We did not measure the accuracy of the coded fields after the second pass. Ten records had no second pass: the seven coded in a single pass and the three added on 24 November. Version and adapter-provenance fields are lower bounds, because fifteen papers were not read to the end of their appendices. Repository facts come from the hosting site on 23 November 2026, and for five systems from pages opened on 24–25 November 2026; we did not build or run any repository. All statements about a paper refer to the text we read.

## 4 Reproducibility audit

##### Code.

For every system we looked for a repository: we followed links in the paper and, where there was none, searched by system name and title. For 24 of the 62 systems we could inspect a repository or artifact record of the system’s own. For 19 of them we recorded the full set of fields; for five (BitDelta, Delta-CoMe, FlexLLM, CacheReforge and CLIMB) we opened the repository page, README or archive record on 24–25 November 2026 but did not obtain a last-push date, and none of the first four is archived. Two more papers link code that we did not open: PetS links an archived artifact on Zenodo that we did not open (a third-party mirror of it exists), and DyMerge-LoRA links an archive record that carries the ACM “Artifacts Available” badge. Two have only a branch on a fork or a draft pull request against an engine. For the remaining 34 we found no code; at least five of those papers state that code will be released. Of the 19 fully audited, two are archived: S-LoRA, the most-used research baseline, and Punica, last pushed in January and May 2024. Ten had a push in the twelve months before our check. Of the 14 whose README we could classify, four document how to start an HTTP inference server; the others provide kernels, scripts or experiment harnesses. For dLoRA there is an artifact snapshot from May 2024; for Toppings the proceedings show artifact badges but we found no repository.

##### Substrate.

Twenty-five of the 62 prototypes are built on vLLM, three on SGLang, five on S-LoRA or its LightLLM base, six on Hugging Face Transformers/PEFT, one on llama.cpp and 18 on custom runtimes or simulators; three do not state it and one uses another runtime. The share built on vLLM or SGLang was 2 of 10 among systems dated 2024, 9 of 20 for 2025 and 17 of 31 for 2026. This is good for adoption and bad for comparison, because “built on vLLM” spans versions from 0.1.3 to 0.30 in our corpus, and over that period the engine’s own multi-adapter path went from absent to one whose kernels its source attributes to Punica and which keeps adapters in an LRU cache.

##### Consequence.

A new system that wants to compare against a published one usually cannot run it and compares instead against the engine it forked. The citation graph of baselines (Section 5) reflects exactly this.

## 5 How systems are evaluated

Table 1 lists, for every system that has either a serving-system baseline or a request workload, what it was compared with and on what.

Table 1: Evaluation practice. _Built on_: implementation substrate. _Baselines_: serving systems compared against; only serving systems count as baselines, so fine-tuning frameworks, serverless platforms, ablations and quality-only baselines are not listed. The superscript on vLLM gives its configuration in that paper: n native multi-adapter path, m adapter weights merged into the model (a copy per adapter, or merge and unmerge on demand), b backbone only, s authors’ model-swapping baseline on vLLM, p inference engine beside a separate fine-tuning framework on split resources. _Ver._: a version or commit of a baseline is stated. _Main_/_Max_: adapters in the main end-to-end evaluation and the largest number in any experiment. _Adapters_ in serving experiments: trained or downloaded (real), random weights (syn), both (mixed), not stated (n/s). _Workload_: syn. synthetic arrivals and popularity; AzFn Azure Functions traces with functions mapped to adapters; LMSYS Chatbot Arena logs with models mapped to adapters; LLM tr. lengths or arrivals from an LLM service trace without adapter identifiers; prod.^† production trace with real adapter usage, not released; prod.^‡ production trace re-labelled into more adapters, not released; prod.^§ production request trace without described adapter popularity.

| System              | Built on  | Baselines                      | Ver. | Main | Max  | Adapters | Workload         |
| ------------------- | --------- | ------------------------------ | ---- | ---- | ---- | -------- | ---------------- |
| PetS                | custom    | –                              |      | 128  | 4344 | n/s      | syn.             |
| dLoRA               | vLLM      | vLLM^_m_, HF PEFT, S-LoRA      |      | 128  | 128  | n/s      | AzFn             |
| FLoRA               | vLLM      | –                              |      | n/s  | n/s  | n/s      | syn.             |
| LoRA-Inlaid         | n/s       | vLLM^_m_, S-LoRA               |      | n/s  | 1000 | n/s      | syn.             |
| Punica              | custom    | vLLM^_b_, HF PEFT              | ✓    | n/s  | n/s  | syn      | syn.             |
| S-LoRA              | S-LoRA    | vLLM^_m_, HF PEFT              |      | 200  | 2000 | n/s      | syn., LMSYS      |
| SwiftDiffusion      | HF        | –                              |      | 3    | 3    | real     | prod.^†          |
| Agullo-DT           | vLLM      | –                              |      | n/s  | 384  | real     | syn.             |
| aLoRA               | vLLM      | vLLM^_n_                       |      | 5    | 5    | syn      | syn.             |
| aLoRA-KV            | vLLM      | vLLM^_n_                       | ✓    | 1    | 5    | syn      | syn.             |
| BD-LoRA             | vLLM      | S-LoRA, vLLM^_n_               | ✓    | 1    | 128  | real     | –                |
| Chameleon           | S-LoRA    | S-LoRA                         |      | 100  | 500  | n/s      | LLM tr.          |
| Compress-then-Serve | vLLM      | vLLM^_n_                       |      | 1024 | 1024 | syn      | syn.             |
| DeltaZip            | vLLM      | vLLM^_s,n_                     |      | 32   | 32   | n/s      | syn., AzFn       |
| Dop                 | custom    | Punica, vLLM^_b_, HF PEFT      |      | n/s  | n/s  | n/s      | syn.             |
| EdgeLoRA            | llama.cpp | llama.cpp                      |      | 50   | 1000 | n/s      | syn.             |
| ExpertWeave         | vLLM      | vLLM^_m,b_                     | ✓    | 20   | 20   | real     | syn.             |
| LLMStation          | vLLM      | vLLM^_p_                       |      | n/s  | 8    | n/s      | LLM tr.          |
| Loquetier           | HF        | HF PEFT, FlexLLM, S-LoRA       |      | 4    | 4    | n/s      | LLM tr., syn.    |
| LoRAServe           | S-LoRA    | S-LoRA, Toppings               |      | 100  | 200  | n/s      | prod.^‡, LLM tr. |
| MixLoRA             | custom    | Punica                         |      | n/s  | n/s  | n/s      | syn.             |
| Predictive-LoRA     | vLLM      | vLLM^_m_, S-LoRA, dLoRA        |      | 1000 | 1000 | syn      | AzFn             |
| Rock                | HF        | –                              |      | n/s  | 200  | mixed    | prod.^†          |
| ServerlessLoRA      | custom    | vLLM^_m,n_, dLoRA              |      | 10   | 170  | real     | AzFn             |
| Symbiosis           | HF        | –                              |      | 8    | 32   | n/s      | LLM tr., syn.    |
| Toppings            | S-LoRA    | S-LoRA, dLoRA                  |      | 200  | 512  | syn      | AzFn, syn.       |
| V-LoRA              | other     | S-LoRA, Punica, dLoRA          |      | n/s  | n/s  | real     | LLM tr.          |
| Agullo-Place        | vLLM      | dLoRA, LoRAServe               | ✓    | 32   | 1024 | real     | LLM tr., syn.    |
| CLIMB               | vLLM      | –                              |      | 8    | 8    | syn      | syn.             |
| DeltaServe          | vLLM      | LLMStation, vLLM^_p_           | ✓    | 1    | n/s  | real     | prod.^§          |
| DyMerge-LoRA        | n/s       | vLLM^_n_, HF PEFT, S-LoRA      |      | n/s  | n/s  | syn      | syn.             |
| ELORA               | vLLM      | vLLM^_n_, S-LoRA               |      | 100  | 2000 | real     | AzFn, LMSYS      |
| EpiLoRA             | vLLM      | vLLM^_n_, SGLang, TensorRT-LLM | ✓    | 32   | 32   | syn      | LLM tr., syn.    |
| FlexLLM             | custom    | vLLM^_p_                       |      | 1    | 1    | n/s      | LLM tr.          |
| ForkKV              | SGLang    | vLLM^_n_, SGLang               | ✓    | 8    | 8    | n/s      | syn.             |
| HALO                | SGLang    | S-LoRA                         |      | 4    | 4    | n/s      | LLM tr.          |
| ICaRus              | vLLM      | vLLM^_n_                       |      | 8    | 8    | real     | syn.             |
| InfiniLoRA          | vLLM      | S-LoRA                         |      | 512  | 512  | syn      | LLM tr., syn.    |
| LayerLoom           | custom    | FlexLLM                        |      | 1    | 1    | n/s      | LLM tr.          |
| LoRAForge           | SGLang    | SGLang, vLLM^_n_               | ✓    | 85   | 85   | real     | syn.             |
| LoRazor             | vLLM      | vLLM^_n_, S-LoRA               | ✓    | 128  | 128  | real     | syn.             |
| LRAgent             | custom    | –                              |      | 3    | 3    | real     | syn.             |
| M-LoRA              | S-LoRA    | vLLM^_n_, Punica, S-LoRA       |      | 20   | 200  | n/s      | LMSYS            |
| MinT                | vLLM      | –                              |      | 64   | n/s  | n/s      | syn.             |
| MoLoRA              | custom    | –                              |      | 4    | 64   | n/s      | syn.             |
| PLoRA-NDP           | custom    | S-LoRA                         |      | 1000 | 1000 | n/s      | syn., LMSYS      |
| PReCache            | vLLM      | –                              |      | 3    | 8    | real     | syn.             |
| PreFT               | vLLM      | vLLM^_n_                       |      | 32   | 512  | syn      | syn.             |
| SALT                | vLLM      | vLLM^_n_                       |      | 512  | 512  | n/s      | –                |
| Scute               | vLLM      | vLLM^_n_                       | ✓    | 1024 | 1024 | syn      | syn.             |

##### Baselines.

Thirty-nine systems compare against at least one serving system; 23 do not. vLLM is a baseline in 27 of the 39 and S-LoRA in 16; HF PEFT follows with 6, dLoRA with 5, Punica with 4 and SGLang with 3. No other system is a baseline in more than two papers. The comparison graph is a star around two nodes, one of which (vLLM) is a moving target and the other (S-LoRA) an archived repository last pushed in January 2024. Eleven of the 39 state a version or commit for a baseline: four of the 25 peer-reviewed papers and seven of the 14 preprints and workshop papers. Only serving systems count as baselines; schedulers, fine-tuning frameworks and serverless platforms used as further comparison points are not listed.

##### What “vLLM” means.

The second pass recorded how each baseline was configured. Among the 27 papers that compare against vLLM, the name covers at least five configurations (Figure 1); we count every configuration a paper runs, so the counts sum to 30. In 17 papers it is the engine’s native multi-adapter path; in one of them (DyMerge-LoRA) each combination of adapters is first pre-merged into one higher-rank adapter that is then served through that path. In 6 the adapter weights are merged into the model, either as one merged copy per adapter in separate instances or processes that are packed or swapped, or by merging and unmerging on demand (S-LoRA, dLoRA, LoRA-Inlaid, ExpertWeave, Predictive-LoRA, ServerlessLoRA). In 3 it is the backbone alone (Punica; Dop, whose text also says adapters are attached through PEFT and is ambiguous; and a second baseline in ExpertWeave, which uses the vLLM-Ascend plugin). In 3 co-serving papers it is the inference engine beside a separate fine-tuning framework on split resources (FlexLLM, LLMStation, DeltaServe). In DeltaZip it is the authors’ own model-swapping baseline built on vLLM. ServerlessLoRA and DeltaZip also run the native path. None of this is a criticism of the individual papers: the early systems predate any multi-adapter path in the engine and chose the only baselines available, and co-serving and full-model-delta papers answer different questions. The problem is the shared name, which lets a reader compare numbers that were never comparable. The same holds for “S-LoRA”: it is the released system in some papers, a re-implementation or a variant integrated in vLLM in others (InfiniLoRA; Toppings for its 70B runs), a compatibility port in LoRazor, and its tensor-parallel sharding scheme alone in BD-LoRA.

Figure 1: Papers per configuration of the baseline called “vLLM” (27 papers). Papers that run two configurations are counted in both, so the bars sum to 30.

##### Headline claims.

Reported gains over “vLLM” cannot be put on one scale. Punica reports up to 12$\times$ throughput over HF PEFT, DeepSpeed, FasterTransformer and vLLM; switching cost was omitted for all baseline systems, and FasterTransformer and vLLM were run backbone-only, relaxations in the baselines’ favour. Against merged copies, S-LoRA reports up to 4$\times$ with few adapters (the baseline runs out of memory beyond that) and dLoRA up to 57.9$\times$ throughput on a 70B model. Against the native multi-adapter path, LoRazor reports up to 3.02$\times$ request throughput on Mistral-7B with 128 adapters built from four trained ones (vLLM 0.30; 1.04–1.12$\times$ at four adapters), Compress-then-Serve about 1.6$\times$ at 1,024 adapters (its Figure 1), and EpiLoRA 1.05–1.09$\times$ over the engine’s tuned configuration (vLLM 0.28, 32 tenants, on seven of nine GPU–model pairs). In other metrics the range is wider still: the vLLM implementation of aLoRA [44] reports up to 58$\times$ lower latency for the adapter-evaluation step. Against S-LoRA, InfiniLoRA reports on average a 3.05$\times$ higher serviceable request rate, LoRAServe up to 2$\times$ throughput, Predictive-LoRA 1.52$\times$ at 1,000 adapters, and Chameleon 80.7% lower P99 TTFT at its highest load point (14.7% and 24.6% at lower loads); Toppings reports up to 1.7$\times$ lower latency than S-LoRA and dLoRA. The spread says nothing about which system is better. It means that the systems cannot be ordered from their papers.

##### Scale.

We recorded two counts: the number of adapters in the main end-to-end evaluation and the largest number in any serving experiment. Forty-seven systems state the first: the median is 20, 29 use 32 or fewer, and four use 1,000 or more. The median is 32 without the boundary cases of Section 3, 20 among peer-reviewed papers and 15 among preprints and workshop papers. (For DeltaZip the count is of full-model deltas; for DyMerge-LoRA and MixLoRA we record none, because the papers give a slot count and two concurrent ranks, not a number of distinct adapters.) Fifty-one state the second: the median is 50 and ten reach 1,000 or more. (We do not count MinT’s catalog of a million adapter revisions, of which 64 are warmed in its serving tests.) The headline scale of a paper is thus usually a separate scalability run. Large counts are often obtained with random-weight adapters or by replicating a few trained ones; ELORA and Agullo et al., which use downloaded adapters at their largest scale, are exceptions.

##### Adapters.

In serving experiments, 23 systems use trained or downloaded adapters, 12 synthetic weights only, one both, and 26 do not say. For throughput the distinction is often immaterial; for any approximate technique, and for anything that depends on adapter content such as compression or cache reuse, it is not.

##### Workloads.

We found no public request trace of language-model serving that carries adapter identifiers. The abstract of Cannikin [124], whose full text we could not read, reports a characterization of a real-world multi-LoRA serving trace; we do not know whether that trace is released. The categories below overlap. Thirty-three systems generate arrivals and adapter popularity synthetically in at least one experiment, 24 of them in all experiments (Poisson or Gamma arrivals with Zipf or power-law popularity, with exponents chosen by the authors). Six map functions of the Azure Functions traces to adapters and four map the models of Chatbot Arena logs to adapters. Twelve take lengths or arrivals from LLM service traces that have no adapter dimension [98, 78] and assign adapters synthetically. Four papers use production data. SwiftDiffusion and Rock evaluate on production data from image-generation services with real adapter usage; SwiftDiffusion says a release is being prepared. LoRAServe uses a production trace that contains five adapters and re-labels its requests into 50–200 adapters by a power law; it states that code and traces will be released on acceptance. DeltaServe uses a production request trace without describing adapter popularity. Fourteen systems have no request workload.

##### What is known about real adapter popularity.

The one public production dataset with adapter information that we found is GenTD26 [9], from a commercial image-generation service; its maintainers list Rock among its users. Its request file gives, for each request, a timestamp, an anonymized base model and the number of adapters used, but not which adapters, and a characterization study [115] reports 874 adapters over 24 days with the top 5% of adapters accounting for 53.5% of occurrences, from adapter records that cannot be joined to request timestamps. For language models the evidence is thinner. LoRAServe reports that, of more than a thousand adapters deployed for one model in one region, the top five receive more than 70% of requests. InfiniLoRA takes its Zipf exponent from production observations in Cannikin, which we could not read. A production LLM trace released in 2026 [8] holds no request-level records: according to its schema it gives daily and five-minute records per serving instance and hourly metrics per application, and marks each instance segment as serving a base model, a fine-tuned model or both. It therefore shows how common fine-tuned variants are in one platform, not how requests distribute over them. We read the documentation and schema of both datasets and the first rows of the GenTD26 request file on 25 November 2026; we did not download the full data.

##### A census of public adapters.

To put numbers on what a realistic adapter collection looks like, we listed on 24 November 2026 the repositories on the Hugging Face Hub that are tagged as adapters of seven widely used base models (Llama-3.1-8B-Instruct, Llama-3.2-3B-Instruct, Llama-3.3-70B-Instruct, Mistral-7B-Instruct-v0.3, Qwen3-8B, Qwen3-32B and the mixture-of-experts model Qwen3-30B-A3B) and read the adapter configuration file of each. Of 8,530 repositories, 7,077 have a readable configuration at the repository root, 7,051 of them a LoRA configuration with a valid rank; 1,246 have no configuration at the root and 207 are gated. The median rank is 16. Ranks 16, 32, 64 and 8 account for 40.8%, 20.8%, 19.0% and 12.0% of adapters, and 2.1% have a rank above 128. Ranks rise with the size of the base model: the median is 64 for the 32B model. Three quarters of the adapters (75.4%) target all seven linear projections of a transformer block, and 9.5% target only the query and value projections. Adapter files are usually stored in 32-bit floats: the median file for an 8B base model is 160 MiB, about twice its size in half precision in accelerator memory, which matters for loading from disk or network. Downloads over the preceding 30 days are skewed, with 1% of adapters receiving 30% of downloads and 10% receiving 51%; a rank-frequency fit over the 500 most downloaded adapters has slope $-0.63$ for Llama-3.1-8B-Instruct and $-0.84$ for Qwen3-8B. ServerlessLoRA reports, for a snapshot of 156,438 adapter repositories, that the top 10% account for 94.2% of downloads [89]; our figure is for adapters of seven base models with a readable configuration and for downloads in the preceding 30 days, so the two are not directly comparable. Synthetic workloads in the corpus draw adapter popularity from Zipf or power-law distributions with exponents chosen by the authors (1.2 in InfiniLoRA, taken from a production observation). Repository downloads are not request traffic, and we do not claim that these exponents are wrong; downloads are one more public indicator, alongside the production figures quoted above. The census has further limits: the adapter tag is set by repository authors, ten authors contribute 32% of the sample, checkpoints of one training run and duplicates are not removed, and it is one snapshot of seven base models. An earlier study of adapter merging collected nearly 1,000 public adapters of one of these base models [59]. The census is first reported here; a fuller analysis is planned as part of separate work. The listing and the scripts are part of the data release.

## 6 What was built: the corpus by lifecycle stage

We index systems by the stage of a request’s life at which they intervene (Table 2); most touch two or three stages. Orthogonal properties are recorded as tags.

Table 2: The 62 coded systems. Stages: F format of the variant, S adapter selection, R residency and loading, X execution, N node-level scheduling, C cluster placement and routing, K cross-request (KV-cache) state, L adapter lifecycle and co-serving with training. Compat.: D drop-in for existing adapters, T adapters must be (re)trained in a special form, A base model or hardware architecture changes, – does not apply. Ex.: E exact, $\approx$ approximate (a quality cost is reported), – not applicable. Base: LLM dense decoder, MoE, VLM, Diff diffusion, Enc encoder. Code: ✓ own repository or artifact snapshot, inspected; ($\circ$) code linked by the paper but not inspected, or only a fork branch or draft pull request; ^_a_ archived. Yr is the year of the version coded; venue “–” is a preprint, W a workshop.

| System                   | Yr  | Venue     | F         | S         | R         | X         | N         | C         | K         | L         | Cp  | Ex        | Base | Code      |
| ------------------------ | --- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --- | --------- | ---- | --------- |
| PetS [123]               | 22  | ATC       | $\bullet$ |           |           | $\bullet$ | $\bullet$ |           |           |           | D   | E         | Enc  | ($\circ$) |
| BitDelta [62]            | 24  | NeurIPS   | $\bullet$ |           | $\bullet$ | $\bullet$ |           |           |           |           | D   | $\approx$ | LLM  | ✓         |
| Delta-CoMe [79]          | 24  | NeurIPS   | $\bullet$ |           | $\bullet$ | $\bullet$ |           |           |           |           | D   | $\approx$ | LLM  | ✓         |
| dLoRA [101]              | 24  | OSDI      |           |           |           | $\bullet$ | $\bullet$ | $\bullet$ |           |           | D   | E         | LLM  | ✓         |
| FLoRA [99]               | 24  | ICLR      |           |           |           | $\bullet$ |           |           |           |           | T   | $\approx$ | LLM  |           |
| LoRA-Inlaid [103]        | 24  | NeurIPS   | $\bullet$ |           |           | $\bullet$ | $\bullet$ |           |           |           | D   | $\approx$ | LLM  | ✓         |
| ME-Switch [63]           | 24  | –         | $\bullet$ | $\bullet$ | $\bullet$ | $\bullet$ |           |           |           |           | D   | $\approx$ | LLM  |           |
| Punica [21]              | 24  | MLSys     |           |           | $\bullet$ | $\bullet$ | $\bullet$ |           |           |           | D   | E         | LLM  | ✓^_a_     |
| S-LoRA [86]              | 24  | MLSys     |           |           | $\bullet$ | $\bullet$ | $\bullet$ |           |           |           | D   | E         | LLM  | ✓^_a_     |
| SHiRA [13]               | 24  | NeurIPS   | $\bullet$ |           | $\bullet$ |           |           |           |           |           | T   | $\approx$ | Diff | ✓         |
| SwiftDiffusion [54]      | 24  | –         |           |           | $\bullet$ | $\bullet$ | $\bullet$ |           |           |           | D   | $\approx$ | Diff |           |
| Agullo-DT [5]            | 25  | NeurIPS-W |           |           |           |           | $\bullet$ |           |           |           | D   | E         | LLM  | ✓         |
| aLoRA [25]               | 25  | NeurIPS   | $\bullet$ |           |           |           |           |           | $\bullet$ |           | T   | E         | LLM  | ✓         |
| aLoRA-KV [44]            | 25  | TMLR      |           |           |           | $\bullet$ |           |           | $\bullet$ |           | T   | E         | LLM  | ($\circ$) |
| BD-LoRA [97]             | 25  | NeurIPS   | $\bullet$ |           |           | $\bullet$ |           |           |           |           | T   | $\approx$ | LLM  | ($\circ$) |
| Chameleon [32]           | 25  | MICRO     |           |           | $\bullet$ |           | $\bullet$ |           |           |           | D   | E         | LLM  |           |
| Compress-then-Serve [14] | 25  | ICML      | $\bullet$ |           | $\bullet$ |           |           |           |           |           | D   | $\approx$ | LLM  |           |
| DeltaZip [109]           | 25  | EuroSys   | $\bullet$ |           | $\bullet$ | $\bullet$ |           |           |           |           | D   | $\approx$ | LLM  | ✓         |
| Dop [122]                | 25  | AAAI      |           |           |           | $\bullet$ |           |           |           |           | D   | E         | LLM  |           |
| EdgeLoRA [85]            | 25  | MobiSys   |           | $\bullet$ | $\bullet$ | $\bullet$ |           |           |           |           | D   | $\approx$ | LLM  | ✓         |
| ExpertWeave [88]         | 25  | –         | $\bullet$ |           | $\bullet$ | $\bullet$ |           |           |           |           | A   | E         | MoE  |           |
| LLMStation [28]          | 25  | ATC       |           |           |           |           | $\bullet$ |           |           | $\bullet$ | –   | E         | LLM  | ✓         |
| Loquetier [116]          | 25  | NeurIPS   |           |           |           | $\bullet$ |           |           |           | $\bullet$ | D   | E         | LLM  | ✓         |
| LoRAServe [33]           | 25  | –         |           |           | $\bullet$ |           | $\bullet$ | $\bullet$ |           |           | D   | E         | LLM  |           |
| MixLoRA [22]             | 25  | ICPP      |           |           |           | $\bullet$ | $\bullet$ |           |           |           | D   | E         | LLM  |           |
| Predictive-LoRA [70]     | 25  | ICCSMT    |           |           | $\bullet$ |           | $\bullet$ |           |           |           | D   | E         | LLM  |           |
| Rock [102]               | 25  | CLUSTER   |           |           | $\bullet$ |           | $\bullet$ | $\bullet$ |           |           | D   | E         | Diff |           |
| ServerlessLoRA [89]      | 25  | –         |           |           | $\bullet$ |           | $\bullet$ | $\bullet$ |           |           | D   | E         | LLM  |           |
| Symbiosis [26]           | 25  | SoCC      |           |           |           | $\bullet$ |           |           |           | $\bullet$ | D   | E         | LLM  |           |
| Toppings [53]            | 25  | ATC       |           |           | $\bullet$ | $\bullet$ |           | $\bullet$ |           |           | D   | E         | LLM  |           |
| V-LoRA [67]              | 25  | EuroSys   | $\bullet$ |           |           | $\bullet$ | $\bullet$ |           |           |           | T   | $\approx$ | VLM  | ✓         |

| System                | Yr  | Venue  | F         | S         | R         | X         | N         | C         | K         | L         | Cp  | Ex        | Base | Code      |
| --------------------- | --- | ------ | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --- | --------- | ---- | --------- |
| AdaFuse [49, 37]      | 26  | AAAI   | $\bullet$ |           |           | $\bullet$ |           |           |           |           | A   | E         | LLM  |           |
| Agullo-Place [6]      | 26  | FGCS   |           |           |           |           | $\bullet$ | $\bullet$ |           |           | D   | E         | LLM  | ✓         |
| CacheReforge [15]     | 26  | –      |           |           |           |           |           |           | $\bullet$ | $\bullet$ | D   | $\approx$ | LLM  | ✓         |
| CLIMB [114]           | 26  | ICML   |           |           | $\bullet$ |           | $\bullet$ |           |           |           | D   | E         | LLM  | ✓         |
| DeltaServe [20]       | 26  | –      |           |           |           |           | $\bullet$ |           |           | $\bullet$ | D   | E         | LLM  |           |
| DyMerge-LoRA [105]    | 26  | KDD    |           |           | $\bullet$ | $\bullet$ | $\bullet$ |           |           |           | D   | E         | LLM  | ($\circ$) |
| ELORA [113]           | 26  | HPCA   |           |           | $\bullet$ |           |           |           | $\bullet$ |           | D   | E         | LLM  |           |
| EpiLoRA [92]          | 26  | –      |           |           |           | $\bullet$ |           |           |           | $\bullet$ | D   | E         | LLM  |           |
| FlexLLM [73]          | 26  | NSDI   |           |           |           |           |           |           |           | $\bullet$ | –   | –         | LLM  | ✓         |
| ForkKV [96]           | 26  | –      |           |           |           |           |           |           | $\bullet$ |           | D   | $\approx$ | LLM  |           |
| HALO [117]            | 26  | –      |           |           |           | $\bullet$ | $\bullet$ |           |           |           | D   | E         | LLM  |           |
| ICaRus [100]          | 26  | ICLR   |           |           |           | $\bullet$ |           |           | $\bullet$ |           | T   | $\approx$ | LLM  |           |
| InfiniLoRA [19]       | 26  | ATC    |           |           | $\bullet$ | $\bullet$ |           | $\bullet$ |           |           | D   | E         | MoE  |           |
| LayerLoom [118]       | 26  | –      |           |           |           |           |           |           |           | $\bullet$ | –   | –         | LLM  |           |
| LoRA-on-a-Budget [51] | 26  | –      | $\bullet$ |           |           |           |           |           |           |           | D   | $\approx$ | LLM  |           |
| LoRAForge [52]        | 26  | –      | $\bullet$ |           |           | $\bullet$ |           |           |           |           | D   | $\approx$ | LLM  | ✓         |
| LoRazor [55]          | 26  | –      |           |           |           | $\bullet$ |           |           |           |           | D   | $\approx$ | LLM  |           |
| LRAgent [34]          | 26  | ICML   |           |           |           |           |           |           | $\bullet$ |           | T   | $\approx$ | LLM  | ✓         |
| M-LoRA [50]           | 26  | IJCAI  |           |           |           |           | $\bullet$ |           |           |           | D   | E         | LLM  |           |
| MARLaaS [111]         | 26  | –      |           |           |           |           |           |           |           | $\bullet$ | –   | –         | LLM  |           |
| MinT [69]             | 26  | –      | $\bullet$ |           | $\bullet$ |           |           |           |           | $\bullet$ | D   | E         | MoE  | ✓         |
| MoLoRA [84]           | 26  | ICML   |           | $\bullet$ | $\bullet$ | $\bullet$ |           |           |           |           | D   | E         | LLM  |           |
| OneForAll-LLM [36]    | 26  | ACL    | $\bullet$ |           |           | $\bullet$ |           |           |           |           | A   | $\approx$ | LLM  |           |
| PLoRA-NDP [112]       | 26  | –      |           |           | $\bullet$ | $\bullet$ |           |           |           |           | A   | E         | LLM  |           |
| PReCache [35]         | 26  | –      |           |           |           |           |           |           | $\bullet$ |           | D   | $\approx$ | LLM  |           |
| PreFT [42]            | 26  | –      | $\bullet$ |           |           | $\bullet$ |           |           |           |           | T   | $\approx$ | LLM  | ✓         |
| PRIMAL [23]           | 26  | ISCAS  |           |           |           | $\bullet$ |           |           |           |           | A   | –         | LLM  |           |
| QUAD [93]             | 26  | CVPR-W | $\bullet$ |           | $\bullet$ |           |           |           |           |           | T   | $\approx$ | Diff |           |
| RouteKV [81]          | 26  | –      |           |           |           |           |           |           | $\bullet$ |           | D   | $\approx$ | LLM  | ✓         |
| SALT [56]             | 26  | –      | $\bullet$ |           | $\bullet$ |           |           |           |           |           | T   | $\approx$ | LLM  |           |
| Scute [95]            | 26  | –      | $\bullet$ |           |           | $\bullet$ |           |           |           |           | D   | E         | LLM  | ✓         |

### 6.1 Stage 1: Format of the variant

Twenty-one systems act here. Some compress a collection of existing adapters and are drop-in but approximate, such as Compress-then-Serve [14], which jointly diagonalizes many LoRAs into a shared basis. Others define formats designed for serving that require adapters trained in that form, such as SALT [56], with a pinned shared centroid and per-user residuals, and BD-LoRA [97], whose block-diagonal factors need no extra tensor-parallel communication. Beyond LoRA, Scute [95] maps DoRA, (IA)^3, VeRA and OFT onto one normal form and serves them exactly in a batch (its abstract also reports a mean error of at most 1.5% against PEFT), and DeltaZip [109] serves compressed full-model deltas beside a shared base.

### 6.2 Stage 2: Adapter selection

Almost every system assumes that the request names its adapter. Three make the choice part of serving: EdgeLoRA [85], ME-Switch [63] and MoLoRA [84], which routes per token so that one pass serves all adapters. A large body of work on retrieving, routing among and composing adapters [120, 74, 30] is evaluated for quality, not for what selection costs a serving system. AdaFuse [49, 37] merges the selected adapters into the backbone for each token with a fused kernel; it concerns one model with internal experts and not many independent tenants.

### 6.3 Stage 3: Residency and loading

Twenty-six systems decide where adapters live and how fast they appear. S-LoRA [86] keeps all adapters in host memory and pages the active ones into a pool shared with the KV cache; later systems add caches, prefetching and pre-loading. CLIMB [114] sits in front of vLLM and, when the active adapters outnumber the engine’s resident slots, queues requests for non-resident adapters outside the engine, with priority for VIP traffic.

### 6.4 Stage 4: Execution

Execution is the most populated stage (35 systems). Punica’s SGMV [21] and S-LoRA’s rank-heterogeneous kernels gather per-row adapters inside one batch. MixLoRA [22] runs one worker per LoRA rank on separate CUDA streams so that mixed-rank requests execute concurrently; DyMerge-LoRA [105] serves requests that each compose several adapters by fusing them on the GPU at run time. Other systems switch between merged and unmerged modes (dLoRA [101]), stop applying an adapter partway through a request (LoRazor [55], PreFT [42], both approximate), or split the work across servers, devices or proposed hardware (InfiniLoRA [19], PRIMAL [23]).

### 6.5 Stages 5–6: Scheduling, placement and routing

On a node (21 systems), schedulers order requests by adapter rank and predicted length [32, 53, 103], by memory demand with speculation [50], or by SLO slack across several services [117]. Across nodes, only seven systems act: dLoRA [101], LoRAServe [33], Toppings [53], InfiniLoRA [19], ServerlessLoRA [89], Rock [102] and Agullo et al. [6]. Fairness between tenants, studied for base-model serving [87], is touched among the coded systems only by HALO, which schedules several adapter services by SLO slack and compares against fairness schedulers. CLIMB gives one class of traffic priority over another, which is a different goal.

### 6.6 Stage 7: Cross-request state

Nine systems, all dated 2025–2026, address KV-cache reuse across adapters, driven by multi-agent pipelines in which several adapters read the same long context. Some split the cache into a shared base part and a small per-adapter part (ForkKV [96], PReCache [35]); others change the adapter or the model so that the base cache is valid by construction (aLoRA [25, 44], ICaRus [100]). RouteKV [81], a name taken from its repository (the paper, arXiv:2609.17109, does not use it), studies two adapters on a 1.7B-parameter model and measures what happens if an unmodified adapter takes over a base-model prefix. ELORA [113] manages adapters and KV blocks jointly without changing either. Apart from it, every technique at this stage is either approximate or requires retraining.

### 6.7 Stage 8: Adapter lifecycle and co-serving

Ten systems place inference next to the process that produces adapters: six co-schedule fine-tuning and inference on the same base (for example FlexLLM [73] and DeltaServe [20]), MinT [69] and MARLaaS [111] build managed platforms around reinforcement-learning loops, and CacheReforge [15] and EpiLoRA [92] handle continually updated adapters or rollouts. Multi-adapter _training_ systems [110, 125, 106] are adjacent and outside our counts.

### 6.8 Tags and what they show

##### Compatibility.

Of 62 systems, 42 are drop-in, 11 require adapters trained in a special form, 5 change the base architecture or hardware, and for 4 co-serving systems the question does not apply. The distinction matters in practice: an operator with an existing collection of adapters can adopt only the first group.

##### Exactness.

Thirty-three systems are exact and 25 approximate (4 not applicable). The approximate ones report quality on different tasks and metrics, so their costs cannot be ranked against each other.

##### Base model.

Fifty-three systems evaluate dense decoder LLMs; three target mixture-of-experts models, four diffusion models, one a vision-language model and one encoders.

##### Environment and trust.

Edge and on-device serving appears in four systems [85, 36, 93, 13]. Among the coded systems trust appears as a design goal once (activation privacy in split execution [26]); the literature on backdoored adapters in sharing ecosystems [61, 24] and on per-permission adapters [43] has not been connected to the serving path.

## 7 Research and production engines

Table 3 summarizes what open-source engines and orchestration layers document for multi-adapter serving, read from their public documentation and, for vLLM, source on 23 November 2026. We list the engines whose documentation describes adapter handling; the KServe row reflects its LLMInferenceService documentation only (documentation version 0.21; latest release v0.20.0 of 6 August 2026).

Table 3: Multi-adapter support documented by engines and orchestration layers (November 2026).

| Engine / layer          | Documented multi-adapter support                                                                                                                                                                                                                  |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| vLLM [94]               | Runtime load and unload endpoints; limits on resident GPU and CPU adapters and on rank; requests for different adapters run in parallel up to the resident limit; source attributes its LoRA kernels to Punica and keeps adapters in an LRU cache |
| SGLang [83]             | Runtime load and unload; batching “based on S-LoRA and Punica” with two kernel backends; cap on adapters per batch and on loaded adapters; LRU or FIFO eviction; pinning                                                                          |
| NIM / TensorRT-LLM [72] | NIM: dynamic adapter discovery with a refresh interval, limits as in vLLM. TensorRT-LLM: adapter named per request, cached after first use                                                                                                        |
| llama.cpp               | Adapter and scale selectable per request; requests with different adapter configurations are not batched together                                                                                                                                 |
| TGI [31]                | Adapters declared at start-up; repository archived, maintenance mode                                                                                                                                                                              |
| LoRAX [80]              | Just-in-time adapter loading; heterogeneous continuous batching with SGMV                                                                                                                                                                         |
| Ray Serve LLM [82]      | Adapters loaded on demand; per-replica LRU with a configurable limit                                                                                                                                                                              |
| KServe [39]             | Adapters declared on the inference service and loaded at start-up; no dynamic loading                                                                                                                                                             |
| AIBrix [7, 91]          | Adapter as a cluster resource; dynamic loading through a runtime sidecar; choice of adapter scheduler                                                                                                                                             |
| Gateway API Inf. Ext.   | LoRA-affinity filter in the endpoint picker; adapter roll-out through configuration                                                                                                                                                               |
| NVIDIA Dynamo           | Runtime endpoints to load, list and remove adapters; adapter resource definition; limits on adapters and rank                                                                                                                                     |
| SageMaker [10]          | Adapter inference components attached to a base component                                                                                                                                                                                         |

Three observations follow from setting this table beside Table 2. First, what reached production is the first generation: gather kernels, paging of adapters with an LRU-style cache, and replica-level routing. Second, formats from Stages 1 and 7 that require retraining have not reached these engines, with the partial exception of aLoRA, which is supported in a training library and was implemented in a vLLM fork [44]. Third, the cluster stage in production is handled by orchestration layers whose policies (route to the replica that already holds the adapter) are comparable to the locality routing of ServerlessLoRA and Rock and simpler than the other five research systems at that stage, and none of the seven reports a comparison against them in the text we read.

## 8 Gaps and open problems

##### Empty cells.

Reading Table 2 by columns shows what has not been built. (i) _Selection as a serving problem_: three systems, although selection, retrieval and composition are where much adapter research goes. (ii) _Cluster-level systems_: seven, none reporting a comparison against the routers of production orchestration layers. (iii) _Heterogeneous formats_: Scute (exact, with a mean error of at most 1.5% against PEFT reported in its abstract) and PetS batch several adapter types and Symbiosis mixes PEFT methods across clients; no system combines format heterogeneity with cache sharing or disaggregation. (iv) _Mixture-of-experts, diffusion and vision-language bases_: three, four and one system respectively, eight in total. (v) _Isolation and admission_: among the coded systems one schedules adapter services against SLOs, one (CLIMB) admits requests for non-resident adapters, and none addresses performance isolation between tenants or admission of untrusted adapters. Three of the papers we could not code address parts of this according to their abstracts (CoLoRA fairness, UniLoRA isolation, LoRATEE trusted execution).

##### Composability.

Techniques at different stages are presented as independent but are not. Formats that need retraining (aLoRA, PreFT, BD-LoRA, SALT) cannot be applied to an existing adapter collection; approximate execution (LoRazor) and approximate cache reuse (ForkKV, PReCache) each report a small quality cost that has never been measured in combination; compression changes ranks and therefore the behaviour of rank-aware schedulers. Beyond compression paired with a kernel designed for it, we found no evaluation of two such techniques together.

##### What a shared benchmark must fix.

The meta-analysis points to five requirements: a public language-model workload with adapter identifiers, or at least a published popularity and churn model calibrated on one; trained adapters at realistic rank mixes (the census in Section 5 gives one) instead of random weights; named and pinned baseline configurations, including the engine’s own multi-adapter path, instead of the bare word “vLLM”; scale points that separate the regimes (tens, hundreds, thousands of adapters; resident versus cold); and a common quality check for approximate techniques. Methodological guidance from base-model serving on metrics and load generation applies directly [1, 16, 3]. Run-to-run reproducibility of the engine itself is a further concern: a November 2026 preprint reports numerical nondeterminism in the kernel that vLLM uses for LoRA multiplications and proposes a deterministic replacement [12].

##### Adapter churn.

Platforms that mint adapters continuously [69, 111] make adapter _revisions_, not adapters, the unit of serving. Hand-off latency, staleness of cached state [15] and rollback are barely studied.

## 9 Related work

##### Evaluation practice in LLM serving.

Agrawal et al. [2] examine recent LLM inference systems and identify recurring evaluation anti-patterns in baseline fairness, evaluation setup and metric design. Anwar and Keshvadi [11] note that benchmarks of serving engines rarely control for configuration differences and show, for vLLM and SGLang, how much of a reported gap one matched setting removes. Pape et al. [76] find that the inference stack is rarely reported in machine-learning publications and that the choice of backend alone shifts benchmark scores. Chandrasekar and Kramberger [16] identify and mitigate systemic measurement bias in production LLM inference benchmarks. These studies concern base-model serving. We ask the same question of one sub-area, per paper, with a coded table: what each multi-adapter system was compared with, at what scale and on what workload.

##### Surveys.

Surveys of LLM serving cover batching, scheduling, memory and cluster management for base models; Miao et al. [68] and Li et al. [45] do not discuss adapter serving, Pan and Li [75], Zhen et al. [121], Noor et al. [71] and Xu et al. [104] give it between a sentence and a paragraph, and Park et al. [77] note adapter support engine by engine. Surveys of LoRA and PEFT are organized around training: Han et al. [27] give about a thousand words to PEFT system design with three serving systems, Li et al. [46] about five hundred, and Mao et al. [66] and Yang et al. [108] a paragraph each. A concurrent review by Luk [65] studies decentralised peer-to-peer adapter inference; our subject is centralized serving. Surveys of KV-cache management [47] treat adapters only as a cache-validity key.

## 10 Conclusion

Multi-adapter serving has grown from a handful of systems first posted in 2022 and 2023 to more than sixty, and in our corpus their results are mostly not comparable with one another. Arranged by request lifecycle, the techniques cover every stage, and one property separates them in practice: whether a technique serves the adapters that already exist. But we could inspect code for 24 of 62 systems and found none for 34, the most-used research baseline has not changed since January 2024, we found no public adapter-level workload for language models, so each paper constructs its own, and the most common baseline name covers five different configurations. We argue that the area would gain more from a public adapter-level trace and a benchmark that holds baselines still than from another kernel.

##### Acknowledgments.

We thank Ferran Agulló (Barcelona Supercomputing Center) for confirming our reading of the evaluation setup of [6]; the maximum number of adapters for that system was corrected in v2 on his information.

##### Data availability.

The coded corpus (one record per system with the second-pass corrections), the repository audit, the census listing with its scripts, and the scripts that produce the tables are available at `https://github.com/kliukovkin/multi-lora-serving-evaluation-study`.

##### Use of AI tools.

The author used a large language model assistant (Claude, Anthropic) for literature search, for extracting the coded fields from the surveyed papers, and for drafting parts of the text. The author checked the final table and takes full responsibility for the content.

##### Competing interests.

The author is employed by Meta Platforms. This work was done independently, in a personal capacity and on personal equipment; it does not use employer resources or data and does not represent the views of the employer. The author is an open-source contributor to KServe, one of the orchestration layers listed in Table 3, including its LoRA adapter support; that row is taken from public documentation only. The author received no funding for this work.

## References

[1] Amey Agrawal, Anmol Agarwal, Nitin Kedia, Jayashree Mohan, Souvik Kundu, Nipun Kwatra, Ramachandran Ramjee, and Alexey Tumanov. Etalon: Holistic Performance Evaluation Framework for LLM Inference Systems. arXiv preprint arXiv:2407.07000, 2024.
[2] Amey Agrawal, Nitin Kedia, Anmol Agarwal, Jayashree Mohan, Nipun Kwatra, Souvik Kundu, Ramachandran Ramjee, and Alexey Tumanov. On Evaluating Performance of LLM Inference Serving Systems. arXiv preprint arXiv:2507.09019, 2025.
[3] Amey Agrawal, Nitin Kedia, Jayashree Mohan, Ashish Panwar, Nipun Kwatra, Bhargav Gulavani, Ramachandran Ramjee, and Alexey Tumanov. Vidur: A Large-Scale Simulation Framework For LLM Inference. MLSys 2024. arXiv:2405.05465, 2024.
[4] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. OSDI 2024. arXiv:2403.02310, 2024.
[5] Ferran Agullo, Joan Oliveras, Chen Wang, Alberto Gutierrez-Torre, Olivier Tardieu, Alaa Youssef, Jordi Torres, and Josep Ll. Berral. A Data-driven ML Approach for Maximizing Performance in LLM-Adapter Serving. NeurIPS 2025 ML for Systems Workshop. arXiv:2508.08343, 2025.
[6] Ferran Agullo, Joan Oliveras, Chen Wang, Alberto Gutierrez-Torre, Olivier Tardieu, Alaa Youssef, Jordi Torres, and Josep Ll. Berral. Data Driven Optimization of GPU efficiency for Distributed LLM-Adapter Serving. Future Generation Computer Systems 186:108735, 2026. doi:10.1016/j.future.2026.108735. arXiv:2602.24044, 2026.
[7] AIBrix Project. AIBrix documentation: LoRA Dynamic Loading. `https://aibrix.readthedocs.io/release-0.2/features/lora-dynamic-loading.html`, 2026. Accessed November 2026.
[8] Alibaba Group. cluster-trace-v2026-maas: production LLM inference trace accompanying Model-as-a-Service in the Wild (ACM ATC 2026). `https://github.com/alibaba/clusterdata`, 2026. Accessed November 2026.
[9] Alibaba Group. GenAI Serving Top-Down Dataset 2026 (GenTD26), cluster-trace-v2026-GenAI. `https://github.com/alibaba/clusterdata`, 2026. Accessed November 2026.
[10] Amazon Web Services. AWS: Efficient multi-adapter inference with Amazon SageMaker. `https://aws.amazon.com/blogs/machine-learning/easily-deploy-and-manage-hundreds-of-lora-adapters-with-sagemaker-efficient-multi-adapter-inference`, 2026. Accessed November 2026.
[11] Muhammad Faizan Anwar and Sina Keshvadi. A Controlled Experimental Evaluation of Configuration and Cache Architecture in LLM Serving Engines. arXiv preprint arXiv:2611.05991, 2026.
[12] Dhayaneshwar Balusamy and Ankur Mohan. Reproducible LoRA Inference Through Deterministic Split-K Reduction. arXiv preprint arXiv:2611.10334, 2026.
[13] Kartikeya Bhardwaj, Nilesh Prasad Pandey, Sweta Priyadarshi, Viswanath Ganapathy, Shreya Kadambi, Rafael Esteves, Shubhankar Borse, Paul Whatmough, Risheek Garrepalli, Mart Van Baalen, Harris Teague, and Markus Nagel. Sparse High Rank Adapters. NeurIPS 2024. arXiv:2406.13175, 2024.
[14] Rickard Brüel-Gabrielsson, Jiacheng Zhu, Onkar Bhardwaj, Leshem Choshen, Kristjan Greenewald, Mikhail Yurochkin, and Justin Solomon. Compress then Serve: Serving Thousands of LoRA Adapters with Little Overhead. ICML 2025. arXiv:2407.00066, 2025.
[15] Yuhang Cao, Yanzhou Mu, Chunrong Fang, and Zhenyu Chen. CacheReforge: Bounded Recovery for Stale KV Caches under Evolving Adapters. arXiv preprint arXiv:2609.30884, 2026.
[16] Ashok Chandrasekar and Jason Kramberger. Identifying and Mitigating Systemic Measurement Bias in Production LLM Inference Benchmarks. arXiv preprint arXiv:2605.24217, 2026.
[17] Rujikorn Charakorn, Edoardo Cetin, Yujin Tang, and Robert Tjarko Lange. Text-to-LoRA: Instant Transformer Adaption. ICML 2025. arXiv:2506.06105, 2025.
[18] Rujikorn Charakorn, Edoardo Cetin, Shinnosuke Uesaka, and Robert Tjarko Lange. Doc-to-LoRA: Learning to Instantly Internalize Contexts. arXiv preprint arXiv:2602.15902, 2026.
[19] Hongyu Chen, Letian Ruan, Zilin Xu, Yuchen Li, Xinyu Chen, Bingsheng He, Jingwen Leng, Jieru Zhao, Shixuan Sun, and Minyi Guo. InfiniLoRA: Disaggregated Multi-LoRA Serving for Large Language Models. ATC 2026. arXiv:2604.07173, 2026.
[20] Jiaxuan Chen, Jianshu She, Ye Yuan, Rajat Ghosh, Karan Gupta, Qirong Ho, Xue Liu, and Oana Balmau. DeltaServe: Host-Agnostic Co-Serving of Inference and Fine-Tuning for LLMs. arXiv preprint arXiv:2607.28848, 2026.
[21] Lequn Chen, Zihao Ye, Yongji Wu, Danyang Zhuo, Luis Ceze, and Arvind Krishnamurthy. Punica: Multi-Tenant LoRA Serving. MLSys 2024. arXiv:2310.18547, 2024.
[22] Ronghuai Chen, Ce Yu, Hao Fu, Xiaoteng Hu, and Bin Yang. MixLoRA: An Efficient Multi-Tenant Framework for Concurrently Serving Diverse LoRA Models in Large Language Models. ICPP 2025, pp. 11–21. doi:10.1145/3754598.3754605, 2025.
[23] Yue Jiet Chong, Yimin Wang, Zhen Wu, and Xuanyao Fong. PRIMAL: Processing-In-Memory Based Low-Rank Adaptation for LLM Inference Accelerator. ISCAS 2026. arXiv:2601.13628, 2026.
[24] Tian Dong, Minhui Xue, Guoxing Chen, Rayne Holland, Yan Meng, Shaofeng Li, Zhen Liu, and Haojin Zhu. The Philosopher’s Stone: Trojaning Plugins of Large Language Models. NDSS 2025. arXiv:2312.00374, 2025.
[25] Kristjan Greenewald, Luis Lastras, Thomas Parnell, Vraj Shah, Lucian Popa, Giulio Zizzo, Chulaka Gunasekara, Ambrish Rawat, and David Cox. Activated LoRA: Fine-tuned LLMs for Intrinsics. NeurIPS 2025. arXiv:2504.12397, 2025.
[26] Saransh Gupta, Umesh Deshpande, Travis Janssen, and Swami Sundararaman. Symbiosis: Multi-Adapter Inference and Fine-Tuning. ACM SoCC 2025. arXiv:2507.03220, 2025.
[27] Zeyu Han, Chao Gao, Jinyang Liu, Jeff Zhang, and Sai Qian Zhang. Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey. arXiv preprint arXiv:2403.14608, 2024.
[28] Yongjun He, Haofeng Yang, Yao Lu, Ana Klimovic, and Gustavo Alonso. Resource Multiplexing in Tuning and Serving Large Language Models. USENIX ATC, 2025.
[29] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. arXiv:2106.09685, 2022.
[30] Chengsong Huang, Qian Liu, Bill Yuchen Lin, Tianyu Pang, Chao Du, and Min Lin. LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition. COLM 2024. arXiv:2307.13269, 2024.
[31] Hugging Face. Hugging Face: TGI Multi-LoRA: Deploy Once, Serve 30 Models. `https://huggingface.co/blog/multi-lora-serving`, 2026. Accessed November 2026.
[32] Nikoleta Iliakopoulou, Jovan Stojkovic, Chloe Alverti, Tianyin Xu, Hubertus Franke, and Josep Torrellas. Chameleon: Adaptive Caching and Scheduling for Many-Adapter LLM Inference Environments. MICRO 2025. arXiv:2411.17741, 2025.
[33] Shashwat Jaiswal, Shrikara Arun, Anjaly Parayil, Ankur Mallick, Spyros Mastorakis, Alind Khare, Chloi Alverti, Renee St Amant, Chetan Bansal, Victor Rühle, and Josep Torrellas. Serving Heterogeneous LoRA Adapters in Distributed LLM Inference Systems. arXiv preprint arXiv:2511.22880, 2025.
[34] Hyesung Jeon, Hyeongju Ha, and Jae-Joon Kim. LRAgent: Efficient KV Cache Sharing for Multi-LoRA LLM Agents. ICML 2026. arXiv:2602.01053, 2026.
[35] Hyesung Jeon, Hyeongju Ha, and Jae-Joon Kim. PReCache: Efficient KV Cache Sharing for Multi-LoRA Agents via Low-Rank Precomputation and Neutral Reconstruction. arXiv preprint arXiv:2609.34054, 2026.
[36] Sravanth Kodavanti, Sowmya Vajrala, Srinivas Miriyala, Utsav Tiwari, Uttam Kumar, Utkarsh Kumar Mahawar, Achal Pratap Singh, Arya D, Narendra Mutyala, Vikram Nelvoy Rajendiran, Sharan Kumar Allur, Euntaik Lee, Dohyoung Kim, HyeonSu Lee, Gyusung Cho, and JungBae Kim. Unlocking the Edge deployment and ondevice acceleration of multi-LoRA enabled one-for-all foundational LLM. ACL 2026. arXiv:2604.18655, 2026.
[37] Rui Kong, Qiyang Li, Xinyu Fang, Qingtian Feng, Qingfeng He, Yazhu Dong, Weijun Wang, Yuanchun Li, Linghe Kong, and Yunxin Liu. LoRA-Switch: Boosting the Efficiency of Dynamic LLM Adapters via System-Algorithm Co-design. arXiv preprint arXiv:2405.17741, 2024.
[38] Dawid J. Kopiczko, Tijmen Blankevoort, and Yuki M. Asano. VeRA: Vector-based Random Matrix Adaptation. ICLR 2024. arXiv:2310.11454, 2024.
[39] KServe Project. KServe documentation: LoRA Adapters for LLMInferenceService. `https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/lora-adapters`, 2026. Accessed November 2026.
[40] Stefan Kuyumdzhiev and Radostin Cholakov. Per-Axis Weight Deltas for Frequent Model Updates. NeurIPS 2025 CCFM Workshop. arXiv:2512.19720, 2025.
[41] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023. arXiv:2309.06180, 2023.
[42] Andrew Lanpouthakoun, Aryaman Arora, Zhengxuan Wu, Dhruv Pai, Ben Keigwin, Dan Jurafsky, and Christopher Potts. PreFT: Prefill-only finetuning for efficient inference. arXiv preprint arXiv:2605.14217, 2026.
[43] Lara Magdalena Lazier, Aritra Dhar, Vasilije Stambolic, and Lukas Cavigelli. AC-LoRA: (Almost) Training-Free Access Control-Aware Multi-Modal LLMs. NeurIPS 2025. arXiv:2505.11557, 2025.
[44] Allison Li, Kristjan Greenewald, Thomas Parnell, and Navid Azizan. Efficient Multi-Adapter LLM Serving via Cross-Model KV-Cache Reuse with Activated LoRA. Transactions on Machine Learning Research, 2026. arXiv:2512.17910, 2025.
[45] Baolin Li, Yankai Jiang, Vijay Gadepally, and Devesh Tiwari. LLM Inference Serving: Survey of Recent Advances and Opportunities. IEEE HPEC 2024. arXiv:2407.12391, 2024.
[46] Bingcong Li, Yilang Zhang, and Georgios B. Giannakis. Low-Rank Adaptation Redux for Large Models. arXiv preprint arXiv:2604.21905, 2026.
[47] Haoyang Li, Yiming Li, Anxin Tian, Tianhao Tang, Zhanchao Xu, Xuejia Chen, Nicole Hu, Wei Dong, Qing Li, and Lei Chen. A Survey on Large Language Model Acceleration based on KV Cache Management. TMLR 2025. arXiv:2412.19442, 2025.
[48] Kevin Li, Dibyadeep Saha, Avni Kanodia, and Fan Lai. tLoRA: Efficient Multi-LoRA Training with Elastic Shared Super-Models. arXiv preprint arXiv:2602.07263, 2026.
[49] Qiyang Li, Rui Kong, Yuchen Li, Hengyi Cai, Shuaiqiang Wang, Linghe Kong, Guihai Chen, and Dawei Yin. AdaFuse: Accelerating Dynamic Adapter Inference via Token-Level Pre-Gating and Fused Kernel Optimization. AAAI 2026. arXiv:2603.11873, 2026.
[50] Shaolong Li, Xiang Yang, Qi Qi, Haifeng Sun, Zirui Zhuang, Bo He, Wanyi Ning, and Jingyu Wang. M-LoRA: Efficient Serving for Concurrent LoRA Adapters with Memory-Aware Speculative Scheduler on Single GPU. Proc. IJCAI 2026, pp. 4509–4517. doi:10.24963/ijcai.2026/502, 2026.
[51] Shenghui Li and Thiemo Voigt. LoRA on a Budget: Function-Aware Post-Hoc Compression for Adapter Fleets. arXiv preprint arXiv:2610.36386, 2026.
[52] Shenghui Li and Thiemo Voigt. LoRAForge: Co-Designing Post-Hoc Compression and Execution for Efficient Multi-LoRA Serving. arXiv preprint arXiv:2611.01256, 2026.
[53] Suyi Li, Hanfeng Lu, Tianyuan Wu, Minchen Yu, Qizhen Weng, Xusheng Chen, Yizhou Shan, Binhang Yuan, and Wei Wang. Toppings: CPU-Assisted, Rank-Aware Adapter Serving for LLM Inference. USENIX ATC 2025. arXiv:2401.11240, 2025.
[54] Suyi Li, Lingyun Yang, Xiaoxiao Jiang, Hanfeng Lu, Dakai An, Zhipeng Di, Weiyi Lu, Jiawei Chen, Kan Liu, Yinghao Yu, Tao Lan, Guodong Yang, Lin Qu, Liping Zhang, and Wei Wang. SwiftDiffusion: Efficient Diffusion Model Serving with Add-on Modules. arXiv preprint arXiv:2407.02031, 2024.
[55] Xiang Li, Pengcheng Wang, Azam Ikram, and Saurabh Bagchi. LoRazor: Trimming Adapter Execution for Efficient Multi-LoRA Serving. arXiv preprint arXiv:2611.10049, 2026.
[56] Xiang Li, Pengcheng Wang, Huazheng Wang, and Saurabh Bagchi. Pin Once, Swap Light: Subspace-Aligned Centroid-Residual Training for Efficient Ultra-LoRA Serving. arXiv preprint arXiv:2608.03579, 2026.
[57] Xiang Lisa Li and Percy Liang. Prefix-Tuning: Optimizing Continuous Prompts for Generation. ACL 2021. arXiv:2101.00190, 2021.
[58] Sheng Lin, Fangcheng Fu, Haoyang Li, Hao Ge, Xuanyu Wang, Jiawen Niu, Yaofeng Tu, and Bin Cui. LobRA: Multi-tenant Fine-tuning over Heterogeneous Data. VLDB 2025. arXiv:2509.01193, 2025.
[59] Haokun Liu, Gyung Hyun Je, Marco Ciccone, Zhenlin Xu, Prasanth YSS, and Colin Raffel. The Appeal and Reality of Recycling LoRAs with Adaptive Merging. arXiv preprint arXiv:2602.12323, 2026.
[60] Haokun Liu, Derek Tam, Mohammed Muqeeth, Jay Mohta, Tenghao Huang, Mohit Bansal, and Colin Raffel. Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning. NeurIPS 2022. arXiv:2205.05638, 2022.
[61] Hongyi Liu, Shaochen Zhong, Xintong Sun, Minghao Tian, Mohsen Hariri, Zirui Liu, Ruixiang Tang, Zhimeng Jiang, Jiayi Yuan, Yu-Neng Chuang, Li Li, Soo-Hyun Choi, Rui Chen, Vipin Chaudhary, and Xia Hu. LoRATK: LoRA Once, Backdoor Everywhere in the Share-and-Play Ecosystem. arXiv preprint arXiv:2403.00108, 2024.
[62] James Liu, Guangxuan Xiao, Kai Li, Jason D. Lee, Song Han, Tri Dao, and Tianle Cai. BitDelta: Your Fine-Tune May Only Be Worth One Bit. NeurIPS 2024. arXiv:2402.10193, 2024.
[63] Jing Liu, Ruihao Gong, Mingyang Zhang, Yefei He, Jianfei Cai, and Bohan Zhuang. ME-Switch: A Memory-Efficient Expert Switching Framework for Large Language Models. arXiv preprint arXiv:2406.09041, 2024.
[64] Shih-Yang Liu, Chien-Yi Wang, Hongxu Yin, Pavlo Molchanov, Yu-Chiang Frank Wang, Kwang-Ting Cheng, and Min-Hung Chen. DoRA: Weight-Decomposed Low-Rank Adaptation. ICML 2024. arXiv:2402.09353, 2024.
[65] Vanja Luk. Decentralised Adapter-Based LLM Inference: A Systematic Literature Review. Zenodo preprint, doi:10.5281/zenodo.22702264, 2026.
[66] Yuren Mao, Yuhang Ge, Yijiang Fan, Wenyi Xu, Yu Mi, Zhonghao Hu, and Yunjun Gao. A Survey on LoRA of Large Language Models. Frontiers of Computer Science 2025. arXiv:2407.11046, 2025.
[67] Liang Mi, Weijun Wang, Wenming Tu, Qingfeng He, Rui Kong, Xinyu Fang, Yazhu Dong, Yikang Zhang, Yunchun Li, Meng Li, Haipeng Dai, Guihai Chen, and Yunxin Liu. Empower Vision Applications with LoRA LMM. EuroSys 2025. arXiv:2411.00915, 2025.
[68] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Hongyi Jin, Tianqi Chen, and Zhihao Jia. Towards Efficient Generative Large Language Model Serving: A Survey from Algorithms to Systems. ACM Computing Surveys 2025. arXiv:2312.15234, 2025.
[69] Mind Lab, Song Cao, Vic Cao, Andrew Chen, Kaijie Chen, Cleon Cheng, Steven Chiang, Kaixuan Fan, Hera Feng, Huan Feng, Arthur Fu, Jun Gao, Hongquan Gu, Aaron Guan, Nolan Ho, et al. MinT: Managed Infrastructure for Training and Serving Millions of LLMs. arXiv preprint arXiv:2605.13779, 2026.
[70] Yinan Ni, Xiao Yang, Yuqi Tang, Zhimin Qiu, Chen Wang, and Tingzhou Yuan. Predictive-LoRA: A Proactive and Fragmentation-Aware Serverless Inference System for LLMs. Proc. ICCSMT 2025, ACM. arXiv:2512.20210, 2025.
[71] Jannatun Noor, Athar Noor Mohammad Rafee, Md. Sadman Haque, Sreezon Das Gupta, Atiar Osman, and Md. Abu Obaida Zishan. LLMs in Cloud: A Discussion on Architecture, Orchestration, and Inference. arXiv preprint arXiv:2610.33475, 2026.
[72] NVIDIA. NVIDIA NIM for LLMs documentation: Fine-Tuning with LoRA. `https://docs.nvidia.com/nim/large-language-models/latest/peft.html`, 2026. Accessed November 2026.
[73] Gabriele Oliaro, Xupeng Miao, Xinhao Cheng, Vineeth Kada, Mengdi Wu, Ruohan Gao, Yingyi Huang, Remi Delacourt, April Yang, Yingcheng Wang, Colin Unger, and Zhihao Jia. FlexLLM: Token-Level Co-Serving of LLM Inference and Finetuning with SLO Guarantees. NSDI 2026. arXiv:2402.18789, 2026.
[74] Oleksiy Ostapenko, Zhan Su, Edoardo Maria Ponti, Laurent Charlin, Nicolas Le Roux, Matheus Pereira, Lucas Caccia, and Alessandro Sordoni. Towards Modular LLMs by Building and Reusing a Library of LoRAs. ICML 2024. arXiv:2405.11157, 2024.
[75] James Pan and Guoliang Li. A Survey of LLM Inference Systems. arXiv preprint arXiv:2506.21901, 2025.
[76] David Pape, Jonathan Evertz, and Lea Schönherr. The Silent Hyperparameter: Quantifying the Impact of Inference Backends on LLM Reproducibility. arXiv preprint arXiv:2605.19537, 2026.
[77] Sihyeong Park, Sungryeol Jeon, Chaelyn Lee, Seokhun Jeon, Byung-Soo Kim, and Jemin Lee. A Survey on Inference Engines for Large Language Models: Perspectives on Optimization and Efficiency. arXiv preprint arXiv:2505.01658, 2025.
[78] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. Splitwise: Efficient generative LLM inference using phase splitting. ISCA 2024. arXiv:2311.18677, 2024.
[79] Bowen Ping, Shuo Wang, Hanqing Wang, Xu Han, Yuzhuang Xu, Yukun Yan, Yun Chen, Baobao Chang, Zhiyuan Liu, and Maosong Sun. Delta-CoMe: Training-Free Delta-Compression with Mixed-Precision for Large Language Models. NeurIPS 2024. arXiv:2406.08903, 2024.
[80] Predibase. Predibase: LoRAX, multi-LoRA inference server. `https://github.com/predibase/lorax`, 2026. Accessed November 2026.
[81] Dushyant Rajput. Shared-Prefix KV Reuse Across Standard LoRA Adapters: Quality and Serving Tradeoffs. arXiv preprint arXiv:2609.17109, 2026.
[82] Ray Project. Ray Serve LLM documentation: Multi-LoRA deployment. `https://docs.ray.io/en/latest/serve/llm/user-guides/multi-lora.html`, 2026. Accessed November 2026.
[83] SGLang Project. SGLang documentation: LoRA Serving. `https://docs.sglang.ai/advanced_features/lora.html`, 2026. Accessed November 2026.
[84] Shrey Shah and Justin Wagle. MoLoRA: Composable Specialization via Per-Token Adapter Routing. ICML 2026. arXiv:2603.15965, 2026.
[85] Zheyu Shen, Yexiao He, Ziyao Wang, Yuning Zhang, Guoheng Sun, Wanghao Ye, and Ang Li. EdgeLoRA: An Efficient Multi-Tenant LLM Serving System on Edge Devices. MobiSys 2025. arXiv:2507.01438, 2025.
[86] Ying Sheng, Shiyi Cao, Dacheng Li, Coleman Hooper, Nicholas Lee, Shuo Yang, Christopher Chou, Banghua Zhu, Lianmin Zheng, Kurt Keutzer, Joseph E. Gonzalez, and Ion Stoica. S-LoRA: Serving Thousands of Concurrent LoRA Adapters. MLSys 2024. arXiv:2311.03285, 2024.
[87] Ying Sheng, Shiyi Cao, Dacheng Li, Banghua Zhu, Zhuohan Li, Danyang Zhuo, Joseph E. Gonzalez, and Ion Stoica. Fairness in Serving Large Language Models. OSDI 2024. arXiv:2401.00588, 2024.
[88] Ge Shi, Hanieh Sadri, Qian Wang, Yu Zhang, Ying Xiong, Yong Zhang, and Zhenan Fan. ExpertWeave: Efficiently Serving Expert-Specialized Fine-Tuned Adapters at Scale. arXiv preprint arXiv:2508.17624, 2025.
[89] Yifan Sui, Hao Wang, Hanfei Yu, Kaiqiang Xu, Yitao Hu, Chen Chen, Jianxun Li, and Kai Chen. ServerlessLoRA: Enabling Low-Latency Serverless Multi-LoRA Serving. arXiv preprint arXiv:2505.14468, 2025.
[90] Zhaoxuan Tan, Qingkai Zeng, Yijun Tian, Zheyuan Liu, Bing Yin, and Meng Jiang. Democratizing Large Language Models via Personalized Parameter-Efficient Fine-tuning. EMNLP 2024. arXiv:2402.04401, 2024.
[91] The AIBrix Team, Jiaxin Shan, Varun Gupta, Le Xu, Haiyang Shi, Jingyuan Zhang, Ning Wang, Linhui Xu, Rong Kang, Tongping Liu, Yifei Zhang, Yiqing Zhu, Shuowei Jin, Gangmuk Lim, Binbin Chen, Zuzhi Chen, Xiao Liu, Xin Chen, Kante Yin, Chak-Pong Chung, Chenyu Jiang, Yicheng Lu, Jianjun Chen, Caixue Lin, Wu Xiang, Rui Shi, and Liguang Xie. AIBrix: Towards Scalable, Cost-Effective Large Language Model Inference Infrastructure. arXiv preprint arXiv:2504.03648, 2025.
[92] Hieu Tran and Hong Yu. EpiLoRA: Fusing Many LoRA Adapters into Low-Precision GEMMs for Serving and RL. arXiv preprint arXiv:2611.03899, 2026.
[93] Sowmya Vajrala, Aakash Parmar, Prasanna R, Sravanth Kodavanti, Manjunath Arveti, Srinivas Soumitri Miriyala, and Ashok Senapati. Quantization with Unified Adaptive Distillation to enable multi-LoRA based one-for-all Generative Vision Models on edge. CVPR 2026 Mobile AI Workshop. arXiv:2603.29535, 2026.
[94] vLLM Project. vLLM documentation: LoRA Adapters. `https://docs.vllm.ai/en/latest/features/lora/`, 2026. Accessed November 2026.
[95] Thomas Walker and Richard Baraniuk. Scute: Exact Batched Serving for PEFT Adapters Beyond LoRA. arXiv preprint arXiv:2611.01089, 2026.
[96] Shao Wang, Rui Ren, and Lin Gui. ForkKV: Scaling Multi-LoRA Agent Serving via Copy-on-Write Disaggregated KV Cache. arXiv preprint arXiv:2604.06370, 2026.
[97] Xinyu Wang, Jonas M. Kübler, Kailash Budhathoki, Yida Wang, and Matthäus Kleindessner. Block-Diagonal LoRA for Eliminating Communication Overhead in Tensor Parallel LoRA Serving. NeurIPS 2025. arXiv:2510.23346, 2025.
[98] Yuxin Wang, Yuhan Chen, Zeyu Li, Xueze Kang, Yuchu Fang, Yeju Zhou, Yang Zheng, Zhenheng Tang, Xin He, Rui Guo, Xin Wang, Qiang Wang, Amelie Chi Zhou, and Xiaowen Chu. BurstGPT: A Real-world Workload Dataset to Optimize LLM Serving Systems. KDD 2025. arXiv:2401.17644, 2025.
[99] Yeming Wen and Swarat Chaudhuri. Batched Low-Rank Adaptation of Foundation Models. ICLR 2024. arXiv:2312.05677, 2024.
[100] Sunghyeon Woo, Jaeeun Kil, Hoseung Kim, Minsub Kim, Joonghoon Kim, Ahreum Seo, Sungjae Lee, Minjung Jo, Jiwon Ryu, Baeseong Park, Se Jung Kwon, and Dongsoo Lee. ICaRus: Identical Cache Reuse for Efficient Multi Model Inference. ICLR 2026. arXiv:2603.13281, 2026.
[101] Bingyang Wu, Ruidong Zhu, Zili Zhang, Peng Sun, Xuanzhe Liu, and Xin Jin. dLoRA: Dynamically Orchestrating Requests and Adapters for LoRA LLM Serving. 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24), pp. 911–927, 2024.
[102] Shuaipeng Wu, Yanying Lin, Shijie Peng, Wenyan Chen, Chong Ma, Min Shen, Le Chen, Chengzhong Xu, and Kejiang Ye. Rock: Serving Multimodal Models in Cloud with Heterogeneous-Aware Resource Orchestration for Thousands of LoRA Adapters. 2025 IEEE International Conference on Cluster Computing (CLUSTER), pp. 1–13. doi:10.1109/CLUSTER59342.2025.11186463, 2025.
[103] Xia, Fu, Zhang, Jiang, and Cui. Efficient Multi-task LLM Quantization and Serving for Multiple LoRA Adapters. NeurIPS, 2024.
[104] Minxian Xu, Jingfeng Wu, Shengye Song, Satish Narayana Srirama, Bahman Javad, Rajiv Ranjan, Devki Nandan Jha, Sa Wang, Wenhong Tian, Huanle Xu, Li Li, Zizhao Mo, Shuo Ren, Thomas Kunz, Petar Kochovski, Vlado Stankovski, Kejiang Ye, Chengzhong Xu, and Rajkumar Buyya. Cloud-native and Distributed Systems for Efficient and Scalable Large Language Models – A Research Agenda. arXiv preprint arXiv:2604.17227, 2026.
[105] Rui Xu, Long Chen, Huazheng Lao, Jinquan Zhang, and Xia Zhu. DyMerge-LoRA: On-GPU Post-Merge Fusion for High-Throughput Multi-Tenant Composite LoRA Serving. KDD 2026, pp. 1728–1738. doi:10.1145/3770854.3780270. Artifact: doi:10.5281/zenodo.18058116, 2026.
[106] Chunyu Xue, Yi Pan, Weihao Cui, Quan Chen, Shulai Zhang, Bingsheng He, and Minyi Guo. MuxTune: Efficient Multi-Task LLM Fine-Tuning in Multi-Tenant Datacenters via Spatial-Temporal Backbone Multiplexing. NSDI 2026. arXiv:2603.02885, 2026.
[107] Minghao Yan, Zhuang Wang, Zhen Jia, Shivaram Venkataraman, and Yida Wang. PLoRA: Efficient Concurrent LoRA Training for Large Language Models. arXiv preprint arXiv:2508.02932, 2025.
[108] Menglin Yang, Jialin Chen, Jinkai Tao, Yifei Zhang, Jiahong Liu, Jiasheng Zhang, Qiyao Ma, Harshit Verma, Regina Zhang, Min Zhou, Irwin King, and Rex Ying. Low-Rank Adaptation for Foundation Models: A Comprehensive Review. arXiv preprint arXiv:2501.00365, 2024.
[109] Xiaozhe Yao, Qinghao Hu, and Ana Klimovic. DeltaZip: Efficient Serving of Multiple Full-Model-Tuned LLMs. EuroSys 2025. arXiv:2312.05215, 2025.
[110] Zhengmao Ye, Dengchun Li, Zetao Hu, Tingfeng Lan, Jian Sha, Sicong Zhang, Lei Duan, Jie Zuo, Hui Lu, Yuanchun Zhou, and Mingjie Tang. mLoRA: Fine-Tuning LoRA Adapters via Highly-Efficient Pipeline Parallelism in Multiple GPUs. arXiv preprint arXiv:2312.02515, 2023.
[111] Timothy Tin Long Yu, Gursimran Singh, Ge Shi, Hanieh Sadri, Yong Zhang, and Zhenan Fan. MARLaaS: Multi-Tenant Asynchronous Reinforcement Learning as a Service. arXiv preprint arXiv:2605.08527, 2026.
[112] Zhongkai Yu, Ohm Rishabh Venkatachalam, Zheng Wang, Yikai Li, Yichen Lin, Zihao Yu, Yuke Wang, Liu Liu, Xulong Tang, Shuyi Pei, Yangwook Kang, and Yufei Ding. PLoRA: An NDP-Enhanced Pooled-Memory System for Cost-Efficient Multi-LoRA Serving. arXiv preprint arXiv:2608.05483, 2026.
[113] Hang Zhang, Jiuchen Shi, Yixiao Wang, Quan Chen, Yizhou Shan, and Minyi Guo. ELORA: Efficient LoRA and KV Cache Management for Multi-LoRA LLM Serving. IEEE HPCA 2026. arXiv:2505.03756, 2026.
[114] Haoran Zhang, Zhiyu Liang, Decheng Zuo, and Hongzhi Wang. CLIMB: Taming the LoRA Residency Cliff in Multi-LoRA Serving. ICML 2026. OpenReview id 4bN7wxsIcL. Artifact: `https://github.com/maxsignalll/CLIMB_artifact`, 2026.
[115] Tao Zhang, Bin Liao, Tao Zhou, and Yanping Liu. Co-occurrence Patterns of LoRA Adapters in Production Diffusion Model Inference Services. arXiv preprint arXiv:2609.23321, 2026.
[116] Yuchen Zhang, Hanyue Du, Chun Cao, and Jingwei Xu. Loquetier: A Virtualized Multi-LoRA Framework for Unified LLM Fine-tuning and Serving. NeurIPS 2025. arXiv:2511.00101, 2025.
[117] Zeshen Zhang, Han Zhao, Weihao Cui, Quan Chen, Yu Liu, Yongjun Deng, Jing Yang, Jiuchen Shi, Chen Chen, Youmin Chen, Yu Feng, and Minyi Guo. From Overloaded to Guaranteed: High-Throughput Multi-SLO Enforcement for LoRA-Assisted On-Premise LLM Deployment. arXiv preprint arXiv:2610.04956, 2026.
[118] Zongpu Zhang, Yishu Yin, and Xuehai Qian. Inference First, Training Underneath: Layer-Granular LoRA Co-Serving with LayerLoom. arXiv preprint arXiv:2611.00652, 2026.
[119] Justin Zhao, Timothy Wang, Wael Abid, Geoffrey Angus, Arnav Garg, Jeffery Kinnison, Alex Sherstinsky, Piero Molino, Travis Addair, and Devvret Rishi. LoRA Land: 310 Fine-tuned LLMs that Rival GPT-4, A Technical Report. arXiv preprint arXiv:2405.00732, 2024.
[120] Ziyu Zhao, Leilei Gan, Guoyin Wang, Wangchunshu Zhou, Hongxia Yang, Kun Kuang, and Fei Wu. LoraRetriever: Input-Aware LoRA Retrieval and Composition for Mixed Tasks in the Wild. ACL 2024. arXiv:2402.09997, 2024.
[121] Ranran Zhen, Juntao Li, Yixin Ji, Zhenlin Yang, Tong Liu, Qingrong Xia, Xinyu Duan, Zhefeng Wang, Baoxing Huai, and Min Zhang. Taming the Titans: A Survey of Efficient LLM Inference Serving. INLG 2025. arXiv:2504.19720, 2025.
[122] Changhai Zhou, Yuhua Zhou, Shiyang Zhang, Yibin Wang, and Zekai Liu. Dynamic Operator Optimization for Efficient Multi-Tenant LoRA Model Serving. Proc. AAAI Conference on Artificial Intelligence 39(21), pp. 22910–22918. doi:10.1609/aaai.v39i21.34453, 2025.
[123] Zhe Zhou, Xuechao Wei, Jiejing Zhang, and Guangyu Sun. PetS: A Unified Framework for Parameter-Efficient Transformers Serving. 2022 USENIX Annual Technical Conference (USENIX ATC 22), pp. 489–504, 2022.
[124] Ruidong Zhu, Ziyue Jiang, Zhi Zhang, Xin Liu, Xuanzhe Liu, and Xin Jin. Cannikin: No Lagger of SLO in Concurrent Multiple LoRA LLM Serving. IEEE Transactions on Parallel and Distributed Systems 36(9), pp. 1972–1984. doi:10.1109/TPDS.2025.3590014, 2025.
[125] Zhanda Zhu, Qidong Su, Yaoyao Ding, Kevin Song, Shang Wang, and Gennady Pekhimenko. LoRAFusion: Efficient LoRA Fine-Tuning for LLMs. EuroSys 2026. arXiv:2510.00206, 2025.
[126] Jingwei Zuo, Xinze Feng, Zien Liu, Kaijian Wang, Fanjiang Ye, Ye Cao, Zhuang Wang, and Yuke Wang. ALTO: Adaptive LoRA Tuning and Orchestration for Heterogeneous LoRA Training Workloads. arXiv preprint arXiv:2604.05426, 2026.
