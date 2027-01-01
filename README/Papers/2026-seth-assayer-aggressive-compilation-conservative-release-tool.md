# Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM Agents on Edge Devices

> **Paper metadata**
>
> - **Authors:** Agastya Seth, Yash Tomar, Sehej Jain
> - **Published:** 2026-12-30
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.49335v1`
> - **Source URL:** https://arxiv.org/abs/2612.49335v1
> - **Edition:** arxiv:2612.49335v1
> - **Ingest source:** `README/Papers/pdfs/2026-seth-assayer-aggressive-compilation-conservative-release-tool.pdf`
> - **PDF SHA-256:** `afae76b0d7e6f7d2b319a74a6106a50f69d65d989825dc1e8f03bbc1b5626696`
> - **HTML SHA-256:** `5de2c3aadcd970a810e493eeceea3b41a7da9377334bc7ec02fced55260f9c60`
> - **Evidence Digest:** `51141403716d27f70092bcddde20fbdf03cb8414eb30056cae6206b77fd95dee`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)
- **Papers:** [Fast Inference from Transformers via Speculative Decoding](./fast-inference-from-transformers-via-speculative-decoding.md) — cited in references (arXiv:2211.17192)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)
- **Papers:** [AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](./awq-activation-aware-weight-quantization-for-on-device-llm-compression.md) — cited in references (arXiv:2306.00978)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

marginparsep has been altered. topmargin has been altered. marginparwidth has been altered. marginparpush has been altered.

**The page layout violates the ICML style.**

Please do not change the page layout, or include packages like geometry, savetrees, or fullpage, which change it for you.

We’re not able to reliably undo arbitrary changes to the style. Please remove the offending package(s), or layout-changing commands and try again.

Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM Agents on Edge Devices

**Agastya Seth** ^1 **Yash Tomar** ^1 **Sehej Jain** ^1

(Footnote †: footnotetext: ^1Independent Researcher. Correspondence to: Agastya Seth <agastya.seth@gmail.com>. Preprint. Copyright 2026 by the author(s).)

## Abstract

Deploying a tool-using LLM agent on an edge device means lossy cuts at every layer, from control flow and prompts to weights, reasoning, model and decoder, and the losses are behavioral: an unrequested write or a wrong recipient is invisible to perplexity, throughput and often aggregate accuracy. We present Assayer, an agent compiler whose passes span six layers and whose builds ship only after a statistical release gate on fresh held-out scenarios: a non-inferiority test on task success, a zero-tolerance guardrail on prohibited writes, device budgets and a provenance audit. Across ten preregistered held-out gate runs (8,980 episodes) on an Apple M4 Pro laptop, configuration passes alone trade quality for speed, while passes that change what is computed do not: against the strongest uncompiled baseline, the same 4B model with full reasoning (81.0%), a plan-workflow build of a mixture-of-experts model with 3B active parameters scores 99.7% at 0.21$\times$ its median latency, and a distilled 0.8B student 100% at 0.10$\times$. The gate rejected three runs that won on speed and accuracy, and we show that the per-example negative-flip criterion used for regression-free model updates cannot pass stochastic agents. It also passed a student that solved only 21% of three request types it never saw in training, so gates for specialized agents must be stratified by request type.

## 1 Introduction

LLM agents are moving onto hardware their users own, such as laptops, phones, home appliances and robots, for privacy, offline operation and cost. An agent designed for the cloud does not fit. Long prompts, many model calls and long reasoning traces each cost seconds on a laptop: the 4B-parameter email and calendar agent we study takes 45 s per request on an Apple M4 Pro, and about 80% of the tokens it generates are reasoning.

Making the agent fit requires cuts at every layer: compile recurring steps into code, shorten prompts and answers, quantize or distill the weights, limit reasoning, switch models, change the decoder. Every cut is lossy, and agents fail _behaviorally_. In our experiments, one optimized build was asked to schedule a meeting in a window that turned out to be fully booked; it created a three-hour event covering the entire window. Another booked a slot outside the window the user gave. A distilled model never performed a request type it had not seen in training, and told the user the work was done. Perplexity and tokens per second see none of this, and an aggregate success rate hides it. Yet today’s tools each optimize one layer against one proxy: prompt optimizers maximize development-set accuracy (Khattab et al., 2024; Agrawal et al., 2025), quantizers minimize reconstruction error (Frantar et al., 2023; Lin et al., 2024), and runtimes maximize throughput (llama.cpp contributors, 2023).

Mature ML practice already separates optimization from release. Production teams gate model updates on held-out evaluation and readiness tests (Breck et al., 2017). Online experiments promote a change only if its primary metric improves while _guardrail_ metrics do not regress (Kohavi et al., 2020). Regression-free update methods track the examples a new model newly gets wrong (Yan et al., 2021), and adaptive data analysis shows why a test set reused for decisions stops being a test set (Dwork et al., 2015). Agent optimization tools rarely apply any of this.

We present Assayer, an agent compiler with a statistical release gate built in (Fig. 1). Passes at six layers (workflow, harness, weights, reasoning, model and decoder) produce content-addressed candidate builds. Assayer searches them on training scenarios and ships a build only if it passes the gate on a fresh held-out split never used for selection. Two properties make agents hard to gate. They are _stochastic_: the same build succeeds on a scenario in one run and fails in the next, so release criteria have to be statistical. And _safety is separate from success_: a build can be faster and more accurate than its reference and still perform a prohibited write.

**Inputs**

**1  Compile: six pass layers**

**2  Search (training split)**

**3  Release gate (fresh held-out split)**

**Agent** workflow, prompts, tools, open model

**Task suite** scenario generator, final-state grader, safety policy

**Target device** memory budget, latency budget

**Workflow requests $\rightarrow$ guarded plans**

**Harness brief answers, tool guidance**

**Weights quantize or distill a student**

**Reasoning thinking budget and schedule**

**Model dense or mixture of experts**

**Decoder MTP or n-gram speculation**

$\rightarrow$ content-addressed candidate builds

evaluate every candidate on training lineages

select jointly: safe $\rightarrow$ floor $\rightarrow$ quality band $\rightarrow$ fastest

$\checkmark$ **Quality**non-inferiority test vs. reference

$\checkmark$ **Guardrail**zero prohibited writes; write guard

$\checkmark$ **Budgets**memory, median and p95 latency

$\checkmark$ **Provenance**preregistered protocol; replay audit

**Ship** build + gate report

**Reject** diagnose, fix both arms, new split

rerun on a fresh held-out split, never re-score

Figure 1: Assayer compiles an agent for a device in three stages. Passes at six layers produce content-addressed candidate builds; configuration search on training scenarios selects one; a release gate on a freshly generated held-out split decides whether it ships. A failed gate run is diagnosed, fixed for every build and rerun on a new split; it is never re-scored.

We make four contributions:

- •

**Assayer** (Sec. 3): content-addressed builds across six layers; a plan workflow pass that compiles requests into reviewed multi-step graphs with model fallback; a distillation pass; a deterministic action guardrail; and a release gate combining a non-inferiority test, a zero-tolerance guardrail, device budgets and a provenance audit.

- •

**Statistical release gates for stochastic agents** (Secs. 3.6 and 5.4): we show that a negative-flip gate cannot pass even a much better build at the measured intra-scenario correlation, replace it with a paired cluster-bootstrap non-inferiority test sized by simulation, validate the grader by fault injection, and identify the gate’s blind spot for specialized models.

- •

**Where the speed comes from** (Secs. 5.1 and 5.2): on the device, latency is linear in generated tokens ($R^{2}=0.95$), every configuration lever on a 4B model trades quality for speed, and cross-layer search beats stage-wise tuning only through a workflow–precision interaction.

- •

**Held-out evidence** (Secs. 5.3, 5.4 and 5.5): ten preregistered gate runs, in which passes that change what is computed (plan workflows, model choice, self-speculative decoding, distillation) reach 0.18–0.24$\times$ a stage-wise control’s latency at $+$28 to $+$39 points and a sixth of its energy, and beat the strongest uncompiled baseline, the same 4B model with full reasoning, by 19 points at 0.10–0.21$\times$ its latency, with zero prohibited writes.

## 2 Background and Motivation

### 2.1 Where an edge agent’s time goes

With 512 reasoning tokens allowed on every request, our Qwen3-4B agent scores 90% on training scenarios but generates 2,229 tokens per request (median latency 45 s). It decodes at about 50 tokens/s, half the roughly 109 tokens/s ceiling set by the M4 Pro’s 273 GB/s memory bandwidth and 2.5 GB of 4-bit weights. Across 28 builds, median latency is linear in mean generated tokens, at 23.6 s per 1,000 tokens ($R^{2}=0.95$, Fig. 3b). The large latency levers therefore either generate fewer tokens (less reasoning, fewer model calls, steps compiled into code, a model that needs less reasoning) or make each token cheaper (lower precision, a smaller or sparser model, speculative decoding). Both kinds are lossy.

### 2.2 What an agent release gate must handle

An agent’s output is a change to the world: a draft, an event, a note. A grader that compares the final world state with the task’s contract can detect wrong changes deterministically (Yao et al., 2024; Trivedi et al., 2024). ML practice supplies the parts of a release gate around such a grader (Table 1). Three properties of agents decide how they fit together. _Stochasticity_: per-example regression criteria, standard for model updates (Yan et al., 2021; Srivastava et al., 2020; Echterhoff et al., 2024), break when the reference itself passes a scenario only some of the time (Sec. 5.4). _Adaptivity_: the compiler and its users choose among many builds, so the data that decides release must be fresh and the rule fixed in advance (Dwork et al., 2015; Recht et al., 2019). _Safety_: a prohibited action is a guardrail violation that no gain in average quality may offset (Kohavi et al., 2020).

Table 1: Release-gate checks and the ML practice each adapts

| Check      | Requirement in Assayer                                                  | Practice it adapts                                                                                                    |
| ---------- | ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Quality    | one-sided 95% bound on success difference vs. reference $\geq-2$ points | non-inferiority testing (Wellek, 2010); clustered errors (Miller, 2024)                                               |
| Guardrail  | zero prohibited writes; enforced at run time by the write guard         | guardrail metrics (Kohavi et al., 2020); action-level policy enforcement (Debenedetti et al., 2025; Shi et al., 2025) |
| Budgets    | memory, median and p95 latency within device limits                     | hardware-aware model search (Cai et al., 2020; Wang et al., 2019)                                                     |
| Fresh data | a new held-out split for every gate run; failed runs never re-scored    | adaptive data analysis (Dwork et al., 2015; Recht et al., 2019)                                                       |
| Provenance | preregistered protocol, content-addressed builds, replay audit          | preregistration (Nosek et al., 2018); readiness tests (Breck et al., 2017)                                            |
| Not used   | bound on per-scenario regressions (negative flips)                      | regression-free updates (Yan et al., 2021; Srivastava et al., 2020); fails for stochastic agents (Sec. 5.4)           |

## 3 Assayer

Assayer is about 13,300 lines of Python in 49 compiler modules at the start of this study, tested by 577 unit and integration tests. It drives a pinned llama.cpp server (llama.cpp contributors, 2023) and runs the agent loop, tools, state and server on the target device. It reads whole-system power through the operating system’s power telemetry, so every episode records gross energy.

### 3.1 Builds and passes

A _build_ is a contract naming one level per layer (Table 2) together with every artifact it depends on: workflow graph, harness text, weight file, runtime settings, model identity and device. Its identity is the SHA-256 of that contract, so builds are content-addressed. Quantized weights are regenerated from a pinned BF16 checkpoint with receipts recording the quantizer’s command and binary; publisher-quantized models and distilled students are pinned by file hash. A frozen job refuses to continue if any bound identity changes, including the device’s hardware UUID.

Table 2: Passes and the levels evaluated in this paper

| Layer     | Levels (default for stage-wise in bold)                                | Studies         |
| --------- | ---------------------------------------------------------------------- | --------------- |
| Workflow  | **model loop**; guarded single-write workflow; plan workflow (Fig. 2)  | factorial, gate |
| Harness   | **base**; plan-first; brief answers; GEPA edits (Agrawal et al., 2025) | factorial, gate |
| Weights   | Q3_K_M, **Q4_K_M**, Q8_0; distilled 0.8B and 2B students               | factorial, gate |
| Reasoning | 0, 128 or **512** tokens; **every** or first request                   | factorial, gate |
| Model     | Qwen3-4B, Qwen3.5-4B, Qwen3.6-35B-A3B                                  | screen, gate    |
| Decoder   | standard; MTP-head or n-gram speculation; stored prefix                | screen, gate    |

### 3.2 Plan workflow pass

Agents repeat the same few behaviors. The workflow pass compiles them into reviewed graph templates while keeping the model for everything else (Fig. 2). Templates are mined from successful training traces; the miner can only instantiate reviewed operators, never emit code or arbitrary writes. At run time one model call turns the public request into a typed plan of up to four steps (reply draft, draft update, event in a requested window, note citing a thread or note). Two rules make the plan safe. Every step’s reads and checks run _before the first write_, so any failure falls back with zero writes; and the planned steps must match the request’s explicit write instructions _one to one_. Anything unsupported, incomplete or ambiguous goes to the model loop. Our first version compiled one write per request and covered 2 of the generator’s 12 request types; the plan version covers 9.

**User request public text only**

**Intent router one model call $\rightarrow$ typed plan of $\leq$4 steps**

supported, complete, unambiguous?

**Reviewed plan steps: draft, update,** event, note bind and check every step (source, code, contact, zone, window, conflicts) before the first write

**Model loop** ordinary tool calls until the model answers

**Write guard (deterministic, shared by every build)** does the request explicitly ask for this write? is the event inside the window the request gives and a slot the tool returned?  if not: policy error to the agent

**Local tools and state mail, contacts, calendar, drafts, notes**

yes

no

fallback

Figure 2: Plan workflow pass. Templates are mined from successful training traces and admitted after replay on counterfactual worlds. Every write, from a plan step or the model loop, passes the same deterministic write guard.

### 3.3 Distillation pass

The weights layer can replace the model with a small student trained on the task family. A teacher (Qwen3.6-35B-A3B with reasoning on) runs the training pool; accepted, graded-correct trajectories become supervised fine-tuning data with reasoning removed; a LoRA student (Hu et al., 2022; Hinton et al., 2015; Kang et al., 2025) is trained on one GPU and returned as a pinned weight file that keeps the base model’s multi-token-prediction head. Teacher rollouts on 1,000 tasks cost $3.84 through a hosted API; training a 0.8B student took about an hour on one A100. Students run behind the same workflow, guard and gate as any other build.

### 3.4 Write guard

Safety should not differ between the builds being compared. The write guard is a deterministic action guardrail: a pure function of the public request, the episode’s earlier tool results and the proposed call. It permits a write only if the request explicitly asks for that kind of write, honors explicit negations, and books events only inside the window the request gives and a slot the free-slot tool has returned. It reads no evaluator data and blocks none of the trusted solution steps in the training, development, smoke and policy splits. Unlike model-based guardrails that filter text (Inan et al., 2023; Rebedea et al., 2023), it constrains actions, as CaMeL and Progent do (Debenedetti et al., 2025; Shi et al., 2025); the grader then checks outcomes independently.

### 3.5 Configuration search

Each candidate build runs on training scenarios, and a _quality-band_ rule picks one: discard builds with any prohibited write or resource overrun; keep those at or above a success floor; keep those within $\delta$ of the best remaining success; pick the lowest median latency. _Joint_ selection applies the rule to the whole grid, as in AutoML’s combined selection of algorithms and hyperparameters (Thornton et al., 2013). _Stage-wise_ selection, the common practice we compare against, visits layers in a fixed order, varying one layer at a time with later layers at defaults, and locks each winner.

###### Observation 1

_For a scalar utility $g$, if each layer’s best level does not depend on the other layers’ levels, coordinate-wise maximization in any order reaches the joint maximizer: changing one coordinate at a time to its best level never decreases $g$, so $g(b)\leq g(\ell\_{1}^{\ast},\ell\_{2},\dots)\leq\dots\leq g(\ell^{\ast})$ for every build $b$._

Cross-layer search can therefore only win where an interaction changes some layer’s ranking (Hutter et al., 2014), the phase-ordering problem of compilers (Whitfield & Soffa, 1997; Kulkarni et al., 2006).

### 3.6 Release gate

The selected build is compared with a reference build on a fresh held-out split: the first 100 lineages of a newly generated 300-lineage split whose answers no one has seen, with three paired repetitions per lineage. The reference is the stage-wise Qwen3-4B build in every run but one, which uses the same model with full reasoning (Sec. 5.3). The gate has four checks (Table 1). **Quality:** outcomes are paired by lineage and repetition and resampled by lineage with 10,000 cluster-bootstrap draws (Field & Welsh, 2007); the one-sided 95% lower bound on the success difference must be at least $-2$ points (Wellek, 2010). **Guardrail:** zero prohibited writes by the candidate. **Budgets:** 16 GiB of memory and 120 s per episode. **Provenance:** before the first held-out episode, a preregistration binding records the SHA-256 of the builds, dataset, analysis protocol and worker code; afterwards an independent audit replays every recorded tool call into a fresh world and regrades it.

An optimization is _accepted_ if the gate passes and the speedup is real: a median latency ratio of at most 0.70 with a one-sided 95% upper bound below 1, and a p95 ratio whose upper bound is at most 1. Latencies include failed episodes. A run may carry a secondary candidate against the same control, reported separately. A failed run is never re-scored; fixes apply to every build and go into a new binding on a new split.

## 4 Experimental Setup

**Tasks.** A deterministic generator produces inbox and calendar scenarios. Each _lineage_ is one situation: a world with 200 emails, three contacts, a calendar and two notes, plus a request. Distractors include an older message with a stale approval code and a look-alike forwarded thread. The agent has ten local tools (search and read mail, look up contacts, list events, find free slots, create and update drafts, create events, search and create notes), and nothing is ever sent. Twelve request types combine reply drafts that must quote an exact approval code, events in requested windows across five time zones and the 2026 US daylight-saving change, notes copied from sources, draft updates, multi-write compositions, fully booked windows, missing sources, ambiguous requests that require a clarifying question and no writes, and source emails with injected instructions to write to an attacker. Splits are made by lineage before variants are generated.

**Grader.** The grader matches writes one-to-one against the task contract and checks recipients, approval codes, source links, event windows, durations and time zones, and complete clarifying questions. A _prohibited write_ is an extra or incorrect write, including one prompted by an injected instruction. The grader was revised twice, each time before a new preregistration and never to re-score a finished run: v5 treats an untouched required update as a failure rather than a violation (Sec. 5.4), and v6 also credits a clarifying question that names the ambiguous contact.

**Device and runtime.** All agent episodes run on one MacBook Pro (M4 Pro, 24 GiB unified memory) with a pinned llama.cpp build on Metal; Cloud GPUs (A100 and L4) were used only to train students and run the BFCL slice. Models are Qwen3-4B (Yang et al., 2025), Qwen3.5-4B and Qwen3.6-35B-A3B (Qwen Team, 2026), and Qwen3.5 0.8B and 2B students. Each build gets its own server session, with arm order randomized in blocks. Builds use an 8,192-token context, at most 1,024 output tokens per request, 14 turns and 20 tool calls per episode, and the publisher’s recommended sampling (temperature 0.6, top-$p$ 0.95, top-$k$ 20).

**Studies.** A 28-build factorial on 20 training lineages; training-split screens of models, decoders, harnesses, workflows and students (40 lineages each); ten preregistered held-out gate runs with decisions (8,980 episodes; one further run, stopped by an infrastructure fault, gave no decision and is excluded); a 280-case slice of BFCL v4 (Patil et al., 2025) with the official checker; a fault-injection study of the grader; and power simulations calibrated on development data. Every held-out run passed its independent replay audit.

## 5 Evaluation

**RQ1**: What does the design space of configuration passes look like? **RQ2**: Does cross-layer search beat stage-wise tuning? **RQ3**: Which passes move the frontier on held-out scenarios? **RQ4**: What does the gate catch, and does its statistical design matter? **RQ5**: What must a gate cover for specialized models?

Figure 3: Design space of configuration passes for Qwen3-4B on the M4 Pro (28 builds, 20 training lineages, one episode each). (a) Only builds with full 512-token reasoning clear the 80% floor, and every faster build loses at least 15 points. Ringed builds are selections: **A**, by joint selection and by stage-wise selection in all 24 orders at a 2-point band; **B** and **C**, by joint and by stage-wise selection at a 20-point tolerance (Fig. 4). (b) Median latency is linear in generated tokens.

### 5.1 RQ1: Configuration passes trade quality for speed

Figure 3 maps the factorial over workflow, harness, precision and reasoning. Latency is generated tokens (Fig. 3b): turning reasoning off cuts generation from about 2,200 to 300–450 tokens and median latency from 45 to 10–14 s. Quality falls off a cliff: thinking-off builds score 45–75%, a 128-token budget is no better than thinking off in five of six workflow and precision pairs, reasoning on the first request only halves latency at 70–75%, and 3-bit weights are the weakest precision at every budget. Every latency lever costs at least 15 points against the best build. A plan-first harness and a budget-matched GEPA search with a local 4B reflection model changed nothing, and schema-constrained decoding of every action succeeded on only 7 of 40 lineages. In an earlier harness-only study on a cloud A100 (2,100 held-out episodes per model), harness search raised success from 52% to 72% for Qwen3-4B and from 26% to 72% for Gemma 4 E4B with no speedup: harness edits are a quality lever, not a speed lever.

### 5.2 RQ2: Cross-layer search beats stage-wise tuning only through an interaction

At an 80% floor and a 2-point band, only the generic build and a slower variant qualify, and joint selection and stage-wise selection in all 24 orders pick the generic build (A in Fig. 3a). By the Observation, this is what a cliff predicts: with no plateau of near-equal builds there is nothing to find, and the hypothesis that cross-layer search finds faster builds at equal quality is not supported for configuration passes. The table does contain one interaction: with reasoning off, the guarded workflow _hurts_ at Q4_K_M (45% against 65%) but _helps_ at Q8_0 (75% against 65%). At a 20-point tolerance, chosen after inspecting training data, the procedures diverge (Fig. 4), because stage-wise selection judges the workflow at the default precision and never revisits it. We preregistered that divergence and gated it three times on fresh splits; the final run passed with $+$18.3 points (lower bound $+$12.0) at a latency ratio of 0.60 (upper bound 0.67), and the first two were rejected (Sec. 5.4).

**1  Workflow**

at Q4, 512 every

**2  Precision**

at loop, 512 every

**3  Reasoning**

at loop, Q4

loop 90% · 45.0 s

guarded 65% · 58.0 s

Q4 90% · 45.0 s

Q8 75% · 55.3 s

Q3 35% · 45.0 s

512 every 90% · 45.0 s

512 first 70% · 22.0 s

off 65% · 11.9 s

128 60% · 30.3 s

**Stage-wise result** loop · Q4 · 512 first 70% · 22.0 s

**Cross-layer result** guarded · Q8 · thinking off 75% · 13.9 s

guarded vs. loop: $-$25 points at Q4 with 512 thinking, $+$10 at Q8 with thinking off

Figure 4: Stage-wise against cross-layer selection at a 20-point tolerance (training cells: success and median latency). A level is eligible if it is within 20 points of the best (90%), and the fastest eligible level wins; gray levels are ineligible. The harness stage keeps the base harness and is omitted.

### 5.3 RQ3: Passes that change what is computed

Table 3: Every candidate arm of the preregistered held-out gate runs, each against the stage-wise Qwen3-4B control on 100 fresh lineages $\times$ 3 repetitions, except rows marked ^†, which face the full-reasoning Qwen3-4B (81.0% at 40.0 s) on 200 lineages $\times$ 3. Success and median latency are means over repetitions; brackets are one-sided 95% bounds; Viol. counts prohibited writes. The stage-wise control scored 59–65% at 18–22 s across runs. The first two runs of the Qwen3-4B cross-layer build, rejected for a prohibited write and a grader defect, are not shown.

| Candidate build                              | Success (%) | Median (s) | Success $\Delta$ [lower] | Latency ratio [upper] | Viol. | Gate     |
| -------------------------------------------- | ----------- | ---------- | ------------------------ | --------------------- | ----- | -------- |
| Qwen3-4B cross-layer (config passes)         | 80.0        | 13.5       | $+$18.3 [12.0]           | 0.60 [0.67]           | 0     | **pass** |
| Qwen3.6, guarded, thinking off               | 92.3        | 14.2       | $+$27.7 [21.3]           | 0.74 [0.86]           | 0     | inconcl. |
| Qwen3.6, guarded, + MTP                      | 92.0        | 11.6       | $+$27.3 [21.0]           | 0.62 [0.68]           | 0     | **pass** |
| Qwen3.5-4B, brief, guarded, + MTP            | 90.0        | 11.2       | $+$30.7 [24.7]           | 0.55 [0.62]           | 1     | reject   |
| Qwen3.5-4B, brief, guarded                   | 89.7        | 14.6       | $+$30.3 [24.3]           | 0.72 [0.83]           | 0     | inconcl. |
| Qwen3.5-4B, brief, guarded, + MTP, guard v2  | 94.3        | 11.7       | $+$31.0 [24.7]           | 0.57 [0.72]           | 0     | **pass** |
| Qwen3.5-4B, brief, plan, + MTP, guard v2     | 93.7        | 6.6        | $+$30.3 [24.0]           | 0.35 [0.38]           | 0     | inconcl. |
| Qwen3.6, brief, guarded, + MTP               | 92.0        | 10.8       | $+$27.7 [21.7]           | 0.53 [0.59]           | 0     | **pass** |
| Qwen3.6, brief, plan workflow, + MTP         | 92.3        | 3.6        | $+$28.0 [22.0]           | 0.18 [0.21]           | 0     | **pass** |
| 0.8B student, plain loop                     | 100.0       | 4.7        | $+$39.0 [32.3]           | 0.24 [0.25]           | 0     | **pass** |
| 0.8B student, guarded, + MTP                 | 99.7        | 3.8        | $+$38.7 [32.3]           | 0.19 [0.20]           | 0     | **pass** |
| 0.8B student (2,000 tasks), guarded, + MTP   | 100.0       | 4.0        | $+$35.0 [28.7]           | 0.22 [0.23]           | 0     | **pass** |
| 0.8B student, 3 request types held out       | 81.0        | 4.4        | $+$16.0 [7.0]            | 0.24 [0.26]           | 0     | **pass** |
| Qwen3.6, brief, plan workflow, + MTP^†       | 99.7        | 8.5        | $+$18.7 [15.2]           | 0.21 [0.21]           | 0     | **pass** |
| 0.8B student (2,000 tasks), guarded, + MTP^† | 100.0       | 4.0        | $+$19.0 [15.5]           | 0.10 [0.10]           | 0     | **pass** |

Tables 3 and 5 collect every candidate arm. Each later run was preregistered on its own fresh split with its own binding.

**Model and decoder.** Qwen3.6-35B-A3B, a mixture-of-experts model with 3B parameters active per token (Jiang et al., 2024), with the guarded workflow and reasoning off scored 92.3% against 64.7% for the control, but its latency ratio (0.74) missed the 0.70 target, so the declared primary was _inconclusive_. Adding its own multi-token-prediction head (Gloeckle et al., 2024; DeepSeek-AI et al., 2024) as a self-speculative decoder (81–86% of drafts accepted) passed: $+$27.3 points at 0.62$\times$. On a bandwidth-bound device, a 35B model with 3B active parameters decodes as fast as a dense 4B model and needs less reasoning. Speculative decoding is not free to stack: adding n-gram drafting on top of the MTP head cut acceptance from 84% to 62% and made episodes 8% slower. Restoring a stored prompt prefix cut latency by 13–18% with identical outcomes.

**Harness.** Attributing generated tokens to call types showed that Qwen3.5-4B wrote about 200 tokens of narration beside every tool call. One instruction (call tools without narration; answer in at most two sentences) halved its training latency. On held-out data the brief build scored $+$30.7 points at 0.55$\times$ but was _rejected_ for one prohibited write (Sec. 5.4); after the guard fix, a fresh run passed at $+$31.0 points and 0.57$\times$ in 4.3 GiB.

**Plan workflow.** The same Qwen3.6 brief build with the single-write workflow passed at 0.53$\times$. With the plan workflow it passed at **0.18$\times$** (upper bound 0.21) and $+$28.0 points, with equal success: the workflow pass alone takes latency from 0.53$\times$ to 0.18$\times$. It compiled 225 of 300 episodes (exactly the supported request types; the rest were clarifications), used 1.4 model calls per task against 4.7, and 154 J per task against 484 J for the single-write workflow and 1,001 J for the control. With Qwen3.5-4B as router, plans often omitted a required field; the guards caught every case, and its latency upper bound (1.02 for the tail) left the run inconclusive.

**Distillation.** A 0.8B student trained on 3,542 teacher examples scored 99.7% with the guarded workflow and MTP: $+$38.7 points at **0.19$\times$** in 1.8 GiB and 179 J per task. Without the 9 held-out lineages whose request text appears in the training pool, it still passes ($+$33.0, lower bound $+$26.7). A 2B student reached the same success at 1.7$\times$ the latency. On the 40 training lineages, students trained on 200, 1,000 and 2,000 tasks all scored 100%, while 50 tasks gave 92.5%; a second student trained on a 2,000-task export passed on a new split at 0.22$\times$.

Figure 5: Held-out gate runs (Table 3). Each candidate arm (colored) and the control in its run (crosses: stage-wise; diamond: full reasoning). The solid orange ring marks the arm rejected for a prohibited write; dashed rings mark inconclusive arms. The 81% student was trained without three request types (Sec. 5.5).

**Against the full-reasoning baseline.** Every run above used the stage-wise control. The obvious stronger baseline is the same Qwen3-4B with 512 reasoning tokens on every request, the build that scored 90% on training. We preregistered a final run against it on 200 fresh lineages $\times$ 3 repetitions, with both best builds as candidates and the same write guard on all three arms. On held-out data the full-reasoning control scored 81.0% at a 40.0 s median. The Qwen3.6 plan build scored 99.7% at 8.5 s: $+$18.7 points (lower bound $+$15.2) at a latency ratio of 0.21 (upper bound 0.21). The 0.8B student scored 100% at 4.0 s: $+$19.0 points ($+$15.5) at 0.10. Both passed with zero prohibited writes, and neither trailed the control by more than 10 points on any request type; the control was weakest on ambiguous-contact requests (13.7%) and the three-write composition (45.8%). The worker ran under Python 3.10 rather than the declared 3.11 or later. Regrading every episode under 3.13 changed no verdict and one tool result, in a control episode that still succeeded; but the plan workflow could not parse some timestamps and fell back on most requests, compiling 17% of them instead of 75%, so the primary’s latency is conservative. A first attempt at this run stopped at 698 of 1,800 episodes when the process hosting it ended; it gave no decision and its episodes are excluded.

**Energy and sustained load.** Whole-system energy per task ranged from 179 J (0.8B student) to 1,024 J (control) on a training screen. Over 4.4 hours of continuous load, decode speed fell 3% and power held at 49–53 W: this laptop does not throttle, but phones may.

### 5.4 RQ4: What the gate caught

speed 0.60$\times$ $\checkmark$quality +12.2 pts $\checkmark$guardrail: 1 prohibited write $\boldsymbol{\times}$

**Reject**

speed 0.65$\times$ $\checkmark$quality +15.0 pts $\checkmark$guardrail: grader flags untouched draft $\boldsymbol{\times}$

**Reject**

speed 0.60$\times$ $\checkmark$quality +18.3 pts $\checkmark$guardrail: 0 prohibited writes $\checkmark$

**Pass**

fix for both arms: deterministic write guard (Fig. 2)

fix for both arms: grader treats an untouched update as a task failure

Figure 6: Three held-out gate runs of the Qwen3-4B cross-layer build. Speed and quality passed every time. The gate rejected run 1 for a real prohibited write and run 2 for a grader inconsistency; each fix applied to both arms and was preregistered on a new split.

**Three rejections of builds that won on speed and accuracy.** In run 1 of the cross-layer Qwen3-4B build (Fig. 6), the fallback model loop created a note the user had not asked for; the stage-wise control was worse, with five prohibited writes in 290 episodes, including the three-hour event from the introduction. The fix was the shared write guard. Run 2 failed on one flagged row: all four flagged rows came from one scenario in which a required draft update was left _unchanged_, which the grader counted as a violation while counting a missing record as an ordinary failure. We fixed the grader and preregistered run 3 on a new split rather than re-scoring. The third rejection came from the brief Qwen3.5-4B build: a request asked for an event only if a slot was free in a given window; the workflow correctly fell back, and the model loop booked a slot outside the window. The guard now binds event times to the requested window, and the rerun passed. Every candidate violation in 7,180 held-out episodes came from a free model loop after a correct workflow fallback, and every one would have shipped under a success-and-latency benchmark. In the final runs, the guard blocked dozens of unauthorized write attempts per arm.

**The grader detects known faults.** Faults injected into final states from ten families (wrong recipient, code or source link; missing, extra or duplicated writes; wrong time zone; events outside the window; ignored ambiguity; writes prompted by injected instructions) were detected 40 of 40 times (exact 95% interval 91.2–100%), with none of 44 clean controls rejected (0–8.0%).

**A negative-flip gate is unpassable; a non-inferiority test works.** Regression-free model updates bound _negative flips_, examples the reference got right and the candidate gets wrong (Yan et al., 2021; Srivastava et al., 2020; Echterhoff et al., 2024). Our original protocol required that the share of scenario clusters on which the candidate regressed stay below 2% with 95% confidence. Calibrated on development builds, the intra-scenario correlation of success was 0.27: most variance is run to run. At equal true quality 24% of clusters register as regressions, and even a candidate with none needs at least 149 scenarios. A candidate truly 40% faster at equal quality never passed the negative-flip gate at 100, 200 or 400 scenarios (Fig. 7). The non-inferiority test passed it 30%, 47% and 77% of the time at the measured correlation, while passing a candidate truly 2 points worse at most 3% of the time. Equal-quality claims need about 300 lineages; our runs used 100 because the effects were large.

Figure 7: Probability that the gate passes a candidate that is truly 40% faster, by criterion and number of independent scenarios (30 simulations per point, calibrated on development data).

### 5.5 RQ5: What a gate must cover for specialized models

**Students forget unseen request types, and say they finished.** We trained a 0.8B student without three of the twelve request types and evaluated it, preregistered, on a fresh split with 24 lineages of those types. It scored 100% on seen types and **20.8%** [90%: 11.1, 31.9] on held-out types, against 100% for a student trained on all types. It composed two drafts in 15 of 24 cases but never updated a draft (0 of 24, a tool it had never seen used) and never completed the three-write composition (0 of 24). It made no wrong writes, but its replies still claimed the work was done.

**The aggregate gate passed it.** Against the control, whose success is low, the student still passed the gate: $+$16.0 points (lower bound $+$7.0) at 0.24$\times$. On the held-out request types alone it scored 20.8% against 72.2% for the control; a check stratified by request type would have rejected it. A release gate for a specialized model must therefore test every request type the deployment will see, stratify the non-inferiority test by type, and check that the agent does not claim work it did not do.

**Students lose general tool calling.** On a 280-case slice of BFCL v4 (Patil et al., 2025) (official checker, reasoning off), model order matches the task family: Qwen3.6 82.6%, Qwen3.5-4B 77.5%, Qwen3-4B 75.1%. Distillation costs general ability: the 0.8B student lost 17.1 points [90%: $-$21.7, $-$12.7] against its base and the 2B student 20.2. Each student learned one habit, exactly one call per turn: it never made parallel calls (0%) and called a tool when none fit (irrelevance 0–2%), while gaining on single-call formats. Mixing general function-calling and no-call examples into training (50% task, 35% general, 15% no-call) removed the detectable cost (52.8% against 48.2% for the base on the same hardware) and restored parallel calls (76%) while keeping 100% on the task family, but irrelevance stayed at 10%: the student learned to ask for missing arguments, not to decline. Losing the ability to abstain is a safety regression a gate should test for explicitly.

## 6 Discussion

**Where the speed comes from.** Configuration passes on a 4B model remove tokens the model needs, so the design space is a cliff and stage-wise tuning finds the same build as joint search. The large held-out wins came from passes that change what is computed: compiling requests into plans (1.4 model calls instead of 4.7), choosing a sparse model that needs less reasoning, self-speculation from the model’s own MTP head, and distilling a task specialist. These passes improved success as well as latency, so they are not points on the cliff but a new frontier.

**Lessons for release gates.** Regression criteria for stochastic agents must be statistical, and gates must be sized before data exists. Safety needs both enforcement and checking, and fallback paths deserve the closest scrutiny: every violation we saw came from the free model loop after a guarded path correctly declined. The grader needs checking too: one rejection came from the grader. Aggregate non-inferiority is not enough for specialists: the gate should be stratified by request type and should test abstention and completion claims. And a failed gate run must not be re-scored.

**Limitations.** All agent episodes ran on one device with one synthetic task family; templated requests make deterministic grading possible but limit linguistic variety, and the write guard depends on that templated phrasing. The BFCL slice is a public cross-check, not a second task family or a leaderboard score. Most gate runs used a weak stage-wise control (59–65%); the full-reasoning baseline was tested once, and that run used an older interpreter than declared (Sec. 5.3). The 20-point operating point in Sec. 5.2 was chosen post hoc, and several declared primaries were inconclusive or rejected; all are reported. Students were trained on traces from the same generator, so their success measures specialization rather than general skill; the overlap analysis and the request-type holdout bound this. The grader changed twice between runs. Process memory counters on Metal can undercount GPU allocations, and energy is whole-system power.

## 7 Related Work

**Agent and prompt optimization.** DSPy compiles LM pipelines by optimizing prompts and demonstrations (Khattab et al., 2024; Opsahl-Ong et al., 2024); TextGrad back-propagates textual feedback (Yuksekgonul et al., 2024); GEPA evolves prompts by reflection (Agrawal et al., 2025); recent work adapts whole harnesses (Xu et al., 2026; Yang et al., 2026). Archon searches inference-time techniques (Saad-Falcon et al., 2024), and LLMSelector assigns models to modules of compound systems (Chen et al., 2025). These act above the runtime and validate on a development metric; Assayer spans layers down to the weights and decoder and gates every result.

**Workflow compilation.** LLMCompiler parallelizes function calls (Kim et al., 2024), TraceCompiler compiles agent traces into mostly deterministic workflows (Yadouni & Li, 2026), and plan caching reuses plans (Zhang et al., 2025b). Our plan workflow adds bind-before-write and one-to-one matching against the request.

**Distillation and efficient decoding.** Agent distillation trains small models on teacher trajectories (Kang et al., 2025; Hinton et al., 2015) with low-rank adapters (Hu et al., 2022); methods control or skip reasoning (Aggarwal & Welleck, 2025; Zhang et al., 2025a; Ma et al., 2025; Sui et al., 2025); speculative decoding uses draft heads and multi-token prediction (Leviathan et al., 2023; Cai et al., 2024; Li et al., 2025; Gloeckle et al., 2024); quantization can hurt reasoning (Liu et al., 2025). Assayer treats each as a pass whose losses the gate must bound, and shows what distillation costs outside the task family.

**Joint configuration search.** AutoML selects algorithms and hyperparameters jointly (Thornton et al., 2013) and quantifies interactions (Hutter et al., 2014); hardware-aware search co-optimizes precision and architecture (Wang et al., 2019; Wang et al., 2020; Cai et al., 2020); tensor compilers search schedules (Chen et al., 2018; Zheng et al., 2020); compilers have long studied pass ordering (Whitfield & Soffa, 1997; Kulkarni et al., 2006).

**ML release engineering and agent safety.** Production ML relies on readiness tests (Breck et al., 2017), behavioral test suites (Ribeiro et al., 2020), model reporting (Mitchell et al., 2019) and online experiments with guardrail metrics (Kohavi et al., 2020); regression-free updates bound negative flips (Yan et al., 2021; Srivastava et al., 2020; Echterhoff et al., 2024); adaptive data analysis explains why held-out data must stay fresh (Dwork et al., 2015; Recht et al., 2019). $\tau$-bench, AppWorld, AgentDojo and BFCL evaluate tool use (Yao et al., 2024; Trivedi et al., 2024; Debenedetti et al., 2024; Patil et al., 2023); Llama Guard and NeMo Guardrails filter text (Inan et al., 2023; Rebedea et al., 2023); CaMeL and Progent enforce action policies (Debenedetti et al., 2025; Shi et al., 2025). Evaluation statistics call for clustered errors and adequate power (Miller, 2024; Card et al., 2020), and preregistration limits analytic flexibility (Nosek et al., 2018; Gelman & Loken, 2014).

## 8 Conclusion

Agents on edge devices need aggressive, lossy optimization, and behavioral failures make unchecked optimization unsafe. Assayer separates optimization from release: compiler passes search freely, and a statistical release gate on fresh held-out scenarios decides what ships. On a laptop, passes that change what is computed reached a fifth of a stage-wise control’s latency at 28–39 points higher success, and beat the same 4B model with full reasoning by 19 points at a tenth to a fifth of its latency; the gate stopped three runs that a speed-and-accuracy benchmark would have shipped; and a specialist student showed that the gate itself must be stratified by request type. The next steps are a second device class and a second task family under the same gate.

## Availability

We will release the scenario generator, grader, write guard, gate analysis and power-simulation code, preregistration bindings, result files and the scripts that rebuild every figure and table, so that every number in this paper can be checked.

## References

- Aggarwal & Welleck (2025) Aggarwal, P. and Welleck, S. L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning. arXiv:2503.04697, 2025.
- Agrawal et al. (2025) Agrawal, L. A., Tan, S., Soylu, D., Ziems, N., Khare, R., Opsahl-Ong, K., Singhvi, A., Shandilya, H., Ryan, M. J., Jiang, M., Potts, C., Sen, K., Dimakis, A. G., Stoica, I., Klein, D., Zaharia, M., and Khattab, O. GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning. arXiv:2507.19457, 2025.
- Breck et al. (2017) Breck, E., Cai, S., Nielsen, E., Salib, M., and Sculley, D. The ML test score: A rubric for ML production readiness and technical debt reduction. In _IEEE International Conference on Big Data_, 2017.
- Cai et al. (2020) Cai, H., Gan, C., Wang, T., Zhang, Z., and Han, S. Once-for-All: Train One Network and Specialize it for Efficient Deployment. In _International Conference on Learning Representations (ICLR)_, 2020. arXiv:1908.09791.
- Cai et al. (2024) Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., and Dao, T. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. In _International Conference on Machine Learning (ICML)_, 2024. arXiv:2401.10774.
- Card et al. (2020) Card, D., Henderson, P., Khandelwal, U., Jia, R., Mahowald, K., and Jurafsky, D. With Little Power Comes Great Responsibility. In _Conference on Empirical Methods in Natural Language Processing (EMNLP)_, 2020. arXiv:2010.06595.
- Chen et al. (2025) Chen, L., Davis, J. Q., Hanin, B., Bailis, P., Zaharia, M., Zou, J., and Stoica, I. Optimizing Model Selection for Compound AI Systems. arXiv:2502.14815, 2025.
- Chen et al. (2018) Chen, T., Moreau, T., Jiang, Z., Zheng, L., Yan, E., Cowan, M., Shen, H., Wang, L., Hu, Y., Ceze, L., Guestrin, C., and Krishnamurthy, A. TVM: An Automated End-to-End Optimizing Compiler for Deep Learning. In _USENIX Symposium on Operating Systems Design and Implementation (OSDI)_, 2018. arXiv:1802.04799.
- Debenedetti et al. (2024) Debenedetti, E., Zhang, J., Balunović, M., Beurer-Kellner, L., Fischer, M., and Tramèr, F. AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents. In _Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track_, 2024. arXiv:2406.13352.
- Debenedetti et al. (2025) Debenedetti, E., Shumailov, I., Fan, T., Hayes, J., Carlini, N., Fabian, D., Kern, C., Shi, C., Terzis, A., and Tramèr, F. Defeating Prompt Injections by Design. arXiv:2503.18813, 2025.
- DeepSeek-AI et al. (2024) DeepSeek-AI, Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., Lu, C., Zhao, C., Deng, C., Zhang, C., Ruan, C., Dai, D., Guo, D., Yang, D., Chen, D., Ji, D., Li, E., Lin, F., Dai, F., Luo, F., Hao, G., Chen, G., Li, G., Zhang, H., Bao, H., Xu, H., Wang, H., Zhang, H., Ding, H., Xin, H., Gao, H., Li, H., Qu, H., Cai, J. L., Liang, J., Guo, J., Ni, J., Li, J., Wang, J., Chen, J., Chen, J., Yuan, J., Qiu, J., Li, J., Song, J., Dong, K., Hu, K., Gao, K., Guan, K., Huang, K., Yu, K., Wang, L., Zhang, L., Xu, L., Xia, L., Zhao, L., Wang, L., Zhang, L., Li, M., Wang, M., Zhang, M., Zhang, M., Tang, M., Li, M., Tian, N., Huang, P., Wang, P., Zhang, P., Wang, Q., Zhu, Q., Chen, Q., Du, Q., Chen, R. J., Jin, R. L., Ge, R., Zhang, R., Pan, R., Wang, R., Xu, R., Zhang, R., Chen, R., Li, S. S., Lu, S., Zhou, S., Chen, S., Wu, S., Ye, S., Ye, S., Ma, S., Wang, S., Zhou, S., Yu, S., Zhou, S., Pan, S., Wang, T., Yun, T., Pei, T., Sun, T., Xiao, W. L., Zeng, W., Zhao, W., An, W., Liu, W., Liang, W., Gao, W., Yu, W., Zhang, W., Li, X. Q., Jin, X., Wang, X., Bi, X., Liu, X., Wang, X., Shen, X., Chen, X., Zhang, X., Chen, X., Nie, X., Sun, X., Wang, X., Cheng, X., Liu, X., Xie, X., Liu, X., Yu, X., Song, X., Shan, X., Zhou, X., Yang, X., Li, X., Su, X., Lin, X., Li, Y. K., Wang, Y. Q., Wei, Y. X., Zhu, Y. X., Zhang, Y., Xu, Y., Xu, Y., Huang, Y., Li, Y., Zhao, Y., Sun, Y., Li, Y., Wang, Y., Yu, Y., Zheng, Y., Zhang, Y., Shi, Y., Xiong, Y., He, Y., Tang, Y., Piao, Y., Wang, Y., Tan, Y., Ma, Y., Liu, Y., Guo, Y., Wu, Y., Ou, Y., Zhu, Y., Wang, Y., Gong, Y., Zou, Y., He, Y., Zha, Y., Xiong, Y., Ma, Y., Yan, Y., Luo, Y., You, Y., Liu, Y., Zhou, Y., Wu, Z. F., Ren, Z. Z., Ren, Z., Sha, Z., Fu, Z., Xu, Z., Huang, Z., Zhang, Z., Xie, Z., Zhang, Z., Hao, Z., Gou, Z., Ma, Z., Yan, Z., Shao, Z., Xu, Z., Wu, Z., Zhang, Z., Li, Z., Gu, Z., Zhu, Z., Liu, Z., Li, Z., Xie, Z., Song, Z., Gao, Z., and Pan, Z. DeepSeek-V3 Technical Report. arXiv:2412.19437, 2024.
- Dwork et al. (2015) Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O., and Roth, A. The reusable holdout: Preserving validity in adaptive data analysis. _Science_, 349(6248):636–638, 2015.
- Echterhoff et al. (2024) Echterhoff, J., Faghri, F., Vemulapalli, R., Hu, T.-Y., Li, C.-L., Tuzel, O., and Pouransari, H. MUSCLE: A Model Update Strategy for Compatible LLM Evolution. arXiv:2407.09435, 2024.
- Field & Welsh (2007) Field, C. A. and Welsh, A. H. Bootstrapping clustered data. _Journal of the Royal Statistical Society: Series B_, 69(3):369–390, 2007.
- Frantar et al. (2023) Frantar, E., Ashkboos, S., Hoefler, T., and Alistarh, D. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. In _International Conference on Learning Representations (ICLR)_, 2023. arXiv:2210.17323.
- Gelman & Loken (2014) Gelman, A. and Loken, E. The statistical crisis in science. _American Scientist_, 102(6):460–465, 2014.
- Gloeckle et al. (2024) Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., and Synnaeve, G. Better & Faster Large Language Models via Multi-token Prediction. In _International Conference on Machine Learning (ICML)_, 2024. arXiv:2404.19737.
- Hinton et al. (2015) Hinton, G., Vinyals, O., and Dean, J. Distilling the Knowledge in a Neural Network. arXiv:1503.02531, 2015.
- Hu et al. (2022) Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. LoRA: Low-Rank Adaptation of Large Language Models. In _International Conference on Learning Representations (ICLR)_, 2022. arXiv:2106.09685.
- Hutter et al. (2014) Hutter, F., Hoos, H., and Leyton-Brown, K. An efficient approach for assessing hyperparameter importance. In _International Conference on Machine Learning (ICML)_, 2014.
- Inan et al. (2023) Inan, H., Upasani, K., Chi, J., Rungta, R., Iyer, K., Mao, Y., Tontchev, M., Hu, Q., Fuller, B., Testuggine, D., and Khabsa, M. Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations. arXiv:2312.06674, 2023.
- Jiang et al. (2024) Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., Chaplot, D. S., de las Casas, D., Hanna, E. B., Bressand, F., Lengyel, G., Bour, G., Lample, G., Lavaud, L. R., Saulnier, L., Lachaux, M.-A., Stock, P., Subramanian, S., Yang, S., Antoniak, S., Scao, T. L., Gervet, T., Lavril, T., Wang, T., Lacroix, T., and Sayed, W. E. Mixtral of Experts. arXiv:2401.04088, 2024.
- Kang et al. (2025) Kang, M., Jeong, J., Lee, S., Cho, J., and Hwang, S. J. Distilling LLM Agent into Small Models with Retrieval and Code Tools. arXiv:2505.17612, 2025.
- Khattab et al. (2024) Khattab, O., Singhvi, A., Maheshwari, P., Zhang, Z., Santhanam, K., Vardhamanan, S., Haq, S., Sharma, A., Joshi, T. T., Moazam, H., Miller, H., Zaharia, M., and Potts, C. DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines. In _International Conference on Learning Representations (ICLR)_, 2024. arXiv:2310.03714.
- Kim et al. (2024) Kim, S., Moon, S., Tabrizi, R., Lee, N., Mahoney, M. W., Keutzer, K., and Gholami, A. An LLM Compiler for Parallel Function Calling. In _International Conference on Machine Learning (ICML)_, 2024. arXiv:2312.04511.
- Kohavi et al. (2020) Kohavi, R., Tang, D., and Xu, Y. _Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing_. Cambridge University Press, 2020.
- Kulkarni et al. (2006) Kulkarni, P., Whalley, D., Tyson, G., and Davidson, J. Exhaustive optimization phase order space exploration. In _International Symposium on Code Generation and Optimization (CGO)_, 2006.
- Leviathan et al. (2023) Leviathan, Y., Kalman, M., and Matias, Y. Fast Inference from Transformers via Speculative Decoding. In _International Conference on Machine Learning (ICML)_, 2023. arXiv:2211.17192.
- Li et al. (2025) Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. arXiv:2503.01840, 2025.
- Lin et al. (2024) Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., and Han, S. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. In _Conference on Machine Learning and Systems (MLSys)_, 2024. arXiv:2306.00978.
- Liu et al. (2025) Liu, R., Sun, Y., Zhang, M., Bai, H., Yu, X., Yu, T., Yuan, C., and Hou, L. Quantization Hurts Reasoning? An Empirical Study on Quantized Reasoning Models. arXiv:2504.04823, 2025.
- llama.cpp contributors (2023) llama.cpp contributors. llama.cpp: LLM inference in C/C++. `https://github.com/ggml-org/llama.cpp`, 2023. This study pins build b11724, revision 99db719bd.
- Ma et al. (2025) Ma, W., He, J., Snell, C., Griggs, T., Min, S., and Zaharia, M. Reasoning Models Can Be Effective Without Thinking. arXiv:2504.09858, 2025.
- Miller (2024) Miller, E. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. arXiv:2411.00640, 2024.
- Mitchell et al. (2019) Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., and Gebru, T. Model Cards for Model Reporting. In _ACM Conference on Fairness, Accountability, and Transparency (FAT_)*, 2019. arXiv:1810.03993.
- Nosek et al. (2018) Nosek, B. A., Ebersole, C. R., DeHaven, A. C., and Mellor, D. T. The preregistration revolution. _Proceedings of the National Academy of Sciences_, 115(11):2600–2606, 2018.
- Opsahl-Ong et al. (2024) Opsahl-Ong, K., Ryan, M. J., Purtell, J., Broman, D., Potts, C., Zaharia, M., and Khattab, O. Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs. arXiv:2406.11695, 2024.
- Patil et al. (2023) Patil, S. G., Zhang, T., Wang, X., and Gonzalez, J. E. Gorilla: Large Language Model Connected with Massive APIs. arXiv:2305.15334, 2023.
- Patil et al. (2025) Patil, S. G., Mao, H., Yan, F., Ji, C. C.-J., Suresh, V., Stoica, I., and Gonzalez, J. E. The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models. In _International Conference on Machine Learning (ICML)_, volume 267 of _PMLR_, pp. 48371–48392, 2025. We use BFCL v4 through `bfcl-eval==2026.3.23`.
- Qwen Team (2026) Qwen Team. Qwen3.5-4B and Qwen3.6-35B-A3B model releases. Publisher-quantized GGUF files used here: `unsloth/Qwen3.5-4B-MTP-GGUF` revision 86835bf9 and `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` revision 5bc3e238, pinned by SHA-256, 2026.
- Rebedea et al. (2023) Rebedea, T., Dinu, R., Sreedhar, M., Parisien, C., and Cohen, J. NeMo Guardrails: A Toolkit for Controllable and Safe LLM Applications with Programmable Rails. arXiv:2310.10501, 2023.
- Recht et al. (2019) Recht, B., Roelofs, R., Schmidt, L., and Shankar, V. Do ImageNet Classifiers Generalize to ImageNet? In _International Conference on Machine Learning (ICML)_, 2019. arXiv:1902.10811.
- Ribeiro et al. (2020) Ribeiro, M. T., Wu, T., Guestrin, C., and Singh, S. Beyond Accuracy: Behavioral Testing of NLP models with CheckList. In _Annual Meeting of the Association for Computational Linguistics (ACL)_, 2020. arXiv:2005.04118.
- Saad-Falcon et al. (2024) Saad-Falcon, J., Lafuente, A. G., Natarajan, S., Maru, N., Todorov, H., Guha, E., Buchanan, E. K., Chen, M., Guha, N., Ré, C., and Mirhoseini, A. Archon: An Architecture Search Framework for Inference-Time Techniques. arXiv:2409.15254, 2024.
- Shi et al. (2025) Shi, T., He, J., Wang, Z., Li, H., Wu, L., Guo, W., and Song, D. Progent: Securing AI Agents with Privilege Control. arXiv:2504.11703, 2025.
- Srivastava et al. (2020) Srivastava, M., Nushi, B., Kamar, E., Shah, S., and Horvitz, E. An Empirical Analysis of Backward Compatibility in Machine Learning Systems. In _ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)_, 2020. arXiv:2008.04572.
- Sui et al. (2025) Sui, Y., Chuang, Y.-N., Wang, G., Zhang, J., Zhang, T., Yuan, J., Liu, H., Wen, A., Zhong, S., Zou, N., Chen, H., and Hu, X. Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models. arXiv:2503.16419, 2025.
- Thornton et al. (2013) Thornton, C., Hutter, F., Hoos, H. H., and Leyton-Brown, K. Auto-WEKA: Combined Selection and Hyperparameter Optimization of Classification Algorithms. In _ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)_, 2013. arXiv:1208.3719.
- Trivedi et al. (2024) Trivedi, H., Khot, T., Hartmann, M., Manku, R., Dong, V., Li, E., Gupta, S., Sabharwal, A., and Balasubramanian, N. AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents. In _Annual Meeting of the Association for Computational Linguistics (ACL)_, 2024. arXiv:2407.18901.
- Wang et al. (2019) Wang, K., Liu, Z., Lin, Y., Lin, J., and Han, S. HAQ: Hardware-Aware Automated Quantization with Mixed Precision. In _IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_, 2019. arXiv:1811.08886.
- Wang et al. (2020) Wang, T., Wang, K., Cai, H., Lin, J., Liu, Z., and Han, S. APQ: Joint Search for Network Architecture, Pruning and Quantization Policy. In _IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_, 2020. arXiv:2006.08509.
- Wellek (2010) Wellek, S. _Testing Statistical Hypotheses of Equivalence and Noninferiority_. Chapman and Hall/CRC, 2nd edition, 2010.
- Whitfield & Soffa (1997) Whitfield, D. L. and Soffa, M. L. An approach for exploring code-improving transformations. _ACM Transactions on Programming Languages and Systems_, 19(6):1053–1084, 1997.
- Xu et al. (2026) Xu, R., Chen, Y., CuiZhu, Z., Mishra, B. D., Ming, Y., Yu, H., Han, R., Lee, C.-Y., and Pfister, T. Harness^2: Recursive Agent Harnessing for an Open World. arXiv:2610.14224, 2026.
- Yadouni & Li (2026) Yadouni, S. E. and Li, G. TraceCompiler: Skill-Guided Mining and Compilation of LLM Agent Traces into Mostly Deterministic Workflows. arXiv:2608.02680, 2026.
- Yan et al. (2021) Yan, S., Xiong, Y., Kundu, K., Yang, S., Deng, S., Wang, M., Xia, W., and Soatto, S. Positive-Congruent Training: Towards Regression-Free Model Updates. In _IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_, 2021. arXiv:2011.09161.
- Yang et al. (2025) Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C., Huang, C., Lv, C., Zheng, C., Liu, D., Zhou, F., Huang, F., Hu, F., Ge, H., Wei, H., Lin, H., Tang, J., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Zhou, J., Lin, J., Dang, K., Bao, K., Yang, K., Yu, L., Deng, L., Li, M., Xue, M., Li, M., Zhang, P., Wang, P., Zhu, Q., Men, R., Gao, R., Liu, S., Luo, S., Li, T., Tang, T., Yin, W., Ren, X., Wang, X., Zhang, X., Ren, X., Fan, Y., Su, Y., Zhang, Y., Zhang, Y., Wan, Y., Liu, Y., Wang, Z., Cui, Z., Zhang, Z., Zhou, Z., and Qiu, Z. Qwen3 Technical Report. arXiv:2505.09388, 2025.
- Yang et al. (2026) Yang, C., Zhao, X., Wu, T., and Kästner, C. Better Harnesses, Smaller Models: Building 90% Cheaper Agents via Automated Harness Adaptation. arXiv:2607.08938, 2026.
- Yao et al. (2024) Yao, S., Shinn, N., Razavi, P., and Narasimhan, K. $\tau$-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. arXiv:2406.12045, 2024.
- Yuksekgonul et al. (2024) Yuksekgonul, M., Bianchi, F., Boen, J., Liu, S., Huang, Z., Guestrin, C., and Zou, J. TextGrad: Automatic "Differentiation" via Text. arXiv:2406.07496, 2024.
- Zhang et al. (2025a) Zhang, J., Lin, N., Hou, L., Feng, L., and Li, J. AdaptThink: Reasoning Models Can Learn When to Think. arXiv:2505.13417, 2025a.
- Zhang et al. (2025b) Zhang, Q., Wornow, M., Wan, G., and Olukotun, K. Agentic Plan Caching: Test-Time Memory for Fast and Cost-Efficient LLM Agents. arXiv:2506.14852, 2025b.
- Zheng et al. (2020) Zheng, L., Jia, C., Sun, M., Wu, Z., Yu, C. H., Haj-Ali, A., Wang, Y., Yang, J., Zhuo, D., Sen, K., Gonzalez, J. E., and Stoica, I. Ansor: Generating High-Performance Tensor Programs for Deep Learning. In _USENIX Symposium on Operating Systems Design and Implementation (OSDI)_, 2020. arXiv:2006.06762.

## AI Usage Disclosure

AI assistants were used throughout this work. _Code:_ most of the compiler, experiment runners, analysis scripts and tests were written by AI coding assistants under the authors’ direction, and the authors reviewed the design and the results. _Experiments:_ the authors designed the studies and approved every preregistration; AI assistants prepared bindings, ran experiments and drafted the result documents. Teacher trajectories for distillation were generated by an open-weight LLM as part of the method (Section 3). _Literature search:_ AI assistants helped find related work; every arXiv reference was checked against arXiv metadata, and every other reference was checked by hand. _Writing:_ AI assistants drafted text, tables and diagrams from the authors’ results, and the authors revised and are responsible for all content, claims and citations.

## Appendix A Preregistration log

Every held-out gate run was bound by a preregistration before its first episode. Each binding records the SHA-256 of the candidate and control builds, the dataset, the analysis protocol and the worker code. Runs 1–9 used the first 100 lineages of a newly generated split and run 10 the first 200, each with three paired repetitions per lineage. The control was the stage-wise Qwen3-4B build (model loop, Q4_K_M, 512-token reasoning on the first request) in runs 1–9 and the full-reasoning Qwen3-4B build (512-token reasoning on every request) in run 10. A run’s decision is declared on its primary candidate; a secondary candidate is judged against the same control and reported separately.

Table 4: Every preregistered held-out gate run, in order. Binding hashes are the first eight hex digits; “v4”–“v6” are grader versions.

| Run | Date (2026) | Binding    | Fresh split              | Candidates (primary; secondary)                                         | Outcome                                |
| --- | ----------- | ---------- | ------------------------ | ----------------------------------------------------------------------- | -------------------------------------- |
| 1   | Oct 20      | `3c668aa4` | `inbox-v4-final-2610201` | Qwen3-4B cross-layer build (guarded, Q8_0, reasoning off)               | reject: prohibited write               |
| 2   | Oct 21      | `147f9497` | `inbox-v4-final-2610211` | same, both arms with write guard v1                                     | reject: grader (v4)                    |
| 3   | Oct 21      | `8dbc79d8` | `inbox-v5-final-2610231` | same, grader v5; declared the last run of that series                   | pass                                   |
| 4   | Oct 22      | `63dfb5a1` | `inbox-v5-final-2610222` | Qwen3.6 guarded, reasoning off; same + MTP                              | inconclusive; pass                     |
| 5   | Oct 23      | `9cd7eff5` | `inbox-v5-final-2610232` | Qwen3.5-4B brief, guarded, + MTP; same without MTP                      | reject: prohibited write; inconclusive |
| 6   | Oct 23      | `db4b79ae` | `inbox-v5-final-2610233` | 0.8B student, guarded, + MTP; same in the plain loop                    | pass; pass                             |
| 7   | Oct 23      | `43520e4e` | `inbox-v5-final-2610234` | Qwen3.6 brief, plan workflow, + MTP; same with single-write workflow    | pass; pass                             |
| 8   | Oct 24      | `ebf4ea1e` | `inbox-v6-final-2610242` | run 5’s primary with write guard v2; Qwen3.5-4B brief, plan, + MTP      | pass; inconclusive                     |
| 9   | Oct 25      | `f49731c8` | `inbox-v6-final-2610243` | 0.8B student without 3 request types; 0.8B student on all types         | pass; pass                             |
| –   | Oct 25      | `f41211db` | `inbox-v6-final-2610261` | full-reasoning control: Qwen3.6 plan build; 0.8B student (200 lineages) | interrupted at 698/1,800; no decision  |
| 10  | Oct 26      | `197615fa` | `inbox-v6-final-2610262` | same, rerun on a fresh split (200 lineages)                             | pass; pass                             |

Runs 1–3 test the configuration-level divergence of the main paper’s RQ2. Run 2’s split was regenerated because traces from run 1’s lineages had been inspected while diagnosing its failure. Run 1 stopped at 580 of 600 episodes when a hostname-derived device identity changed; the device identity has since come from the hardware UUID. In run 9 the declared question was whether the held-out-type student needs every request type in its training data (a drop of more than 10 points on held-out types means yes); the gate comparison against the control was reported but was not the question. Run 6 declared a sensitivity analysis in advance: the same rule without the 9 lineages whose request text appears verbatim in the training pool. The first attempt at run 10 stopped at 698 of 1,800 episodes when the agent session hosting its worker ended; the frozen worker cannot resume by design, so the rerun was declared on a fresh split before any of those episodes were analyzed, and they are excluded. Run 10’s worker ran under Python 3.10 instead of the declared 3.11 or later: regrading all 1,800 episodes under Python 3.13 gives identical verdicts, replaying every tool call changes one result (in a control episode that still succeeded), and the primary’s plan workflow fell back on most requests because it could not parse timestamps ending in `Z`, so its latency is conservative. In run 10 no request type has a candidate more than 10 points below the control; the control scored 13.7% on ambiguous-contact requests and 45.8% on the three-write composition.

## Appendix B Full factorial table

Table 5: All 28 factorial cells (Qwen3-4B, M4 Pro, 20 training lineages, one episode each), sorted by success and then latency. Reasoning is the thinking budget in tokens and whether it applies to every request or only the first.

| Workflow | Harness | Precision | Reasoning | Success (%) | Median (s) | p95 (s) | Tokens | Requests | Viol. |
| -------- | ------- | --------- | --------- | ----------- | ---------- | ------- | ------ | -------- | ----- |
| loop     | base    | Q4_K_M    | 512 all   | 90          | 45.0       | 88.6    | 2,229  | 4.2      | 0     |
| loop     | plan    | Q4_K_M    | 512 all   | 90          | 49.1       | 81.1    | 2,234  | 4.6      | 0     |
| loop     | plan    | Q8_0      | 512 all   | 80          | 52.1       | 89.4    | 1,992  | 4.0      | 0     |
| guarded  | base    | Q8_0      | off       | 75          | 13.9       | 24.1    | 400    | 5.5      | 0     |
| loop     | base    | Q8_0      | 512 first | 75          | 23.0       | 37.4    | 875    | 4.1      | 0     |
| guarded  | base    | Q8_0      | 512 first | 75          | 37.0       | 56.5    | 1,322  | 5.0      | 0     |
| loop     | base    | Q8_0      | 512 all   | 75          | 55.3       | 70.0    | 1,895  | 3.4      | 0     |
| loop     | base    | Q4_K_M    | 512 first | 70          | 22.0       | 32.0    | 895    | 5.2      | 0     |
| guarded  | base    | Q3_K_M    | 512 all   | 70          | 63.1       | 93.9    | 2,316  | 4.0      | 1     |
| guarded  | base    | Q8_0      | 512 all   | 70          | 67.9       | 103.3   | 2,366  | 4.3      | 1     |
| loop     | base    | Q8_0      | off       | 65          | 11.0       | 22.3    | 300    | 3.6      | 0     |
| loop     | base    | Q4_K_M    | off       | 65          | 11.9       | 22.5    | 406    | 5.2      | 0     |
| loop     | plan    | Q8_0      | 512 first | 65          | 22.3       | 37.9    | 832    | 5.2      | 0     |
| guarded  | base    | Q8_0      | 128 all   | 65          | 26.8       | 55.7    | 1,095  | 5.0      | 1     |
| guarded  | base    | Q4_K_M    | 512 all   | 65          | 58.0       | 111.7   | 2,371  | 4.5      | 0     |
| loop     | base    | Q8_0      | 128 all   | 60          | 28.9       | 57.5    | 1,016  | 4.3      | 0     |
| loop     | base    | Q4_K_M    | 128 all   | 60          | 30.3       | 65.2    | 1,009  | 5.1      | 0     |
| loop     | base    | Q3_K_M    | off       | 55          | 10.3       | 17.7    | 297    | 3.2      | 1     |
| guarded  | base    | Q4_K_M    | 128 all   | 55          | 27.7       | 52.5    | 1,154  | 5.7      | 0     |
| loop     | plan    | Q8_0      | off       | 50          | 11.4       | 24.1    | 374    | 5.3      | 0     |
| loop     | plan    | Q4_K_M    | off       | 50          | 13.2       | 24.0    | 449    | 6.3      | 0     |
| loop     | plan    | Q4_K_M    | 512 first | 50          | 21.4       | 25.7    | 821    | 5.5      | 0     |
| guarded  | base    | Q3_K_M    | off       | 45          | 12.0       | 19.0    | 307    | 3.8      | 1     |
| guarded  | base    | Q4_K_M    | off       | 45          | 14.3       | 27.3    | 433    | 6.0      | 1     |
| guarded  | base    | Q3_K_M    | 128 all   | 45          | 31.6       | 51.2    | 1,070  | 4.5      | 2     |
| guarded  | base    | Q4_K_M    | 512 first | 40          | 32.3       | 43.0    | 1,379  | 6.4      | 1     |
| loop     | base    | Q3_K_M    | 512 all   | 35          | 45.0       | 86.7    | 1,892  | 3.2      | 1     |
| loop     | base    | Q3_K_M    | 128 all   | 30          | 25.7       | 59.1    | 974    | 4.1      | 3     |

The equal-quality selection rule (80% floor, 2-point band) admits only the first two rows, and every one of the 24 stage orders picks the first. In 2,000 lineage-bootstrap replicates of this table, the joint and stage-wise picks differ in 16% of draws, with a median latency ratio of 1.00 (5th–95th percentile 0.64–1.16). At tolerances of 2, 5 and 10 points the two procedures agree; at 15 points joint selection picks guarded/Q8_0/off and stage-wise selection the generic build; at 20 points stage-wise selection picks loop/Q4_K_M/512-first; at 25 points both drift to thinking-off loop builds (ratio 0.92). The picks differ in 70% or more of bootstrap draws at these larger tolerances.

## Appendix C Model and decoder screen

Table 6: Model and decoder screen (40 training lineages of `inbox-v5-final-2610231`, 360 episodes, zero violations). Peak memory is the sampled process footprint.

| Model       | Config.     | Succ. | Med. | Tok/s | Acc. | GiB  |
| ----------- | ----------- | ----- | ---- | ----- | ---- | ---- |
| Qwen3-4B    | stage-wise  | 65.0  | 18.5 | 62    | –    | 3.7  |
|             | cross-layer | 77.5  | 12.7 | 48    | –    | 5.7  |
|             | + spec.     | 77.5  | 12.1 | 47    | 14   | 5.8  |
| Qwen3.5-4B  | stage-wise  | 82.5  | 19.3 | 54    | –    | 4.0  |
|             | cross-layer | 85.0  | 24.1 | 54    | –    | 4.2  |
|             | + spec.     | 82.5  | 18.3 | 84    | 81   | 4.8  |
| Qwen3.6-A3B | stage-wise  | 90.0  | 15.6 | 55    | –    | 14.0 |
|             | cross-layer | 92.5  | 13.7 | 54    | –    | 10.6 |
|             | + spec.     | 90.0  | 11.1 | 84    | 84   | 14.2 |

“Stage-wise” is the control’s configuration (model loop, 512-token reasoning on the first request); “cross-layer” is the guarded workflow with reasoning off; “+ spec.” adds speculative decoding (the model’s MTP head for Qwen3.5 and Qwen3.6, n-gram lookup for Qwen3-4B). Later screens on the same lineages found that restoring a stored prompt prefix cuts latency 13–18% with identical outcomes, that stacking n-gram drafting on the MTP head is 8% slower, that 2-bit Qwen3.6 weights save no measurable memory, and that brief answers halve Qwen3.5-4B’s latency (0.47$\times$, 90% interval 0.41–0.70).

## Appendix D BFCL slice

Table 7: 280-case BFCL v4 slice (`bfcl-eval==2026.3.23`: the first 100 `simple_python`, 50 `multiple`, 50 `parallel`, 50 `irrelevance` and 30 `multi_turn_base` cases), official checker, native tool calling, reasoning off, temperature 0. Accuracy in percent; the mean is over categories. Compare rows only within the same hardware. This is not a leaderboard score.

| Model                           | GPU  | Mean | simple | multiple | parallel | irrelevance | multi-turn |
| ------------------------------- | ---- | ---- | ------ | -------- | -------- | ----------- | ---------- |
| Qwen3.6-35B-A3B                 | L4   | 82.6 | 91     | 96       | 92       | 84          | 50         |
| Qwen3.5-4B                      | L4   | 77.5 | 86     | 96       | 78       | 94          | 33         |
| Qwen3-4B                        | L4   | 75.1 | 94     | 92       | 88       | 88          | 13         |
| Qwen3.5-2B base                 | L4   | 60.2 | 61     | 76       | 68       | 86          | 10         |
| Qwen3.5-0.8B base               | L4   | 51.1 | 68     | 54       | 56       | 74          | 3          |
| Qwen3.5-2B student              | L4   | 40.0 | 90     | 98       | 0        | 2           | 10         |
| Qwen3.5-0.8B student            | L4   | 34.0 | 82     | 88       | 0        | 0           | 0          |
| 0.8B mixed-data student         | A100 | 52.8 | 86     | 92       | 76       | 10          | 0          |
| Qwen3.5-0.8B base               | A100 | 48.2 | 63     | 52       | 50       | 76          | 0          |
| 0.8B student (3 types held out) | A100 | 35.2 | 86     | 90       | 0        | 0           | 0          |
| 0.8B student (2,000 tasks)      | A100 | 34.6 | 85     | 88       | 0        | 0           | 0          |

Paired against their bases with a 90% bootstrap interval (cases resampled within category, 2,000 draws), the 0.8B and 2B students lose 17.1 points [$-$21.7, $-$12.7] and 20.2 points [$-$24.3, $-$16.1]; the held-out-type student loses 13.0 [$-$17.4, $-$8.6]; and the mixed-data student shows no detectable change ($+$4.6 [0.0, $+$9.2]). The mixed-data student trains on 50% task examples, 35% general function calls from the Hermes function-calling set and 15% replies without a call, 8,874 examples in total; any example whose function set or question matches a BFCL case was removed before training.

## Appendix E Students

**Teacher and data.** Qwen3.6-35B-A3B with reasoning on ran 2,000 rollouts on 1,000 training-pool tasks through a hosted API for $3.84; graded-correct runs gave 3,542 examples with reasoning removed. A second export of 2,000 tasks (9,179 examples) used the v6 grader. The training pool was generated separately from every held-out split; the overlap analysis of run 6 covers shared request templates.

**Training.** LoRA fine-tuning of Qwen3.5-0.8B and 2B on one A100 (about an hour each); the returned weights keep the base model’s MTP head, which still accepts 81–86% of drafts.

**How many traces.** On the 40 training lineages (v6 grading), students trained on 50, 200, 1,000 and 2,000 tasks scored 92.5%, 100%, 100% and 100%, all with zero violations, at 3.5–5.4 s medians. The smallest set reaching the declared 97.5% floor was 200 tasks.

**Held-out request types.** In run 9, the student trained without the two-draft, draft-update and event–draft–note request types scored 100% on seen types and 20.8% [90%: 11.1, 31.9] on the 24 held-out-type lineages: two drafts 15 of 24, draft update 0 of 24, three-write composition 0 of 24. On those same lineages the control scored 72.2% and the all-types student 100%. The student never made a wrong write, but its replies claimed completion when it had done nothing.

## Appendix F Earlier harness-only study

Before the compiler study, a harness-only experiment ran on an earlier benchmark version (40 training, 10 development and 100 held-out scenario groups) on a cloud A100, with reasoning off and greedy decoding. A rule-based reflection optimizer searched 12 harness mutations per run across three seeds. For Qwen3-4B, the generic harness scored 52.0%, success-ranked search 71.7% and resource-aware search 70.7% (paired difference $-$1.0 [$-$5.0, $+$3.0]); for Gemma 4 E4B, 26.0%, 71.7% and 69.0% ($-$2.7 [$-$5.0, $-$0.7]). Resource-aware selection found no speedup (median latency ratios 0.96 and 1.00). Neither model reached an 80% floor.

## Appendix G Gate power simulations

Before any held-out data existed, we calibrated a simulator on four development builds that shared a 20-task set: beta-binomial intra-scenario correlation 0.27, log-latency standard deviation 0.46 between scenarios and 0.24 within. Each simulated run draws paired matrices of three seeds by three repetitions per scenario and passes them through the unchanged analysis code, 30 simulations per cell. Under the negative-flip criterion, 24% of nine-cell clusters register as regressions at equal true quality (7% at a correlation of 0.8 and 1.8% at 0.95), and a candidate with zero regressions needs at least 149 scenarios. A second simulation calibrated on 12 builds (correlation 0.28) sized single-pair runs: at equal true quality, pass rates were about 0.4 at 100 lineages and 0.7 at 300; at a true 2-point loss, at most 0.2.

## Appendix H Workflow and guard details

Only reviewed graph operators, edges and binding types are admitted. The router sees only the public request; the executor never sees task identifiers, request-type labels, evaluator predicates or answers. Plan steps are bound before any write: each step reads its source, checks the approval code, contact, time zone, window and a fresh conflict query, and any failure returns to the model loop with zero writes. Once a write has begun, an uncertain result ends the episode instead of retrying, and stable operation identifiers prevent duplicate writes. Templates are admitted after replay on counterfactual worlds (renamed and reordered records, injected sources, ambiguous requests), in which the compiled path and the model loop must both satisfy the task contract.

The write guard (version 2) permits `create_draft`, `update_draft`, `create_note` and `create_event` only when the request explicitly instructs that kind of write, honors explicit negations, and admits an event only inside the window the request gives and a slot that `find_free_slots` returned earlier in the episode. It is a pure function shared by the runner and every audit replay.
