# NumericBridge: Mitigating Numerical Discrepancies in Existing GPU and NPU Stacks at Scale

> **Paper metadata**
>
> - **Authors:** Xinyuan Xie, Zheng Yu, Ruijie Zhang, Yibo Feng, Peizheng Yuan, Yexing Zhang, Xinfei Deng, Shuncai Wang, Liang Zhang, Tian Ding, Xiang Li, Bingyi Jing, Benyou Wang
> - **Published:** 2026-12-24
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.41334v1`
> - **Source URL:** https://arxiv.org/abs/2612.41334v1
> - **Edition:** arxiv:2612.41334v1
> - **Ingest source:** `README/Papers/pdfs/2026-xie-numericbridge-mitigating-numerical-discrepancies-existing-gpu.pdf`
> - **PDF SHA-256:** `3131753741e575d21f8e12ddac8456cdd3d1571db9b39ae53dab225e36a07ebb`
> - **HTML SHA-256:** `95fe75693b9e798c78e6b7abc818dc2d67a4c5100a02d749c7f28ff105f4dad7`
> - **Evidence Digest:** `d64e3f7bd9dad1150ea01bf4c8201dab9b4da9106ed7ec850b48a54237e5a402`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layouts](./2026-rhyner-certisum-bitwise-identical-mxfp4-training-across.md) — cited in references (arXiv:2611.21584)
- **Papers:** [Mind the Gap: Revealing Inconsistencies Across Heterogeneous AI Accelerators](./2025-wen-mind-gap-revealing-inconsistencies-across-heterogeneous.md) — cited in references (arXiv:2025.00054)
- **Papers:** [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](./understanding-and-mitigating-numerical-sources-of-nondeterminism-in-llm-inference.md) — cited in references (DOI 10.52202/085713-5653)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Moving large language models between existing GPU and NPU stacks can change their predictions and parameter updates. For AI infrastructure engineers, reproducing, diagnosing, and fixing these discrepancies across software versions can be time-consuming. Users with limited NPU experience may be unsure what to change when their results differ from a GPU baseline. We introduce NumericBridge, an open-source framework for diagnosing and mitigating numerical discrepancies across inference, supervised fine-tuning, and reinforcement learning. Given a single natural-language request, an agent can autonomously adapt both environments, run experiments, identify the cause, implement and verify a fix, and draft an upstream pull request. We also establish an open community where developers extend shared cases with new measurements, tests, and fixes that agents can reuse in later investigations. By December 2026, the NumericBridge community had documented 1,109 cases, 677 issues, and 279 validated repairs. Contributors had also submitted 45 pull and merge requests to 21 upstream projects, with three already merged.

**Anonymous authors**

Paper under double-blind review

## 1 Introduction

A large language model (LLM) can make different next-token predictions on stacks built for graphics processing units (GPUs) and neural processing units (NPUs), even with the same checkpoint and prompt. A change in batch size (Yuan et al., 2025) or a faulty operator implementation (Wen et al., 2025) can alter model outputs. During training, different parameter updates change the starting point for the next step.

Figure 1: **Two challenges in numerical alignment.** (a) Choosing a fix can require detailed knowledge of both stacks. (b) Engineers may need to repeat the same checks across models and software versions.

When training or deploying LLMs on NPUs (Feng et al., 2025; Yu, 2026), users need to check whether their results match a GPU baseline within tolerance. If a discrepancy exceeds that tolerance, users with limited NPU experience may be unsure whether to change a setting, upgrade a library, or patch the code (Figure 1a). AI infrastructure engineers may need to reproduce and diagnose the same discrepancy across models and software versions, then verify that a fix works in each affected configuration (Figure 1b).

A user can describe a discrepancy in natural language and ask an agent to diagnose it (Ascend, 2026). An engineer could ask a coding agent to implement a fix and verify it across releases. Yet without access to earlier investigations, the agent may repeat another team’s work. It needs to know which configurations were affected, which tests exposed the discrepancy, and which fixes worked.

We introduce **NumericBridge**, an open-source framework for diagnosing and mitigating numerical discrepancies across existing GPU and NPU stacks. It combines an end-to-end workflow for coding agents with a public case library. Given a single natural-language request, an agent can autonomously adapt both environments, run experiments to identify the cause of a discrepancy, implement a fix, and verify it on the original workload. For library defects, the agent can also draft an upstream pull request.

We also establish an open community where developers share cases that document the configurations they tested, the results they observed, and any fixes they verified. An agent investigating a similar discrepancy can retrieve a case, rerun its tests, and check whether the same fix applies to the user’s stacks. With the user’s consent, the agent can submit new results for review. A case can then show which library versions needed a patch and which passed the same test without it.

We analyze a sample of 145 community cases spanning inference, supervised fine-tuning (SFT), and reinforcement learning (RL). In some cases, a configuration change or a library upgrade was enough to pass the relevant checks. In others, developers patched the code and verified the fix.

We make three contributions.

- •

**An end-to-end agentic framework for resolving numerical discrepancies.** We release NumericBridge, which enables a coding agent to produce a tested patch, a verification report, and a draft pull request from a single natural-language request. With the user’s consent, NumericBridge maintainers review the draft and decide whether to submit it upstream.

- •

**An open community for sharing diagnostic findings.** Anyone can search for cases by model, hardware, software library, and task. Users can contribute new cases, propose fixes, and add tests or measurements to existing cases.

- •

**A ready-to-use case library for numerical alignment.** The library contains 1,109 cases, 677 documented issues, and 279 validated repairs. Users and agents can immediately draw on tests and fixes for inference, SFT, and RL across NVIDIA GPU and Ascend NPU stacks. By 16 December 2026, contributors had submitted 45 pull and merge requests to 21 upstream projects. Maintainers had merged three fixes, one each in Transformers, AReaL, and Megatron Bridge. Hugging Face released our checkpoint-loading fix in Transformers 5.24.1.

## 2 Motivation

**Background.** Comparing intermediate tensors can help locate the layer where two runs diverge (Pham et al., 2019). On existing GPU and NPU stacks, the same tensor can have different layouts. For example, one stack may keep an attention tensor on a single GPU while the other partitions it across several NPUs. We pair elements by logical coordinate after accounting for sharding, replication, and padding. For values $y_{i}$ and $\hat{y}_{i}$ at coordinate $i$, the absolute difference is

$$
\Delta_{i}=\lvert y_{i}-\hat{y}_{i}\rvert.
$$

Figure 2 illustrates the comparison at successive layers. An attention block may receive different inputs, and its implementations may also produce different outputs from the same input. Both effects can occur together. Replaying both implementations on a common input checks whether their outputs still differ.

For inference, we compare scores for the same token given an identical prefix. For SFT, we compare gradients and stored updates for the same parameters at the same step. In RL, we match each action to its history and reward because both affect the policy update (Schulman et al., 2017).

Figure 2: Comparing intermediate tensors across two native stacks. The runs start from matched inputs, weights, and state. Numbered observations follow the embedding, attention, and MLP stages. Each cell in the central grid shows the absolute difference at one shared logical coordinate.

**Sources of numerical differences.** We group possible sources into three layers (Figure 3). At the software level, two stacks may load different weights or mask different tokens (Table 2). Operator implementations and hardware can change the order of addition and thus the value of a floating-point sum (Higham, 1993; Xie et al., 2025). The order can depend on batch size (Yuan et al., 2025) or on how a reduction is split across GPUs (Zhang et al., 2026). Even with identical inputs, results can vary across devices or software releases (PyTorch, 2026a; PyTorch, 2026b). Changing one setting on a fixed device can expose a discrepancy without identifying its cause (Section 4.3). An output mismatch alone does not tell a user whether to change a setting, upgrade a library, or patch the code.

Figure 3: Software, operators, and hardware jointly determine how a workload executes.

**From a discrepancy to a pull request draft.** Resolving a discrepancy spans environment preparation, numerical comparison, diagnosis, repair, and verification. Table 1 compares numerical tools and their support for collaboration. NADPE studies accumulation in quantized GPU inference (Kim et al., 2026). TrainBridge uses GPU compilation evidence to guide NPU training optimization (Chen et al., 2026). CANNBot lets developers share solutions in a knowledge base (CANN, 2026). NumericBridge connects these stages in an agentic workflow that starts from a single natural-language request. The agent uses each result to choose the next experiment or code change, allowing users with limited NPU experience to delegate the investigation. For library defects, the agent can also prepare a pull request draft with a reproducer, regression tests, and measurements before and after the fix.

Table 1: Hardware coverage and support for sharing numerical checks and repairs. Icons cover reference and target devices. _Agnostic_ denotes hardware-independent tools. PR support includes documented workflows for drafting or submitting pull requests. ^*CANNBot’s PR workflow covers contributions to its knowledge base.

| **Method**                                                   | **Hardware** **scope** | **Upstream** **PR support** | **Community** **sharing** |
| ------------------------------------------------------------ | ---------------------- | --------------------------- | ------------------------- |
| _Diagnostic tools and studies_                               |                        |                             |                           |
| CRADLE (Pham et al., 2019)                                   | Agnostic               | ✗                           | ✗                         |
| Mind the Gap (Wen et al., 2025)                              |                        | ✗                           | ✗                         |
| FPRev (Xie et al., 2025)                                     | Agnostic               | ✗                           | ✗                         |
| PyTorch Accuracy Minifier (PyTorch, 2025)                    | Agnostic               | ✗                           | ✗                         |
| ONNX Runtime Quantization Debug (Microsoft, 2026)            | Agnostic               | ✗                           | ✗                         |
| Transformer Engine Precision Debug (NVIDIA, 2025)            |                        | ✗                           | ✗                         |
| SLAI RL Diagnosis (SLAI-AITP, 2026)                          | Agnostic               | ✗                           | ✗                         |
| Polygraphy (NVIDIA, 2026)                                    |                        | ✗                           | ✗                         |
| MindStudio Probe + Agent (Ascend, 2026)                      |                        | ✗                           | ✓                         |
| _Numerical mitigation and error reduction_                   |                        |                             |                           |
| ExBLAS (Iakymchuk et al., 2015)                              |                        | ✗                           | ✗                         |
| Tensor Core error correction (Ootomo & Yokota, 2022)         |                        | ✗                           | ✗                         |
| LiteRT Quantization Debugger (Google, 2026)                  | Agnostic               | ✗                           | ✗                         |
| NNCF Accuracy Control (Intel, 2025)                          | Agnostic               | ✗                           | ✗                         |
| Batch-invariant inference (He & Thinking Machines Lab, 2025) |                        | ✗                           | ✗                         |
| LayerCast (Yuan et al., 2025)                                |                        | ✗                           | ✗                         |
| TBIK (Zhang et al., 2026)                                    |                        | ✗                           | ✗                         |
| CertiSum (Rhyner et al., 2026)                               |                        | ✗                           | ✗                         |
| VeXact (Zhong et al., 2026)                                  |                        | ✗                           | ✗                         |
| _Cross-stack studies and workflows_                          |                        |                             |                           |
| Cross-Backend Model Checker (Li, 2025)                       | Agnostic               | ✗                           | ✗                         |
| NADPE (Kim et al., 2026)                                     |                        | ✗                           | ✗                         |
| TrainBridge (Chen et al., 2026)                              |                        | ✗                           | ✗                         |
| CANNBot (CANN, 2026)                                         |                        | ✓^*                         | ✓                         |
| **NumericBridge**                                            |                        | ✓                           | ✓                         |

NVIDIA GPUs  Ascend NPUs  Moore Threads GPUs  CPU  AMD  Intel  Apple

The symbols ✓ and ✗ indicate whether the cited sources document the capability. The case library lists tested configurations.

**Reusing a test across deployments.** A fix may reach one deployment through a library upgrade and another through a backport. Recording the model, backend, and tolerances helps other teams reproduce a comparison (Li, 2025). To avoid repeating the diagnosis, they also need to know which versions required a patch. The NumericBridge community links reusable tests and fixes to tested configurations (Section 6). Our checkpoint-loader case compares sampled expert weights with the checkpoint and measures next-token agreement on fixed prefixes. The regression test merged into Transformers uses a small CPU tensor to check whether the loader selects the correct rows for a shard (Section 5). Engineers and agents can rerun this test across library versions without the original checkpoint. With the user’s consent, the agent can contribute new results to the case.

## 3 Cross-Stack Numerical Alignment with NumericBridge

Figure 4 summarizes NumericBridge’s end to end workflow. Given a single natural language request, a coding agent prepares both environments, runs numerical comparison, diagnoses discrepancies, and verifies candidate fixes against the original workload. Along the way, it can retrieve prior cases from the community library, share new verified findings with user permission, and draft pull requests for library defects. Sections 5 and 6 detail the upstream and community workflows.

Figure 4: The verification loop tests proposed changes against the original baseline. The local package includes the implementation, configuration, and repair summary. The agent can retrieve related cases from the community library and, with permission, submit new evidence for review.

### 3.1 Task Definition

##### Objective.

NumericBridge compares two native runs of the same workload across inference, supervised fine tuning (SFT), reinforcement learning (RL), and diffusion or video generation. Either stack may require a fix. A workload passes when discrete outputs match identically and numerical differences stay within tolerance. Before execution starts, NumericBridge locks the workload, baseline runtime, and versioned acceptance rules, and keeps them unchanged across all candidate fixes and resumed runs.

##### Inputs.

The user gives a natural language request naming the model, target hardware and software stacks, workload, acceptance requirements, and available resources. The system prepares both environments independently and records software versions, devices, data types, tensor layouts, and any intentional setup differences.

##### Outputs.

The agent delivers a local package containing the adapted code, plugin, or patch, its runtime configuration, and a verification report. The report separates focused regression tests, single operator errors against a double precision (FP64) reference, and full results on the original workload. It also lists software versions, test coverage, and any checks that could not run. For library defects, the agent drafts a pull request for maintainer review.

### 3.2 Cross-Stack Alignment

##### Step 1. Numerical Comparison.

Precision Compare runs both native stacks from identical inputs, weights, and starting state. Because the two stacks may split, replicate, or pad tensors differently, it maps elements onto shared logical positions before computing differences (Figure 2), and repeats the run on each stack alone to measure normal variation. Task specific metrics and thresholds are specified in the default acceptance profile and Section 4.1, covering next token predictions in inference (Kwon et al., 2023), gradients and parameter updates in SFT (Loshchilov & Hutter, 2019), live rollouts and replayed trajectories in RL (Schulman et al., 2017; Feng et al., 2025; Zhong et al., 2026), and latents and frame quality in diffusion and video generation. All comparisons are judged and routed under the locked rules:

- •

**Exact checks.** Discrete quantities such as token IDs, masks, rule rewards, valid counts, and optimizer events must match identically.

- •

**Numerical tolerances.** Continuous metrics must remain within fixed bounds for the active data type. Quantized paths outside the default profile report measured values without a formal pass verdict.

- •

**Next steps.** Passing runs proceed to delivery or optional operator tuning in Step 3. Runs failing only from normal variation are stabilized first, incomplete runs collect missing observations, and any real mismatch enters Step 2.

##### Step 2. Issue Diagnosis.

When Step 1 finds a real mismatch or reproducible crash, Precision Repair first retrieves similar community cases and clears obvious setup mismatches, then narrows the root cause across the three layers in Figure 3:

- •

**Check runtime sensitivity.** Holding code fixed on a single device, the agent varies execution settings such as chunking or restarts (Section 4.3) to separate runtime variation from implementation differences.

- •

**Trace and replay.** The agent traces forward from the last matching logical observation to the first diverging step and replays both stacks on identical inputs, separating a local fault from upstream error propagation.

- •

**Check against FP64.** Recomputing the isolated step in FP64 as an independent reference shows whether Stack A deviates, Stack B deviates, or both face a shared low precision limit.

##### Step 3. Repair and Optimization.

Once the cause is localized, Precision Repair changes one factor at a time on the affected stack. It tries simpler fixes before invasive ones, moving from configuration and precision settings to known patches or library upgrades, and finally source edits. Every candidate must clear two gates: a focused regression test that fails on the baseline and passes after the change, followed by rerunning Step 1 on the full original workload under the same locked rules. Any remaining failure reopens Step 2.

When an implicated operator still exceeds its expected FP64 error bound, or when optimization is explicitly requested, Operator Optimize tests precision settings, alternative backends, and upstream fixes on the captured inputs before writing a custom kernel (operator optimization guide). Because reducing one operator’s local error can break prior error cancellation and widen the overall gap, every promising variant is retested on the original workload, with numerical agreement, speed, and memory reported separately.

### 3.3 Community Knowledge Base and Upstream Contributions

Because models, libraries, and drivers change over time, a verified fix may stop working or become unnecessary in a later release. NumericBridge links local verification with a shared case library and an upstream contribution process.

##### Recording a case.

Before delivery, the agent labels each finding by root cause, such as a library defect, precision policy, environment difference, or adapter issue, and notes any unexplained gap. With user permission, the community workflow submits a clean summary of versions, tests, candidate fixes, and measured results, while keeping checkpoints, raw tensors, and private inputs local. Maintainers review new entries and append them to the public catalog while keeping prior version records intact.

##### Retrieving and retesting a case.

At setup, the agent searches the community service by hardware, model, library, and task to prioritize diagnostic checks. It can test a recommended fix or newer library release as a separate candidate without changing the user baseline. Reused fixes are always retested on the user’s native stacks, and new measurements extend the case history across releases.

##### Contributing upstream.

When a verified fix resolves a library defect or unsafe default setting, the agent compares the pinned version against newer releases and upstream `main`, then drafts a pull request with the minimal patch, a small reproducing test, and measured results before and after the fix. With user permission, NumericBridge maintainers review the draft and decide whether to submit it upstream (Section 5).

## 4 Evaluation of NumericBridge

We evaluate NumericBridge on the 14 December 2026 public catalog (1,109 cases, 677 issues, and 279 validated repairs). Section 4.1 defines the setting, Section 4.2 reports headline effectiveness and root cause patterns, and Section 4.3 evaluates each diagnostic and verification step.

### 4.1 Experimental Setting

##### Case selection.

Catalog wide tables and figures use the 14 December 2026 catalog (1,109 cases after excluding workflow benchmarks, covering precision evaluations and repair investigations). Aggregate repair results cover all 393 paired workloads whose baseline failed acceptance and received a verified fix across five model families and three hardware regimes (Table 2). Mechanistic case studies in Section 4.3 and Appendix A draw from the earlier curated sample (Table 5).

##### Test suite.

LLM evaluations use a shared set of two choice probability questions across inference, SFT, and rule based RL. Diffusion and video evaluations compare runs from identical checkpoints, prompts, and initial noise.

##### Evaluation protocol.

The coding agent `gpt-6.1-sol-medium` runs Section 3 autonomously under locked acceptance profiles (`nb-default-v1` for LLMs and `nb-diffusion-v1` for diffusion and video). Discrete outputs must match identically, while key BF16 numerical limits appear directly on Figure 5. A _pass_ clears tighter optimization targets, a _gap_ meets all acceptance limits, and a _fail_ opens diagnosis. Table 2 summarizes cross task repair performance with **Acceptance Met** (failing baselines restored to _pass_ or _gap_) and **Error Reduction** (average largest relative error drop per workload).

##### Outcome classification.

The finding register groups issues into _confirmed defects_ (traced to a concrete read, write, or operator), _measured discrepancies_ (reproduced without an isolated code cause), and _unconfirmed hypotheses_ (reproducer only), counting each issue once per stage in Table 3.

### 4.2 Main Results

Table 2: Repair effectiveness (%) across all 393 paired workloads whose baseline failed numerical acceptance in the 14 December 2026 catalog, grouped symmetrically by five native model families and three hardware regimes. **Error Reduction** averages the largest relative error drop per workload ($N=342$). **Acceptance Met** counts workloads meeting all numerical limits ($N=393$, up from 0.0% at baseline). Within **Error Reduction**, the highest task score in each column is in **bold**.

| **Metric**                  | **Task**  | **Overall** | **Model Family** |           |           |          |           | **Hardware Regime** |          |            |
| --------------------------- | --------- | ----------- | ---------------- | --------- | --------- | -------- | --------- | ------------------- | -------- | ---------- |
| **Metric**                  |           |             | Qwen             | LFM       | SmolLM2   | Gemma    | Diffusion | GPU–NPU             | GPU–GPU  | Accel.–CPU |
| **Error** **Red.** **(%)**  | Inf./Gen. | 81.5        | 81.5             | 80.4      | 76.8      | 73.3     | **85.4**  | 52.3                | 83.2     | 85.2       |
| **Error** **Red.** **(%)**  | SFT       | 80.6        | 85.1             | 85.7      | 81.6      | 57.5     | 40.0      | 74.4                | 78.1     | 85.3       |
| **Error** **Red.** **(%)**  | RL        | **89.8**    | **87.8**         | **93.9**  | **87.7**  | **99.2** | –         | **79.6**            | **90.5** | **94.1**   |
| **Error** **Red.** **(%)**  | **All**   | **83.5**    | 85.0             | **87.8**  | 82.3      | 75.4     | 75.8      | 71.6                | 83.3     | **87.1**   |
| **Accept.** **Met** **(%)** | Inf./Gen. | 98.0        | 98.0             | 100.0     | 100.0     | 80.0     | 100.0     | 88.9                | 100.0    | 98.1       |
| **Accept.** **Met** **(%)** | SFT       | 99.4        | 99.0             | 100.0     | 100.0     | 100.0    | 100.0     | 100.0               | 100.0    | 98.6       |
| **Accept.** **Met** **(%)** | RL        | 98.4        | 97.3             | 100.0     | 100.0     | 100.0    | –         | 100.0               | 97.1     | 100.0      |
| **Accept.** **Met** **(%)** | **All**   | **98.7**    | 98.2             | **100.0** | **100.0** | 96.2     | **100.0** | 97.9                | **98.9** | 98.8       |

_Note._ Families ($N=393$): **Qwen** 2.5–3.8 (225), **LFM** 2.5–3 (54), **SmolLM2** (51), **Gemma** 3–4 (26), **Diffusion** (37, Wan2.1/2.2, CogVideoX, SDXL, FLUX, RL N/A “–”). Hardware: **GPU–NPU** (47), **GPU–GPU** (186), **Accel.–CPU** (160).

##### From diagnosis to verification.

Table 2 highlights three headline outcomes across previously failing workloads:

- •

**Broad acceptance recovery.** NumericBridge restores numerical acceptance on **98.7%** of failing workloads and cuts error by **83.5%** on average, with over two fifths also clearing tighter _pass_ targets.

- •

**Largest gains in RL.** RL sees the strongest error reduction (**89.8%**) because resolving a single rollout or normalization mismatch stops compounding trajectory drift.

- •

**Few residual failures.** Only five workloads still fail acceptance, all stemming from partial single operator trials rather than unresolved diagnosis.

##### Verification by finding type.

Table 3 shows that **localization, not patch generation, is the primary bottleneck**. Confirmed defects concentrate in SFT and RL and almost always succeed once tested (**98.7%**). By contrast, unconfirmed hypotheses sit overwhelmingly in inference where multi layer drift obscures single causes, few unlocalized discrepancies yield a repair proposal, and none of the unconfirmed hypotheses pass verification.

Table 3: Diagnosis and verification funnel across all 677 issues in the 14 December 2026 catalog, broken down by task and stage conversion. Each issue is counted once per stage even when addressed by multiple candidate changes.

| **Finding type**       | **Issues by Task** |         |         |           | **Total** | **Verification Funnel** |         |         |               |
| ---------------------- | ------------------ | ------- | ------- | --------- | --------- | ----------------------- | ------- | ------- | ------------- |
| **Finding type**       | Inference          | SFT     | RL      | Diffusion |           | Proposal (%)            | Tested  | Fixed   | Pass / Tested |
| Confirmed defects      | 68                 | 130     | **227** | 22        | 447       | 377 (84.3%)             | 230     | 227     | **98.7%**     |
| Measured discrepancies | 51                 | 96      | 48      | 5         | 200       | 49 (24.5%)              | 45      | 39      | 86.7%         |
| Unconfirmed hypotheses | **28**             | 1       | 1       | 0         | 30        | 3 (10.0%)               | 1       | 0       | 0.0%          |
| **Total**              | **147**            | **227** | **276** | **27**    | **677**   | **429 (63.4%)**         | **276** | **266** | **96.4%**     |

_Note._ The 266 resolved issues map to 279 validated repairs (248 structured catalog solutions and 31 legacy repairs).

##### Effects on the workload.

Figure 5 translates these summary percentages into physical boundary crossings across all four modalities. Nearly every failing LLM inference run moves back inside BF16 log probability bounds, every training gradient and objective violation drops to zero, and every video diffusion workload enters the acceptance pass region. Representative per library fixes appear in Table 5.

Figure 5: **Before and after numerical alignment across four modalities.** Open coral markers show failing baselines, filled teal markers show repaired runs, and dashed crimson lines with shaded zones mark locked BF16 bounds (`nb-default-v1` in a–c, `nb-diffusion-v1` in d). Half violins in (b) and (c) show log distributions with interquartile bars and medians.

##### Hardware and execution.

Cross stack discrepancies are neither purely hardware driven nor strictly low precision arithmetic bugs:

- •

**Deterministic kernels cover only one slice.** Homogeneous GPU pairs account for far more failing baselines than GPU and NPU pairs (Table 2). Across verified code patches, two thirds fix silent precision or accumulation policies while nearly one third (**32.3%**) repair masking, layout, or backend routing defects that persist even under deterministic arithmetic (He & Thinking Machines Lab, 2025; Zhang et al., 2026; Zhong et al., 2026).

- •

**Lightweight operator policies resolve most cases.** Nearly four fifths of matched workloads succeed through runtime operator or precision policies at error reductions comparable to full code patches. SFT is the notable exception where source patches lead because broken loss scaling and masking require code fixes.

### 4.3 Diagnosing Discrepancies and Verifying Repairs

##### Detecting discrepancies.

Figure 6 shows at catalog scale why Step 1 inspects per coordinate tails and individual layers rather than scalar averages:

- •

**Mean NLL hides tail errors.** Dozens of inference runs clear the mean NLL bound while breaching tail log probability limits (Figure 6a), mirroring DeepSeek-V4.1-Flash where a tiny mean NLL gap conceals severe per token tail drift.

- •

**Top-1 agreement hides probability drift.** Runs can maintain high top-1 agreement while failing tail probability bounds. On Qwen3.8-Flash-Next, fixed prefix replay exposes a severe ranking mismatch hidden by a full forward pass, which disappears after patching the checkpoint loader (Appendix A.1.1).

- •

**Global cosine hides broken layers and scale bugs.** Training runs can pass global gradient cosine while failing badly on their worst individual tensor (Figure 6b) or violating gradient norm ratio checks.

Figure 6: **Aggregate metrics mask local failures across the catalog.** (a) Mean NLL relative error versus log probability P99 across 670 inference runs, highlighting 45 masked tail failures. (b) Global versus worst tensor gradient cosine gap across 427 training runs, highlighting 10 localized layer faults.

##### Isolating execution effects.

Controlling runtime variation comes before blaming code (Xie et al., 2025; Yuan et al., 2025). In controlled catalog checks, almost every same stack repeat reproduces exact zero error while cross stack gaps exceed repeat noise. Yet single device execution choices can still outweigh cross device differences: changing prefill chunking on Gemma 4 12B shifts the K/V cache more within a single GPU or NPU than across them, and enabling deterministic execution on 910C eliminates restart drift on Qwen3.5-9B.

Adaptive optimizers also amplify tiny gradient gaps across training steps. Across Adam training evaluations (Figure 7a), nearly half of runs (**49.5%**) keep strong gradient alignment yet diverge beyond tolerance in stored parameter updates, matching multi step LoRA runs on H200 and 910C whose parameter gap grows steadily despite near identical gradients.

Figure 7: **Optimizer amplification and catalog wide outcomes.** (a) Gradient versus Adam update gap across 216 training runs, showing 107 runs diverging past tolerance despite aligned gradients. (b) Formal verdict breakdown across all 926 judged workloads covering stock baselines, repaired mismatches, and rescued crashes.

##### Verifying candidate repairs.

Replaying the full original workload in Step 3 verifies three practical properties beyond isolated unit tests:

- •

**Rescuing crashes alongside numerical drift.** Across all formally judged workloads (Figure 7b), NumericBridge restores numerical acceptance on failing baselines and rescues **97.9%** of native crashes whose baseline could not run, mostly through code patches.

- •

**Exposing compound bugs.** Fixing a first defect often unmasks a second: in PEFT, restoring a missing LoRA bias still leaves measurable logit drift until FP32 accumulation clears the residual (Appendix A.1.2). Likewise, all five remaining failures in Table 2 came from partial single operator trials.

- •

**Guarding end to end accuracy and speed.** Local operator gains against FP64 can diverge on the full workload, as on Gemma 4 31B where an RMSNorm change improves average error yet worsens tail error (Appendix A.1.4), or stay unconfirmed without replay (Qwen3.6-35B-A3B). On Qwen3.8-27B, retaining FP32 in triangular inversion clears BF16 bounds while preserving latency and prefill throughput (Appendix A.1.3).

##### Documenting a repair.

Every verification report records residual numerical gaps alongside a portable regression test (Table 5), distinguishing resolved defects from expected low precision remainders on workloads such as Qwen3.5-2B SFT and MindSpeed RMSNorm. Once merged upstream, as in Transformers PR #51042 (Section 5), these regression checks let teams verify newer software releases without repeating diagnosis (Section 6).

## 5 Upstream contributions

By 16 December 2026, NumericBridge contributors had submitted 45 pull and merge requests to 21 upstream projects. Maintainers had merged three fixes (Table 4). Hugging Face released our checkpoint-loading fix in Transformers 5.24.1. Users running PyTorch 2.9 can obtain the fix by upgrading Transformers without applying a local patch.

##### Checkpoint loading in Transformers.

On PyTorch 2.9, the unpatched loader treats strided slices of packed expert weights as contiguous blocks. In a CPU test on a $4\times 4$ tensor, rank 0 reads rows 0 and 1 instead of 0 and 2. PR #51042 corrects the row selection. All 16 CPU sharding tests pass, up from 13. In a separate Qwen3.8-Flash-Next test with a local patch to Transformers 5.20.2, the sampled weights match the checkpoint on all eight NPU ranks. Top-1 agreement between the GPU and NPU stacks rises from 2/32 to 31/32 on the same fixed prefixes (Appendix A.1.1).

##### Attention masking in AReaL.

SmolLM2 cannot score actions when AReaL passes a dictionary as the mask for single-rank Llama attention. PR #2139 removes the mask while preserving trajectory boundaries. In two CPU tests, packed and separate runs yield matching logits, losses, and gradients with and without gradient checkpointing. With the fix, SmolLM2 returns 28 finite action scores and completes one GRPO update on each GPU (H200 and RTX 5090).

##### Model initialization in Megatron Bridge.

The RL example omits the callback that loads pretrained weights for the training policy. PR #7351 passes the callback to the model builder. All four CPU tests pass, including a new test that checks whether the builder receives the callback. A separate component test records zero calls to the loader before the fix and one afterward.

Table 4: Upstream submissions as of 16 December 2026. The table links to 43 GitHub pull requests and two GitCode merge requests.  denotes Shenzhen Loop Area Institute, and  denotes Autokernel.

| **Project**            | **Merged** | **Under review**                          | **Archived**                              | **Total** |
| ---------------------- | ---------- | ----------------------------------------- | ----------------------------------------- | --------- |
| **Transformers**       | `#51042`   | `#52008`^_,  `#52009`^_                   | `#52010`,  `#52011`,  `#52012`,  `#52042` | 7         |
| **AReaL**              | `#2139`    | –                                         | –                                         | 1         |
| **Megatron Bridge**    | `#7351`    | `#7341`                                   | –                                         | 2         |
| **Accelerate**         | –          | `#4641`                                   | –                                         | 1         |
| **Axolotl**            | –          | `#4358`,  `#4359`,  `#4360`               | –                                         | 3         |
| **Diffusers**          | –          | `#15584`,  `#15612`                       | –                                         | 2         |
| **FlashInfer**         | –          | `#10052`,  `#10053`,  `#10054`            | –                                         | 3         |
| **LlamaFactory**       | –          | `#11112`,  `#11113`,  `#11118`            | –                                         | 3         |
| **LMDeploy**           | –          | `#5297`                                   | –                                         | 1         |
| **Megatron-LM**        | –          | `#10509`                                  | –                                         | 1         |
| **MindSpeed-LLM**      | –          | `!5240`,  `!5241`                         | –                                         | 2         |
| **ms-swift**           | –          | `#10770`,  `#10772`,  `#10780`,  `#10794` | –                                         | 4         |
| **NeMo RL**            | –          | `#5695`                                   | –                                         | 1         |
| **OpenRLHF**           | –          | `#1487`,  `#1488`,  `#1489`               | –                                         | 3         |
| **PEFT**               | –          | `#4324`^*,  `#4344`                       | –                                         | 2         |
| **ROLL**               | –          | `#2`,  `#7`,  `#16`                       | –                                         | 3         |
| **SGLang**             | –          | `#57684`,  `#58263`                       | –                                         | 2         |
| **slime**              | –          | `#2632`                                   | –                                         | 1         |
| **Transformer Engine** | –          | –                                         | `#4085`                                   | 1         |
| **vLLM**               | –          | `#73652`                                  | –                                         | 1         |
| **vLLM Ascend**        | –          | –                                         | `#23191`                                  | 1         |
| **21 projects**        | **3**      | **36**                                    | **6**                                     | **45**    |

^* Of the 36 submissions listed as under review, 33 were open. After the three starred PRs closed, discussion continued in Transformers issue #52020 and PEFT issue #4325.

## 6 An Open Community for Sharing Diagnostic Findings

In the NumericBridge community, users with limited NPU experience can report a discrepancy with a GPU baseline without first identifying its cause. AI infrastructure engineers can use the reported configuration to reproduce the discrepancy, contribute a regression test, and propose a fix. Other users can then ask a coding agent to test the fix on their own GPU and NPU stacks. By 16 December 2026, contributors had documented 1,109 cases, 677 issues, and 279 validated repairs.

### 6.1 Reusing a Case Across Deployments

Users and agents can search the case library by model, hardware, software library, and task. A user running Qwen3.8-Flash-Next on Ascend 910C might ask, “Do I still need my local loader patch after upgrading to Transformers 5.24.1?” The agent can retrieve the original inference case, which reports a mismatch in next-token predictions between the 910C and an NVIDIA H200. A follow-up test shows that patching the checkpoint loader in Transformers 5.20.2 improves agreement. The upstream fix ships with version 5.24.1 (Section 5).

The agent can test the new release without the local patch. It first runs the existing CPU regression test to check which rows the loader reads from a sharded tensor. On the user’s stacks, it compares sampled weights with the checkpoint and measures next-token agreement on a fixed set of local prefixes (Appendix A.1.1). If the release meets the user’s criteria, the user can remove the patch for this configuration. If predictions still differ beyond tolerance, the user can share the results to help others investigate the remaining discrepancy.

### 6.2 Contributing to the Case Library

Figure 8: A user contributes a new case. NumericBridge maintainers decide whether to submit a proposed fix upstream.

Figure 8 follows a contributor who reuses a test, shares a new measurement, and proposes a fix for an upstream library.

- •

**Retrieve a case.** Find a test for the same symptom and check which versions of the library the contributor tested.

- •

**Share a result.** Add the result from another configuration to the existing case or create a new case for a distinct issue.

- •

**Propose a fix.** Supply a regression test and compare results on the same workload before and after the change.

##### Sharing a measurement.

Contributors can report a passing or failing result without proposing a fix. They record the model revision, hardware, software versions, and test procedure, then compare the observed result with the expected one. If the inputs are private, contributors can share a small example that reproduces the failure. For instance, the $4\times 4$ tensor and the row selection rule in Section 5 let other teams test the loader on a CPU without access to the original checkpoint.

##### Reviewing a contribution.

With the user’s consent, the agent submits a summary to NumericBridge for review. Private inputs, checkpoints, and raw logs remain local. Maintainers preserve earlier measurements when adding new results so that users can compare configurations. If the agent also drafts a pull request for a library defect, NumericBridge maintainers review the evidence and decide whether to submit the fix upstream (Section 3.3).

##### Supporting an existing pull request.

Contributors who encounter a known defect can cite the same upstream pull request in separate case reports. For example, the actor trainer in OpenRLHF 0.9.6 and 0.9.9 imports vLLM even when the workload does not use it. Deferring the import lets the trainer start without vLLM in both configurations. The case library links 14 cases to OpenRLHF PR #1487 (Table 4). Ten of these cases provide additional evidence without a new pull request draft.

## 7 Conclusion and Discussion

NumericBridge lets users with limited NPU experience specify what to compare against a GPU baseline and delegate the investigation to a coding agent. Given a single natural-language request, the agent can autonomously adapt both environments and run experiments to diagnose numerical discrepancies. It can then implement a fix, verify it on the user’s workload, and draft an upstream pull request. Through the open NumericBridge community, AI infrastructure engineers can search 1,109 cases for relevant tests and fixes, then share results from new configurations. These tests remain useful after a fix ships. Now that Transformers 5.24.1 includes our checkpoint-loading fix, teams can rerun the shared tests on their own stacks to decide whether they still need a local patch.

In future work, we will track which fixes remain effective as models, libraries, and hardware change. For each new library release, we will rerun the original test without the local patch. If the discrepancy recurs, we will test the recorded fix. We will also evaluate whether reusing community cases helps agents resolve discrepancies faster and with fewer tokens.

## References

- Ascend (2026) Ascend. MindStudio Agent: Accuracy precision debugging. Project documentation, 2026. URL `https://raw.gitcode.com/Ascend/msagent/raw/13ce3a10ca8e7c77402590da52e779512728dda1/docs/en/agent_guide/accuracy.md`. November 2026 snapshot.
- CANN (2026) CANN. CANNBot. Project documentation, 2026. URL `https://raw.gitcode.com/cann/cannbot/raw/791c7a52b7fd8cf3db5026270454161625675cb3/README.md`. November 2026 snapshot.
- Chen et al. (2026) Yupeng Chen, Kunxiang Zhao, Xingjian Wang, Yue Zhao, Yijing Wu, Ye Liu, Kai Li, Congliang Chen, and Ruoyu Sun. TrainBridge: Agentic NPU training optimization guided by GPU compilation evidence. _arXiv preprint arXiv:2610.29171_, 2026. URL `https://arxiv.org/abs/2610.29171`.
- Feng et al. (2025) Liangjun Feng, Chenyi Pan, Xinjie Guo, Fei Mei, Benzhe Ning, Jianxiang Zhang, Xinyang Liu, Beirong Zhou, Zeng Shu, Chang Liu, Guang Yang, Zhenyu Han, Jiangben Wang, and Bo Wang. MindSpeed RL: Distributed Dataflow for Scalable and Efficient RL Training on Ascend NPU Cluster. _arXiv preprint arXiv:2507.19017_, 2025. URL `https://arxiv.org/abs/2507.19017`.
- Google (2026) Google. Inspecting quantization errors with Quantization Debugger. LiteRT documentation, 2026. URL `https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_debugger`. November 2026 snapshot.
- He & Thinking Machines Lab (2025) Horace He and Thinking Machines Lab. Defeating nondeterminism in LLM inference. Thinking Machines Lab: Connectionism, September 2025. URL `https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/`.
- Higham (1993) Nicholas J. Higham. The accuracy of floating point summation. _SIAM Journal on Scientific Computing_, 14(4):783–799, 1993. doi: 10.1137/0914050. URL `https://doi.org/10.1137/0914050`.
- Iakymchuk et al. (2015) Roman Iakymchuk, Caroline Collange, David Defour, and Stef Graillat. ExBLAS: Reproducible and accurate BLAS library. In _Workshop on Numerical Reproducibility at Exascale (NRE)_, 2015. URL `https://hal.science/hal-01202396v3`.
- Intel (2025) Intel. Quantizing with accuracy control. OpenVINO 2025 documentation, 2025. URL `https://docs.openvino.ai/2025/openvino-workflow/model-optimization-guide/quantizing-models-post-training/quantizing-with-accuracy-control.html`.
- Kim et al. (2026) Jongyeop Kim, Chaeyeon Kim, and Jeongwoo Park. Not all dot products are equal: The hidden MMA arithmetic design space drives cross-architecture LLM inference gaps. In _Proceedings of the 59th IEEE/ACM International Symposium on Microarchitecture (MICRO)_, pp. 32–47, 2026. URL `https://arxiv.org/abs/2612.26952`. Artifact.
- Kwon et al. (2023) Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles_, pp. 611–626, 2023. doi: 10.1145/3600006.3613165. URL `https://doi.org/10.1145/3600006.3613165`.
- Li (2025) Zehua Li. Toward reproducible cross-backend compatibility for deep learning: A configuration-first framework with three-tier verification. _arXiv preprint arXiv:2509.06977_, 2025. URL `https://arxiv.org/abs/2509.06977`.
- Loshchilov & Hutter (2019) Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In _International Conference on Learning Representations_, 2019. URL `https://openreview.net/forum?id=Bkg6RiCqY7`.
- Microsoft (2026) Microsoft. Quantize ONNX models: Quantization debugging. ONNX Runtime documentation, 2026. URL `https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#quantization-debugging`. November 2026 snapshot of the May 2025 revision.
- NVIDIA (2025) NVIDIA. Transformer Engine 2.10: Precision debug tools, getting started. User guide, 2025. URL `https://archive.docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.10/user-guide/debug/1_getting_started.html`.
- NVIDIA (2026) NVIDIA. Polygraphy, version 0.53.9. TensorRT software repository, 2026. URL `https://github.com/NVIDIA/TensorRT/tree/7fe18f085276e1e1dd1f872c5b6568143b31b57d/tools/Polygraphy`.
- Ootomo & Yokota (2022) Hiroyuki Ootomo and Rio Yokota. Recovering single precision accuracy from Tensor Cores while surpassing the FP32 theoretical peak performance. _The International Journal of High Performance Computing Applications_, 36(4):475–491, 2022. doi: 10.1177/10943420221090256. URL `https://arxiv.org/abs/2203.03341`.
- Pham et al. (2019) Hung Viet Pham, Thibaud Lutellier, Weizhen Qi, and Lin Tan. CRADLE: Cross-backend validation to detect and localize bugs in deep learning libraries. In _2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE)_, pp. 1027–1038, 2019. doi: 10.1109/ICSE.2019.00107. URL `https://www.cs.purdue.edu/homes/lintan/publications/cradle-icse19.pdf`.
- PyTorch (2025) PyTorch. `torch.compile` troubleshooting: Minifier. PyTorch 2.9 documentation, 2025. URL `https://docs.pytorch.org/docs/2.9/torch.compiler_troubleshooting.html#minifier`.
- PyTorch (2026a) PyTorch. Numerical accuracy. PyTorch 2.15 documentation, 2026a. URL `https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html`. Accessed December 2, 2026.
- PyTorch (2026b) PyTorch. Reproducibility. PyTorch 2.15 documentation, 2026b. URL `https://docs.pytorch.org/docs/2.15/notes/randomness.html`. Accessed December 2, 2026.
- Rhyner et al. (2026) Steve Rhyner, Yubo Gao, Stefan de Lasa, Sankeerth Durvasula, and Nandita Vijaykumar. CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layouts. _arXiv preprint arXiv:2611.21584_, 2026. URL `https://arxiv.org/abs/2611.21584`.
- Schulman et al. (2017) John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. _arXiv preprint arXiv:1707.06347_, 2017. URL `https://arxiv.org/abs/1707.06347`.
- SLAI-AITP (2026) SLAI-AITP. RL train–infer diagnosis. Software repository, 2026. URL `https://github.com/SLAI-AITP-Team/rl-train-infer-diagnosis-tool/tree/8be8a941c4a2605619af98f58f798fc36f9247be`. November 2026 snapshot, revision 8be8a94.
- Wen et al. (2025) Elliott Wen, Sean Ma, Evan Tempero, Bruce Sham, Yousong Sun, Hong Jia, Daniel Luo, Jiayi Hua, Jens Dietrich, Kaiqi Zhao, and Jiaxing Shen. Mind the gap: Revealing inconsistencies across heterogeneous AI accelerators. In _21st International Conference on Mobility, Sensing and Networking (MSN)_, pp. 359–366, 2025. doi: 10.1109/MSN69125.2025.00054. URL `https://doi.org/10.1109/MSN69125.2025.00054`.
- Xie et al. (2025) Peichen Xie, Yanjie Gao, Yang Wang, and Jilong Xue. Revealing Floating-Point accumulation orders in Software/Hardware implementations. In _2025 USENIX Annual Technical Conference (USENIX ATC)_, pp. 1425–1440. USENIX Association, 2025. URL `https://www.usenix.org/conference/atc25/presentation/xie`.
- Yu (2026) Zheng Yu. On the limitations of non-GPU AI accelerators for large-model inference: A field study of MoE and multimodal serving on Huawei Ascend. _arXiv preprint arXiv:2607.08215_, 2026. URL `https://arxiv.org/abs/2607.08215`.
- Yuan et al. (2025) Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. Understanding and mitigating numerical sources of nondeterminism in LLM inference. In _Advances in Neural Information Processing Systems_, volume 38, pp. 169819–169851, 2025. doi: 10.52202/085713-5653. URL `https://proceedings.neurips.cc/paper_files/paper/2025/hash/f80094a824ba5912d4a2de169c404a40-Abstract-Conference.html`.
- Zhang et al. (2026) Ziyang Zhang, Xinheng Ding, Jiayi Yuan, Rixin Liu, Huizi Mao, Jiarong Xing, and Zirui Liu. Deterministic inference across tensor parallel sizes that eliminates training-inference mismatch. In _Proceedings of the 43rd International Conference on Machine Learning (ICML)_, volume 306, pp. 155026–155042. PMLR, 2026. URL `https://proceedings.mlr.press/v306/zhang26ag.html`.
- Zhong et al. (2026) Tianle Zhong, Neiwen Ling, Yifan Pi, Zijun Wei, Tianshu Yu, Geoffrey Fox, Peng Wu, and Xiao Yu. Diagnosing Training-Inference Mismatch in LLM Reinforcement Learning via a Zero-Mismatch Reference. _arXiv preprint arXiv:2605.14220_, 2026. URL `https://arxiv.org/abs/2605.14220`.

## Appendix A Representative cases and reproduction settings

The cases below describe representative workloads, the controls used to isolate discrepancies, and the results of rerunning the workloads. Table 5 collects the per-case measurements across five libraries that complement the catalog-wide aggregate results in Table 2. The linked records provide run versions, input identifiers, and additional measurements.

Table 5: Representative case-level repairs across five libraries. Each row reports a workload rerun or regression test from the deep-dive studies in Section 4.3 and Appendix A. $d(\cdot)$ denotes the maximum absolute difference between paired values.

| Task | Library      | Mechanism          | Workload                 | Metric ($N$)              | Measured effect      |                               |                                    | Resolution |
| ---- | ------------ | ------------------ | ------------------------ | ------------------------- | -------------------- | ----------------------------- | ---------------------------------- | ---------- |
| Task |              |                    |                          |                           | Before               | After                         | Change                             |            |
| Inf. | Transformers | Expert weights     | Qwen3.8 (H200/910C)      | Top-1 (32)                | 2/32                 | **31/32**                     | $+29$                              | Patch      |
| Inf. | PEFT 0.20    | LoRA bias          | Qwen3.5-9B (H200)        | $d(z)$ (19.9M)            | 0.3125               | **0**                         | exact                              | Backport   |
| SFT  | Transformers | Loss scaling       | Qwen3.5-2B (B200/910C)   | Grad RMSE (65.5K)         | $1.67\times 10^{-2}$ | $\mathbf{5.80\times 10^{-5}}$ | $288\times\downarrow$              | Config     |
| SFT  | Transformers | Backward divisor   | LFM2.5-1.2B (910C)       | $d(g)$ (81.9K)            | —                    | $1.87\times 10^{-7}$          | —                                  | Config     |
| SFT  | Transformers | Label masking      | Qwen3.5-0.8B (B200/910C) | EOS targets (100)         | 0/100                | **100/100**                   | $+100$                             | Patch      |
| SFT  | PyTorch 2.3  | ASGD schedule      | Qwen3.5-9B (H200)        | $d(\theta)$ (1.67M)       | $3.27\times 10^{-4}$ | $\mathbf{2.79\times 10^{-9}}$ | $1.2\times 10^{5}\times\downarrow$ | Backport   |
| RL   | MindSpeed    | RMSNorm $1+\gamma$ | Qwen3.5-9B (GPU/910C)    | MAE $(\log p)$ (32)       | 10.64                | **0.026**                     | $-99.8\%$                          | Patch      |
| RL   |              |                    |                          | $d(\log p)$ (32)          | 13.95                | **0.113**                     | $-99.2\%$                          |            |
| RL   |              |                    |                          | Grad cosine (448)         | 0.0718               | **0.9987**                    | $+0.927$                           |            |
| RL   | TRL 1.18     | GRPO row order     | LFM3-1.7B (910C)         | $d(\log p)$ (308)         | 0.276                | **0**                         | exact                              | Patch      |
| RL   | TRL 0.7.10   | PPO masking        | GPT-2 test (CPU)         | $d(\Delta\theta)$ (1,113) | $6.68\times 10^{-4}$ | $\mathbf{3.73\times 10^{-9}}$ | $1.8\times 10^{5}\times\downarrow$ | Backport   |

_Note._ $z$, $g$, $\theta$, and $\Delta\theta$ denote logits, gradients, parameters, and updates. Log probabilities are in nats. $N$ counts paired observations. The MindSpeed cosine uses 448 rank views of selected gradients before clipping. The archive groups NVIDIA H20Z under H200. For LFM2.5, only the corrected run reports $d(g)$ against an FP64 loss reference; the maximum gradient difference of $3.90\times 10^{-2}$ compares native runs with divisors 34 and 1.

### A.1 Inference and model outputs

#### A.1.1 Qwen3.8-Flash-Next: strided expert weight reads

The inference study uses the same checkpoint with automatic placement on GPU and eight-way tensor parallelism on Ascend 910C. In the full-forward comparison, the two stacks agree on the top-ranked token at 254 of 264 positions. A separate repair test uses 32 fixed histories. Both stacks receive the same history at each position, so the next-token comparison does not depend on what either stack generated previously.

The local repair corrects how the loader reads strided slices of packed expert weights. After the change, sampled weights on all eight Ascend ranks match the expected checkpoint bytes. Top-1 agreement at the same 32 positions rises from 2/32 to 31/32. In the held-out evaluation, both stacks score the same four candidate answers on each of nine questions by summing the log probabilities of the answer tokens. Each ranks the correct candidate first on six questions, and their first choices coincide on five. The corresponding upstream fix merged as Transformers PR #51042. Its separate CPU regression improves from 13/16 to 16/16 passing cases (Section 5).

#### A.1.2 PEFT: bias accumulation in single-adapter composition

The PEFT 0.20.0 regression starts from a Qwen3.5-9B-Base LoRA adapter trained for three steps on H200. Composing the adapter with unit weight and unit scaling should preserve its output. To check that identity, the experiment reloads the same adapter and compares logits at all 80 positions across two held-out text passages, covering 19,865,600 logit coordinates.

The original composition omitted the learned bias. Backporting PEFT #3844 restores the bias term and reduces the maximum logit difference from 0.3125 to 0.125, but still fails the identity check. The affected layer receives identical inputs and LoRA factors. Its bias accumulator, however, rounds the FP32 bias to BF16 before the final cast. Accumulating in FP32 restores exact agreement at all measured logit coordinates. The result covers single-adapter composition on the two cache-off text forwards.

#### A.1.3 Qwen3.8-27B: triangular inverse precision

The BF16 inference task compares vLLM-Ascend on 910C with vLLM on B200 at 200 targets across 100 fixed histories. The stock configurations yield a target log-probability MAE of 0.1221 nats and a P99 of 0.9992 nats. Running both sides synchronously in-process without operator overrides yields 0.1037 and 0.4673 nats, the baseline used to evaluate the precision candidate.

The layer-0 replay on 910C uses four single-chunk histories with zero initial state. It compares casting the Gated DeltaNet triangular inverse $T$ to BF16 before the WY update $u$ with keeping $T$ in FP32. Against FP64, retaining FP32 lowers the maximum absolute error of $T$ from $1.95\times 10^{-3}$ to $1.27\times 10^{-7}$, and the mean absolute error of $u$ from $5.95\times 10^{-5}$ to $5.47\times 10^{-10}$. With the candidate installed, the workload rerun reaches 0.0942 and 0.3150 nats, passing the default alignment criteria. In paired timing on 910C, median operator latency falls from 441.9 to 431.7 $\mu$s, while workload prefill throughput changes from 143.86 to 143.41 tokens per second.

#### A.1.4 Gemma 4 31B: output rounding and task-level trade-offs

In 100 BF16 prefill histories, native runs on 910C and B200 agree on all top-ranked tokens. The MAE of 0.0633 nats and P99 of 0.4835 nats meet the default criteria. On the captured layer-0 input of shape $56\times 5376$, the tested RMSNorm variants have relative RMSE of about 0.001682 against FP64, close to the error obtained by rounding the reference output to BF16. In the B200 workload rerun, one candidate lowers MAE from 0.0579 to 0.0566 nats but increases P99 from 0.3653 to 0.4521 nats. Each of these changes is measured against that candidate’s B200 rerun baseline.

### A.2 Supervised fine-tuning and parameter updates

#### A.2.1 Qwen3.5-2B: normalization over an accumulation window

The fine-tuning task uses the same Qwen3.5-2B checkpoint on B200 and 910C. It runs one AdamW update over 100 events containing 200 valid target tokens, split into 34 microbatches. The last microbatch has only two target tokens. The experiment compares gradients and stored updates across 65,536 coordinates in two LoRA matrices.

Averaging the loss by microbatch gives equal weight to microbatches with different numbers of valid tokens. The candidate divides the sum of the losses by the valid-token count across the accumulation window. It also removes a second division by 34 during the 910C backward pass while leaving the number of microbatches unchanged. On the same batch, cross-stack gradient RMSE falls from $1.67\times 10^{-2}$ to $5.80\times 10^{-5}$, but the maximum stored update difference remains near $6\times 10^{-4}$. The record also uses an independent FP64 loss calculation to check the normalization and backward scaling.

#### A.2.2 ASGD: backporting the multi-tensor learning-rate schedule

The ASGD regression loads the PyTorch 2.3 optimizer source under PyTorch 2.9 on H200. It compares the historical single-tensor path, the original multi-tensor path, and the multi-tensor path with PyTorch #126375 backported. All three train the same Qwen3.5-9B-Base LoRA workload for three steps with matched starts and inputs. The backport makes the multi-tensor path follow the same learning-rate schedule as the single-tensor control.

Comparing the 557,056 stored trainable values at each step gives 1,671,168 parameter observations. Relative to the single-tensor control, the maximum stored parameter difference falls from $3.27\times 10^{-4}$ to $2.79\times 10^{-9}$ (Table 5). Comparing the actual step increments yields a maximum difference of $3.26\times 10^{-4}$ before and $1.86\times 10^{-9}$ after the backport.

### A.3 Reinforcement learning scores and updates

#### A.3.1 GRPO: controlling row order on the shared first batch

The LFM3-1.7B experiment runs native GRPO on 910C and B200, with and without preserving row order between old-policy scoring and learner recomputation. The two 910C runs share 40 generated sequences and 308 action tokens in the first batch. Before any update, rollout and old-policy scores are unchanged on those tokens. After aligning the learner’s row order, the maximum absolute gap between learner and old-policy log probabilities falls from 0.276 nats to zero.

The runs generate their own trajectories after the common first batch. Across the full 910C trajectories, unintended first-pass clipping affects 16 of 5,686 action tokens in the original run and 0 of 1,715 in the candidate run. Both B200 runs record zero unintended first-pass clips. Differences between rollout and old-policy scores remain on both stacks.

#### A.3.2 PPO: masking after reward whitening

The TRL 0.7.10 regression uses a small GPT-2 model on CPU to compare a native PPO step against an independent calculation with the same inputs, responses, and initial state. The original implementation masks padding before whitening the rewards. Whitening turns zero rewards at padded positions into nonzero values, which can affect returns for valid actions. The change reapplies the mask after whitening.

In an auxiliary FP64 check, the maximum return error across six valid tokens falls from 0.218 to zero. Rerunning the native PPO step with the same change reduces the maximum absolute error in the stored SGD update across 1,113 parameters from $6.68\times 10^{-4}$ to $3.73\times 10^{-9}$.
