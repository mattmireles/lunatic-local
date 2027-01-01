# AReaL-TIK: Stateful Agentic Optimization of Unified RL Kernels through an Optimization IR

> **Paper metadata**
>
> - **Authors:** Ran Yan, Youhe Jiang, Jiayi Nie, Wenshuang Li, Yingqi Peng, Taiyi Wang, Tongkai Yang, Binhang Yuan
> - **Published:** 2026-09-28
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2609.35140v1`
> - **Source URL:** https://arxiv.org/abs/2609.35140v1
> - **Edition:** arxiv:2609.35140v1
> - **Ingest source:** `README/Papers/pdfs/2026-yan-areal-tik-stateful-agentic-optimization-unified.pdf`
> - **PDF SHA-256:** `1a11f9573a517a18dccccc0b029d0b255f1b291a04048f95bc3622bc907ac874`
> - **HTML SHA-256:** `3cc519040477f1f718abe219d26c0c93ba7660e005bc081828bb0445c3a2a97d`
> - **Evidence Digest:** `ad79c4b2e3a33b5291568e7787338be94cafa0c78fe74ee1d2033eb235a6c9ca`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Reinforcement learning (RL) post-training often uses distinct GPU kernels for rollout and policy update. In synchronous PPO and GRPO, numerical disagreement can perturb ratios between current token probabilities and those assigned during rollout. Recomputing rollout log-probabilities with the policy-update backend avoids this discrepancy but adds a forward pass. Bitwise-consistent unified kernels permit reuse when the policy snapshot and probability processing match the objective. Their optimization must preserve agreement across distinct execution regimes. We present AReaL-TIK, an agentic framework starting from a hand-tuned, bitwise-consistent implementation. Its optimization intermediate representation (IR) organizes source-code search by linking implementations and modifications to numerical requirements, workload measurements, and derivation history. The agent coordinates changes and retains verified intermediates for further exploration; promotion requires passing correctness checks and improving aggregate latency within per-workload limits. Across 12 end-to-end training configurations on H20, AReaL-TIK achieves $1.10\times$ average throughput relative to AReaL with log-probability recomputation, and the mean training-reward ratio rounds to $1.00\times$. Isolated-layer profiling yields $1.40\times$ average speedup in summed phase time across 15 model–GPU pairs. Operator-level evaluation covers correctness and performance for 10 operators on A100, H20, and H200, all passing the prescribed bitwise checks. Unified-attention search achieves $2.52\times$ speedup in summed workload latency over the starting implementation using 7M LLM tokens; ablations assess the contributions of retained evidence and branch exploration to search efficiency and attained performance.

(Footnote 0: footnotetext: Co-first authors: Ran Yan and Youhe Jiang. Corresponding author: Binhang Yuan (biyuan@ust.hk).)

`Code: https://github.com/areal-project/AReaL-TIK`

## 1 Introduction

RL-based post-training has advanced the reasoning capabilities of large language models (LLMs) [1, 2, 3, 4, 5, 6]. RL systems generate responses during rollout and update model weights using those responses and their rewards [7, 8, 9]. The two phases favor different GPU execution strategies, yet differences in their numerical computations can perturb the token-probability ratios used for training. Unified kernels seek to make corresponding forward computations agree bit for bit while retaining efficient execution in each phase. This paper studies how to automate the joint performance optimization of already consistent rollout and policy-update kernels while preserving bitwise-identical outputs for identical inputs and model weights.

Numerical consistency matters because the RL objective compares probabilities computed in the two phases. In standard synchronous Proximal Policy Optimization (PPO) [10] and Group Relative Policy Optimization (GRPO) [11], each generated token’s probability under the current model is divided by the fixed probability assigned by the _behavior policy_, the model version that generated the response. Both probabilities condition on the same prompt and preceding response tokens. The logarithms of the denominator probabilities, conventionally called _old-policy log-probabilities_, remain fixed while the model is updated on those responses. Before the first optimizer step, identical weights and probability processing should yield a ratio of one.

Separately optimized backends can violate this equality before any policy change. Policy-update attention commonly uses FlashAttention [12, 13, 14, 15], whereas rollout engines such as SGLang [16] and vLLM [17] use specialized prefill and decode kernels from FlashInfer [18]. Differences in reduction order, precision conversion, and approximate instructions can change logits (unnormalized next-token scores) and token probabilities. Prior work shows that this Training–Inference Mismatch (TIM) can cause training collapse in controlled diagnostic experiments [19], intensify during optimization [20], and disproportionately affect low-probability tokens [21]. Precision choices also matter: `BF16` rounding is a principal source of mismatch, and `FP16` can improve numerical agreement [22].

The AReaL baseline studied here evaluates the token log-probabilities needed for the ratio’s fixed denominator with an additional policy-update forward pass over each selected prompt–response sequence. Figure 1 illustrates how this removes execution-path disagreement at identical weights. Unified kernels can avoid the extra pass by reusing recorded token log-probabilities when they match the policy snapshot and probability processing required by the objective. This condition also bounds the benefit under asynchronous training: consistent kernels do not make different policy versions interchangeable. In decoupled PPO [7], a newer _proximal policy_ may supply the clipped ratio’s denominator; behavior-policy probabilities cannot replace its evaluation. This proximal policy is distinct from the reference model used for KL regularization.

Figure 1: Token-probability ratios in the first minibatch, before any optimizer step, with identical inputs, weights, and probability processing. $\pi_{\mathrm{old}}$ denotes a recorded response token’s probability under its generating behavior policy, conditioned on the same prompt and preceding tokens. AReaL computes $\pi_{\mathrm{current}}$ and $\pi_{\mathrm{old}}$ using different kernels, so direct reuse may yield $r=\pi_{\mathrm{current}}/\pi_{\mathrm{old}}\neq 1$. An additional policy-update forward pass recomputes the denominator as $\pi_{\mathrm{old}}^{\mathrm{recomp}}$, restoring $r_{\mathrm{recomp}}=1$. AReaL-TIK reuses recorded rollout token log-probabilities from consistent kernels (dashed box), yielding $r=1$ without recomputation.

Improving unified kernels requires optimizing two execution regimes. The policy-update forward pass and rollout prefill use a _full-sequence entry point (Footnote 1: An entry point is a callable host-side function that dispatches an invocation to a GPU kernel variant and launches it.)_, processing a complete prompt–response sequence or the prompt, respectively. A _token-wise decode entry point_ processes one response token at a time against the key–value (KV) cache. Attention illustrates two challenges:

- •

**Preserving numerical agreement during specialization.** Full-sequence execution favors compute-intensive matrix multiplications, whereas decode is typically memory-bandwidth-bound. Each path therefore benefits from different data movement and GPU schedules. However, changes to tiling, reduction order, or intermediate precision can alter output values. Optimization must improve these specialized paths while preserving their numerical agreement.

- •

**Exploring coupled changes with delayed benefits.** Shared numerical and layout choices couple the two entry points: a change that accelerates one can slow the other or require a corresponding modification. Useful improvements can also require several steps, with an intermediate implementation enabling a later change without immediately improving aggregate performance. Optimizing each path in isolation, or retaining only the current fastest implementation, can miss such improvements.

Existing agentic kernel optimizers generate and evaluate source-code variants [23, 24, 25, 26], and evolutionary systems retain program history and evaluation feedback [27, 28, 29]. For unified kernels, the search must connect this information to numerical dependencies and performance effects across both entry points. A candidate’s aggregate score alone cannot identify which numerical requirement a change violated, which workload limited its benefit, or which intermediate implementation enables a follow-up optimization.

Our approach exploits the distinction between numerical agreement and execution scheduling: the paths can use different GPU schedules provided their computations preserve the required numerical behavior. We present AReaL-TIK, an agentic framework that starts from a bitwise-consistent hand-tuned implementation and searches for faster implementations of both paths. Its optimization intermediate representation (IR) organizes search state by linking source-code versions and proposed modifications to numerical requirements, workload measurements, and parent–child history. The agent uses these links to choose both what to change and which implementation to modify.

To preserve agreement during specialization, the IR associates each implementation with its shared source regions and numerical requirements, including reduction order and precision-conversion points. The agent consults these records when proposing full-sequence, decode, or joint modifications. The evaluator then checks bitwise agreement between the entry points and numerical accuracy against external references. Failed attempts remain linked to their source changes as evidence for later decisions.

To explore coupled changes, the evaluator measures both paths and promotes a candidate only if it reduces the weighted sum of workload latencies while respecting every workload’s slowdown limit. The IR links these measurements to implementations and follow-up opportunities, allowing the agent to retain verified alternatives. In our H200 attention search, this lets the agent continue from a buffer-removal change that is not promoted but enables a later improvement (§5.5).

Our contributions are as follows:

**Contribution 1.** We develop an optimization IR for joint source-code search across full-sequence and token-wise decode entry points. It links complete implementations, numerical requirements, workload evidence, and derivation history to guide the agent’s choice of modifications and parents (§4).

**Contribution 2.** We implement IR-guided search that separates verification and performance promotion from branch selection. The agent can retain verified intermediates for subsequent changes even when they do not replace the current best. The workflow covers attention, normalization, position encoding, routing, activation, and KV-cache kernels (§5).

**Contribution 3.** We evaluate search effectiveness, training throughput and reward, isolated-layer phase times, and 10 operators. H20 unified-attention search achieves $2.52\times$ speedup in summed workload latency over the shared starting implementation using 7M LLM tokens; training throughput averages $1.10\times$ that of AReaL with recomputation across 12 configurations. Ablations distinguish search efficiency from attained performance: withholding numerical requirements raises token use to 16M, whereas restricting search to the current best lowers speedup to $2.00\times$ (§6.5).

## 2 Related Work

**RL training infrastructure.** AReaL [7], veRL [8], OpenRLHF [30], SLiME [9], and DeepSpeed-Chat [31] coordinate distributed rollout generation and policy update. AReaL overlaps these phases through asynchronous execution, while veRL supports flexible RL dataflows and efficient model resharding between generation and training. Such frameworks commonly integrate rollout engines [17, 16] with policy-update backends [32, 33]. AReaL-TIK complements these optimizations by jointly optimizing full-sequence and token-wise decode kernels, preserving bitwise consistency while allowing distinct GPU schedules.

**Training–inference mismatch in RL.** Studies of training–inference mismatch (TIM) examine `BF16` rounding [22], the growth of mismatch during training [20], and errors affecting low-probability tokens [21]. Proposed mitigations include importance sampling [34], adaptive learning rates [20], and deterministic inference [35]. VeXact [19] establishes a zero-mismatch diagnostic setting using unified implementations whose outputs are invariant to batch composition. AReaL-TIK focuses on improving the performance of already bitwise-consistent rollout and policy-update kernels while preserving their numerical agreement.

**Agentic GPU kernel development.** GPU libraries and programming systems provide building blocks for kernel implementation and optimization [36, 37, 38, 39, 40, 41, 42]. KernelBench [43] evaluates LLM-generated GPU kernels. CuTeGen [23], AI CUDA Engineer [24], CudaForge [25], and CUDA Agent [26] automate kernel generation and refinement. AReaL-TIK targets coupled full-sequence and token-wise decode entry points, evaluating source-code changes against both bitwise consistency between the paths and a joint performance objective with per-workload slowdown limits.

**In-context learning and persistent agent memory.** Algorithm Distillation [44] and Retrieval-Augmented Decision Transformer [45] use interaction histories for in-context adaptation; Reflexion [46] retains episodic feedback to guide subsequent attempts. AlphaEvolve [27] combines LLM-generated source-code modifications, evaluators, and an evolutionary program database. OpenEvolve [28] and SkyDiscover [29] also retain program history and evaluation feedback. AReaL-TIK organizes retained search experience for coupled kernels in an optimization IR linking numerical requirements and workload measurements to source implementations, follow-up opportunities, and derivation history. These links guide modifications and selection of verified parents, including intermediates, without training another optimization policy.

## 3 Motivating Coupled Kernel Optimization

Figure 1 illustrates how numerical differences between rollout and policy-update kernels can perturb the RL probability ratio even before the model weights change. We first formulate this discrepancy and the consistency requirement used to avoid it, then examine how preserving that requirement shapes joint kernel optimization.

### 3.1 Numerical Inconsistency

Comparing execution paths at a fixed policy snapshot separates numerical disagreement from genuine policy change.

**Notation.** Scalars and indices use italic symbols; vectors and tensors use $\mathbf{p}$, $\mathbf{y}$, and $\mathbf{z}$. Calligraphic symbols denote sets, model execution, and structured objects, including $\mathcal{W}$, $\mathcal{M}$, $\mathcal{I}$, and $\mathcal{S}$. Action and audit records use $a$ and $e$; aggregate latency uses $T$.

Let $\mathbf{p}$ be a prompt and $\mathbf{y}$ a recorded response. For $i=1,\ldots,|\mathbf{y}|$, response token $y_{i}$ is conditioned on the prefix $\mathbf{x}_{i}=\mathbf{p}\|\mathbf{y}_{<i}$, where $\|$ denotes sequence concatenation. To isolate numerical disagreement, we hold model weights, tokens, positions, and causal masking fixed. For a complete source-code implementation $\mathcal{I}$ containing both execution paths, let $\mathbf{z}_{\mathcal{I},i}^{\mathrm{upd}}$ and $\mathbf{z}_{\mathcal{I},i}^{\mathrm{roll}}$ denote the logit vectors that predict $y_{i}$ through policy update and rollout, respectively. The update path processes the complete trajectory under causal masking. During rollout, the final prompt-prefill logits predict $y_{1}$; subsequent predictions use decode after processing the preceding response tokens, with the KV cache representing the same prefix $\mathbf{x}_{i}$.

Applying the same deterministic logit processing and normalization yields token log-probabilities $\ell_{\mathcal{I},i}^{\mathrm{upd}}$ and $\ell_{\mathcal{I},i}^{\mathrm{roll}}$. Define their discrepancy as $\delta_{\mathcal{I},i}=\ell_{\mathcal{I},i}^{\mathrm{upd}}-\ell_{\mathcal{I},i}^{\mathrm{roll}}$. Directly reusing the rollout value gives the probability ratio $r_{\mathcal{I},i}^{\mathrm{reuse}}=\exp\!\bigl(\delta_{\mathcal{I},i}\bigr)$. Before the first optimizer step in synchronous training, the intended values are $\delta_{\mathcal{I},i}=0$ and $r_{\mathcal{I},i}^{\mathrm{reuse}}=1$. Differences in numerical execution can produce a nonzero $\delta_{\mathcal{I},i}$, perturbing the ratio despite unchanged weights. Recomputing the denominator through the policy-update path at the same snapshot removes this discrepancy but incurs another forward pass, as shown in Figure 1. After an update, or with different current- and behavior-policy snapshots, a ratio other than one can reflect genuine policy change; the fixed-snapshot comparison isolates numerical disagreement.

**Required agreement.** Unified execution targets a stronger condition than equality of the recorded token’s probability: its corresponding logit vectors must agree bit for bit, $\mathbf{z}_{\mathcal{I},i}^{\mathrm{upd}}\stackrel{{\scriptstyle\mathrm{bit}}}{{=}}\mathbf{z}_{\mathcal{I},i}^{\mathrm{roll}}$. Under the common probability computation, this condition gives $\delta_{\mathcal{I},i}=0$ and permits reuse when the recorded values match the policy snapshot required by the objective. The equality compares the two paths within $\mathcal{I}$; coordinated changes may alter both paths’ outputs relative to a parent implementation. Numerical accuracy against external references is checked separately. Section 4.1 extends this response-token requirement to complete model outputs and defines the joint performance objective.

### 3.2 Key Observations for Coupled Optimization

Two observations explain how the search benefits from considering both execution paths and retaining useful intermediate implementations. Attention illustrates the corresponding operator-level requirement: outputs must agree at matching query positions for the same query data and causal KV prefix. Full-sequence execution processes many query rows concurrently during rollout prefill and policy-update forward, whereas decode processes one new query at a time. These paths favor different GPU execution strategies, but numerical dependencies and shared source code couple their optimization. We denote the query, key, and value tensors by $\mathbf{Q}$, $\mathbf{K}$, and $\mathbf{V}$, respectively. The product $\mathbf{Q}\mathbf{K}^{\top}$ computes attention scores, $\mathbf{P}$ denotes the resulting normalized attention weights, and $\mathbf{P}\mathbf{V}$ computes the attention output.

**Insight 1: Numerical constraints couple specialized execution paths.**

An edit that changes arithmetic in one path may require a corresponding edit in the other. Changes to shared data layouts can also affect both paths. The following examples show a trade-off and a joint improvement.

- $\circ$

_A resource improvement in one path can increase work in the other._ Attention partitions the KV sequence into tiles. Their boundaries determine online-softmax rescaling, `FP32`-to-`BF16` conversion of attention weights, and $\mathbf{P}\mathbf{V}$ accumulation order. In one full-sequence kernel, reducing the tile from 128 to 64 keys lowered shared memory per thread block (CTA) from approximately 56 KiB to 34 KiB, raising the residency limit from four to six CTAs per streaming multiprocessor (SM). Within this design, preserving bitwise agreement requires decode to use the same 64-key partition. Decode therefore processes twice as many sequential KV blocks and softmax/$\mathbf{P}\mathbf{V}$ updates. More full-sequence residency comes at the cost of additional decode work; the latency effects must be measured for both paths.

- $\circ$

_A shared layout change can benefit both entry points._ While optimizing long-context decode, we found that the shared memory layout for transposed $\mathbf{V}$ decomposed each 32 KiB tile into 32 Tensor Memory Accelerator (TMA) transfers of 1 KiB. Changing its CuTe tiling order produced two operations of 16 KiB and reduced the static TMA instructions in each kernel from 34 to 4. Both entry points construct their TMA descriptors and warp-group matrix multiply-accumulate (WGMMA) operands from this layout definition in the shared source code, so the modification also changed the full-sequence entry point. It passed all 12 bitwise-consistency tests between the two entry points and improved decode by up to $1.27\times$ and full-sequence execution by up to $1.09\times$, with average gains of $1.15\times$ and $1.06\times$, respectively. A decode-motivated source-code modification can therefore benefit policy update and rollout prefill when both entry points are changed coherently.

These examples motivate coordinated edits and measurements: resource changes alone do not establish a speedup, and a modification targeting one path can affect the other’s correctness or performance.

**Insight 2: Intermediate implementations can enable later gains.**

A change can enable a useful follow-up without immediately improving performance. Retaining its verified implementation lets the search pursue that opportunity, even while another implementation remains the current best.

In our H200 attention search, removing a temporary $\mathbf{K}$ staging buffer produces a verified implementation that does not replace the current best. Its revised layout nevertheless enables a subsequent optimization of TMA loading for transposed $\mathbf{V}$ and WGMMA computation of $\mathbf{P}\mathbf{V}$. The agent retains the intermediate implementation and the follow-up opportunity, then uses them to reach an implementation that satisfies the aggregate promotion criteria. Section 5.5 traces the associated records and decisions.

These observations identify three requirements for the search: numerical requirements must inform candidate edits, workload measurements must expose effects on both paths, and implementation history must preserve opportunities enabled by earlier changes. Section 4 defines an IR that links this information; Section 5 explains how the agent and evaluator use it to guide exploration and promotion.

## 4 Optimization IR

The observations above require the search to connect numerical constraints, performance measurements, and opportunities across implementation versions. The optimization IR provides a schema for search records and their relationships, linking each source-code version to the evidence and opportunities associated with it. We define the optimization problem, records of each attempt, and persistent state that makes them available for later decisions.

### 4.1 Optimization Problem

We first define the implementation being optimized, the required output agreement, and the joint latency objective. These definitions specify what the IR must describe and what the evaluator must measure.

**Implementation and execution.** Using the prompt $\mathbf{p}$, response $\mathbf{y}$, and concatenation operator defined in §3, the complete trajectory is $\mathbf{p}\|\mathbf{y}$. The implementation $\mathcal{I}$ introduced in §3.1 contains the model’s complete kernel source code: the entry points, shared helpers, shape- and architecture-specific kernel variants, and dispatch rules needed by policy update and rollout generation. Depending on the model architecture, $\mathcal{I}$ includes attention, normalization, position encoding, routing, KV-cache, and activation operators. Operators invoked during both policy update and rollout generation are unified within $\mathcal{I}$; rollout-only operators, such as KV-cache writes, are optimized by the same workflow but are not themselves subject to equality between policy-update and rollout outputs. We use $\mathcal{M}^{\mathrm{upd}}_{\mathcal{I}}(\cdot)$ to denote the forward pass used during policy update over a complete prompt–response sequence, $\mathcal{M}^{\mathrm{pre}}_{\mathcal{I}}(\cdot)$ to denote rollout prefill over a prompt, and $\mathcal{M}^{\mathrm{dec}}_{\mathcal{I}}(\cdot\mid\cdot)$ to denote autoregressive rollout decode conditioned on the cached prefix. Each function returns a matrix with one logit vector per processed token position, in sequence order. That vector scores the next token: the last prompt position scores the first response token, and each response position scores the following token. Thus, the response-token vector $\mathbf{z}_{\mathcal{I},i}^{\mathrm{upd}}$ in §3.1 is row $|\mathbf{p}|+i-1$ of the policy-update output, using one-based indexing. Policy-update execution and rollout prefill invoke the full-sequence entry point, whereas autoregressive rollout decode invokes the token-wise decode entry point.

**Consistency constraint.** During policy update, the model computes logits over the complete prompt–response trajectory in a single invocation, $\mathcal{M}^{\mathrm{upd}}_{\mathcal{I}}(\mathbf{p}\|\mathbf{y})$. For comparison, we replay the same recorded sequence through the rollout path: prefill over the prompt, $\mathcal{M}^{\mathrm{pre}}_{\mathcal{I}}(\mathbf{p})$, followed by processing the recorded response tokens one at a time, $\mathcal{M}^{\mathrm{dec}}_{\mathcal{I}}(\mathbf{y}\mid\mathbf{p})$. The replay uses the fixed-snapshot conditions in §3.1, with the decode cache representing the corresponding prefix. Here, $\|$ also denotes concatenation of output matrices along their token-position dimension. We extend the response-token consistency requirement in §3.1 to every corresponding output position. At prompt positions, policy-update logits are compared with rollout-prefill logits; at response positions, with logits from autoregressive decode of the same response tokens. For every supported prompt–response pair $(\mathbf{p},\mathbf{y})$, we require

$$
\mathcal{M}^{\mathrm{upd}}_{\mathcal{I}}(\mathbf{p}\|\mathbf{y})\stackrel{{\scriptstyle\mathrm{bit}}}{{=}}\mathcal{M}^{\mathrm{pre}}_{\mathcal{I}}(\mathbf{p})\|\mathcal{M}^{\mathrm{dec}}_{\mathcal{I}}(\mathbf{y}\mid\mathbf{p}) \tag{1}
$$

The sequence-wide comparison includes the final response-position logits, although scoring the recorded response does not require them. Reuse remains subject to the policy-snapshot and probability-computation conditions in §3. Constraint (1) specifies the target model-level equality. Search verification uses prescribed tests; the operator-level checks are reported in §6.3.

**Joint optimization objective.** Let $\mathcal{W}^{\mathrm{full}}$ and $\mathcal{W}^{\mathrm{dec}}$ be the full-sequence and token-wise decode workload sets. The former includes rollout prefill over prompts and policy-update forward passes over complete trajectories. Each workload identifies its entry point, so the two sets are disjoint; their union is $\mathcal{W}$. For each workload $w\in\mathcal{W}$, let $\mathrm{lat}(\mathcal{I},w)$ denote its latency under implementation $\mathcal{I}$ and $c_{w}\geq 0$ its fixed scalar weight. The joint objective is the weighted sum

$$
T(\mathcal{I})=\sum_{w\in\mathcal{W}}c_{w}\,\mathrm{lat}(\mathcal{I},w). \tag{2}
$$

We seek an implementation $\mathcal{I}$ minimizing $T(\mathcal{I})$ subject to Constraint (1), fixed per-workload latency limits, and the prescribed numerical-accuracy and other correctness requirements in the evaluation specification below. This kernel-search objective is not end-to-end training time; search efficiency measures the LLM tokens and candidate evaluations needed for a verified improvement.

**Evaluation specification.** The immutable specification $\mathcal{S}$ fixes the target hardware, workload sets, correctness tests, objective weights, and a baseline latency and maximum permitted slowdown for every workload. These fixed criteria make candidate measurements comparable within a search. An implementation is _verified_ when compilation and execution succeed and all prescribed correctness checks pass. A verified implementation is _admissible_ when complete measurements also establish that every workload meets its latency limit. _Promotion_ replaces the current best only with an admissible implementation having strictly lower $T(\mathcal{I})$.

### 4.2 Records and Relationships

The IR links attempted modifications to source implementations, motivations, and measured outcomes so later decisions can use the evidence behind aggregate scores. Implementation records identify lineage vertices, action records identify derivations, and audit records attach evidence. Opportunity and lineage-management records describe possible next steps and branch status. Five record types express these relationships:

- •

_Optimization-opportunity record._ An opportunity proposes a search direction: an optimization mechanism, affected workloads or entry points, supporting evidence, and records of potentially affected implementations, without prescribing an exact source-code modification. Audit records supply correctness outcomes, workload dispatch, latency, compiler-reported resource usage, profiler measurements, and generated instructions.

- •

_Implementation record._ This record stores one complete source-code implementation, its target GPU architecture, entry points, shared source-code regions, dispatch rules, and numerical requirements between the entry points.

- •

_Action record._ An action specifies the exact source-code modification, linking its originating opportunity and preceding implementation records to the resulting implementation record. It identifies targeted workloads and kernel variants, modification scope, affected source-code regions, expected hardware effect, numerical risks, and the measurement that would contradict its rationale.

- •

_Audit record._ An audit stores compilation and execution outcomes, correctness results, observed kernel dispatch, per-workload latencies, and compiler, profiler, and generated-instruction evidence. It records $T(\mathcal{I})$ given all required workload latencies; failed checks and incomplete measurements remain evidence without implying verification or promotion.

- •

_Lineage-management record._ This record stores the agent’s interpretation of the audit, branch status, and evidence-supported follow-up opportunities.

The agent retrieves and summarizes linked records to choose source-code modifications and parents.

### 4.3 Persistent Search State

The search state collects the records and separates the best measured implementation from alternatives retained for exploration. After $t$ completed candidate audits and their branch decisions, the state is

$$
\mathcal{Z}_{t}=\langle\mathcal{S},\mathcal{G}_{t},\mathcal{F}_{t},\mathcal{R}_{t},\mathcal{O}_{t},\mathcal{I}_{t}^{*},\kappa_{t}\rangle. \tag{3}
$$

- •

$\mathcal{S}$ is the immutable evaluation specification defined in §4.1. It keeps correctness and performance criteria fixed across attempts.

- •

$\mathcal{G}_{t}$ is the directed derivation graph of implementation lineage through iteration $t$. Its vertices identify complete source-code implementations through their implementation records, and each derivation links the parent implementation or implementations to an offspring through the corresponding action record. Linked audit, opportunity, and lineage-management records preserve the evidence and decisions associated with each attempt, including failed offspring and previously explored opportunities.

- •

$\mathcal{F}_{t}$ is the active frontier, a set of verified implementations with agent-identified immediate follow-up opportunities.

- •

$\mathcal{R}_{t}$ is the set of verified implementations archived for possible reuse, with no immediate follow-up opportunity.

- •

$\mathcal{O}_{t}$ is the set of pending optimization opportunities. Each opportunity references one or more verified implementations to which it may apply and supporting audit evidence in $\mathcal{G}_{t}$, which may include failed attempts.

- •

The current-best implementation $\mathcal{I}_{t}^{*}$ minimizes recorded $T(\mathcal{I})$ among admissible implementations.

- •

$\kappa_{t}$ is the counter of consecutive attempts without improvement, defined as the number of consecutive audited offspring that have not improved the current-best implementation. The stopping threshold $\kappa_{\max}$ is normally configured between 20 and 50; it limits unproductive search rather than certifying convergence.

Records remain in the derivation history after their implementations leave the frontier. The workflow below specifies how each attempt updates this history and the implementations retained for exploration.

## 5 IR-Guided Kernel Search

To use retained evidence during optimization, AReaL-TIK alternates source-code modifications, evaluation, and branch decisions. This workflow updates the IR: the agent proposes edits and manages branches, while evaluator results determine verification and promotion. A worked attention example shows how these decisions enable a sequence of improvements.

### 5.1 Workflow and Initialization

The workflow starts from a checked baseline so that every later attempt has a verified parent and comparable measurements. After _Initialization_, it repeats _Action_, _Audit_, and _Lineage Management_. Figure 2 shows the stages’ interaction with the IR; Algorithm 1 specifies state updates and the stopping rule.

_Initialization_ receives the evaluation specification $\mathcal{S}$ and a complete starting implementation $\mathcal{I}_{0}$, called the root, whose full-sequence and token-wise decode outputs already agree bit for bit; constructing this initial alignment is a prerequisite, not an optimization stage. The agent invokes the evaluator to verify and profile $\mathcal{I}_{0}$. The search starts only after compilation and execution succeed, every mandatory correctness check passes, all required workloads are measured, and the root satisfies the per-workload latency limits. _Initialization_ then creates $\mathcal{G}_{0}$, places $\mathcal{I}_{0}$ in $\mathcal{F}_{0}$, sets $\mathcal{R}_{0}=\varnothing$ and $\mathcal{I}_{0}^{\*}=\mathcal{I}_{0}$, and initializes $\kappa_{0}=0$. The agent examines the root implementation and its audit evidence to derive the initial opportunities $\mathcal{O}_{0}$ used by the first _Action_.

Figure 2: The agent loop and its IR records. _Initialization_ validates the root and creates the state; _Action_ produces an offspring from a selected opportunity and verified parent; _Audit_ records results and applies promotion criteria; _Lineage Management_ updates branches and opportunities. The figure’s “Convergence Counter” counts consecutive audited attempts without improvement. Record types and state components are defined in §4.2 and §4.3.

In Algorithm 1, $t$ counts completed search attempts after initialization; $a_{t+1}$ records the selected parents and source-code modification, $\widehat{\mathcal{I}}_{t+1}$ is the resulting offspring, and $e_{t+1}$ contains its audit outcomes. The function RecordAudit retains the action, offspring implementation record, and audit, including for failed attempts, and applies the promotion and counter updates. The loop stops when no pending opportunity remains or the non-improvement threshold is reached.

**Algorithm 1** IR-Guided Unified RL Kernel Search

**Input:** Bitwise-consistent starting implementation $\mathcal{I}_{0}$; specification $\mathcal{S}$; stopping threshold $\kappa_{\max}$

**Output:** Current best $\mathcal{I}_{t}^{*}$

**1** $e_{0}\leftarrow\textsc{Audit}(\mathcal{I}_{0},\mathcal{S})$

**2** **if** _the root is unverified, incompletely measured, or inadmissible_ **then**

**3** **stop without initializing the search**

**4** $\mathcal{Z}_{0}\leftarrow\textsc{InitializeState}(\mathcal{S},\mathcal{I}_{0},e_{0})$; $t\leftarrow 0$

**5** **while** _$\mathcal{O}*{t}\neq\varnothing\ \text{and}\ \kappa*{t}<\kappa\_{\max}$_ **do**

**6** $(a_{t+1},\widehat{\mathcal{I}}_{t+1})\leftarrow\textsc{Action}(\mathcal{Z}_{t})$

**7** $e_{t+1}\leftarrow\textsc{Audit}(\widehat{\mathcal{I}}_{t+1},\mathcal{S})$

**8** $\mathcal{Z}_{t+1}\leftarrow\textsc{RecordAudit}(\mathcal{Z}_{t},a_{t+1},\widehat{\mathcal{I}}_{t+1},e_{t+1})$

**9** $\mathcal{Z}_{t+1}\leftarrow\textsc{LineageManagement}(\mathcal{Z}_{t+1})$

**10** $t\leftarrow t+1$

**11** **return** $\mathcal{I}_{t}^{*}$

### 5.2 Candidate Generation

Candidate generation turns a recorded opportunity into a concrete source-code change. In _Action_, the agent interprets recorded results, selects a pending opportunity from $\mathcal{O}_{t}$, and chooses one or more verified parent implementations retained for exploration. An archived implementation can be reactivated when a new opportunity applies to it. Using the linked code and audit evidence, the agent chooses a source-code change expected to reduce $T(\mathcal{I})$ directly or enable an evidence-supported follow-up, while considering numerical and resource constraints. It records the modification’s scope and rationale before applying it to produce a complete offspring.

Figure 3: A source-code search step $a_{1}$: _Action_ reads root implementation $\mathcal{I}_{0}$ and its associated audit evidence, records TMA loading of $\mathbf{K}$ directly into WGMMA’s required shared-memory layout, and produces offspring $\mathcal{I}_{1}$. The figure’s “Convergence Counter” is $\kappa_{t}$, the count of consecutive audited attempts without improvement.

The resulting action has one of three forms:

- $\circ$

_Full-sequence-only action._ The source code used by the policy-update forward pass and rollout prefill changes. The decode source code remains unchanged, providing the numerical counterpart for the bitwise-consistency check.

- $\circ$

_Decode-only action._ The token-wise rollout-decode source code changes. The full-sequence source code remains unchanged, providing the numerical counterpart for the bitwise-consistency check.

- $\circ$

_Joint action._ Both entry points or shared source code change. For promotion, a gain on one may offset the other’s bounded slowdown only if $T(\mathcal{I})$ falls and all workload limits hold.

Every action creates, never overwrites, an implementation record, regardless of audit success.

### 5.3 Verification and Promotion

Verified offspring can support further exploration; promotion also requires measured performance improvement. In _Audit_, the agent invokes the evaluator to compile and execute the offspring under $\mathcal{S}$, check bitwise consistency between entry points and separately check numerical accuracy against external references, and measure the required workloads. An unverified offspring cannot enter the frontier or archive or become a parent. Its vertex remains in $\mathcal{G}_{t+1}$; its audit record retains failures and incomplete measurements.

The offspring $\widehat{\mathcal{I}}_{t+1}$ replaces the incumbent as $\mathcal{I}_{t+1}^{_}$ only if it is verified, fully measured, satisfies every per-workload latency limit in $\mathcal{S}$, and has lower aggregate latency: $T(\widehat{\mathcal{I}}*{t+1})<T(\mathcal{I}*{t}^{_})$. Promotion resets $\kappa_{t+1}$ to zero; otherwise, $\mathcal{I}_{t+1}^{\*}=\mathcal{I}_{t}^{*}$ and $\kappa_{t+1}=\kappa_{t}+1$, including ties and failed audits. The agent selects branches separately from these updates.

For unified attention, recorded numerical requirements guide edits and audit-failure analysis across four risks: $(\textbf{i})$ the $\mathbf{Q}\mathbf{K}^{\top}$, $\mathbf{P}\mathbf{V}$, online-softmax, and final-normalization reduction orders; $(\textbf{ii})$ the precision and placement of scaling and masking; $(\textbf{iii})$ the exact exponential, reciprocal, and square-root instructions, including constants and whether subnormal values are flushed to zero; and $(\textbf{iv})$ the `BF16`–`FP32` conversion points and the order of accumulator rescaling, update, and normalization.

### 5.4 Branch Exploration

_Lineage Management_ selects implementations to explore independently of promotion. After _Audit_ fixes $\mathcal{I}_{t+1}^{*}$, the agent reviews evidence, identifies follow-up opportunities, and records a branch decision without changing the incumbent:

- $\circ$

Continue keeps a verified implementation active so that a long optimization path can be divided into short, separately verified actions. If an offspring fails, revisions must start from a retained verified parent, not that offspring.

- $\circ$

Merge records an opportunity when the agent identifies compatible modifications on different branches; a later _Action_ constructs the combined implementation for _Audit_.

- $\circ$

Archive retains a verified implementation and its evidence without an immediate follow-up. The agent may reactivate it when new evidence supports further work.

- $\circ$

Abandon stops work only after repeated retries remain unverified or the audit evidence falsifies the optimization direction; failed attempts remain as negative evidence.

Figure 4: _Lineage Management for the unified-attention search rooted at $\mathcal{I}*{0}$. Solid arrows $a*{1}$–$a\_{4}$ denote executed actions; dashed $\mathcal{I}*{5}$ is a proposed merge, neither constructed nor audited. “Error Detected” denotes failed bitwise checks; “No Progress” denotes no improvement of the aggregate objective. Retry arrows denote attempts from verified parent $\mathcal{I}*{0}$; failed $\mathcal{I}\_{3}$ cannot be a parent._

### 5.5 Attention Case Study

The H200 attention search illustrates how IR records guide edits and parent choices. Here, $\mathcal{I}_{0},\ldots,\mathcal{I}_{4}$ are constructed implementations, $\mathcal{I}_{5}$ is a proposed merge, and $a_{1},\ldots,a_{4}$ are executed actions.

**From opportunity to offspring.** Figure 3 traces $a_{1}:\mathcal{I}_{0}\rightarrow\mathcal{I}_{1}$. In root implementation $\mathcal{I}_{0}$, the H200 full-sequence kernel stages $\mathbf{K}$ through a temporary 32 KiB shared-memory buffer; an opportunity record links this source code to profiler evidence that the buffer limits block residency. The agent records and applies direct-$\mathbf{K}$ TMA loading into WGMMA’s shared-memory layout, removing the buffer while leaving token-wise decode unchanged.

**Verification without promotion.** _Audit_ verifies $\mathcal{I}_{1}$: all mandatory correctness checks pass, shared memory falls from approximately 99 to 68 KiB, and the residency limit rises from two to three CTAs per SM. $\mathcal{I}_{1}$ remains unpromoted under the aggregate objective and per-workload latency limits; its unchanged 1,024-token prefill latency of approximately 0.21 ms cannot alone determine promotion.

**An intermediate implementation enables promotion.** In Figure 4, a follow-up opportunity identifies how $\mathcal{I}_{1}$’s layout supports TMA loading of transposed $\mathbf{V}$ and WGMMA computation of $\mathbf{P}\mathbf{V}$. *Lineage Management* assigns Continue; *Action* selects verified $\mathcal{I}_{1}$ rather than incumbent $\mathcal{I}_{0}$ for $a_{2}:\mathcal{I}_{1}\rightarrow\mathcal{I}_{2}$. $\mathcal{I}_{2}$ meets the promotion criteria, reducing 1,024-token prefill latency from approximately 0.21 to 0.10 ms.

**Rejected and archived alternatives.** On another branch, $a_{3}$ produces $\mathcal{I}_{3}$ by skipping accumulator rescaling when the scale factor is one. Repeated variants fail bitwise checks because skipping the instruction changes whether subnormal values are flushed to zero, leading to Abandon; action and audit records retain the attempted simplification and rejection rationale. Action $a_{4}$ adds TMA cache hints for $\mathbf{K}$ and $\mathbf{V}$ to produce $\mathcal{I}_{4}$, which passes all 12 bitwise tests but reduces aggregate performance by 0.08%, receiving Archive. Dashed $\mathcal{I}_{5}$ proposes combining this archived modification with $\mathcal{I}_{2}$; it has not been constructed or audited.

## 6 Evaluation

We evaluate optimized-kernel performance at the training, layer, and operator levels (Q1–Q3), compare search systems (Q4), and ablate AReaL-TIK’s components (Q5). Q1, Q4, and Q5 use NVIDIA H20 GPUs; Q2 and Q3 also include A100 and H200 GPUs.

### 6.1 Q1: End-to-End PPO and GRPO Training

We train Qwen2.5-1.5B and Qwen3-4B with PPO and GRPO on GSM8K [47] at configured data-staleness values $s\in\{0,2,4\}$. Here, $s=0$ is synchronous and on-policy; $s=2$ and $s=4$ permit asynchronous, off-policy execution. For each configuration, AReaL and AReaL-TIK use identical training settings for 300 policy updates, with reward and throughput averaged across three random seeds.

Under the same AReaL orchestration, the baseline combines `SGLang` rollout and `FSDP` policy-update kernels and recomputes token log-probabilities for the clipped ratio’s fixed denominator; AReaL-TIK uses unified kernels and reuses recorded rollout values. Numerical consistency alone does not make behavior-policy probabilities interchangeable with those of a distinct proximal-policy snapshot.

At each update, we report mean task reward over 256 selected trajectories, actor policy loss, and pre-clipping actor gradient norm. End-to-end throughput is completed training-response tokens divided by elapsed time from the first rollout dispatch through completion of in-flight work after update 300, including rollout, policy update, scheduled evaluation, checkpointing, synchronization, and queueing. We also estimate AReaL throughput without recomputation. Reported reward and throughput ratios compare AReaL-TIK with AReaL and are averaged arithmetically across 12 configurations. Training hyperparameters appear in Appendix A.

Figure 5: Training reward over 300 updates. Rows distinguish model and algorithm; columns show staleness $s\in\{0,2,4\}$. Faint lines average per-update rewards across three seeds, each with 256 trajectories selected for the update; opaque lines show centered 15-update moving averages.

Figure 6: Actor policy loss ($10^{-3}$ units) for the configurations in Figure 6. Faint lines show per-update values; opaque lines show centered 15-update moving averages.

Figure 7: Pre-clipping actor gradient norm for the configurations in Figure 6. Faint lines show per-update values; opaque lines show centered 15-update moving averages.

Figure 8: End-to-end training-response throughput over 300 policy updates at $s\in\{0,2,4\}$, averaged across three seeds. AReaL-TIK and AReaL with recomputation are measured; AReaL without recomputation is estimated.

**End-to-end results.** The average training-reward ratio of AReaL-TIK to AReaL rounds to $1.00\times$ across 12 configurations, using each configuration’s mean reward over all 300 updates (Figure 6). GRPO and Qwen3-4B PPO range from $0.999\times$ to $1.003\times$, but Qwen2.5-1.5B PPO at $s=2$ reaches $0.955\times$. Actor policy loss and pre-clipping gradient norm (Figure 6, Figure 8) diagnose optimization, not task performance; lower values need not indicate better training.

**Training throughput.** AReaL-TIK averages $1.10\times$ AReaL’s throughput with recomputation, improving 11 of 12 configurations; GRPO and PPO average $1.14\times$ and $1.07\times$ (Figure 8). Without recomputation, AReaL’s estimated throughput is $1.11\times$ the measured baseline. Measured gains combine unified kernels and rollout-log-probability reuse; Q4 instead measures search gains over a shared bitwise-consistent implementation.

### 6.2 Q2: Isolated-Layer Performance Across Models

We profile isolated transformer layers from two dense models, Qwen3-4B and Qwen3-8B, and three MoE models, Mixtral-8$\times$7B, Qwen3-30B-A3B, and Qwen3-235B-A22B. We use batch size 1, a 1,024-token prefill, and decode lengths of 128, 1,024, 4,096, and 8,192 tokens. Attention shares the implementation in §6.3, with model-specific query, key, and value tensor dimensions.

Figure 9: Aggregate isolated-layer phase time, including AReaL’s recomputation forward pass. Rows show A100, H20, and H200; columns show the five models. Panels use independent vertical scales, decode lengths of 128, 1K, 4K, and 8K, and 1K prefill. Labels report the ratio of AReaL’s summed phase time to AReaL-TIK’s.

Per-layer time sums prompt prefill once, token-wise decode over the complete response, and policy-update forward and backward each once over the complete prompt–response trajectory. AReaL-TIK uses unified kernels; AReaL uses `SGLang` rollout and `Megatron` policy-update kernels, plus a forward pass recomputing the objective’s fixed-denominator token log-probabilities. This sum is not wall-clock training throughput and does not account for phase overlap.

**Layer performance.** Speedups average $1.40\times$ across 15 GPU–model pairs, with gains in 13 (Figure 9). Qwen3-4B and Qwen3-8B average $2.10\times$ on A100 and H200; the five H20 models average $1.15\times$. Gains combine kernel-execution differences and avoided recomputation.

Figure 10: H20 per-layer phases: batch size 1, 1K prefill. Each response length compares AReaL-TIK (purple) with AReaL (green, hatched). The top row stacks prefill and cumulative decode; the bottom stacks measured policy-update forward and backward times. AReaL’s forward time also includes the extra pass for denominator token log-probabilities.

**H20 phase breakdown.** AReaL-TIK reduces cumulative rollout-decode time in all 20 configurations (Figure 10). Avoided fixed-denominator recomputation lowers policy-update forward totals; backward times are comparable. With 1K prompts, prefill times are similar and contribute little.

### 6.3 Q3: Per-Operator Performance

Prefill workloads use 1K, 4K, 8K, and 16K tokens at batch size 1; decode combines lengths of 128, 1K, 4K, and 8K with batch sizes of 1, 4, 8, and 16. Attention baselines are FlashAttention-2 on A100, FlashAttention-3 on H20 and H200, and the fastest qualified FlashInfer configuration for each decode workload. The other nine operators use `nn.Linear`/`ATen-cuBLAS` for dense linear layers and the applicable `Megatron-Core` or `SGLang` implementations otherwise. Speedup is baseline latency divided by AReaL-TIK latency; values below one indicate slower execution.

**Correctness checks.** Under Constraint (1), we compare full-sequence and token-wise outputs for identical inputs per GPU and verify exact KV-cache post-write states (Table 1). Attention passes 64 prompt–response cases and 36 batched-versus-single decode comparisons on A100, and 16 prompt–response cases with 128-token responses on H200. H20 passes entry-point consistency checks, 32 bitwise-preservation checks, and CUDA-graph checks with varying inputs.

Table 1: Prescribed bitwise checks for operator outputs and KV-cache post-write states. Checkmarks indicate passing the tests within each GPU’s tested domain, not arbitrary-shape coverage or bitwise equality with external libraries.

| **Operator**                           | **A100**     | **H20**      | **H200**     |
| -------------------------------------- | ------------ | ------------ | ------------ |
| Attention                              | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| Generic dense FFN                      | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| MoE router                             | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| Hidden RMSNorm                         | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| $\mathbf{Q}$ RMSNorm                   | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| $\mathbf{K}$ RMSNorm                   | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| Fused residual + RMSNorm               | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| NeoX RoPE ($\mathbf{Q}$, $\mathbf{K}$) | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| Indexed KV-cache write                 | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| Standalone SwiGLU                      | $\checkmark$ | $\checkmark$ | $\checkmark$ |

Figure 11: Operator speedups across prefill and rollout-decode workloads on A100, H20, and H200. Attention bars show average speedups of GPT-6-optimized kernels. Panels use independent vertical scales; operator labels apply to both rows.

**Operator performance.** Attention’s average prefill and decode speedups remain below one on all three GPUs (Figure 11). Hidden RMSNorm and NeoX RoPE average $10.30\times$ and $18.03\times$ prefill speedups; NeoX RoPE averages $2.90\times$ for decode. Layer-level gains (Figure 9) combine avoided policy-update recomputation with other operators’ improvements, whose contributions depend on model-specific tensor dimensions and workloads.

**Attention-development time.** GPT-6 generates attention source-code modifications. Recorded optimization spans 2.51 hours on H200 and 1.38 hours on A100, including setup and between-command intervals. Across both GPUs, 113 compilation, correctness-validation, and performance-measurement jobs average 45.0 seconds of execution, including rejected-candidate jobs and 14 unsuccessful jobs.

### 6.4 Q4: Kernel-Search Comparison

We compare AReaL-TIK with OpenEvolve [28], inspired by AlphaEvolve [27], and SkyDiscover [29] on unified attention using the workloads in §6.3. All systems share a starting implementation $\mathcal{I}_{0}$ verified under $\mathcal{S}$, editable source-code regions, code-generating model, sampling settings, compiler and profiler interfaces, and evaluator. Searches use equal optimization-step counts rather than independent stopping; LLM-token usage is measured, not matched. Baselines retain native prompts and search organizations; AReaL-TIK selects modifications and manages branches through persistent IR records. Workloads have unit weights in Equation (2) and latency limits of $1.1\times$ their fixed baselines in $\mathcal{S}$. Best aggregate speedup, $T(\mathcal{I}_{0})/T(\mathcal{I}^{*})$, divides the starting implementation’s summed workload latency by the lowest sum achieved by a verified candidate satisfying every limit; compilation or correctness failures cannot improve it. We count all model input and output tokens, including unsuccessful modifications and retries. Metrics are arithmetic means of five independent trials.

Figure 12: H20 unified-attention search versus optimization step: best aggregate speedup over the shared bitwise-consistent starting implementation (left) and cumulative LLM tokens (right), averaged over five independent trials.

**Search results.** Best aggregate speedups reach $2.52\times$ for AReaL-TIK, $2.00\times$ for SkyDiscover, and $1.50\times$ for OpenEvolve, largely stabilizing after approximately 65 steps (Figure 12). All retain program history and evaluation feedback, so this compares complete search procedures, not the IR alone. AReaL-TIK uses $7$M tokens versus SkyDiscover’s $8.5$M and OpenEvolve’s $10$M, with lower cumulative usage throughout optimization. For speedup $S$ and cumulative tokens $N$, efficiency $(S-1)/(N/10^{6})$ measures improvement over the starting speedup of one per million tokens. At step 60, AReaL-TIK reaches $2.52\times$ using $5.21$M tokens versus OpenEvolve’s $1.44\times$ using $8.73$M, a $5.8\times$ efficiency advantage.

### 6.5 Q5: Ablation Study

Ablations use Q4’s unified-attention setup, workloads, optimization-step count, and evaluator, reporting arithmetic means of five independent trials. Mandatory correctness checks, unit workload weights, and $1.1\times$ per-workload latency limits remain unchanged; only admissible candidates can improve results. We evaluate:

- •

_Without persistent IR history._ Only the current-best implementation and its latest audit record are available; earlier attempts’ records are withheld.

- •

_Without explicit numerical requirements._ Requirements between entry points are withheld during modification proposals but still enforced by the evaluator.

- •

_Without detailed audit evidence._ Only correctness outcomes and aggregate execution time are provided; per-workload latency, dispatch, compiler-resource, profiler, and generated-instruction evidence are withheld.

- •

_Without optimization-opportunity records._ Modifications are proposed directly from the remaining state, without selecting evidence-grounded opportunities from $\mathcal{O}_{t}$.

- •

_Without multi-branch lineage management._ Each modification starts from the current best; implementations that do not replace it cannot be continued, reactivated, or merged.

Figure 13: Ablation study on unified-attention optimization. Best aggregate speedup (left) and cumulative LLM-token usage (right), averaged across five independent trials and plotted against optimization step.

**Ablation results.** Removing lineage management reduces speedup most: $2.00\times$ versus the complete system’s $2.52\times$ (Figure 13). Removing persistent history yields $2.50\times$; removing opportunity records, detailed audit evidence, or numerical requirements yields $2.44$–$2.46\times$. Every ablation exceeds the complete system’s $7$M tokens. Withholding numerical requirements consumes the most at $16$M, despite unchanged correctness enforcement. The opportunity-record, audit-evidence, history, and lineage ablations consume $13.5$M, $13.6$M, $10$M, and $13$M, respectively. Within the step budget, history mainly affects token use; lineage management affects both token use and attained speedup.

## 7 Conclusion

AReaL-TIK uses an optimization IR as persistent memory for joint source-code search across rollout and policy-update kernels. Numerical requirements, workload evidence, and verified alternatives support multi-step exploration under bitwise-consistency constraints. Unified kernels permit rollout-log-probability reuse when the policy snapshot and probability processing match the objective. End-to-end evaluation yields $1.10\times$ average throughput relative to AReaL with recomputation, with comparable average training reward but configuration-dependent gains and regressions. Isolated-layer profiling yields $1.40\times$ average speedup in summed phase time. Operator-level evaluation covers 10 operators across three GPU architectures, passing the prescribed bitwise checks.

## References

[1] OpenAI (2024) Learning to reason with LLMs. Note: `https://openai.com/index/learning-to-reason-with-llms/`
[2] OpenAI (2026) GPT-5.6: frontier intelligence that scales with your ambition. Note: `https://openai.com/index/gpt-5-6/`Accessed July 2026
[3] D. Guo, D. Yang, H. Zhang, J. Song, P. Wang, Q. Zhu, R. Xu, R. Zhang, S. Ma, X. Bi, et al. (2025) DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. Nature 645 (8081), pp. 633–638. External Links:
[4] DeepSeek-AI, A. Xu, B. Lin, B. Xue, B. Wang, B. Xu, et al. (2026) DeepSeek-V4: towards highly efficient million-token context intelligence. arXiv preprint arXiv:2606.19348. External Links:
[5] Qwen, A. Yang, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Li, D. Liu, F. Huang, et al. (2025) Qwen2.5 technical report. arXiv preprint arXiv:2412.15115. External Links:
[6] Anthropic (2026) Claude Fable 5 and Claude Mythos 5. Note: `https://www.anthropic.com/news/claude-fable-5-mythos-5`Accessed July 2026
[7] W. Fu, J. Gao, X. Shen, C. Zhu, Z. Mei, C. He, S. Xu, G. Wei, J. Mei, J. Wang, et al. (2025) AReaL: a large-scale asynchronous reinforcement learning system for language reasoning. In Advances in Neural Information Processing Systems, Vol. 38.
[8] G. Sheng, C. Zhang, Z. Ye, X. Wu, W. Zhang, R. Zhang, Y. Peng, H. Lin, and C. Wu (2024) HybridFlow: a flexible and efficient rlhf framework. In Proceedings of the ACM Symposium on Cloud Computing, External Links:
[9] THUDM (2025) SLiME: scalable lightweight infrastructure for model evolution. Note: `https://github.com/THUDM/slime`
[10] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov (2017) Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347. External Links:
[11] Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. K. Li, Y. Wu, and D. Guo (2024) DeepSeekMath: pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300. External Links:
[12] T. Dao, D. Fu, S. Ermon, A. Rudra, and C. Ré (2022) FlashAttention: fast and memory-efficient exact attention with IO-awareness. In Advances in Neural Information Processing Systems, Vol. 35, pp. 16344–16359.
[13] T. Dao (2024) FlashAttention-2: faster attention with better parallelism and work partitioning. In The Twelfth International Conference on Learning Representations, External Links:
[14] J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, and T. Dao (2024) FlashAttention-3: fast and accurate attention with asynchrony and low-precision. In Advances in Neural Information Processing Systems, Vol. 37. External Links:
[15] T. Zadouri, M. Hoehnerbach, J. Shah, V. Thakkar, and T. Dao (2026) FlashAttention-4: algorithm and kernel pipelining co-design for asymmetric hardware scaling. In Proceedings of Machine Learning and Systems, Vol. 8. External Links:
[16] L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng (2024) SGLang: efficient execution of structured language model programs. In Advances in Neural Information Processing Systems, Vol. 37. External Links:
[17] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, and I. Stoica (2023) Efficient memory management for large language model serving with PagedAttention. In Proceedings of the 29th Symposium on Operating Systems Principles, pp. 611–626.
[18] Z. Ye, L. Chen, R. Lai, W. Lin, Y. Zhang, S. Wang, T. Chen, B. Kasikci, V. Grover, A. Krishnamurthy, and L. Ceze (2025) FlashInfer: efficient and customizable attention engine for LLM inference serving. In Proceedings of Machine Learning and Systems, Vol. 7. External Links:
[19] T. Zhong, N. Ling, Y. Pi, Z. Wei, T. Yu, G. Fox, P. Wu, and X. Yu (2026) Diagnosing training inference mismatch in LLM reinforcement learning. arXiv preprint arXiv:2605.14220. External Links:
[20] Y. Zhang, Y. Li, J. Liu, J. Xu, Z. Li, Q. Liu, and H. Li (2026) Beyond precision: training-inference mismatch is an optimization problem and simple LR scheduling fixes it. arXiv preprint arXiv:2602.01826. External Links:
[21] Y. Li, J. Xu, J. Liu, Y. Tong, Z. Li, T. Cai, G. Zhang, Q. Liu, and B. Wang (2025) Dynamic vocabulary pruning: stable LLM-RL by taming the tail. arXiv preprint arXiv:2512.23087. External Links:
[22] P. Qi, Z. Liu, X. Zhou, T. Pang, C. Du, W. S. Lee, and M. Lin (2025) Defeating the training-inference mismatch via FP16. arXiv preprint arXiv:2510.26788. External Links:
[23] T. Saba, Z. Chen, J. J. Li, A. Ouyang, X. Si, and F. Long (2026) CuTeGen: an LLM-based agentic framework for generation and optimization of high-performance GPU kernels using CuTe. arXiv preprint arXiv:2604.01489. External Links:
[24] R. T. Lange, A. Prasad, Q. Sun, M. Faldor, Y. Tang, and D. Ha (2025) The ai cuda engineer: agentic cuda kernel discovery, optimization and composition. Technical report Sakana AI.
[25] Z. Zhang, R. Wang, S. Li, Y. Luo, M. Hong, and C. Ding (2025) CudaForge: an agent framework with hardware feedback for CUDA kernel optimization. arXiv preprint arXiv:2511.01884. External Links:
[26] W. Dai, H. Wu, Q. Yu, H. Gao, J. Li, C. Jiang, W. Lou, Y. Song, H. Yu, J. Chen, W. Ma, Y. Zhang, J. Liu, M. Wang, X. Liu, and H. Zhou (2026) CUDA Agent: large-scale agentic RL for high-performance CUDA kernel generation. arXiv preprint arXiv:2602.24286. External Links:
[27] A. Novikov, N. Vũ, M. Eisenberger, E. Dupont, P. Huang, A. Z. Wagner, S. Shirobokov, B. Kozlovskii, F. J. R. Ruiz, A. Mehrabian, M. P. Kumar, A. See, S. Chaudhuri, G. Holland, A. Davies, S. Nowozin, P. Kohli, and M. Balog (2025) AlphaEvolve: a coding agent for scientific and algorithmic discovery. arXiv preprint arXiv:2506.13131. External Links:
[28] A. Sharma (2025) OpenEvolve: an open-source evolutionary coding agent. GitHub. Note: `https://github.com/algorithmicsuperintelligence/openevolve`
[29] S. Liu, M. Cemri, S. Agarwal, A. Krentsel, A. Naren, Q. Mang, Z. Li, A. Gupta, M. Maheswaran, A. Cheng, M. Pan, E. Boneh, K. Ramchandran, K. Sen, M. Zaharia, A. G. Dimakis, and I. Stoica (2026) SkyDiscover: a flexible, adaptive framework for ai-driven scientific and algorithmic discovery. In Proceedings of the ACM Conference on AI and Agentic Systems, CAIS ’26, pp. 1223–1227. External Links:
[30] J. Hu, X. Wu, W. Shen, J. K. Liu, Z. Zhu, W. Wang, S. Jiang, H. Wang, H. Chen, B. Chen, W. Fang, Xianyu, Y. Cao, H. Xu, and Y. Liu (2025) OpenRLHF: an easy-to-use, scalable and high-performance RLHF framework. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, pp. 656–666. External Links:
[31] Z. Yao, R. Y. Aminabadi, O. Ruwase, S. Rajbhandari, X. Wu, A. A. Awan, J. Rasley, M. Zhang, C. Li, C. Holmes, et al. (2023) DeepSpeed-Chat: easy, fast and affordable RLHF training of ChatGPT-like models at all scales. arXiv preprint arXiv:2308.01320. External Links:
[32] Y. Zhao, A. Gu, R. Varma, L. Luo, C. Huang, M. Xu, L. Wright, H. Shojanazeri, M. Ott, S. Shleifer, A. Desmaison, C. Balioglu, P. Damania, B. Nguyen, G. Chauhan, Y. Hao, A. Mathews, and S. Li (2023) PyTorch FSDP: experiences on scaling fully sharded data parallel. Proceedings of the VLDB Endowment 16 (12), pp. 3848–3860. External Links:
[33] M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, and B. Catanzaro (2019) Megatron-LM: training multi-billion parameter language models using model parallelism. arXiv preprint arXiv:1909.08053. External Links:
[34] F. Yao, L. Liu, D. Zhang, C. Dong, J. Shang, and J. Gao (2025) On the rollout-training mismatch in modern RL systems. In 17th Annual Workshop on Optimization for Machine Learning, External Links:
[35] Z. Zhang, X. Ding, J. Yuan, R. Liu, H. Mao, J. Xing, and Z. Liu (2026) Deterministic inference across tensor parallel sizes that eliminates training-inference mismatch. In Proceedings of the 43rd International Conference on Machine Learning, Proceedings of Machine Learning Research, Vol. 306. External Links:
[36] NVIDIA (2024) cuBLAS: CUDA basic linear algebra subroutine library. Note: `https://docs.nvidia.com/cuda/cublas/`
[37] S. Chetlur, C. Woolley, P. Vandermersch, J. Cohen, J. Tran, B. Catanzaro, and E. Shelhamer (2014) cuDNN: efficient primitives for deep learning. In Deep Learning and Representation Learning Workshop at NIPS, External Links:
[38] NVIDIA (2023) CUTLASS: CUDA templates for linear algebra subroutines. Note: `https://github.com/NVIDIA/cutlass`
[39] NVIDIA (2024) CuTe: CUDA template abstractions for tensor layouts and data movement. Note: `https://github.com/NVIDIA/cutlass/tree/main/include/cute`
[40] P. Tillet, H. T. Kung, and D. Cox (2019) Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL),
[41] B. F. Spector, S. Arora, A. Singhal, A. Parthasarathy, D. Y. Fu, and C. Ré (2025) ThunderKittens: simple, fast, and adorable kernels. In The Thirteenth International Conference on Learning Representations, External Links:
[42] J. Ansel et al. (2024) PyTorch 2: faster machine learning through dynamic python bytecode transformation and graph compilation. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS),
[43] A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Ré, and A. Mirhoseini (2025) KernelBench: can llms write efficient gpu kernels?. In International Conference on Machine Learning (ICML),
[44] M. Laskin, L. Wang, J. Oh, E. Parisotto, S. Spencer, R. Steigerwald, D. Strouse, S. S. Hansen, A. Filos, E. Brooks, M. Gazeau, H. Sahni, S. Singh, and V. Mnih (2023) In-context reinforcement learning with algorithm distillation. In International Conference on Learning Representations (ICLR),
[45] T. Schmied, F. Paischer, V. P. Patil, M. Hofmarcher, R. Pascanu, and S. Hochreiter (2026) Retrieval-augmented decision transformer: external memory for in-context rl. In Proceedings of the 4th Conference on Lifelong Learning Agents, Proceedings of Machine Learning Research, Vol. 330, pp. 376–417.
[46] N. Shinn, F. Cassano, E. Berman, A. Gopinath, K. Narasimhan, and S. Yao (2023) Reflexion: language agents with verbal reinforcement learning. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 36, pp. 8634–8652.
[47] OpenAI (2021) GSM8K: grade school math 8k. Note: Hugging Face dataset repository: `https://huggingface.co/datasets/openai/gsm8k`Accessed: 2026-08-10

## Appendix A Training Hyperparameters

Table 2: Training Hyperparameters for Qwen2.5-1.5B and Qwen3-4B on GSM8K. Unless noted, settings apply to both systems, both algorithms, and all data-staleness values.

| **Category** | **Configuration**                | **Value**                                                                      |
| ------------ | -------------------------------- | ------------------------------------------------------------------------------ |
| Workload     | Models                           | `Qwen/Qwen2.5-1.5B-Instruct`; `Qwen/Qwen3-4B`                                  |
|              | Dataset                          | GSM8K                                                                          |
|              | Algorithms                       | PPO with a trained critic; GRPO without a critic                               |
|              | Data staleness value             | $s\in\{0,2,4\}$                                                                |
| Data         | Seeds                            | 1, 42, 1023                                                                    |
|              | Training batch                   | 64 prompts                                                                     |
|              | Validation batch                 | 64 prompts; no shuffle or drop-last; four workers                              |
|              | Responses per prompt             | 4 (256 responses per update)                                                   |
|              | Prompt length limit              | 1,024 tokens                                                                   |
|              | Decoding length limit            | 1,024 tokens                                                                   |
| Execution    | Hardware                         | $8\times$ H20                                                                  |
|              | Rollout backend                  | `sglang:d4p1t1`                                                                |
|              | Policy-update backend            | `fsdp:d4p1t1` for the policy model (actor), KL-reference model, and PPO critic |
|              | Precision                        | `BF16` parameters; `FP32` actor-gradient reduction and optimizer state         |
|              | Rollout concurrency              | 256 maximum concurrent rollouts                                                |
| Optimization | Optimizer                        | Adam                                                                           |
|              | Learning rate                    | $1\!\times\!10^{-6}$                                                           |
|              | Weight decay                     | 0.017                                                                          |
|              | Momentum coefficients            | $\beta_{1}=0.9$; $\beta_{2}=0.999$                                             |
|              | Adam epsilon                     | $\epsilon=10^{-8}$                                                             |
|              | Learning-rate schedule           | Cosine                                                                         |
|              | Warmup                           | 5% of training                                                                 |
|              | Minimum learning rate            | 0.1 times the configured learning rate                                         |
|              | Gradient clipping                | 0.5                                                                            |
| Objective    | Actor minibatches                | 4                                                                              |
|              | Clipping coefficient             | 0.2                                                                            |
|              | Reward processing                | Scale 1; bias 0; clip 20                                                       |
|              | Discount                         | 1                                                                              |
|              | Advantage normalization          | Batch mean and standard deviation                                              |
|              | KL regularization                | Coefficient 0.001; `k3` estimator                                              |
| Microbatch   | Actor token cap                  | 10,240 for Qwen2.5-1.5B GRPO; 2,048 otherwise                                  |
|              | KL-reference token cap           | 10,240                                                                         |
| PPO          | Generalized advantage estimation | $\lambda=1$                                                                    |
| GRPO         | Reward-normalization scope       | Responses to the same prompt                                                   |
|              | Group size                       | 4 responses per prompt                                                         |
|              | Standard-deviation estimator     | Unbiased                                                                       |
|              | Normalization epsilon            | $10^{-5}$                                                                      |
