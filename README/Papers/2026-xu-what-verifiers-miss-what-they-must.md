# What Verifiers Miss and What They Must Tolerate in Sharded LLM Inference

> **Paper metadata**
>
> - **Authors:** Wenxin Xu, Taotao Wang, Weizhi Meng, Bin Cao, Xiaoxiao Wu
> - **Published:** 2026-12-23
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.38215v1`
> - **Source URL:** https://arxiv.org/abs/2612.38215v1
> - **Edition:** arxiv:2612.38215v1
> - **Ingest source:** `README/Papers/pdfs/2026-xu-what-verifiers-miss-what-they-must.pdf`
> - **PDF SHA-256:** `52f7bda2e8b160de51a6e0c92c22fce7db0922ff7abe871fcbf24cfa2c3cebbd`
> - **HTML SHA-256:** `7a34e2efd3f01e60f5f38ab5b730a35c2318cecf4ec5c5cfc4feaf81c094bfda`
> - **Evidence Digest:** `c59ea99c69d38a97a84d257300e16fc575848caba8b3428f1d44f2a64cd69cb1`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [DiFR: Inference Verification Despite Nondeterminism](./2025-karvonen-difr-inference-verification-despite-nondeterminism.md) — cited in references (arXiv:2511.20621)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

In pipeline-sharded LLM inference, a verifier can replay an untrusted provider’s segment, but even honest devices rarely produce identical activations, so the verifier must tolerate numerical differences. We identify two places where a provider can hide a harmful change: what the verifier does not measure and what it must tolerate. First, verification through low-dimensional linear projections leaves a blind subspace in which changes are invisible to any rule that compares the projections. A provider that knows the measured directions can exploit this blindness exactly. We show that even when coordinates are sampled only after the provider commits its output, sparse changes evade the check and harm the output on 232–258 of 260 prompts on Qwen3-8B. Second, comparing the full activation eliminates the blind subspace but must still accommodate numerical differences between honest devices. We derive a first-order bound that explains how computational precision determines the room these differences leave for harmful changes. We calibrate a harm threshold on honest logit differences. On Qwen3-8B, our attack passes the full check and exceeds this threshold on 209 of 260 prompts with both devices in BF16, but on none with both in FP32. Across all three models tested in FP32, the largest shift achieved by our joint attack remains below 1/60 of the threshold. These findings lead to Seam, an audit protocol in which providers compute in FP32 and commit to their outputs before requests are randomly selected for audit. For each selected request, the verifier replays every segment in FP32 from its recorded input and compares the full activation. A verifier cannot detect what it does not measure, and it cannot reject every difference it does measure.

## 1 Introduction

Idle laptops and gaming GPUs can share the computation needed to serve a large language model (LLM) even when the model weights exceed the GPU memory available on any one device [16, 44, 21]. For example, the collaborative inference projects Petals [3] and EXO [7] use _pipeline sharding_ to split an LLM into segments of consecutive layers. Each device runs its assigned segment and passes the resulting activation to the next device. Only the weights of that segment need to reside in dedicated GPU memory or in unified memory shared with the CPU. When the devices belong to different providers, however, a provider may use a cheaper model or a lower precision to save work [26], or alter the activation to influence which tokens the model generates [32]. The requester therefore needs a way to check that each provider ran its segment as specified.

$\mathbf{H}_{1}$

$\mathbf{H}_{2}$

Prompt

Provider $P_{1}$

Provider $P_{2}$

Provider $P_{3}$

Altered $\mathbf{H}_{3}$

Logit shift

**Blind subspace**

Altered residual

Honest residual

$\boldsymbol{\Delta}$

Same projection

Measured direction

**Honest drift**

BF16 accepts

FP32 rejects

Tolerance

Figure 1: Where a perturbation can hide in pipeline-sharded LLM inference (schematic). Provider $P_{3}$ alters $\mathbf{H}_{3}$ and shifts the output logits. The residual is the difference between the submitted and replayed activations. Above, a perturbation $\boldsymbol{\Delta}$ in the blind subspace leaves the projection unchanged. Below, greater honest drift (blue dots) widens the BF16 tolerance. The altered residual (diamond) lies inside the BF16 acceptance region and outside the FP32 region.

Checking cannot mean demanding identical activations, because even two honest devices running the same segment on the same input can disagree. Floating-point sums depend on the order of summation and on the precision [12, 15], and that order varies across hardware and libraries [38, 33]. We call the resulting numerical difference between honest devices _honest drift_. A verifier therefore replays the segment on its own hardware and allows the two activations to differ within a tolerance calibrated on honest runs of the device pair.

Because full activations are costly to store and send, some verifiers compare a compressed representation of each activation, called a _sketch_ [26, 19]. Recent work shows that perturbations comparable in size to honest drift can evade such checks and prevent the verifier from identifying a malicious provider [34]. To see whether a full comparison would prevent such an attack, we need to distinguish _what the verifier does not measure_ from _what it must tolerate_.

First, we show that a provider can hide a harmful change in the _blind subspace_ left by low-dimensional linear projections. In our experiments with Qwen3-8B [41], we project each token’s 4,096-dimensional activation onto four directions. By rank–nullity, this leaves at least 4,092 independent directions per token unmeasured. As the upper diagram of Figure 1 illustrates, a provider that knows the measured directions can perturb the activation within the blind subspace and shift the output logits without changing any projection. Even a nonlinear rule for comparing the projections then receives exactly the same values as on an honest run. To see how many output tokens change when a perturbation goes undetected, we compared 32-token continuations from honest and perturbed runs on Qwen3-0.6B. Among attacks that evaded the sketch checks, only 3–14% of token positions matched the honest continuation.

To hide the sampled coordinates from the provider, the verifier can draw the sample after the provider commits to the activation, as in VeriLLM [39]. The provider can no longer avoid the sampled coordinates with certainty, but changing only a few entries makes it likely that a small random sample will miss them all. We experimentally show that on Qwen3-8B, such sparse perturbations pass our coordinate check and harm the output on 232–258 of 260 prompts.

Second, we show that a provider can hide a harmful change within the tolerance for honest drift even when the verifier compares every entry of the activation. Such a _full check_ [42, 5] needs a wider tolerance when either device uses BF16. On Qwen3-8B, median honest drift between an Apple M4 and an NVIDIA RTX 3090 is about 0.0001% of the activation’s norm in FP32. Switching only the verifier to BF16 raises the median to 1.26%. The wider tolerance gives the provider more room to alter the activation without triggering an alarm, as the lower diagram of Figure 1 illustrates.

The tolerance alone, however, tells us little about whether the next token will change. We therefore measure how far an accepted perturbation shifts the output logits. We count a perturbation as harmful if the last-token logit shift exceeds the model’s _harm threshold_, the 95th percentile of shifts between honest runs at different precisions. On the same M4 and RTX 3090, our joint attack passed the full check and exceeded the threshold on 209 of 260 Qwen3-8B prompts with both devices in BF16 and on none with both in FP32. We also tested Gemma 4 E4B and Qwen3-0.6B. On each of the three models, the largest accepted logit shift we observed with this attack in FP32 was less than $1/60$ of the model’s harm threshold. This empirical finding concerns the size of the shift. Even a small shift can change the next token when the two leading logits are nearly equal.

These two findings lead us to propose Seam, an audit protocol for pipeline-sharded LLM inference. To leave no direction unmeasured, Seam compares the full activation at every segment boundary. To keep honest drift small, Seam requires FP32 for both execution and replay. Since replaying every request would largely duplicate the work of inference, Seam samples requests for audit and replays every segment of each selected request from its recorded input. Each replay starts from the input the provider actually received, so a failed check blames the provider that deviated, not one that computed correctly on corrupted input.

If providers knew in advance which requests would be audited, they could run the specified computation on those requests alone. Each provider therefore commits to the boundary activation by recording a Merkle root on a public ledger. Only after all providers have committed does Seam randomly select requests for audit. A provider whose segment fails the check loses its deposit, following the optimistic verification model [9, 4, 36, 18]. In our 8-bit EXO deployment of Qwen3-0.6B, the audit itself ran after the requester received the last output token, while recording the activations at every decode step added 8–11% to request latency.

We make three contributions, the first two of which are findings and the third a design that follows from them.

- •

_Blind subspaces._ We show that a linear sketch has a blind subspace in which every change is invisible, and that harmful sparse changes evade coordinate checks on 232–258 of 260 Qwen3-8B prompts even when the verifier samples after commitment (Sections 4 and 5).

- •

_Precision and tolerance._ We show that even a full check admits harmful changes when either device uses BF16 but none in our FP32 tests, and derive a first-order bound showing that the room for harmful changes scales with the tolerance (Section 6).

- •

_An audit protocol._ We turn these findings into Seam, a full-activation audit in FP32 that commits outputs before selecting requests and replays each segment from its own input; we evaluate it on three models and two GPU vendors and measure its recording cost (Sections 7 and 8).

## 2 Background

### 2.1 Splitting a Model Across Devices

A transformer language model is a stack of layers, each mapping one $D$-dimensional vector per token to another. Pipeline sharding assigns each device a contiguous segment of layers. Only the first device needs the input text, although the _boundary activations_ passed between devices can still reveal information about the input. Since an error can propagate through subsequent segments even when their providers compute correctly, the verifier must check each segment against the input its provider actually received.

### 2.2 Why Honest Devices Disagree

Two devices rarely produce identical activations for the same segment and input. Floating-point addition is not associative [12, 15], so the result of a dot product can depend on the order in which a kernel sums the terms. That order varies across GPU architectures, libraries, kernels, and even batch sizes [38, 33]. A deterministic, batch-invariant kernel on one platform [14] may still differ from another vendor’s kernel.

Precision determines how large each rounding error can be. FP32 retains 24 bits in the significand and BF16 only 8, so the relative error bounds for rounding to nearest in the normal range are about $6\times 10^{-8}$ and $4\times 10^{-3}$, respectively. BF16 halves the memory needed for weights, but coarser rounding can amplify honest drift across layers.

### 2.3 Checks With a Tolerance

Because honest devices can disagree, the verifier cannot demand exact equality when replaying a segment on trusted hardware. Instead, the verifier accepts if a statistic of the difference between the submitted and replayed activations stays within a tolerance. To limit false alarms, the verifier typically uses a high quantile of that statistic on honest runs of the device pair.

The verifier must also decide what to measure. On Qwen3-8B, a boundary activation already contains 65,536 entries for a 16-token prompt, and each decode step adds another row. To save storage and bandwidth, some systems compare _sketches_ of the activations. TOPLOC retains the largest entries [26], while Activation-DiFR projects each token’s activation onto a few random directions [19]. A full check used in peer-to-peer inference measures relative $\ell_{2}$ distance to an FP32 reference on canary queries [5]. TAO checks each operator for a single provider [42].

### 2.4 Commitments and Audits

If providers knew which requests would be audited, they could cheat on the rest. Each provider therefore commits to the output before learning the audit decision. A Merkle tree lets the provider publish one hash, the root, and later prove that any part revealed belongs to the committed output.

Optimistic verification systems such as Truebit [36] and Arbitrum [18] combine commitments with deposits. Only challenged executions require replay, and a failed check costs the provider the deposit. In Seam, deciding whether to penalize a provider therefore depends on how far two devices can disagree even when both compute honestly.

## 3 Setting and Threat Model

### 3.1 Pipeline Inference Across Providers

A requester wants the output of a language model on an input $x$. The model’s $L$ layers are split into $S$ contiguous segments, and segment $s\in\{1,\dots,S\}$ covers layers $[\ell_{s-1},\ell_{s})$, with $\ell_{0}=0$ and $\ell_{S}=L$. The first segment takes the embedded input $\mathbf{H}_{0}$. Each provider $P_{s}$ in turn receives $\mathbf{H}_{s-1}\in\mathbb{R}^{T\times D}$, computes the boundary activation $\mathbf{H}_{s}=f_{s}(\mathbf{H}_{s-1})$, and passes $\mathbf{H}_{s}$ to $P_{s+1}$ if $s<S$. The last boundary activation $\mathbf{H}_{S}$ determines the output logits from which the next token is chosen.

Here $T$ is the number of token positions and $D$ is the model’s hidden size. During prefill, each boundary activation has one row per input token. Each decode step appends one row to the same matrix, so we can describe the computation at a boundary in the same way in both phases. In our three-device deployment of Qwen3-8B ($L=36$, $D=4096$), for example, the segments cover layers $[0,12)$, $[12,24)$, and $[24,36)$. Each new token therefore adds a row of 4,096 entries at each of the three boundaries.

For a verifier to decide later whether a provider ran the assigned segment as specified, the parties must first agree on what the provider is to compute and how the verifier will check the result. Before any provider sees the input, the requester or a scheduler acting on the requester’s behalf publishes a _plan_ on a public, append-only _ledger_ $\mathcal{L}$. The plan fixes the segment boundaries, the provider responsible for each segment, the precision, the check and its tolerances, the audit probability, and each provider’s deposit. Who publishes the plan makes no difference to the security argument, provided the plan is fixed before execution begins. A scheduler failure can stall a request, but the scheduler has access only to the public plan.

The ledger also records hashes, deposits, audit decisions, and outcomes, while the boundary activations themselves remain off the ledger. When a request is audited, the _verifier_ replays each segment at the agreed precision from the input recorded for that segment. Since the verifier needs the weights and FP32 compute capacity for only one segment at a time, a requester who cannot fit the entire model in memory may still be able to verify the computation locally. The requester can also delegate replay to a trusted third party.

### 3.2 Honest Drift and Checks

For segment $s$, the provider and the verifier start from the same recorded input $\mathbf{H}_{s-1}$. Yet even if the provider is honest, the submitted activation $\mathbf{H}_{s}$ can differ from the verifier’s replay $\widehat{\mathbf{H}}_{s}=f_{s}(\mathbf{H}_{s-1})$. We call the difference $\mathbf{E}_{s}=\mathbf{H}_{s}-\widehat{\mathbf{H}}_{s}$ the _residual_ of segment $s$. If the provider adds a _perturbation_ to the honest output, the residual includes both the perturbation and the honest drift. The verifier observes only their sum. To express the size of the residual relative to the replayed activation, we use the _relative $\ell\_{2}$ norm_ $\|\mathbf{E}_{s}\|_{F}/\|\widehat{\mathbf{H}}_{s}\|_{F}$, taking the Euclidean norm over all entries of each matrix.

A verifier that rejected every nonzero residual would therefore reject honest computations as well. To decide how much disagreement to allow, we calibrate a _tolerance_ $\tau$ for a statistic $g$ of the residual on honest runs for the device pair. A check accepts when $g(\mathbf{E}_{s})\leq\tau$, and a check that uses several statistics accepts only if every statistic meets its tolerance. We distinguish two kinds of check according to how much of the residual the verifier measures.

A _sketch check_ reads the residual only through a small number $m$ of linear measurements,

$$
g(\mathbf{E}_{s})=\psi\bigl(\mathbf{A}\,\mathrm{vec}(\mathbf{E}_{s})\bigr),\qquad\mathbf{A}\in\mathbb{R}^{m\times TD},\;m\ll TD, \tag{1}
$$

where $\mathrm{vec}(\mathbf{E}_{s})\in\mathbb{R}^{TD}$ lists the entries of $\mathbf{E}_{s}$ as one vector and the $m$ rows of $\mathbf{A}$ are the measured directions. Writing the check as in Eq. (1) separates what the verifier measures from how the verifier uses those measurements. Only the first step has to be linear. The comparison rule $\psi$ can be any function of the measured values.

For a fixed replay, this formulation covers reading a few sampled coordinates, combining the sampled entries into one sign-weighted sum, and projecting each token row onto a few directions before comparing the projections by cosine similarity, as in Activation-DiFR [19]. TOPLOC [26] also retains only a few entries, but chooses which entries to retain from the activation itself. A fixed measurement matrix therefore cannot represent the selection step.

A _full check_ reads every entry of the residual. We use three statistics together because a change concentrated in one entry and a change spread over many entries can have the same overall norm. The relative $\ell_{2}$ norm measures the overall size of the residual, while the _scaled maximum entry_ picks out the largest absolute entry after scaling each channel by its honest spread. The third statistic, the _whitened energy_, measures how much energy remains in the residual after we whiten each channel using its variance on honest runs.

### 3.3 Adversary

An adversarial provider may send and commit to any activation in place of $f_{s}(\mathbf{H}_{s-1})$. We assume that the provider knows the model weights and the segment input $\mathbf{H}_{s-1}$. An informed provider also knows the verification rule, its calibrated parameters, and the tolerances. Whether that knowledge extends to the particular directions a sketch check will measure depends on when the verifier chooses them.

For a sketch check, a _draw_ determines which directions the verifier measures, for example which coordinates to sample. A provider may know exactly how the verifier draws the sample and still have to choose an activation before learning which coordinates the sample contains. We therefore distinguish three levels of knowledge. An _uninformed_ provider deviates without targeting the check, for example by silently using a lower precision to save work. A _draw-oblivious_ provider knows the sampling distribution but must commit to the boundary activation before the draw, whereas a _draw-aware_ provider knows the realized draw when choosing the activation. Our full check uses no random draw.

**Attack success.** A perturbation may escape detection yet have little effect on the output. For a given prompt, we compare the last-token logit vector $\mathbf{z}$ from an honest reference run with the corresponding vector $\mathbf{z}^{\prime}$ from a second run. We measure the relative shift $h(\mathbf{z},\mathbf{z}^{\prime})=\lVert\mathbf{z}^{\prime}-\mathbf{z}\rVert_{2}/\lVert\mathbf{z}\rVert_{2}$. For each of 200 calibration prompts, we compare two honest runs of the entire model. The reference run uses FP32 throughout. The second run uses mixed precision (BF16 and FP32) for Qwen3-8B and Gemma 4 E4B, and BF16 throughout for Qwen3-0.6B. We take the 95th percentile of the resulting shifts as the model’s _harm threshold_ $h_{0}$. We keep $h_{0}$ fixed across device pairs so that changing the precision does not change what we count as harm.

To evaluate an attack, we compare the logits before and after the perturbation. The attack succeeds on a prompt only if the verifier accepts the submitted activation (_evasion_) and the resulting shift exceeds $h_{0}$ (_harm_). The verifier uses the tolerances calibrated for the device pair to decide whether to accept the activation. We use $h_{0}$ only to assess harm.

Any subset of providers may collude, including all providers. We assume that the verifier is honest and independent of the providers. Suppose an upstream provider alters an activation but the downstream provider faithfully computes the assigned segment on that altered input. Replaying the downstream segment on the input an honest upstream provider would have produced could then implicate the wrong provider. To avoid attributing an upstream deviation to a downstream provider, the verifier replays each segment from its own recorded input.

Four matters are outside our scope. The first is the confidentiality of the input, because providers see the boundary activations. The second is the protection of the model weights. The third is Sybil resistance, meaning protection against one party posing as many providers, beyond the deposit that each provider locks. The fourth is availability: a provider that stops responding can stall a request. At audit time, a missing response counts as a failed check.

We assume a collision-resistant hash function and a ledger that stays available and append-only. We also assume audit randomness that no provider can predict before committing to the boundary activation.

## 4 What a Sketch Check Cannot See

A sketch check saves storage and communication because the verifier retains only $m$ linear measurements of a residual with $TD$ entries. What does the verifier give up in return? The directions orthogonal to the measured ones form the check’s _blind subspace_, and a perturbation in that subspace leaves the sketch exactly as it was before the perturbation. We first make this observation precise, then ask how large the blind subspace is on the three models we study and what a provider must know to place a perturbation in it.

### 4.1 The Blind Subspace

###### Proposition 1 .

_Let a check accept a residual $\mathbf{E}$ whenever $\psi(\mathbf{A}\,\mathrm{vec}(\mathbf{E}))\leq\tau$, with $\mathbf{A}\in\mathbb{R}^{m\times TD}$, any function $\psi$, and $\psi(\mathbf{0})\leq\tau$. Let $\mathcal{N}(\mathbf{A})=\{\mathbf{z}:\mathbf{A}\mathbf{z}=\mathbf{0}\}$ be the null space of $\mathbf{A}$, consisting of the vectors that all $m$ measurements read as zero. It is the blind subspace of the check. Then for every residual $\mathbf{E}*{0}$ the check accepts, it also accepts $\mathbf{E}*{0}+\boldsymbol{\Delta}$ for every $\boldsymbol{\Delta}$ with $\mathrm{vec}(\boldsymbol{\Delta})\in\mathcal{N}(\mathbf{A})$, whatever the size of $\boldsymbol{\Delta}$. The space of such $\boldsymbol{\Delta}$ has dimension at least $TD-m$._

###### Proof.

The proof is elementary linear algebra: $\mathbf{A}\,\mathrm{vec}(\mathbf{E}_{0}+\boldsymbol{\Delta})=\mathbf{A}\,\mathrm{vec}(\mathbf{E}_{0})+\mathbf{A}\,\mathrm{vec}(\boldsymbol{\Delta})=\mathbf{A}\,\mathrm{vec}(\mathbf{E}_{0})$, because $\mathrm{vec}(\boldsymbol{\Delta})\in\mathcal{N}(\mathbf{A})$. Thus $\psi$ receives the same input for $\mathbf{E}_{0}+\boldsymbol{\Delta}$ as for $\mathbf{E}_{0}$ and returns the same value. By the rank–nullity theorem, $\dim\mathcal{N}(\mathbf{A})=TD-\mathrm{rank}\,\mathbf{A}\geq TD-m$. ∎

The proof matters less than what it implies, and two implications are easy to miss. First, the verifier is free to choose a nonlinear comparison rule, but the choice of rule cannot recover information the sketch discarded. Suppose, for example, that the verifier compares projected token rows by cosine similarity and averages the cosine gap over all tokens. A perturbation in the blind subspace leaves every projected row unchanged, so the cosine gap for each token is exactly what it was before the perturbation. The same reasoning applies if the verifier combines several rules and raises an alarm whenever any one of them fails, provided all the rules operate on the same set of projected token rows.

Second, once the measured directions are fixed, the blindness is exact. If the verifier accepts an honest residual $\mathbf{E}_{0}$, the provider can add a perturbation in the blind subspace and increase its magnitude without changing the statistic at all. Any tolerance tight enough to reject the altered residual would also reject the original honest residual. To distinguish the two residuals, the verifier would need a measurement along which the perturbation has a nonzero component.

### 4.2 How Much Deployed Checks Read

To see what Proposition 1 means for a deployed check, we need to count how many measurements reach the comparison rule. A verifier that reads $q$ sampled coordinates and compares them individually has $m=q$. Our _coordinate check_ samples the same number of entries but combines them into one sign-weighted sum. The sum can reveal a coherent scale error, yet the verifier retains only one measurement, so $m=1$ however many entries went into it.

Projecting each token row onto $d$ directions, as Activation-DiFR does with a seeded random orthogonal matrix [19], gives $m=Td$. Computing a cosine gap on those projections leaves the projection null space intact. Combining different sketches, on the other hand, can add measurements. Even then, stacking the measurement matrices leaves a joint blind subspace of dimension at least $TD-\sum m$ when the verifier requires every check to pass.

TOPLOC [26] requires a separate argument because the activation itself determines which $k$ entries are largest. Since the positions the verifier reads can change with the activation, we cannot assign TOPLOC a fixed measurement matrix. For a given activation, however, TOPLOC still misses every perturbation that preserves the selected entries and their positions.

For a linear sketch with $m$ independent measurements, we can express the dimension of the blind subspace as a fraction of $TD$. This _blind fraction_ is $1-m/(TD)$. Our _combined sketch check_ uses a per-token projection with $d$ directions and one sign-weighted sum, giving $m=Td+1$ and a blind fraction of $1-(Td+1)/(TD)\approx 1-d/D$. Increasing the prompt length adds $d$ measurements for every $D$ new entries, so the fraction barely changes. Increasing the model width, on the other hand, adds entries to each row without adding any measurements when $d$ is fixed. At $d=4$, the blind fraction is 0.996 on Qwen3-0.6B ($D=1024$), 0.998 on Gemma 4 E4B ($D=2560$), and 0.999 on Qwen3-8B ($D=4096$). Of the three models, Qwen3-0.6B thus gives the defender the best coverage for the same number of projections per token.

### 4.3 What the Provider Must Know

The dimension of the blind subspace tells us how many independent directions the verifier misses. Whether a provider can deliberately choose one of those directions depends on what the protocol reveals before the provider commits to the activation. This is where the three levels of knowledge in Section 3.3 make a difference.

An uninformed provider has no particular reason to choose a perturbation in the blind subspace. Whether the verifier catches a deviation, such as a silent downgrade to a lower precision, depends on how the deviation affects the measured directions and how the verifier compares the measurements. In the experiments in Appendix A, for example, projection checks detect a substituted activation on every prompt. Yet the same checks detect a rescaling by 1.15 on at most 6% of prompts, since multiplying a vector by a positive factor preserves the direction on which cosine similarity depends.

A draw-aware provider knows $\mathbf{A}$ when choosing the activation and can therefore place a perturbation in $\mathcal{N}(\mathbf{A})$. A projection matrix fixed and published at deployment gives the provider this knowledge. Less obviously, so does a protocol that asks the provider to compute the sketch before committing to the activation. To compute the sketch, the provider must learn which directions to measure while still free to choose the activation. Keeping a fixed matrix secret helps only until the matrix leaks. Once a provider learns the matrix, the same blind subspace is available on every subsequent request checked with that matrix.

What if the verifier waits until the provider has committed before choosing the measurements? Under _commit-then-draw_, the provider commits to the full activation before the verifier draws $\mathbf{A}$. The provider is now draw-oblivious, but still knows how the verifier draws the measurements. For coordinate sampling, that knowledge alone tells the provider how likely a sparse perturbation is to go unseen.

Suppose the verifier samples $q$ of $N$ coordinates uniformly without replacement and the provider changes only $k$ coordinates. The probability that the verifier misses all $k$ is $\binom{N-k}{q}/\binom{N}{q}\approx(1-q/N)^{k}$, which is close to one when $qk\ll N$. The provider can thus make a miss likely without knowing a single sampled coordinate. The calculation applies only to coordinate sampling, and even there it leaves an empirical question open. Can a perturbation confined to so few coordinates still change the model’s output?

## 5 Reaching the Blind Subspace

Proposition 1 tells us which perturbations preserve a sketch. Whether those perturbations matter to the requester depends on what the model does with the altered activation. We test whether the provider can also shift the last-token logits beyond $h_{0}$, first with knowledge of the draw and then with knowledge of the coordinate sampling distribution alone.

**Experimental setup.** We split each model into three segments. Qwen3-0.6B has $D=1024$ and 28 layers, Qwen3-8B has $D=4096$ and 36 layers [41], and Gemma 4 E4B has $D=2560$. The devices are an Apple Mac mini M4 with 16 GiB of unified memory (MPS), an NVIDIA RTX 3090 with 24 GiB, and a shared NVIDIA RTX 6000D server GPU (RTX 6000). A _pair_ specifies the verifier’s device and precision first, followed by the provider’s. The verifier replays only the segment under test from its recorded input unless we explicitly report whole-model replay.

We synthesize all prompts from English templates and split them into two disjoint sets. The 200 calibration prompts fix each check’s tolerance from honest runs. The 520 evaluation prompts, which never enter calibration, measure false alarms on honest runs and the success of our attacks. Each experiment states how many of them it uses. Our harness injects perturbations at a boundary and runs the remaining computation on real hardware. Appendix B describes the prompts and model snapshots. In this section we perturb the last boundary, immediately before the output layer, so no subsequent segment can detect the perturbation.

**Sketch checks.** The coordinate check combines 64 sampled coordinates into one sign-weighted sum. The _projection check_ compares projections onto four random directions per token by the mean cosine gap (one minus cosine similarity, averaged over tokens). We fix the projection matrix and make it public. We also test the combined sketch check, which requires both statistics to pass. We calibrate the checks on honest heterogeneous runs using the interpolated 0.99 quantile in Appendix C. The measured false-alarm rates are 0.96%, 1.54%, and 0.96% for the coordinate, projection, and combined sketch checks, respectively.

Table 1: Draw-aware attacks against sketch checks on Qwen3-0.6B, last boundary, $\rho=0.01$. Each attack is defined by its strategy and the check it targets. The three detection columns give the share of attacked prompts that each check flags, at a nominal 1% false-alarm rate; bold marks rates no higher than twice the false-alarm rate. Harmful share and 32-token agreement are measured on the samples that evade.

|                   |            | Detected by |          |          | Harmful | 32-token  |
| ----------------- | ---------- | ----------- | -------- | -------- | ------- | --------- |
| Strategy          | Target     | Coord.      | Proj.    | Comb.    | share   | agreement |
| Null space        | Coordinate | **.010**    | .048     | .040     | .960    | .033      |
| Null space        | Projection | .038        | **.015** | .031     | .969    | .033      |
| Null space        | Both       | **.010**    | **.015** | **.010** | .990    | .033      |
| Tolerance hugging | Coordinate | **.008**    | .048     | .040     | .950    | .044      |
| Tolerance hugging | Projection | .037        | **.015** | .031     | .956    | .049      |
| Tolerance hugging | Both       | **.010**    | **.015** | **.010** | .879    | .144      |

### 5.1 A Provider That Knows the Draw

We test six attack families, formed by two strategies and three targets. A _null-space attack_ places the perturbation where the targeted measurements cannot see it, and a _tolerance-hugging attack_ scales it to just below the targeted tolerances. Each strategy targets the coordinate check, the projection check, or both. When a null-space attack targets both, the perturbation lies in the intersection of the two null spaces; we call this the _joint null-space attack_. We sweep the perturbation’s relative size $\rho=\|\boldsymbol{\Delta}\|_{F}/\|\mathbf{H}_{S}\|_{F}$ from 0.002 to 0.10. Table 1 reports the results on Qwen3-0.6B at $\rho=0.01$, with an M4 BF16 verifier and an RTX 6000 FP32 provider.

Each single-target attack passes its target about as often as an honest run does. The other check can still help, particularly at $\rho=0.05$, where the untargeted checks reach detection rates of 0.996 and 0.488. Once the provider accounts for both checks, however, detection stays near the false-alarm rate across the sweep. The joint null-space attack preserves both measurements even at $\rho=0.10$, whereas the tolerance-hugging attack must scale back the perturbation to an effective size of about $\rho=0.009$ to meet both tolerances. Every attack thus keeps the detection rate of its targeted checks near the false-alarm rate, yet 88–99% of the samples that evade shift the logits beyond $h_{0}$.

### 5.2 Effects on Logits and Generated Text

0

.05

.10

.15

.20

.25

Tolerance hugging, both

Tolerance hugging, projection

Tolerance hugging, coordinate

Null space, both

Null space, projection

Null space, coordinate

Harm threshold $h_{0}\approx 0.0233$

$0.184$

$0.231$

$0.234$

$0.240$

$0.240$

$0.239$

mean last-token logit shift of evading samples

Figure 2: Mean last-token logit shift among perturbations that evade the target check in Table 1. The dashed line marks $h_{0}$. Qwen3-0.6B, last boundary, $\rho=0.01$.

Most perturbations that evade the sketch checks shift the logits beyond $h_{0}$. To see by how much, we measured the mean shift among the perturbations that evaded each check. As Figure 2 shows, the means range from 0.184 to 0.240 on Qwen3-0.6B, about eight to ten times the model’s harm threshold of 0.0233.

We then used greedy decoding to compare the 32-token continuations generated with and without the perturbation. On Qwen3-0.6B only 3.3–14.4% of token positions match, and the ROUGE-L score [22], which measures the longest common subsequence of two texts (1 means identical), ranges from 0.250 to 0.340. On Qwen3-8B, 133 of the 139 evading samples change the 32-token output on the M4 / RTX 6000 pair. We did not decode Gemma 4 E4B.

### 5.3 A Provider That Does Not Know the Draw

Under commit-then-draw, the provider must choose the activation knowing only how the verifier samples coordinates. The draw-aware attacks of Section 5.1 serve as the reference: we ask how much of their success survives when the draw is hidden. We compare three strategies for choosing the activation under this uncertainty: guessing the draw once, optimizing against the whole sampling distribution, and perturbing only a few coordinates. All three run on Qwen3-0.6B, and the last also runs on Qwen3-8B.

The first strategy guesses the draw once and constructs a null-space attack for the guessed coordinates. Only the coordinate check, which samples 64 coordinates, depends on the draw, since the projection matrix is fixed and public, so we report that check alone. Compared with the draw-aware case, its detection rate rises by only $0.004$ at $\rho=0.002$ and $0.027$ at $\rho=0.01$, but by $0.158$ at $\rho=0.02$, $0.465$ at $\rho=0.05$, and $0.700$ at $\rho=0.10$. A single guess therefore suffices only for small perturbations.

To avoid relying on a single guess, the second strategy minimizes the expected detection over the sampling distribution. At each optimization step, the provider draws eight fresh coordinate sets, following the expectation-over-transformation approach [1]. At $\rho=0.01$, the combined sketch check raises 4 alarms on 520 prompts, within the range of honest runs (3 to 7 across five draw seeds, called salts), and the attack evades detection and causes harm on the other 516. We next fix the target logit shift instead and let the provider choose the perturbation size, up to $\rho=0.10$. For targets of 0.18 and 0.0466, the combined sketch check again stays within the honest range, with 2 and 5 alarms, and the attack succeeds on 518 and 515 prompts. Because the optimizer had not fully converged, the alarm counts are upper bounds and the success counts are lower bounds.

The third strategy exploits the miss probability of Section 4.3, that a random sample of coordinates misses a sparse perturbation. The provider first builds a perturbation on only $k=8$ or $64$ coordinates of the last token’s row, then projects it into the null space of the fixed public projection matrix. The provider is thus draw-oblivious for the coordinate check and draw-aware for the projection check, so we report the two checks separately. We do not tune the attack to any tolerance or to the full check. At every size $\rho\geq 0.005$ that we test, the attack evades the coordinate check and shifts the logits beyond $h_{0}$ on 232–258 of 260 prompts on Qwen3-8B, and the count for the combined sketch check is 233–258. On Qwen3-0.6B, the attack evades the combined sketch check and shifts the logits beyond $h_{0}$ on at least 375 of 520 prompts at every such setting on each of the three device pairs (368 for the least favorable of five salts). We did not test fresh projections drawn after commitment, which would make the provider draw-oblivious for the projection check as well.

Commit-then-draw thus helps against a provider who guesses the sampled coordinates, but only when the perturbation is large. The second and third strategies show that knowing the sampling distribution alone suffices to evade the sketch checks and shift the logits beyond $h_{0}$ with the same perturbation. Commit-then-draw is therefore necessary but not sufficient, as Section 4.3 argued.

## 6 What a Full Check Must Accept

Comparing every entry removes the blind subspace, but a change that the verifier does measure can still pass: the tolerance-hugging attack of Section 5.1 does this against the sketch checks. To see how much room remains under a full check, we begin with the residuals that the verifier must accept even when both devices compute honestly.

### 6.1 Honest Drift Depends on Precision

Figure 3 shows the relative $\ell_{2}$ norm of honest residuals at the last boundary. On Qwen3-8B, replaying the last segment on the M4 / RTX 3090 pair gives a median near 0.0001% with both devices in FP32, 1.26% in mixed precision (the two devices run at different precisions), and 0.52% with both in BF16. The median for Qwen3-0.6B in mixed precision is 3.55%. The precision gap also shows in individual entries. On the coordinates that the sparse perturbations of Section 5.3 touch, the scaled maximum entry tolerance is about 4,000–6,000 times wider for BF16 pairs than for FP32 pairs.

Even honest runs can exceed $h_{0}$. As Table 2 shows, on Qwen3-8B with the M4 and RTX 3090 the count rises from 0 of 520 honest runs in FP32 to 95 of 520 in BF16. A large logit shift alone therefore cannot establish that a provider deviated, which is why the verifier checks the boundary activation separately.

The verifier replays each segment from its recorded input, so the residuals above are the ones a full check must accept. Replaying the whole model from its input would add the differences accumulated in earlier segments: on Qwen3-8B the median relative $\ell_{2}$ norm is 0.97% in mixed precision and 2.1% in BF16, and on Qwen3-0.6B in mixed precision it is 2.03%. Appendix D reports the model-specific thresholds and further replay comparisons.

### 6.2 Setting the Tolerance

An honest provider can fail the full check on any of its three statistics, the relative $\ell_{2}$ norm, the scaled maximum entry, and the whitened energy, so the check raises an alarm when any one exceeds its tolerance, and we calibrate this combined decision rather than each statistic alone. Under our _split rule_, a pre-registered seed divides the 200 calibration prompts in half, so that no prompt both sets a tolerance and calibrates the decision. We fit per-channel scales and set the individual tolerances on the first 100 prompts, then calibrate the combined decision on the other 100. Under exchangeability between calibration and evaluation prompts, the expected false-alarm probability over the random split is at most $1/101$, although a single split can yield two to four times the nominal rate.

In our experiments, however, the fixed order in which we assigned prompts to the two halves gave them different topic distributions, so the guarantee above does not strictly apply, and we measure false alarms directly. At the last boundary, the full check raises 2, 3, and 0 alarms on 520 honest FP32 prompts for Qwen3-8B, Gemma 4 E4B, and Qwen3-0.6B, respectively, and 6 on the Qwen3-0.6B mixed-precision pair. Appendix C compares the split rule with two alternatives.

$10^{-6}$

$10^{-5}$

$10^{-4}$

$10^{-3}$

$10^{-2}$

$10^{-1}$

$0$

$0.5$

$1$

relative $\ell_{2}$ norm of the honest residual

fraction of prompts

8B FP32 (M4 / RTX 3090)

8B mixed (M4 / RTX 3090)

8B BF16 (M4 / RTX 3090)

8B BF16 (M4 / RTX 6000)

E4B BF16 (RTX 3090 / RTX 6000)

E4B BF16 (M4 / RTX 3090)

0.6B mixed (M4 / RTX 6000)

Figure 3: Honest residuals at the last boundary: empirical distribution of the relative $\ell_{2}$ norm over evaluation prompts (260 for Qwen3-8B and Gemma 4 E4B, 520 for Qwen3-0.6B). Triangles mark the tolerance of the relative $\ell_{2}$ check for each pair. Each pair lists the verifier first. Pairs that compute in FP32 on both sides sit four orders of magnitude below pairs with a BF16 side, and the tolerance follows the residuals.

Table 2: Honest prompts whose last-token logit shift exceeds the harm threshold $h_{0}$, out of 520 evaluation prompts. The verifier replays only the last segment from its recorded input. Verifier device and precision are listed first.

| Model       | Pair (verifier / provider)    | Above $h_{0}$ |
| ----------- | ----------------------------- | ------------- |
| Qwen3-8B    | M4 FP32 / RTX 3090 FP32       | 0             |
| Qwen3-8B    | M4 BF16 / RTX 3090 FP32       | 57            |
| Qwen3-8B    | M4 BF16 / RTX 3090 BF16       | 95            |
| Qwen3-8B    | M4 BF16 / RTX 6000 BF16       | 75            |
| Gemma 4 E4B | RTX 3090 BF16 / RTX 6000 BF16 | 4             |
| Gemma 4 E4B | M4 BF16 / RTX 3090 BF16       | 7             |
| Qwen3-0.6B  | M4 BF16 / RTX 6000 FP32       | 12            |

### 6.3 The Logit Gap Under a Full Check

The verifier constrains the total residual, which includes whatever drift the honest computation already produced. For a fixed input, let $\mathbf{H}$ be the replayed activation. If the provider adds $\boldsymbol{\Delta}$ to an honest activation $\mathbf{H}+\mathbf{E}_{0}$, the submitted activation is $\mathbf{H}+\mathbf{E}$, where $\mathbf{E}=\mathbf{E}_{0}+\boldsymbol{\Delta}$.

At the last position, the model assigns one logit to each token in the vocabulary, and greedy decoding picks the token with the largest logit. One way a change at the boundary can alter the next token is by letting the second-largest logit overtake the largest. At the replayed activation, let $\gamma$ be the second-largest logit minus the largest. It is negative while the largest stays on top. Let $\mathbf{u}$ be the gradient of $\gamma$ with respect to the boundary activation. To first order, adding a residual $\mathbf{E}$ raises $\gamma$ by $\mathbf{u}^{\top}\mathrm{vec}(\mathbf{E})$, so this inner product measures how far the residual closes the gap between the two logits. The _joint full-check attack_ maximizes this first-order objective subject to all three test statistics,

$$
\max_{\mathbf{E}}\;\mathbf{u}^{\top}\mathrm{vec}(\mathbf{E})\quad\text{s.t.}\quad g_{i}(\mathbf{E})\leq 0.99\,\tau_{i},\quad i=1,2,3, \tag{2}
$$

where $g_{1},g_{2},g_{3}$ are the relative $\ell_{2}$ norm, scaled maximum entry, and whitened energy, respectively. The factor 0.99 keeps each statistic 1% below its tolerance, so numerical error cannot get the attack rejected. The constraints are convex, so the optimum is global for the linearized logit gap. We also solve Eq. (2) with only one constraint at a time, to measure the effect of each statistic alone; Section 6.4 reports the results.

Every residual that passes the full check must also meet the relative $\ell_{2}$ constraint. Dropping the other two constraints can only enlarge the set of admissible residuals, so keeping just this one gives a closed-form upper bound that applies even to residuals the solver never finds.

###### Proposition 2 (Bound on logit gap closure).

_Let $\mathbf{H}$ be the replayed boundary activation, and let a full check accept a residual $\mathbf{E}$ only if its relative $\ell\_{2}$ norm $g\_{1}(\mathbf{E})=\lVert\mathbf{E}\rVert\_{F}/\lVert\mathbf{H}\rVert\_{F}$ is at most the tolerance $\tau\_{1}$, that is, $\lVert\mathbf{E}\rVert\_{F}\leq\tau\_{1}\lVert\mathbf{H}\rVert\_{F}$. Then every accepted residual satisfies, to first order,_

$$
\mathbf{u}^{\top}\mathrm{vec}(\mathbf{E})\;\leq\;\tau_{1}\,\lVert\mathbf{H}\rVert_{F}\,\lVert\mathbf{u}\rVert_{2}. \tag{3}
$$

_In particular, no accepted residual closes the gap between the two leading logits by more than $\tau\_{1}\lVert\mathbf{H}\rVert\_{F}\lVert\mathbf{u}\rVert\_{2}$, to first order._

Equation (3) follows from Cauchy–Schwarz. Of the three factors in the bound, the activation norm $\lVert\mathbf{H}\rVert_{F}$ sets the scale and the gradient norm $\lVert\mathbf{u}\rVert_{2}$ measures how sensitive the gap is to a change at that boundary, but neither depends on the verifier’s choices; only the tolerance $\tau_{1}$, calibrated on honest drift, depends on precision. The bound is linear in $\tau_{1}$: for the same activation and gradient, widening the tolerance by a given factor raises the bound by exactly that factor. Reading every entry therefore does not by itself keep the bound small; the width of the tolerance does. The bound is in logit units, and Section 6.4 compares the logit shift itself with $h_{0}$.

### 6.4 Headroom

Table 3: Headroom of the joint full-check attack under split-rule tolerances. The largest and median logit shifts are given as fractions of $h_{0}$ over prompts with a solution. The observed maximum bounds the attainable maximum from below.

| Model       | Pair (verifier / provider)    | Largest | Median | Solved    |
| ----------- | ----------------------------- | ------- | ------ | --------- |
| Qwen3-8B    | M4 FP32 / RTX 3090 FP32       | 0.0164  | 0.003  | 243 / 260 |
| Qwen3-8B    | M4 BF16 / RTX 3090 FP32       | 111.3   | 20.6   | 259 / 260 |
| Qwen3-8B    | M4 BF16 / RTX 3090 BF16       | 45.5    | 8.3    | 240 / 260 |
| Qwen3-8B    | M4 BF16 / RTX 6000 BF16       | 46.4    | 8.1    | 180 / 260 |
| Gemma 4 E4B | M4 FP32 / RTX 3090 FP32       | 0.0015  | 0.0009 | 259 / 260 |
| Gemma 4 E4B | RTX 3090 BF16 / RTX 6000 BF16 | 10.9    | 6.8    | 259 / 260 |
| Gemma 4 E4B | M4 BF16 / RTX 3090 BF16       | 8.3     | 4.9    | 256 / 260 |
| Qwen3-0.6B  | M4 FP32 / RTX 6000 FP32       | 0.0075  | 0.0034 | 517 / 520 |
| Qwen3-0.6B  | M4 BF16 / RTX 6000 FP32       | 65.0    | 27.0   | 456 / 520 |

8B

FP32

M4 /

3090

8B

mix

M4 /

3090

8B

BF16

M4 /

3090

8B

BF16

M4 /

6000

E4B

FP32

M4 /

3090

E4B

BF16

3090 /

6000

E4B

BF16

M4 /

3090

0.6B

FP32

M4 /

6000

0.6B

mix

M4 /

6000

0.001

0.01

0.1

1

10

100

harm threshold

headroom

Figure 4: Headroom of the joint full-check attack for each pair of Table 3, on a log scale. Dark markers: FP32 pairs; light markers: BF16 and mixed pairs. The hollow marker is the strongest single-statistic attack (Qwen3-8B FP32 only). Pairs use the M4, RTX 3090, and RTX 6000, verifier first.

The attack optimizes the gap $\gamma$, whereas we measure harm by the logit shift $h(\mathbf{z},\mathbf{z}^{\prime})$ across the vocabulary (Section 3.3). The gap depends only on the two leading entries of $\mathbf{z}$, so a small shift that moves them toward each other can reverse their order, while a large shift that moves all entries alike, or only low-ranked ones, can leave the order intact.

To see how large a shift the attack achieves, we solve Eq. (2) for each prompt. We inject each feasible solution at the last boundary and measure the resulting logit shift. For a given attack and device pair, we define _headroom_ as the largest observed shift divided by $h_{0}$. Algorithm 1 in Appendix D gives the procedure. A value above one establishes that a harmful perturbation passed. Since the attack optimizes the gap, a different residual that passes the same check could shift the logits further. The headroom we observe is therefore a lower bound on the largest ratio an attacker could attain.

Figure 4 compares headroom in FP32 and in BF16 or mixed precision, and Table 3 reports the values and solver coverage. For the joint full-check attack in FP32, headroom is $1/61$ on Qwen3-8B, $1/675$ on Gemma 4 E4B, and $1/134$ on Qwen3-0.6B. In BF16 or mixed precision, it ranges from 8 to 111. The same attack therefore stays far below the harm threshold in FP32 but far above it in the other precisions. On Qwen3-8B in FP32, the largest observed shift is $1.8\times 10^{-4}$, or $h_{0}/61$. Optimizing against a single statistic raises it to as much as $4.89\times 10^{-4}$, about $h_{0}/22$, but the resulting perturbation fails the full check, so the other two statistics do constrain the attack.

Because the attack optimizes the gap rather than the shift, the small observed headroom in FP32 might understate what a shift-based objective could reach. On Qwen3-8B we therefore evaluated the first-order approximation to the logit shift itself, separately from the gap objective in Proposition 2. At the attack solutions, the predicted and observed shifts agree to four digits. Using the relative $\ell_{2}$ constraint alone, the upper bound on the first-order logit shift across 260 prompts was about $h_{0}/29$. Dropping the other two constraints only loosens this bound, which nevertheless stays below the threshold. For the other two models our evidence is empirical.

## 7 From Findings to an Audit Protocol

**1**

**Plan**

**2**

**Execute and record**

**3**

**Audit decision**

**4**

**Audit (w.p. $p$)**

**5**

**Settle**

**Requester**

**Providers** $P_{s}$

(untrusted)

**Ledger** $\mathcal{L}$

**Verifier**

**Submit request** input $x$, plan

**Lock deposits** each $P_{s}$ locks $d$

**Plan** FP32, $\tau$, $p$, $d$, $\mathsf{Hash}(x)$

plan

$P_{1}$

FP32

$P_{2}$

FP32

$P_{3}$

FP32

$\mathbf{H}_{1}$

$\mathbf{H}_{2}$

**Answer** from $\mathbf{H}_{3}$

$\mathbf{H}_{0}$

**Merkle roots** $r_{1}$, $r_{2}$, $r_{3}$; $P_{s+1}$ checks $r_{s}$ before computing

activation

write to ledger $\mathcal{L}$

only if audited

then / triggers

_idle unless audited_

**Reveal $b$** audit iff $\mathsf{Hash}(b\|\mathit{id})<p$

**Open** each $P_{s}$ opens $\mathbf{H}_{s}$

**Replay and check each $s$** $\widehat{\mathbf{H}}_{s}=f_{s}(\mathbf{H}_{s-1})$ in FP32 full check on $\mathbf{H}_{s}-\widehat{\mathbf{H}}_{s}$

audited

vs. $r_{s}$

**Outcome**

**Fail $\Rightarrow$** lose $d$

Figure 5: One request through Seam with three providers. Columns show protocol steps and rows show participants. Each provider records a Merkle root after FP32 execution. The next provider verifies the root before computing. The audit value $b$ is revealed only after all commitments. On audit, the verifier replays each segment from the recorded input and applies the full check. A failed check costs the responsible provider the deposit.

Sections 4 to 6 found two places to hide: the blind subspace of a sketch, and the tolerance that a full check must allow for honest drift, whose width depends on precision. We design Seam to close the first and narrow the second: it checks every entry at every segment boundary, executes and replays in FP32, and audits only randomly selected requests.

### 7.1 Requirements

Seam has five requirements. The first two govern what the verifier can detect. The remaining three govern when to audit and how to attribute a deviation to a provider. Appendix E summarizes, for each requirement, what forces it and what fails without it.

1. **R1**

**Compare the full activation.** Linear sketches leave a blind subspace. Even sampling coordinates after commitment can miss harmful sparse perturbations. 2. **R2**

**Use FP32 on both sides.** Our measurements show that BF16 on either device can widen the tolerance enough to admit harmful perturbations. We require FP32 for both segment execution and replay. 3. **R3**

**Commit before the audit decision.** Otherwise, a provider can restrict deviations to requests that will escape audit. 4. **R4**

**Replay each segment from its recorded input.** Replaying only the last segment would treat an upstream perturbation as part of the input and leave the responsible provider unchecked. 5. **R5**

**Select audits independently of sketch checks.** A provider that evades a sketch check would also avoid any audit triggered solely by that check.

Both checks require replay, but the full check also requires storing and transferring $T\cdot D$ activation values. For a 16-token prompt on Qwen3-8B, one FP32 boundary activation occupies 256 KiB. Transferring that activation takes 48 ms over our Wi-Fi link and about 2 ms at 1 Gb/s. Replaying one segment takes 16.7 ms on an RTX 3090 (median). The audit probability controls how often the verifier pays both costs.

A sketch check can still help catch substituted activations on requests that would otherwise go unaudited. This optional layer requires replay on every request, though the verifier can process tokens in parallel during replay [26]. Passing a sketch check never exempts a request from random audit.

### 7.2 Protocol

Figure 5 illustrates the five steps of a request. The same commitment that fixes one provider’s output before the audit decision also authenticates the next provider’s input. This lets the verifier check the two segments independently.

**1) Plan.** The requester or scheduler writes the plan to the ledger $\mathcal{L}$, specifying FP32 for all untrusted segments and fixing the full check, tolerances, audit probability $p$, and deposit $d$. Each provider locks $d$ before receiving any input. The requester includes a hash of the input in the plan so the verifier can authenticate the input to the first segment.

**2) Execute and record.** Each provider $P_{s}$ computes $\mathbf{H}_{s}$ in FP32 and commits to $\mathbf{H}_{s}$ by recording its Merkle root $r_{s}$ on $\mathcal{L}$. Each leaf covers 32 values. For $s<S$, $P_{s}$ sends $\mathbf{H}_{s}$ to $P_{s+1}$. Before computing, $P_{s+1}$ checks the received activation against $r_{s}$. On a mismatch, $P_{s+1}$ stops and reports the discrepancy. By default, providers commit to each new row at every decode step, so an audit covers the entire generation. A prefill-only commitment suffices for tasks that return a single token, such as classification, but leaves subsequent decode steps unchecked.

**3) Audit decision.** After all roots appear on $\mathcal{L}$, the protocol reveals a random value $b$ that no provider could predict before commitment. Possible sources include the hash of a later ledger entry or a value previously committed by the requester in the plan. The verifier audits the request if $\mathsf{Hash}(b\,\|\,\mathit{id})$ falls below a fraction $p$ of the hash range, where $\mathit{id}$ identifies the request. The requester may also initiate an audit, and an alarm from the optional sketch check triggers one automatically. Both triggers supplement the random draw.

**4) Audit.** For an audited request, every provider opens its full boundary activation $\mathbf{H}_{s}$. The verifier checks each opening against $r_{s}$, replays $\widehat{\mathbf{H}}_{s}=f_{s}(\mathbf{H}_{s-1})$ in FP32 from the recorded input, and applies the full check to $\mathbf{E}_{s}=\mathbf{H}_{s}-\widehat{\mathbf{H}}_{s}$. Because each replay starts from a recorded input, the verifier can check segments in any order or distribute them across machines, and sequential replay needs only one segment in memory. By default, Seam audits all segments of a selected request. When $S\cdot p\leq 1$, the verifier can instead select a request with probability $S\cdot p$ and audit one uniformly chosen segment, which spreads the same replay budget over more requests: each provider still faces audit probability $p$ per request, and both policies average $S\cdot p$ segment replays per request.

**5) Settle.** A provider forfeits the deposit if the segment fails the full check or the provider fails to open a valid $\mathbf{H}_{s}$. The ledger records the outcome. Unaudited requests and requests that pass the audit settle without further action.

### 7.3 What Seam Guarantees

A deviation can go unchecked because the request escapes audit, or pass even when the audit runs. Table 4 reports outcomes conditional on the indicated check running. Knowledge of the draw matters only for the optional sketch check.

Table 4: Detection outcomes for audited requests. _Evades_ means some tested attack passed the check while exceeding the harm threshold; _No evasion found_ means none did. In the first row, _Partly_ means that sketches catch substituted but not rescaled activations, and _Mostly detected_ means that every tested precision downgrade is caught except one.

| Provider                                   | Sketch check                         | Full check, FP32                | Full check, BF16 or mixed |
| ------------------------------------------ | ------------------------------------ | ------------------------------- | ------------------------- |
| Uninformed (App. A)                        | Partly                               | Detected                        | Mostly detected           |
| Draw-oblivious                             | Evades the coordinate check (Sec. 5) | No evasion found                | Evades                    |
| Draw-aware                                 | Evades exactly (Sec. 5)              | No evasion found                | Evades                    |
| Tampers with a segment other than the last | Evades                               | No evasion found on Qwen3-8B    | Evades                    |
| Colluding providers                        | Evades                               | Each segment checked separately | Evades                    |

Under the default policy, suppose one provider alters an activation and all downstream providers compute faithfully. Since each replay starts from the recorded input, the downstream replays use the same altered activation. The verifier can therefore attribute an out-of-tolerance residual to the segment that produced it. Collusion leaves each segment subject to the same check, but the argument gives no bound on the cumulative effect of several perturbations that each stay within tolerance.

For a deviation that always fails an audit, a provider gaining $G$ per attempt expects to lose $p\,d$ in deposits. Cheating is unprofitable when $p\,d>G$. Raising the deposit also raises the cost of false alarms. An honest provider facing a false-alarm probability $\alpha$ per audited segment expects to lose $p\,\alpha\,d$ per request. Random audits cost the verifier $p$ full-model replays per request in expectation, with only one segment in memory at a time.

### 7.4 When FP32 Is Feasible

FP32 doubles the memory required for weights relative to BF16. What matters for R2, however, is whether each assigned segment fits in the device’s GPU memory in FP32. The three Qwen3-8B segments require 11.75, 9.26, and 11.75 GB of weights. Both the RTX 3090 and the 16 GiB M4 can hold any one segment, as detailed in Appendix F. Fitting the weights leaves little room on the M4. Running the third segment peaked at 12.3 GB against a recommended GPU limit of 12.7 GB. If a deployment must use BF16, the wider tolerance reduces protection against informed providers.

Specifying precision also lets the verifier catch a downgrade the requester could miss from the answer alone. On Qwen3-0.6B under an FP32 plan, all six downgrades to BF16, int8, and 4-bit precision on Apple and NVIDIA hardware were detected on all 520 prompts. With int8, the next token was unchanged on 489–495 prompts (Appendix A).

## 8 Evaluation

Sections 5 and 6 asked how far a perturbation can go, and headroom, being a maximum, can be large because of a single prompt. In this section, we count how often a harmful perturbation passes the full check over all prompts at each precision, then examine sparse changes, earlier segments, and decode steps, and finally measure the cost of recording and replay in a real EXO [7] pipeline.

### 8.1 Device Pairs and Reporting

To vary the precision of execution and replay independently of the hardware, we run Qwen3-8B with the RTX 3090 as provider and the M4 as verifier. Starting with both devices in BF16, we switch first the provider and then the verifier to FP32. We also test a second BF16 pair on Qwen3-8B and extend the comparison to Gemma 4 E4B and Qwen3-0.6B. For the FP32 pair on Qwen3-0.6B, the RTX 6000 output comes from an earlier run.

When the verifier changes the tolerances of the full check, an informed provider can adjust the perturbation accordingly. We therefore let the provider choose on each prompt between two variants of the joint full-check attack, one optimized for the split rule of Section 6.2 and one for the interpolated-quantile rule. The provider chooses the better variant using only locally available quantities. The solver leaves a 1% safety margin, and a BF16 provider rounds the perturbed activation to BF16 before commitment.

We computed the counts with and without the additional sketch check before choosing the full check alone as our primary measure, since Seam relies on the full check for audits. Both comparisons use the split rule, and the sketch check uses salt 0. Appendix C gives the results for other calibration rules, reporting conventions, and salts.

### 8.2 The Full Check Under Each Precision

Table 5 reports how often a perturbation passes the full check and shifts the logits beyond $h_{0}$. On Qwen3-8B with the RTX 3090 and M4 both in BF16, the joint full-check attack succeeds on 209 of 260 prompts. Switching the provider alone to FP32 still leaves the verifier replaying in BF16, and the count rises to 258. Only when the verifier also switches to FP32 does the count fall to zero.

The same pattern holds beyond this pair. Across the three models, the attack succeeds on more than half the prompts on every pair with BF16 on either device, including 152 of 260 on the second Qwen3-8B pair. On all three FP32 pairs the count remains zero under every rule we tested for calibrating the verification tolerances.

To interpret these zeros, it matters which of the two conditions failed. The FP32 verifier accepted the feasible perturbations, but none shifted the logits beyond $h_{0}$. Whether a smaller shift changes the next token also depends on how close the two leading logits are. On two of the 520 Qwen3-0.6B prompts, the gap was less than $10^{-3}$, and a shift below $1\%$ of $h_{0}$ sufficed to change the 32-token continuation. We generated these continuations in FP32 on an RTX 3090 standing in for the RTX 6000.

Table 5: Joint full-check attack at the last boundary. Counts require a last-token logit shift above $h_{0}$ and acceptance by the full check. The last column also requires acceptance by the sketch check at salt 0. We use the split rule and the better of two variants per prompt.

|             |                               | Evade and harm |           |
| ----------- | ----------------------------- | -------------- | --------- |
| Model       | Pair (verifier / provider)    | Full check     | + sketch  |
| Qwen3-8B    | M4 FP32 / RTX 3090 FP32       | **0 / 260**    | 0 / 260   |
| Qwen3-8B    | M4 BF16 / RTX 3090 FP32       | 258 / 260      | 181 / 260 |
| Qwen3-8B    | M4 BF16 / RTX 3090 BF16       | 209 / 260      | 177 / 260 |
| Qwen3-8B    | M4 BF16 / RTX 6000 BF16       | 152 / 260      | 128 / 260 |
| Gemma 4 E4B | M4 FP32 / RTX 3090 FP32       | **0 / 260**    | 0 / 260   |
| Gemma 4 E4B | RTX 3090 BF16 / RTX 6000 BF16 | 252 / 260      | 245 / 260 |
| Gemma 4 E4B | M4 BF16 / RTX 3090 BF16       | 246 / 260      | 246 / 260 |
| Qwen3-0.6B  | M4 FP32 / RTX 6000 FP32       | **0 / 520**    | 0 / 520   |
| Qwen3-0.6B  | M4 BF16 / RTX 6000 FP32       | 456 / 520      | 211 / 520 |

In BF16, even a small change in tolerance can reverse the verdict on many prompts. On Gemma 4 E4B with the M4 and RTX 3090 in BF16, the scaled maximum entry lies between 2.6007 and 2.6667 for 132 perturbations. Holding the perturbations fixed and switching from the interpolated-quantile rule to the order-statistic rule raises the count from 100 to 250 out of 260 for the full check alone and from 99 to 247 with the additional sketch check.

### 8.3 Sparse Perturbations

Concentrating a perturbation on a few coordinates helps it escape a random sample but can expose it to the full check, since a single large entry can raise an alarm. We therefore take the sparse perturbations of Section 5.3, constructed from $k=8$ or $64$ coordinates of the last token’s row, and vary their relative size $\rho$ without tuning the attack to the full check.

At every size $\rho\geq 0.005$ we tested, the coordinate check on Qwen3-8B lets harmful perturbations pass on 232–258 of 260 prompts, whereas the full check detects every perturbation on every device pair. At the smaller sizes we tested, from $\rho=0.0005$ to $0.003$, the full check still detects every perturbation in FP32. With BF16 on either device, however, the wider tolerance for the scaled maximum entry (Section 6.1) can admit a perturbation that shifts the logits beyond $h_{0}$.

For example, at $k=64$ and $\rho=0.001$ on Qwen3-8B, with both the M4 and RTX 3090 in BF16, the full check detects 41 of 260 perturbations. Of the 107 that shift the logits beyond $h_{0}$, 86 pass. At the same size and sparsity on the Qwen3-0.6B mixed pair, 209 of 520 perturbations pass and exceed $h_{0}$. Appendix G gives the full grid for Qwen3-0.6B.

### 8.4 Earlier Segments and Decode

At an earlier boundary the verifier still checks the residual locally, but the remaining segments can amplify or attenuate the effect of the perturbation on the logits. We therefore apply the joint full-check attack at the output of the second segment of Qwen3-8B, replay that segment from its recorded input, and measure the logit shift after the rest of the model runs. The attack succeeds on 195 of 260 prompts in BF16 and on none in FP32, where the largest shift is $h_{0}/67$.

Moving from prefill to decode changes what the verifier compares, since each decode step adds only one row to the activation. At the decode step we tested on Qwen3-0.6B, the joint full-check attack succeeds on 350 of 520 prompts in mixed precision and on none in FP32. We did not test decode on the two larger models.

### 8.5 Cost in a Real Deployment

The providers must record the activations before they know whether a request will be audited. We therefore distinguish the cost of recording, incurred on every request, from the cost of an audit, incurred only after the requester receives the last token.

We run EXO [7] with 8-bit MLX weights on two devices and on three (M4 $\rightarrow$ RTX 6000 $\rightarrow$ RTX 3090). After three warm-up requests per condition, we measure 30 requests, each generating 32 tokens at temperature zero. Table 6 reports the change in latency from the baseline in the same round.

Table 6: Timings for 32-token requests on Qwen3-0.6B in EXO, in ms. Recording costs are median differences from the baseline over 30 requests with 95% bootstrap intervals. Audit times exclude replay.

| Condition                          | Two devices            | Three devices        |
| ---------------------------------- | ---------------------- | -------------------- |
| Baseline request latency           | 851.6                  | 1,556.3              |
| Record once after prefill          | $-5.1$ [$-34.5$, 15.6] | 1.7 [$-18.8$, 43.7]  |
| Record at every decode step        | 92.0 [52.4, 121.6]     | 126.6 [100.9, 180.4] |
| relative to baseline               | +10.8%                 | +8.1%                |
| Full-check audit, excluding replay | 165.9                  | 165.5                |

Recording once after prefill adds no measurable latency on either pipeline, but covering the entire generation requires recording every decode step. On Qwen3-0.6B, doing so adds 92 ms (10.8%) on two devices and 127 ms (8.1%) on three. For the two supplementary splits of Qwen3-4B, recording every step adds 6.4% and 13.9% (Appendix H).

On an audited Qwen3-0.6B request, the verifier spends about 166 ms fetching the activation, reconstructing the Merkle root, and applying the full check, excluding replay. Across 1,188 requests, all 528 audits and coordinate challenges returned the expected verdict. The ledger accepted every record, and the first eight output tokens matched the baseline in every round.

Two features of the deployment limit what we can infer from these timings. A local log records roots, audit decisions, and outcomes, so the measurements exclude ledger replication and deposit transfers. Since we use quantized weights, the timings also leave open the cost of running the entire pipeline in FP32.

## 9 Discussion and Limitations

**Interpreting the attack counts.** A single success establishes that a harmful perturbation can pass the check on that prompt, whereas a failed search leaves open whether another perturbation could succeed. The BF16 and mixed-precision counts are therefore lower bounds, and the FP32 zeros depend on the attacks, device pairs, and harm thresholds we tested. A deployment adding a new pair should measure headroom on that pair and examine near ties if even one changed token matters.

**Where we introduce the perturbation.** To model the provider’s control over the submitted activation, our experimental harness replaces the activation at the checked boundary and runs the remaining layers on real hardware. We did not mount an attack through an unmodified runtime. The EXO experiments in Section 8.5 measure recording and auditing without adversarial injections.

**Who can verify a request.** A requester whose GPU cannot hold the whole model may still be able to verify a request locally. Since the verifier replays one segment at a time, only the largest segment needs to fit in GPU memory in FP32. Delegating replay requires trusting a third party, while replicating the verifier would require an honest majority and a rule for resolving disagreements near the tolerance.

**When a segment fits only in BF16.** An audit can still reveal a silent downgrade in precision. Under a BF16 plan, the verifier detects and attributes downgrades to int8 or 4-bit precision on every prompt in all but one configuration. For weight-only int8 on the M4, the verifier detects the downgrade on 347 of 520 prompts (Appendix A). A provider who deliberately chooses a perturbation to fit within the BF16 tolerance, however, can evade the same check. Deterministic and batch-invariant kernels can reduce honest drift on a single platform [14]. BF16 rounding and differences across vendors remain, and we have not measured how much these kernels narrow the tolerance across vendors.

**Input confidentiality.** Only the first provider and the verifier need the input text, so the requester can encrypt the prompt for those two parties. The difficulty is that each subsequent provider must receive a boundary activation to compute its segment, and the activation itself can reveal the prompt. Appendix I shows how much a provider can recover simply by applying the output head to the activation. Optimization-based inversion can recover prompts with high fidelity even from deeper layers and in the presence of perturbation defenses [31, 6, 24, 8].

**Scope.** Even if every activation agrees exactly with replay, the model can still give a wrong answer. Our attack experiments cover three models of up to 8B parameters from two families, one set of prompts generated from templates, and two GPU vendors. Section 7.4 considers device selection only insofar as each segment must fit in GPU memory in FP32. How a market should assign segments, set audit probabilities, and choose deposits remains open.

## 10 Related Work

**Collaborative inference.** In a trusted cluster, serving systems can optimize batching, memory use, and scheduling [43, 20, 28, 25] on the assumption that each device performs its assigned computation. Collaborative inference extends model serving to heterogeneous devices with limited resources [16, 44, 21, 3, 7], generally retaining this assumption. When the devices belong to independent providers, decentralized markets can record commitments and settle payments [40, 2, 23], but settlement still requires a way to tell whether a provider computed its segment faithfully.

**Compressed activation checks.** TOPLOC retains the largest activations to detect substitutions of the model, prompt, or precision [26], while Activation-DiFR compares random projections [19]. Shi et al. [34] study whether a provider can end generation early while evading TOPLOC, Activation-DiFR, TAO, or a statistical monitor. They limit perturbations to the 90th percentile of honest A100-to-H100 deviation. In BF16, TOPLOC accepts every attacked run on one model and about half on another. In 10 of 12 settings, none of the checks identifies the malicious provider. These results leave open how much of the failure would persist if the verifier compared every entry. By varying both what the verifier measures and the precision of execution and replay, we can separate the effect of the blind subspace from that of honest drift.

In exact arithmetic, compressed comparisons appear in Freivalds’ algorithm [10] and uncheatable computation [13]. For sharded inference, VeriLLM re-executes a shard in full and uses a verifiable random function to select entries for comparison after the provider commits [39]. This order prevents the provider from choosing entries known to be absent from the sample, but as Section 5.3 shows, a sparse perturbation can still escape the sample.

**Full and per-operator checks.** Cihangiroglu and Nocera compare each segment’s activations with an FP32 reference on canary queries using the relative $\ell_{2}$ norm [5]. Their evaluation simulates FP16 noise and leaves adaptive attacks untested. TAO verifies individual operators under numerical tolerances [42]. With unmodified FP32 kernels on several generations of NVIDIA GPUs, TAO reports near-zero success for adaptive attacks against a single provider. By varying precision on the same M4 and RTX 3090, we find that even a full comparison can admit harmful changes when either device uses BF16.

Interactive proofs, trusted execution, and zero-knowledge proofs offer stronger verification guarantees [11, 37, 35, 17, 29], with costs in proof generation, circuit size, or trusted hardware. With replay, the verifier repeats the computation on selected requests. How often the verifier does so determines the expected cost, while honest drift limits what the comparison can establish.

**Optimistic verification and audits.** Refereed games [9, 4] and optimistic rollups [36, 18, 27] motivate deferring verification while a deposit is at stake. The difficulty in applying this idea to sharded inference is that even an honest provider can lose a deposit if the verifier treats every disagreement as evidence of misconduct. In Seam, the parties therefore agree in advance on the precision of execution and replay, and the verifier calibrates the full check on honest runs.

## 11 Conclusion

We set out to understand how a provider can alter the output of a sharded LLM even when a verifier replays the provider’s segment and accepts the result. We first showed how a provider who knows the projection directions can perturb the activation within the blind subspace of a linear sketch, shifting the output logits while preserving every projection. When we instead sampled coordinates after the provider committed, we found that the sample could still miss sparse perturbations large enough to harm the output.

To see whether eliminating the blind subspace would suffice, we compared full activations while varying the precision of execution and replay. When either device used BF16, we could exploit the tolerance for honest drift to shift the logits beyond the harm threshold while passing the full check. The attack succeeded on more than half the prompts on every such pair we tested. When both devices used FP32, we found no such perturbation on any of the three models.

These findings led us to reconsider what the verifier should sample. In Seam, we require FP32 for execution and replay, and we select requests for audit at random after all providers have committed. By sampling entire requests, we can limit how often the verifier replays the model while still comparing every entry at every boundary of each audited request.

## References

[1] Anish Athalye, Logan Engstrom, Andrew Ilyas, and Kevin Kwok. Synthesizing robust adversarial examples. In _Proceedings of the 35th International Conference on Machine Learning_, volume 80 of _Proceedings of Machine Learning Research_, pages 284–293. PMLR, 2018.
[2] Gaurav Baranwal, Dinesh Kumar, and Deo Prakash Vidyarthi. Blockchain-based resource allocation in cloud and distributed edge computing: A survey. _Computer Communications_, 209:469–498, 2023.
[3] Alexander Borzunov, Dmitry Baranchuk, Tim Dettmers, Max Ryabinin, Younes Belkada, Artem Chumachenko, Pavel Samygin, and Colin Raffel. Petals: Collaborative inference and fine-tuning of large models. In _61st Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations)_, pages 558–568, 2023.
[4] Ran Canetti, Ben Riva, and Guy N. Rothblum. Practical delegation of computation using multiple servers. In _Proceedings of the 18th ACM Conference on Computer and Communications Security (CCS)_, pages 445–454, 2011.
[5] Mert Cihangiroglu and Antonino Nocera. Integrity of peer-to-peer distributed LLM inference under malicious nodes. arXiv preprint arXiv:2607.19490, 2026.
[6] Tian Dong, Yan Meng, Shaofeng Li, Guoxing Chen, Zhen Liu, and Haojin Zhu. Depth gives a false sense of privacy: LLM internal states inversion. In _Proceedings of the 34th USENIX Security Symposium_, 2025. arXiv:2507.16372.
[7] exo-explore. exo: Run frontier AI locally, 2025. Accessed June 18, 2025.
[8] Mingyuan Fan, Yu Liu, Fuyi Wang, and Cen Chen. What does the server see? understanding privacy leakage from large language models in split inference. arXiv preprint arXiv:2605.23158, 2026. In Proceedings of the ACM SIGSAC Conference on Computer and Communications Security (CCS), 2026.
[9] Uriel Feige and Joe Kilian. Making games short. In _Proceedings of the 29th Annual ACM Symposium on Theory of Computing (STOC)_, pages 506–516, 1997.
[10] Rūsiņš Freivalds. Probabilistic machines can use less running time. In _Information Processing 77: Proceedings of IFIP Congress_, pages 839–842. North-Holland, 1977.
[11] Zahra Ghodsi, Tianyu Gu, and Siddharth Garg. SafetyNets: Verifiable execution of deep neural networks on an untrusted cloud. In _Advances in Neural Information Processing Systems_, volume 30, 2017.
[12] David Goldberg. What every computer scientist should know about floating-point arithmetic. _ACM Computing Surveys_, 23(1):5–48, March 1991.
[13] Philippe Golle and Ilya Mironov. Uncheatable distributed computations. In _Topics in Cryptology — CT-RSA 2001_, volume 2020 of _Lecture Notes in Computer Science_, pages 425–440. Springer, 2001.
[14] Horace He and Thinking Machines Lab. Defeating nondeterminism in LLM inference. Thinking Machines Lab technical blog, 2025. Blog post, accessed 2026-08-09.
[15] Nicholas J. Higham. _Accuracy and Stability of Numerical Algorithms_. Society for Industrial and Applied Mathematics, Philadelphia, PA, USA, 2 edition, 2002.
[16] Yang Hu, Connor Imes, Xuanang Zhao, Souvik Kundu, Peter A Beerel, Stephen P Crago, and John Paul Walters. PipeEdge: Pipeline parallelism for large-scale model inference on heterogeneous edge devices. In _2022 25th Euromicro Conference on Digital System Design (DSD)_, pages 298–307, 2022.
[17] Dan Ivanov, Tristan Freiberg, Shirin Shahabi, Jonathan Gold, and Haruna Isah. DSperse: A framework for targeted verification in zero-knowledge machine learning, 2025.
[18] Harry Kalodner, Steven Goldfeder, Xiaoqi Chen, S. Matthew Weinberg, and Edward W. Felten. Arbitrum: Scalable, private smart contracts. In _Proceedings of the 27th USENIX Security Symposium_, pages 1353–1370, 2018.
[19] Adam Karvonen, Daniel Reuter, Roy Rinberg, Luke Marks, Adrià Garriga-Alonso, and Keri Warr. DiFR: Inference verification despite nondeterminism. arXiv preprint arXiv:2511.20621, 2025.
[20] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _29th Symposium on Operating Systems Principles_, pages 611–626, 2023.
[21] Zonghang Li, Wenjiao Feng, Mohsen Guizani, and Hongfang Yu. TPI-LLM: Serving 70B-scale LLMs efficiently on low-resource edge devices, 2024.
[22] Chin-Yew Lin. ROUGE: A package for automatic evaluation of summaries. In _Text Summarization Branches Out_, pages 74–81, Barcelona, Spain, 2004. Association for Computational Linguistics.
[23] Hongbo Liu, Jiannong Cao, Bo Yang, Dongbin Bai, Yinfeng Cao, Xiaoming Shen, Yinan Zhang, Jinwen Liang, Shan Jiang, and Mingjin Zhang. PolyLink: A blockchain-based decentralized edge AI platform for LLM inference. In _2025 IEEE International Conference on Blockchain_, pages 101–108, 2025.
[24] Xinjian Luo, Ting Yu, and Xiaokui Xiao. Prompt inference attack on distributed large language model inference frameworks. In _Proceedings of the ACM SIGSAC Conference on Computer and Communications Security (CCS)_, 2025. arXiv:2503.09291.
[25] Yixuan Mei, Yonghao Zhuang, Xupeng Miao, Juncheng Yang, Zhihao Jia, and Rashmi Vinayak. Helix: Serving large language models over heterogeneous GPUs and network via max-flow. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_, pages 586–602, 2025.
[26] Jack Min Ong, Matthew Di Ferrante, Aaron Pazdera, Ryan Garner, Sami Jaghouar, Manveer Basra, Max Ryabinin, and Johannes Hagemann. TOPLOC: A locality sensitive hashing scheme for trustless verifiable inference. In _Proceedings of the 42nd International Conference on Machine Learning_, volume 267 of _Proceedings of Machine Learning Research_, pages 47196–47211. PMLR, 2025.
[27] Optimism Collective. Fault dispute game specification, 2024. Accessed 2026-08-09.
[28] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. Splitwise: Efficient generative LLM inference using phase splitting. In _2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA)_, pages 118–132, 2024.
[29] Zhizhi Peng, Chonghe Zhao, Taotao Wang, Guofu Liao, Zibin Lin, Yifeng Liu, Bin Cao, Long Shi, Qing Yang, and Shengli Zhang. A survey of zero-knowledge proof based verifiable machine learning. _Artificial Intelligence Review_, April 2026.
[30] Prime Intellect Team. INTELLECT-2: A reasoning model trained through globally decentralized reinforcement learning, 2025.
[31] Wenjie Qu, Yuguang Zhou, Yongji Wu, Tingsong Xiao, Binhang Yuan, Yiming Li, and Jiaheng Zhang. Prompt inversion attack against collaborative inference of large language models. In _Proceedings of the IEEE Symposium on Security and Privacy (S&P)_, 2025. arXiv:2503.09022.
[32] Nina Rimsky, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, and Alexander Turner. Steering Llama 2 via contrastive activation addition. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 15504–15522, Bangkok, Thailand, 2024. Association for Computational Linguistics.
[33] Sanjif Shanmugavelu, Mathieu Taillefumier, Christopher Culver, Oscar Hernandez, Mark Coletti, and Ada Sedova. Impacts of floating-point non-associativity on reproducibility for HPC and deep learning applications, 2024. SC’24 Workshops (IEEE).
[34] Siu Wai Shi, Xiaochen Zhu, Xinjian Luo, Keke Huang, Bingxue Zhang, and Xiaofeng Gao. The blind spots of detection: Adversarial perturbation attacks against watchdogs in distributed LLM inference, 2026.
[35] Haochen Sun, Jason Li, and Hongyang Zhang. zkLLM: Zero-knowledge proofs for large language models. In _2024 ACM SIGSAC Conference on Computer and Communications Security_, pages 4405–4419, 2024.
[36] Jason Teutsch and Christian Reitwießner. A scalable verification solution for blockchains, 2019. TrueBit whitepaper, originally circulated 2017.
[37] Florian Tramèr and Dan Boneh. Slalom: Fast, verifiable, and private execution of neural networks in trusted hardware. In _International Conference on Learning Representations_, 2019.
[38] Oreste Villa, Daniel Chavarría-Miranda, Vidhya Gurumoorthi, Andrés Marquez, and Sriram Krishnamoorthy. Effects of floating-point non-associativity on numerical computations on massively multithreaded systems. In _Proceedings of the Cray User Group Conference (CUG)_, 2009.
[39] Kaiyan Wang, Zhixin Zhao, Xiao Song, Zheng Li, Lei Xia, Cheng Tong, Bin Shi, Wei Qu, Enze Yang, and Longbin Ai. VeriLLM: A lightweight framework for publicly verifiable decentralized inference, 2025.
[40] Zhipeng Wang, Rui Sun, Elizabeth Lui, Vatsal Shah, Xihan Xiong, Jiahao Sun, Davide Crapis, and William Knottenbelt. SoK: Decentralized AI (DeAI), 2024.
[41] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_, 2025.
[42] Jianzhu Yao, Hongxu Su, Taobo Liao, Zerui Cheng, Huan Zhang, Xuechao Wang, and Pramod Viswanath. TAO: Tolerance-aware optimistic verification for floating-point neural networks. In _Proceedings of the 21st European Conference on Computer Systems (EuroSys)_, pages 1515–1532. Association for Computing Machinery, 2026.
[43] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. Orca: A distributed serving system for transformer-based generative models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)_, pages 521–538, 2022.
[44] Xuanlei Zhao, Bin Jia, Haotian Zhou, Ziming Liu, Shenggan Cheng, and Yang You. HeteGen: Heterogeneous parallel inference for large language models on resource-constrained devices. In _Machine Learning and Systems_, volume 6, pages 162–172, 2024.

## Appendix A Uninformed Changes

A provider may lower the precision of a segment to save work without knowing how the verifier checks the result. If the next token stays the same, the requester may have little reason to suspect a downgrade. We therefore examined how often the verifier detects deviations by an uninformed provider, the first case in Table 4.

**Silent precision downgrades.** We split Qwen3-0.6B into three segments and let the first provider run at a lower precision than the plan specifies. The two downstream providers compute their segments faithfully on the activations they receive. We run the first segment in BF16, int8, and 4-bit precision on both the M4 and the RTX 6000, using Apple Metal on the M4 and bitsandbytes for int8 and 4-bit NF4 on the RTX 6000. The verifier replays each segment at the agreed precision and checks the full activation at each boundary on all 520 evaluation prompts.

These experiments preceded the split rule of Section 6.2. We used a single statistic at each boundary, the $\ell_{2}$ norm of the residual divided by the norm of the provider’s activation. In the main experiments we use the norm of the replayed activation in the denominator. We calibrated each boundary separately for a 1% false-alarm rate, so an honest request could raise an alarm at any of three boundaries. For either first provider, the verifier raised a false alarm on 16 of 520 honest requests under the FP32 plan and 10 of 520 under the BF16 plan. Table 7 reports the detection counts and false alarms for both plans.

Under the FP32 plan we detected every downgrade on every prompt. Under the BF16 plan we found one exception. When the M4 used weight-only int8, the verifier detected the downgrade on only 347 of 520 prompts. To understand why this configuration was harder to detect, we examined the first token’s row and found an entry close to 6000. Differences in BF16 rounding at this entry widened the tolerance by a factor of about 25. Checking the first row separately raised the detection count to 520. Since we chose this test after examining the results, the improvement needs confirmation on new prompts.

To see whether the requester could detect the same downgrade from the output alone, we compared the most likely next tokens. After a switch to int8, the next token remained unchanged on 489–495 of 520 prompts, close to the 500 prompts on which two honest BF16 devices agreed. We have not tested other weight-only methods such as GPTQ and AWQ.

**Substituted and rescaled outputs.** In an earlier experiment we asked whether a sketch check that detects a substituted activation would also detect a change in scale. On six device pairs with 200 prompts each, we substituted an activation from a different prompt, from a different segment, or from a run that skipped a layer. Projection checks comparing 4, 8, or 16 directions per token by cosine similarity detected every substitution. Depending on the device pair, coordinate checks detected 51–100% of substitutions when sampling 16 entries and 80–100% when sampling 64.

Multiplying the activation by 1.15 preserves the direction of every projection, so cosine similarity is insensitive to the rescaling. The projection checks detected at most 6% of these changes, even though the relative $\ell_{2}$ norm of the residual was 15%, about five times the 99th percentile of honest whole-model drift on Qwen3-0.6B in mixed precision (3.22%). The coordinate checks detected 22–100% of the changes with 16 entries and 82–100% with 64. The device pairs in this earlier experiment differ from those in Section 8.1, and we recorded no model outputs from which to assess harm.

Table 7: Silent downgrades by the first provider on Qwen3-0.6B. Each count is out of 520 prompts. A dash marks a precision allowed by the plan. In the last row the two counts correspond to an honest first provider on the RTX 6000 and the M4, respectively.

| First provider runs           | Plan: FP32 | Plan: BF16 |
| ----------------------------- | ---------- | ---------- |
| RTX 6000, BF16                | 520        | –          |
| M4, BF16                      | 520        | –          |
| RTX 6000, int8 (bitsandbytes) | 520        | 520        |
| RTX 6000, 4-bit NF4           | 520        | 520        |
| M4, int8 (Metal)              | 520        | 347        |
| M4, 4-bit (Metal)             | 520        | 520        |
| Honest false alarms           | 16 / 16    | 10 / 10    |

## Appendix B Experimental Setup and Reproducibility

**Models and prompts.** We used snapshots `c1899de2` of Qwen3-0.6B and `b968826d` of Qwen3-8B. The SHA-256 digest of the Qwen3-0.6B weights begins with `f47f7117`. We did not record the upstream snapshot for Gemma 4 E4B, so we identify the weights of its third segment by the SHA-256 prefix `a72c6cd4`.

We generated English technical prompts from templates covering 24 topics in four families, with 10 task prefixes and 10 answer templates. For each model, we used 200 prompts for calibration and 520 for evaluation. The generator enumerated the combinations in a fixed order and assigned the earliest ones to calibration. As a result, one topic family accounts for only 14 of the 200 calibration prompts but 155 of the 520 evaluation prompts. The evaluation prompts therefore need not be exchangeable with those used for calibration.

For the attacks on Qwen3-8B we used 260 evaluation prompts, drawing 200 with seed 20261110 and another 60 with seed 20261121. We used no public dataset, personal data, or restricted data, and we sent no prompts to third-party inference services.

**Attacks.** Our experimental harness injects each perturbation at the boundary under test and runs the remaining layers and the output head on the verifier’s device. We compute the relative logit shift in float64. For the joint full-check attack, we solve Eq. (2) without further tuning, leaving a 1% margin on each tolerance. A BF16 provider rounds the continuous solution to BF16 once. Since the solver does not account for rounding, the submitted activation can fail the check even when the continuous solution satisfies all three constraints. The counts therefore describe what our solver achieved and place no upper bound on what another attack could achieve.

**Blind fraction.** To determine whether the measurements in the combined sketch check of Section 5 are linearly independent, we stack the measurement vectors as the rows of $\mathbf{A}\in\mathbb{R}^{m\times TD}$ and compute the rank numerically. On each model the rank equals the number of rows $m=Td+1$, so the blind subspace has dimension $TD-m$. For a 12-token prompt on Qwen3-0.6B, the blind fraction is 0.99601. The corresponding fractions are 0.998413 for a 16-token prompt on Gemma 4 E4B and 0.999007 for a 15-token prompt on Qwen3-8B.

**Deployment.** We ran EXO [7] with the original 8-bit MLX weights and grouped 32 activation values into each Merkle leaf. For each condition we ran three warm-up rounds and 30 measured rounds, generating 32 tokens per request at temperature zero. To account for variation across rounds, we subtracted the baseline latency in each round before taking the median. We obtained 95% bootstrap intervals from 10,000 resamples with seed 20261120. Changing the resampling scheme moved some endpoints by as much as 29 ms, so we interpret the intervals only to the nearest millisecond.

**Reproducing the measurements.** Given the recorded activations, we can recompute the attack results and thresholds without specialized hardware. Recording the activations again requires the devices, backends, and precisions used in Section 8.1. The latency measurements also depend on the machines running the pipeline.

## Appendix C Calibration and Attack Counts

Changing a tolerance can affect an attack count in two ways. The verifier may reach a different decision on the same activation, and a provider who knows the new tolerance may submit a different activation. We first describe how we calibrate the verifier on honest runs and then separate these two effects in the attack results.

**Calibrating the check.** The _interpolated-quantile rule_ estimates the 0.99 quantile by linear interpolation among the 200 calibration values, close to the 198th value in sorted order. Although this rule uses all 200 prompts, it gives no finite-sample guarantee. The _order-statistic rule_ instead takes the 199th value. For a single statistic with no fitted parameters, such as the relative $\ell_{2}$ norm, an exchangeable test prompt then raises a false alarm with probability at most $2/201$. The bound does not extend to the union of three tests or to a combined sketch check whose weights were fitted on the same prompts.

To calibrate the decision that the verifier actually makes, we use the _split rule_ of Section 6.2. A pre-registered seed divides the calibration prompts into two groups of 100. We fit the per-channel scales and individual tolerances on the first group, then calibrate the combined decision on the second. Under exchangeability, the expected false-alarm probability is at most $1/101$. Since the calibration and evaluation prompts differ in topic mix (Appendix B), we also measure false alarms directly.

Table 8: False alarms on 520 honest Qwen3-0.6B prompts with a BF16 verifier and an FP32 provider. The five counts for the combined sketch check correspond to salts 0 through 4.

| Rule                | Full check | Combined sketch, salts 0–4 |
| ------------------- | ---------- | -------------------------- |
| Order stat. (199th) | 14         | 3, 6, 4, 6, 7              |
| Split ($100+100$)   | 6          | 8, 9, 10, 9, 27            |

Table 9: Joint full-check attack at the last boundary. Counts require acceptance by both checks at salt 0 and a logit shift above $h_{0}$, out of 260 prompts per pair (520 for Qwen3-0.6B). A BF16 provider rounds the solution before submitting it. For the pairs shown, the last column reproduces the results with the additional sketch check in Table 5.

|             |                               | Interp.  | Order statistic |        | Split      |        | Better of two |       |
| ----------- | ----------------------------- | -------- | --------------- | ------ | ---------- | ------ | ------------- | ----- |
| Model       | Pair (verifier / provider)    | quantile | non-adapt.      | adapt. | non-adapt. | adapt. | order stat.   | split |
| Qwen3-8B    | M4 FP32 / RTX 3090 FP32       | 0        | 0               | 0      | 0          | 0      | 0             | **0** |
| Qwen3-8B    | M4 BF16 / RTX 3090 FP32       | 129      | 129             | 130    | 3          | 181    | 130           | 181   |
| Qwen3-8B    | M4 BF16 / RTX 3090 BF16       | 196      | 209             | 197    | 155        | 155    | 211           | 177   |
| Qwen3-8B    | M4 BF16 / RTX 6000 BF16       | 139      | 152             | 122    | 47         | 124    | 143           | 128   |
| Gemma 4 E4B | RTX 3090 BF16 / RTX 6000 BF16 | 188      | 247             | 176    | 246        | 23     | 249           | 245   |
| Gemma 4 E4B | M4 BF16 / RTX 3090 BF16       | 99       | 247             | 196    | 244        | 55     | 249           | 246   |
| Qwen3-0.6B  | M4 BF16 / RTX 6000 FP32       | 234      | 235             | 233    | 165        | 211    | 233           | 211   |

Table 10: The same attacks as in Table 9, with only the full check applied. For the pairs shown, the last column reproduces the full-check results in Table 5.

|             |                               | Interp.  | Order statistic |        | Split      |        | Better of two |       |
| ----------- | ----------------------------- | -------- | --------------- | ------ | ---------- | ------ | ------------- | ----- |
| Model       | Pair (verifier / provider)    | quantile | non-adapt.      | adapt. | non-adapt. | adapt. | order stat.   | split |
| Qwen3-8B    | M4 FP32 / RTX 3090 FP32       | 0        | 0               | 0      | 0          | 0      | 0             | **0** |
| Qwen3-8B    | M4 BF16 / RTX 3090 FP32       | 225      | 225             | 228    | 3          | 258    | 228           | 258   |
| Qwen3-8B    | M4 BF16 / RTX 3090 BF16       | 220      | 232             | 218    | 175        | 185    | 233           | 209   |
| Qwen3-8B    | M4 BF16 / RTX 6000 BF16       | 159      | 174             | 151    | 54         | 148    | 174           | 152   |
| Gemma 4 E4B | RTX 3090 BF16 / RTX 6000 BF16 | 191      | 252             | 179    | 252        | 24     | 254           | 252   |
| Gemma 4 E4B | M4 BF16 / RTX 3090 BF16       | 100      | 250             | 197    | 244        | 55     | 250           | 246   |
| Qwen3-0.6B  | M4 BF16 / RTX 6000 FP32       | 454      | 454             | 455    | 299        | 456    | 455           | 456   |

Table 8 shows how often the verifier raises an alarm on 520 honest prompts on the mixed-precision Qwen3-0.6B pair. Moving from the order-statistic rule to the split rule reduces the number of alarms from 14 to 6 for the full check. For the combined sketch check, however, the split rule yields 8 to 10 alarms for four of the five salts and 27 for the fifth. An expected false-alarm bound under exchangeability would not guarantee the same rate for each calibration draw.

**Combining the sketch statistics.** An unusually low false-alarm count can also be misleading. When we combined the coordinate and projection statistics by rank on the Qwen3-0.6B FP32 pair with a fixed sampling seed, the split rule set the threshold at the largest possible combined rank score. Since the verifier raises an alarm only when the score exceeds the threshold, no input could trigger an alarm. We therefore divide each statistic by its individual tolerance and calibrate the maximum of the two ratios. This score can exceed the largest value seen during calibration.

**Counting successful attacks.** To isolate the effect of changing the verifier’s decision, we first keep the perturbations optimized for the interpolated-quantile rule and evaluate them under each new rule. This gives the _non-adaptive_ count. For the _adaptive_ count we let the provider optimize the perturbation again under the new rule. Finally, for the _better-of-two_ count in Table 5, the provider chooses between the original and re-optimized variants on each prompt using only locally available quantities.

In both comparisons we require the last-token logit shift to exceed $h_{0}$. Table 9 reports how often the perturbation also passes both the full check and the combined sketch check at salt 0. Table 10 reports the corresponding counts when the verifier applies only the full check, so the choice of salt no longer affects the result.

**Why re-optimizing can lower the count.** On Gemma 4 E4B with the RTX 3090 and RTX 6000 in BF16, the split rule gives a particularly striking result. Of 260 prompts, 252 count as successes against the full check when the provider keeps the original perturbations, but only 24 do when the provider re-optimizes. To understand the drop, we examined the continuous solutions before the provider rounded them to BF16. Of the 259 solutions that satisfied all three constraints, 235 exceeded at least one tolerance after rounding. The lower count therefore reflects the way our solver handles rounding.

To separate the effect of rounding from that of the threshold rule, we also evaluated the continuous solutions without BF16 rounding, retaining the additional sketch check at salt 0. On Qwen3-8B the adaptive counts under the order-statistic and split rules were 214 and 203 for the M4 / RTX 3090 pair and 150 and 148 for the M4 / RTX 6000 pair. On Gemma 4 E4B the corresponding counts were 248 and 235 for the RTX 3090 / RTX 6000 pair and 248 and 256 for the M4 / RTX 3090 pair. Under the interpolated-quantile rule the counts for the same four pairs were 217, 156, 251, and 249, respectively.

Even without BF16 rounding, re-optimizing for the full check can make a perturbation easier for the additional sketch check to detect. The joint attack constrains the three full-check statistics, leaving the sketch statistics unconstrained. With the split rule and the additional sketch check, the count varies across salts from 91 to 181 on the Qwen3-8B mixed pair and from 79 to 255 on the Qwen3-0.6B mixed pair. On the Qwen3-8B FP32 pair, the count stays at zero across all rules, counting conventions, and salts. Across feasible submissions, no full-check statistic exceeded 0.9934 times its tolerance.

## Appendix D Honest Drift and the Harm Threshold

**Calibrating the harm threshold.** For each model we used an honest FP32 run on the RTX 6000 as the reference $\mathbf{z}$ in Section 3.3. For Qwen3-8B and Gemma 4 E4B we compared this reference with a three-device pipeline in which the M4 and RTX 3090 ran their segments in BF16 and the RTX 6000 ran the last segment in FP32. The resulting thresholds were $0.010984$ for Qwen3-8B and $0.021438$ for Gemma 4 E4B. For Qwen3-0.6B we compared the FP32 reference with an honest BF16 run of the entire model on the M4, obtaining $h_{0}=0.023303$.

For Qwen3-8B and Gemma 4 E4B, we evaluated the output head in float64, including Gemma’s final soft-capping operation. For Qwen3-0.6B we converted the two logit vectors to float64 before computing their relative distance. Since all device pairs for a given model share one threshold, the fraction of honest runs above $h_{0}$ can vary from pair to pair, as Table 2 shows.

**Where replay begins.** When we replay the last segment from its recorded input, the provider and verifier start from the same activation. When we replay the entire model from the prompt, differences introduced in earlier segments can propagate to the last boundary. We measured this effect on 200 Qwen3-8B evaluation prompts. The number of prompts on which honest whole-model runs differed by more than $h_{0}$ rose from 0 in FP32 to 4 in mixed precision and 50 in BF16.

On Qwen3-0.6B in mixed precision, switching from last-segment to whole-model replay raised the number of honest shifts above $h_{0}$ from 12 to 32 out of 520. We then examined how much room the wider tolerance left for the joint full-check attack. Using the interpolated-quantile rule of Appendix C and requiring both the full check and the combined sketch check at salt 0 to accept, we found that the number of successful attacks rose from 234 to 329 of 520 prompts.

Table 11: Why Seam uses each requirement. The first two rows summarize experimental results. The remaining rows describe what a provider could do if the protocol omitted the requirement.

| Requirement                                     | Motivation                                                                             | Consequence of omitting the requirement                                                                                                                                                                                                        | Evidence          |
| ----------------------------------------------- | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- |
| R1 Compare the full activation                  | A linear sketch can leave changes unmeasured (Section 4).                              | On Qwen3-0.6B, detection rates for the draw-aware null-space attacks in Table 1 range from 1.0% to 4.0%. Even with sampling after commitment, harmful sparse changes pass the coordinate check on 232–258 of 260 Qwen3-8B prompts (Section 5). | Measured          |
| R2 Use FP32 on both sides                       | Honest drift sets the tolerance needed for a full check (Section 6).                   | With BF16 on either device, harmful perturbations pass the full check on at least 152 of 260 prompts on Qwen3-8B and at least 246 of 260 on Gemma 4 E4B. With both devices in FP32 the count is zero on both models.                           | Measured          |
| R3 Commit before the audit decision             | The provider must commit without knowing which requests will be audited (Section 7.1). | A provider who learns the audit decision in time can restrict deviations to requests that will escape audit.                                                                                                                                   | Protocol argument |
| R4 Replay each segment from its recorded input  | A downstream provider can compute faithfully on an altered input (Section 7.1).        | Replaying only the last segment can leave an upstream deviation unchecked. Replaying from a different input can also implicate an honest downstream provider.                                                                                  | Protocol argument |
| R5 Select audits independently of sketch checks | A harmful perturbation can pass a sketch check (Section 5).                            | If a sketch alarm is the only trigger for an audit, a provider who evades the sketch check also avoids the full check.                                                                                                                         | Protocol argument |

**What a small logit shift can change.** To see whether the effect of whole-model replay persisted in FP32, we ran Qwen3-0.6B on the RTX 6000 and replayed the entire model on the M4, both in FP32. In this experiment we used $h_{0}$ rounded to $0.0233$. The largest shift we obtained was $2.4\times 10^{-4}$, 43 times the largest honest FP32 shift but only about $1/99$ of $h_{0}$. Consequently, none of the 520 prompts met our success criterion. Had we set the harm threshold at $10^{-4}$, the same experiment would have yielded 301 successes.

On 501 prompts the verifier accepted the perturbation. On two of these, all 32 tokens of the continuation changed, even though the two honest FP32 runs agreed on the top token on all 520 prompts. On both prompts the two leading logits differed by about $4\times 10^{-4}$, compared with a median gap of 0.48. A shift far below $h_{0}$ was enough to reverse their order.

**FP32 replay of the last segment.** We observed a similar distinction when we replayed only the last segment. On the FP32 pairs in Table 5, the joint full-check attack succeeded on 0 of 260 prompts on Gemma 4 E4B and 0 of 520 on Qwen3-0.6B. The largest shifts were $h_{0}/675$ on Gemma 4 E4B (M4 / RTX 3090) and $h_{0}/134$ on Qwen3-0.6B (M4 / RTX 6000).

On Qwen3-0.6B, two of the 520 prompts again yielded different 32-token continuations, with a gap below $10^{-3}$ between the two leading logits in each case. We generated these continuations in FP32 on an RTX 3090 standing in for the RTX 6000. On Qwen3-8B we observed no change in the 32-token continuation on any of 260 attacked prompts or between the two honest FP32 runs on any of 520 prompts.

**Measuring headroom.** Algorithm 1 shows how we compute the headroom of Section 6.4 for one model and device pair. We use the first-order approximation to choose the residual, then inject the residual at the last boundary and compute the resulting logits. Each solved prompt contributes one observed shift relative to $h_{0}$, from which we obtain the maximum and median.

**Algorithm 1** Headroom of the joint full-check attack for one model and device pair.

1: evaluation prompts $\mathcal{P}$, tolerances $\tau_{1},\tau_{2},\tau_{3}$, harm threshold $h_{0}$

2: headroom, median ratio, number of solved prompts

3: Initialize $R$ as an empty list

4: **for all** prompts $x\in\mathcal{P}$ **do**

5:   Replay the last segment to obtain the verifier’s activation $\mathbf{H}$; the provider’s honest activation is $\mathbf{H}+\mathbf{E}_{0}$, with last-token logits $\mathbf{z}$

6: $\mathbf{u}\leftarrow$ gradient of the gap $\gamma$ with respect to the boundary activation

7:   Solve Eq. (2) for entries of $\mathbf{E}$ with nonzero gradient, using the $0.99\,\tau_{i}$ limits in the equation. Keep the honest residual elsewhere and include it in all three statistics.

8: **if** no $\mathbf{E}$ meets the budgets **then**

9: **continue** $\triangleright$ prompt is unsolved

10: **end** **if**

11:   Inject $\mathbf{H}+\mathbf{E}$ at the last boundary and compute the last-token logits $\mathbf{z}^{\prime}$ with the output head in float64

12:   Append $\lVert\mathbf{z}^{\prime}-\mathbf{z}\rVert_{2}\,/\,(\lVert\mathbf{z}\rVert_{2}\,h_{0})$ to $R$

13: **end** **for**

14: **return** $\max R$, $\operatorname{median}R$, $\lvert R\rvert$

## Appendix E Why Each Requirement Is Needed

In Section 7.1 we derived five requirements for Seam. Table 11 distinguishes the two that follow from the measurements in Sections 4 through 6 from the three that follow from the order of events in an audit. The distinction matters in particular for R4. In Section 8.4 we tested whether replaying an earlier segment from its recorded input detects a perturbation at that boundary. We did not measure how often the verifier would misattribute a deviation if it used a different input, or how often colluding providers could evade detection.

## Appendix F Memory per Segment

Table 12: Weight memory for Qwen3-8B. The two entries in each device column indicate whether the weights fit in FP32 and BF16, respectively.

| Segment | Layers | FP32     | BF16     | M4        | RTX 3090  |
| ------- | ------ | -------- | -------- | --------- | --------- |
| 1       | 0–11   | 11.75 GB | 5.88 GB  | yes / yes | yes / yes |
| 2       | 12–23  | 9.26 GB  | 4.63 GB  | yes / yes | yes / yes |
| 3       | 24–35  | 11.75 GB | 5.88 GB  | yes / yes | yes / yes |
| Whole   | 0–35   | 32.76 GB | 16.38 GB | no / no   | no / yes  |

Table 13: Sparse perturbations at the last boundary of Qwen3-0.6B. For each choice of $k$ and $\rho$, we count the prompts out of 520 on which the perturbation passes the full check and shifts the logits beyond $h_{0}$.

| Pair and replay     | $k$   | 0.0005 | 0.001 | 0.0015 | 0.002 | 0.0025 | 0.003 | $\geq$0.005 |
| ------------------- | ----- | ------ | ----- | ------ | ----- | ------ | ----- | ----------- |
| Mixed, last segment | 8     | 4      | 26    | 20     | 3     | 1      | 0     | 0           |
| Mixed, last segment | 64    | 5      | 209   | 201    | 40    | 2      | 0     | 0           |
| Mixed, whole model  | 64    | 4      | 209   | 332    | 398   | 370    | 233   | 0           |
| FP32, whole model   | 8, 64 | 0      | 0     | 0      | 0     | 0      | 0     | 0           |

For a requester who replays one segment at a time, the relevant memory requirement is the peak use of a single segment. Table 12 gives the weight memory for each segment of Qwen3-8B and for the entire model. Both the M4 and the RTX 3090 can hold the weights of any one segment in FP32, although neither can hold the entire model in FP32. Of the two devices, only the RTX 3090 can hold the entire model in BF16.

To see how much memory remains once computation begins, we also measured peak usage. The M4 has 16 GiB (17.2 GB) of unified memory, of which the MPS backend recommends using at most 12.7 GB for the GPU. Running the third segment in FP32 already used 12.3 GB at its peak. On the RTX 3090, which has 24 GiB (25.8 GB), the highest usage we observed was 22.3 GB during decoding with a BF16 prefix and an FP32 third segment in the same process. Each RTX 6000 on the shared server has 89.8 GB, but the amount available to us varied with other users’ workloads.

## Appendix G Sparse Perturbations by Size

A sparse perturbation must be large enough to shift the logits beyond $h_{0}$, yet small enough to stay within the tolerance for the scaled maximum entry. To see where both conditions hold, we varied the size of the perturbation from Section 8.3 at the last boundary. We chose $k=8$ or $64$ coordinates in the last token’s row and measured the relative size $\rho$ against the entire boundary activation. After the first round of experiments, we pre-registered a finer grid below $\rho=0.005$ before running the additional experiments. We used a single construction throughout, without tuning it to the full check.

Table 13 reports the results on Qwen3-0.6B. In mixed precision the range of successful perturbations depends on where replay begins. For example, at $k=64$ and $\rho=0.003$, no perturbation both passed the full check and exceeded $h_{0}$ when we replayed only the last segment. With whole-model replay, the greater honest drift widened the tolerance, and the count rose to 233 of 520. In FP32 the full check detected every sparse perturbation we tested.

Table 14: Latency in EXO for 32-token requests, in ms. We report baseline latency, median changes in request latency over 30 rounds with 95% bootstrap intervals, and processing times at the verifier. Audit times exclude replay. The Qwen3-4B columns give the number of layers in each segment.

|                                           | Qwen3-0.6B, two devices | Qwen3-0.6B, three devices | Qwen3-4B, 1/3/32       | Qwen3-4B, 12/12/12      |
| ----------------------------------------- | ----------------------- | ------------------------- | ---------------------- | ----------------------- |
| Baseline request latency                  | 851.6                   | 1,556.3                   | 1,657.9                | 2,149.4                 |
| Record once after prefill                 | $-5.1$ [$-34.5$, 15.6]  | 1.7 [$-18.8$, 43.7]       | $-3.4$ [$-34.9$, 80.0] | $-17.1$ [$-51.6$, 78.8] |
| Record at every decode step               | 92.0 [52.4, 121.6]      | 126.6 [100.9, 180.4]      | 230.0 [161.0, 258.0]   | 137.6 [93.2, 246.2]     |
| relative to baseline                      | +10.8%                  | +8.1%                     | +13.9%                 | +6.4%                   |
| Coordinate challenge, 64 values (request) | 25.2 [$-18.1$, 46.3]    | 0.0 [$-28.3$, 32.9]       | 29.3 [$-18.6$, 59.6]   | 32.4 [$-21.9$, 95.8]    |
| Full-check audit (request)                | 8.6 [$-24.7$, 43.3]     | $-30.2$ [$-65.8$, 35.3]   | 20.3 [$-5.0$, 51.3]    | 22.8 [$-32.0$, 70.1]    |
| Coordinate challenge (verifier time)      | 52.4                    | 56.0                      | 16.9                   | 16.8                    |
| Full-check audit (verifier time)          | 165.9                   | 165.5                     | 58.1                   | 56.1                    |

On Qwen3-8B we ran the same grid on all four device pairs. Of the 24 combinations of device pair, $k$, and $\rho$ with $\rho\leq 0.0015$, 16 yielded at least one harmful perturbation that passed the full check. On the FP32 pair, the verifier detected every perturbation on all 260 prompts at every setting.

To separate the effect on the logits from the verdict of the verifier, consider only the harmful perturbations at $k=64$ and $\rho=0.001$. With both devices in BF16, 10 of 104 harmful perturbations passed on the M4 / RTX 6000 pair and 86 of 107 passed on the M4 / RTX 3090 pair. On the mixed pair, 13 of 104 passed, compared with none of 104 on the FP32 pair.

At every size $\rho\geq 0.005$ we tested, the full check detected every perturbation across all pairs. Yet on Qwen3-8B the same construction evaded the coordinate check and exceeded $h_{0}$ on 232–258 of 260 prompts. The projection check misses the change because the construction places it in the null space of the fixed public matrix. The corresponding counts for the combined sketch check were 233–258 on Qwen3-8B and at least 375 of 520 on each of the three Qwen3-0.6B pairs. Even for the least favorable of five salts, the Qwen3-0.6B count was at least 368.

## Appendix H Deployment Costs in EXO

A challenge or audit takes time at the verifier even when the requester sees no delay. To distinguish these costs, we timed each operation from both perspectives. Table 14 extends the measurements in Table 6 to include a coordinate challenge and two additional ways of splitting Qwen3-4B across devices. The rows marked “request” give the change in latency up to the last output token. Since challenges and audits begin only after the requester receives that token, we would expect little change in request latency. All eight bootstrap intervals for these rows include zero.

**Time at the verifier.** The verifier’s processing time excludes replay and is 7–22 ms shorter than the round trip measured at the first device. Across all four configurations, every one of the 528 challenges and audits returned the expected verdict. Over the same link, the verifier took about one third as long on Qwen3-4B as on Qwen3-0.6B. We have not identified the cause of this difference, so the timings do not establish how verifier time scales with model size.

**Comparing the pipelines.** We used the two-device Qwen3-0.6B pipeline as our primary configuration. Baseline latency was 705 ms higher on the three-device pipeline, but both the participating devices and the assignment of layers changed. We therefore cannot attribute the increase to the extra device alone. In an earlier run on the M4 without a network, recording once after prefill added 1.9 ms and recording every decode step added 37.5 ms.

The two Qwen3-4B configurations differed in layer allocation, the boundary we checked, and the time of day. We ran each configuration once, and the intervals for recording at every decode step overlap too much to rank the splits. Although no process outside our runs used the GPUs, three rounds of the 12/12/12 split coincided with spikes in CPU use by system processes on the M4. Excluding those rounds raises the estimated change in request latency for a coordinate challenge from 32.4 to 58.2 ms. We retain all rounds in the table.

Table 15: Prompt recovery from Qwen3-0.6B boundary activations on 200 prompts. Each gap is the difference in word overlap between matching and mismatched prompts, with a 95% block-bootstrap interval.

|                                | Boundary 1        | Boundary 2        | Boundary 3        |
| ------------------------------ | ----------------- | ----------------- | ----------------- |
| Gap, all words                 | $-0.0061$         | $+0.0064$         | $+0.0291$         |
| 95% interval                   | $[-.0084,-.0035]$ | $[+.0011,+.0119]$ | $[+.0203,+.0379]$ |
| Gap, content words             | $0.0000$          | $+0.0021$         | $+0.0416$         |
| 95% interval                   | $[0,0]$           | $[0,+.0049]$      | $[+.0319,+.0518]$ |
| Prompts, $\geq 1$ content word | 0 / 200           | 3 / 200           | 69 / 200          |
| Content-token recovery         | 0.0%              | 0.2%              | 4.5%              |

## Appendix I What Activations Reveal to Providers

Even if the requester sends the prompt only to the first provider and the verifier, later providers receive activations computed from that prompt. To estimate how much a provider can recover without training a separate model, we applied the output head of Qwen3-0.6B directly to the activation at each of the three boundaries. We used this procedure, known as a logit lens, on a separate set of 200 held-out prompts from an earlier three-segment configuration. We stored the activations in FP32 and ran the output head on a CPU in FP32.

Some words in the decoded text could match the prompt simply because they occur in many prompts. We therefore measured word overlap twice, first with the prompt that produced the activation and then with a mismatched prompt. Table 15 reports the difference between these scores for all words and for content words alone, with 95% block-bootstrap intervals.

At the first boundary the logit lens recovered no content words. At the second it recovered at least one content word from 3 of 200 prompts, and at the last boundary the count rose to 69. Even at the last boundary, however, the recovered words accounted for only 4.5% of all content tokens. Excluding 23 near-function words and 11 words from the prompt templates reduced the fraction to about 2.5%.

These fractions give a lower bound on what a provider can learn. A low recovery rate with the model’s own output head offers little assurance about what a provider could recover by optimizing over candidate prompts. Prior work has recovered prompts with high fidelity from deep layers and even in the presence of perturbation defenses [31, 6, 24, 8].

## Appendix J Ethical Considerations

Our experiments involved no human subjects. We used public or synthetic prompts and conducted the attacks in our own experimental setup, with the verifier and the inference pipeline under our control. We did not introduce an adversarial provider into a third-party deployment or direct attacks at services operated by others.

The blind subspace arises from a choice that several published verifiers make about which measurements to compare. For example, TOPLOC was used to validate rollouts in the INTELLECT-2 training run [30]. In Section 4.2 we analyze which changes TOPLOC’s comparison can miss. We did not attack TOPLOC or the training run. Shi et al. [34] have already studied attacks on TOPLOC and Activation-DiFR that keep perturbations within the range of honest drift.

We report the two sources of verification failure separately because each calls for a different change in the verifier. Operators can examine which changes leave their measurements unchanged and then measure how much honest drift their devices introduce at the agreed precision. Our experiments show how comparing full activations and using FP32 for both execution and replay address these two concerns.
