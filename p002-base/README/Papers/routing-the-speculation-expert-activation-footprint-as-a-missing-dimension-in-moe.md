# Routing the Speculation: Expert-Activation Footprint as a Missing Dimension in MoE Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Farhoud Jafari Kaleibar, Amr M. Zaki, Honggeun Ji, Marin Litoiu
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-19
> - **Identifier:** arXiv:2612.32635v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.32635v1)
> - **Ingest source:** `README/Papers/pdfs/routing-the-speculation-expert-activation-footprint-as-a-missing-dimension-in-moe-speculative-decodi.pdf` ([PDF](https://arxiv.org/pdf/2612.32635))
> - **Source SHA-256:** `c9d8466a41bc2a396640831a1a983de8796869a55035784284bcf82c7ec91002`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding](./making-every-verified-token-count-adaptive-verification-for-moe-speculative-decoding.md) — Count the union of activated experts when widening a batch or tree.
- [Utility-Driven Speculative Decoding for Mixture-of-Experts](./utility-driven-speculative-decoding-for-mixture-of-experts.md) — Count the union of activated experts when widening a batch or tree.

---

# Routing the Speculation: Expert-Activation Footprint as a Missing Dimension in MoE Speculative Decoding

Farhoud Jafari Kaleibar, York University, Toronto, Canada

Amr M. Zaki, York University, Toronto, Canada

Honggeun Ji, York University, Toronto, Canada

Marin Litoiu, York University, Toronto, Canada

## Abstract

Speculative decoding accelerates LLM inference by verifying a tree of draft tokens in one target forward pass, and every serving system that sizes that tree relies on a cost model for verification. For dense models this cost is accurately linear in the number of draft tokens; we show it _breaks_ for Mixture-of-Experts (MoE) targets, where verify cost is governed by the tree’s _expert-activation footprint_—how many distinct experts its tokens route to—because the grouped expert GEMM pays for every activated expert, not per token. A token-count model therefore mis-prices width and mis-ranks tree shapes under load. Measuring the footprint directly inside a production stack (SGLang), a single footprint term lifts within-operating-point cost-model $R^2$ from 0.78 to 0.92 and collapses the fitted width cost by a median of 76%; the footprint is itself load-dependent through verify-batch coalescing. A cost-model-driven tree-shape picker, evaluated across multiple MoE targets and hardware against static and adaptive baselines (including the stack’s built-in adaptive speculation), improves goodput under load by up to 2× over a static default and 63% over an architecture-blind budget, while doing no harm where hardware leaves no headroom. We validate the effect on three MoE targets spanning ∼7× in activated-expert count, recovering the fit to $R^2 \approx 0.90\text{–}0.95$ on all three.

### ACM Reference Format

Farhoud Jafari Kaleibar, Amr M. Zaki, Honggeun Ji, and Marin Litoiu. 2026. Routing the Speculation: Expert-Activation Footprint as a Missing Dimension in MoE Speculative Decoding. In . ACM,

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org. _Conference’17, Washington, DC, USA_

© 2026 Copyright held by the owner/author(s). Publication rights licensed to ACM.

ACM ISBN 978-x-xxxx-xxxx-x/YYYY/MM

https://doi.org/10.1145/nnnnnnn.nnnnnnn

New York, NY, USA, 15 pages. https://doi.org/10.1145/nnnnnnn.nnnnnnn

## 1 Introduction

Large language models (LLMs) have become the backbone of a broad range of applications, from conversational assistants and code generation to search, summarization, and agentic workflows [1, 19]. To serve these computationally demanding workloads efficiently at scale, Mixture-of-Experts (MoE) architectures have emerged as the dominant design choice, decoupling total parameter capacity from per-token compute by activating only a sparse subset of experts for any given token [21, 34]. Independently, _speculative decoding_ has become the standard latency-reduction technique in production serving [14]; a cheap draft model proposes a tree of candidate continuations, and the target verifies the whole tree in a single forward pass, accepting the longest correct prefix [16]. Every serving system that uses speculation must decide the _shape_ of that draft tree—its depth $D$ (speculative steps) and width $W$ (candidates per position)—and increasingly does so adaptively, per request or per load level [6, 15–17]. Each of these decisions rests on a _cost model_ for the verification pass: how expensive is it to verify a tree of a given shape?

Choosing the draft-tree shape is not a one-time tuning decision but a multi-parameter trade-off with no fixed answer [10, 32]. A deeper or wider tree raises the expected number of tokens accepted per verification step, but also raises the cost of that step; the balance that maximizes useful throughput depends on the depth $D$ and width $W$ of the tree together, on the serving operating point—batch size $B$ and arrival rate $\lambda$—and on the target model’s architecture. Existing tree-based speculative decoders make this choice in different ways—fixed multi-branch trees [2, 20], hardware-aware tree sizing [6], and context-adaptive dynamic trees driven by draft confidence [15, 16]—but each allocates within a budget expressed in tokens, and load-aware speculative serving likewise adapts the token budget to the number of active requests [17]. The same tree shape that is optimal at light load can be far from optimal under contention, and a shape tuned for one model need not transfer to another.

A serving system therefore cannot rely on a fixed tree or a hand-tuned heuristic; it needs a cost model that captures how verification cost varies with tree shape and operating point, so that the throughput-maximizing configuration can be identified for a given serving regime. The accuracy of that cost model determines the quality of every such decision—which is precisely where MoE targets create a problem. For dense targets, that cost model is well understood and simple [11, 18]; the verify pass is one batched forward over all draft tokens, so its cost is essentially linear in token count. The entire literature on adaptive tree construction inherits this assumption—tree “budgets” are expressed in tokens, and optimality proofs assume per-token cost is uniform.

**This paper’s thesis is that the token-count cost model is wrong for MoE targets, in a way that systematically mis-guides tree-shaping decisions.** In an MoE layer each token routes to top-k of $N$ experts, and the grouped/fused expert GEMM that implements the layer pays for every distinct expert that _any_ token in the batch touches [30, 31]—the cost tracks the set of activated experts and their load balance, not the raw token count. Two draft trees with identical token counts can therefore have very different verify costs. Crucially, **widening** a draft tree adds divergent sibling candidates that tend to route to _different_ experts, inflating the footprint fast; **deepening** it extends an already-committed path whose tokens route similarly. A token-count model is blind to this asymmetry, so it under-prices width and, under load, can lead a configuration policy to select trees that the MoE cannot serve efficiently.

We investigate four research questions:

- **RQ1 (measurement & mechanism).** Can the true expert-activation footprint of a draft tree—over the full verify batch, including rejected candidates—be observed inside a CUDA-graph-based serving stack, and does it explain the MoE width-cost anomaly?

- **RQ2 (characterization).** Is the footprint a property of tree shape alone or of serving load, through what mechanism, and is it stable enough to model?

- **RQ3 (systems impact).** Does selecting the draft-tree shape from the corrected cost model improve goodput under load beyond existing static and adaptive baselines?

- **RQ4 (generalization).** How well does the proposed expert-aware cost model generalize to previously unseen serving operating points, including larger batch sizes and different arrival rates?

### Contributions

1. **A quantitative diagnosis** (RQ1) showing that the affine token-count cost model, adequate for a dense target of the same model family ($R^2 = 0.91$), leaves ∼22% of the verify-cost variance unexplained on an MoE target ($R^2 = 0.78$), while an interaction term recovers only part of this residual without providing a physical mechanism.

2. **A new empirical verify-cost model for MoE-based LLMs** (RQ1) that augments token-count cost with the tree’s expert-activation footprint, enabled by a CUDA-graph-safe technique that measures the routing of the full rejected-inclusive verify batch.

3. **A characterization of the footprint against load and batch size** (RQ2), showing it is driven by arrival rate through verify-batch coalescing and is nearly invariant to the batch cap at fixed rate, saturating toward the expert ceiling.

4. **A profiling-guided, cost-model-driven tree shape picker** (RQ3), evaluated comprehensively across multiple MoE targets and hardware settings and against static and adaptive baselines (including the serving stack’s own adaptive speculation).

5. **A frozen-coefficient generalization study** (RQ4) showing that the fitted cost model transfers without refitting to six previously unseen operating points — batch caps 2–4× larger than any in the fitting data, crossed with unseen arrival rates .

The rest of this paper is organized as follows. §2 motivates the problem, showing that the token-count verify-cost model is accurate on dense targets but breaks on MoE. §3 derives our expert-footprint cost model from MoE execution, and §4 builds the cost-model-driven tree-shaping method on top of it. §5 describes the experimental setup, and §6 evaluates the cost model and the shaping method across three MoE targets and multiple hardware settings. §7 surveys related work, §8 discusses implications, §9 states limitations, and §10 concludes.

## 2 Background and Problem Setting

This section establishes the empirical foundation and core motivation for the paper by demonstrating where and why existing speculative decoding models fail on MoE architectures.

### 2.1 Mixture-of-Experts architectures

A standard (dense) Transformer applies the same feed-forward network (FFN) to every token, so its per-token compute grows with the model’s parameter count. Mixture-of-Experts (MoE) architectures break this coupling: each FFN layer is replaced by $N$ parallel _expert_ sub-networks and a lightweight _router_ that, for every token, selects only top-$k$ of the $N$ experts to execute [13, 29]. Because only a small fraction of experts fire per token, an MoE model can hold far more parameters than a dense model of the same per-token cost, which is why recent open-weight LLMs increasingly adopt this design [7, 12]. The architectural difference that matters for this paper is in _execution_: a dense FFN routes all tokens through one shared weight matrix, whereas an MoE layer is realized as a grouped or fused expert GEMM whose cost is driven by the _set of experts activated by the batch_—each activated expert’s weights must be staged and its GEMM launched—rather than by the raw token count. This distinction, invisible in the dense case, is precisely what makes the token-count verify-cost model fail for MoE targets (§2.4).

### 2.2 Speculative decoding and tree drafting

Autoregressive decoding emits one token per target-model forward pass, so its latency is bounded by the number of sequential target invocations rather than by available compute. Speculative decoding [4, 14] breaks this bound with a cheap _draft_ model that proposes several future tokens, which the expensive _target_ verifies in a single parallel forward pass, accepting the longest correct prefix and preserving the target’s exact output distribution. Its speedup is governed by the _accepted length_—the expected number of tokens accepted per verification step—which rises with draft quality and the number of candidates offered. Because a single linear draft chain is discarded entirely on the first wrong prediction, tree-based drafting [2, 6, 20] instead proposes a _tree_ of candidate continuations rooted at the last committed token, offering multiple sibling tokens per position and verifying all root-to-node paths at once. The EAGLE family [15, 16] drafts from the target’s own hidden features and, in its later versions, builds this tree dynamically from draft-model confidence. A serving system must set two knobs: the tree depth $D$ (how many speculative steps) and width $W$ (how many candidates per position); larger $D$ and $W$ raise accepted length but also enlarge the verify batch.

### 2.3 The verify-cost model

Every system that sets $D$ and $W$—statically, per request, or per load level [6, 15–17]—does so against a model of how expensive verification is as a function of tree shape. For dense target models this cost model is simple and accurate: a verification pass is a single batched forward over all tokens in the draft tree, and its cost is essentially linear in the number of those tokens. Each token flows through the same weights, so doubling the token count roughly doubles the work, and a serving system can reason about a tree’s cost by counting its tokens. This token-count view is the implicit or explicit basis of adaptive tree construction: budgets are expressed in tokens, and allocation and optimality arguments assume a uniform per-token cost [17].

### 2.4 Motivation: The token-count model fails on MoE

We swept EAGLE3 [16] tree depth and width against measured GPU serving latency for a dense target (Llama-3.1-8B) and an MoE target (Qwen3-30B-A3B) across a 4 × 3 batch×rate grid. Defining the per-step verify cost $T_{\text{step}}$ as the median per-token latency times the mean accepted length, we fit the affine model

$$T_{\text{step}} = C_0 + C_d D + C_w W \tag{1}$$

**Table 1.** Token-cost-model fit quality (mean within-load-point $R^2$) for Dense vs MoE based LLM

| Target | nodes-only ($D\cdot W$) | D+W | $+D\cdot W$ |
|---|---|---|---|
| Dense (Llama-3.1-8B) | 0.58 | 0.91 | 0.92 |
| MoE (Qwen3-30B-A3B) | 0.44 | 0.78 | 0.86 |

as the natural generalization of “linear in token count” that additionally grants width its own coefficient (Table 1) where $C_0$ is the shape-independent base cost of a verification pass (the fixed target forward and overhead); and $C_d$, $C_w$ are the fitted marginal costs per unit depth and per unit width, respectively. On dense, affine suffices (the interaction term adds +0.01) but on MoE, affine leaves 22% of variance unexplained, and an interaction term recovers 8 of those points—signalling a real MoE-specific effect, but $D\cdot W$ is a product with no physical meaning; it is curve-fitting, not a mechanism.

Figure 1 decomposes the RQ1 diagnosis into three views. The left panel reports the headline fit: aggregated per load point, the token cost model explains measured D+W cost almost perfectly on the dense target, Llama-3.1-8B ($R^2=0.91$), but drops markedly on every MoE target — Qwen3-30B-A3B ($R^2=0.78$), GLM-4.7-Flash ($R^2=0.70$), gpt-oss ($R^2=0.77$) — showing the degradation is a property of the MoE execution regime, not one model or timing source. The middle panel plots predicted against measured verify cost (normalized per load point): dense predictions track the diagonal tightly with small, unbiased residuals, while MoE predictions fan symmetrically about it, indicating variance-dominated rather than bias-dominated error — and thus not fixable by recalibrating a single scaling constant. The right panel sorts load points by per-point $R^2$ and shows the gap _widens_ with load: the dense curve stays near its ceiling until the heaviest load, while the MoE curve declines monotonically to roughly 0.6, so the token model is least trustworthy precisely where its cost estimate drives scheduling decisions.

Together these views localize the root cause. A token-count cost model presumes that verify cost per token is near-constant, which holds for a dense model whose per-token compute is fixed. Under MoE routing, the set of activated experts—and hence the compute and memory traffic per token—varies from token to token and shifts with batch composition and load, injecting exactly the load-dependent dispersion seen in the middle and right panels. Because the token model cannot observe this signal, its fit degrades systematically as the MoE workload intensifies. This motivates identifying the missing cost term and correcting the model, the subject of the rest of the paper.

**Figure 1.** The token-count verify-cost model works on dense LLMs but breaks on MoE. _Left:_ D+W fit quality. _Middle:_ same testbed, predicted-vs-measured (normalized per load point)—dense. _Right:_ the gap holds at every load point.

## 3 Design: A Verify-Cost Model for MoE Speculation

We derive the cost model that the rest of the paper validates. The derivation rests on one physical premise about MoE execution, yields an additive cost form in which the expert footprint is a separate term, provides a physical explanation for why a token-count model can fail (§6.3).

### 3.1 Premise: grouped-expert cost is paid per activated expert

An MoE layer routes each token to top-$k$ of $N$ experts and is executed as a grouped or fused expert GEMM [3]. Such a kernel launches work for every expert that receives at least one token: the expert’s weight block must be staged and its grouped GEMM issued regardless of how many tokens it serves. Consequently the expert-layer cost of a verification pass scales with the number of _distinct experts activated_ by the verify batch—its activation footprint $E$—while attention, KV, and the dense projections scale with the token count [30]. We take this as the model’s sole architectural assumption; §3.2 below scopes precisely which implementations and routing regimes it is validated for, rather than claiming it as a universal property of MoE execution.

### 3.2 Cost decomposition from grouped-expert execution

We derive the cost model by counting the work a verification pass issues. A verify batch presents $m$ routed tokens, routed independently at each of the model’s MoE layers; we define the resulting expert footprint precisely below (Eqs. 2–3).

**Assumption 1** (Per-activated-expert cost). _In a grouped or fused MoE layer, execution issues work for every expert in $\mathcal{A}$: each activated expert incurs a fixed staging cost $\gamma$ (weight-block load and grouped-GEMM launch) independent of how many tokens it serves, plus a per-token compute cost $\beta_{\text{moe}}$. Attention, KV, and dense projections incur a per-token cost $\beta_{\text{dense}}$, and the pass has a fixed overhead $\alpha$ (embedding, sampling, launch) independent of the batch._

We treat Assumption 1 as a testable approximation of grouped-GEMM MoE execution, not a general execution law.

It holds when routing is top-$k$ with no token dropping or capacity-based padding — the common case for inference-time MoE, as opposed to training-time capacity-constrained routing — and when per-expert weight matrices are GPU-resident, so that $\gamma$ reflects kernel staging/launch overhead rather than off-device weight loading. Under these conditions, $\gamma$ is approximately independent of how many tokens land on each activated expert; this approximation can break down at high tokens-per-expert, where compute-bound cost begins to dominate staging cost, or under severe load imbalance across experts. We validate the approximation empirically (§3.3, §6.2) rather than derive it from first principles, and we scope our claim accordingly: the cost decomposition in Eq. 5 is validated for grouped-GEMM MoE inference under the SGLang backend and the routing/capacity regime described above, not claimed as a property of MoE execution in general.

Expert activation is determined independently at each MoE layer, so we first state the cost decomposition at layer granularity before aggregating. Let $\mathcal{M}$ index the model’s MoE layers ($|\mathcal{M}| = L$), let $A_\ell$ be the set of experts activated by the verify batch at layer $\ell$, and define the per-layer footprint $E_\ell = |A_\ell|$. The layer-level cost decomposition is

$$T_{\text{step}} = \alpha + \beta_m + \sum_{\ell\in\mathcal{M}} \gamma_\ell E_\ell \tag{2}$$

where $\gamma_\ell$ is the per-activated-expert staging cost at layer $\ell$. We further assume $\gamma_\ell = \gamma$ is uniform across layers — i.e., staging cost is set by kernel/launch overhead common to the grouped-GEMM implementation, not by a layer’s position in the network. Under this assumption, Eq. 2 collapses to

$$\sum_{\ell\in\mathcal{M}} \gamma_\ell E_\ell = \gamma \sum_{\ell\in\mathcal{M}} E_\ell = \gamma L E, \qquad E := \frac{1}{L}\sum_{\ell\in\mathcal{M}} E_\ell \tag{3}$$

recovering $C_e E$ with $C_e = L\gamma$ (Eq. 4) and $E$ defined precisely as the _per-layer mean_ distinct-expert count, not a sum, single-layer sample, or union across layers. This is the quantity we measure directly from SGLang’s per-layer routing hooks (§5).

Under Assumption 1, summing the per-token terms over the model’s $L$ MoE layers and substituting the footprint collapse of Eq. 3 for the expert term, the verify-step cost of a batch with $m$ tokens and footprint $E$ is

$$T_{\text{step}} = \underbrace{\alpha}_{\text{fixed}} + \underbrace{L\beta_{\text{dense}} m}_{\text{token-linear}} + \underbrace{L\beta_{\text{moe}} m}_{\text{token-linear}} + \underbrace{L\gamma E}_{\text{footprint-linear}} \tag{4}$$

The token count $m$ of an EAGLE-style draft tree is an affine function of its shape, $m = a_0 + a_D D + a_W W$, so the two token-linear terms collect into a base, a depth term, and a width term, yielding

$$T_{\text{step}} = C_0 + C_d D + C_w W + C_e E \tag{5}$$

with $C_0 = \alpha + L(\beta_{\text{dense}}+\beta_{\text{moe}})a_0$, $C_d = L(\beta_{\text{dense}}+\beta_{\text{moe}})a_D$, $C_w = L(\beta_{\text{dense}}+\beta_{\text{moe}})a_W$, and $C_e = L\gamma$. Here $C_0$ is the shape-independent base cost of a verification pass, $C_d$ and $C_w$ are the marginal token-side costs of depth and width, and $C_e$ is the marginal cost per activated expert. On a dense target $N = 1$ (number of experts), so $E \equiv 1$ is constant and folds into $C_0$: the expert term disappears and Eq. (5) reduces to the affine token-count model that fits dense verification well (§2). The derivation makes the paper’s claim precise: the expert term is separate and additive because $C_e = L\gamma$ multiplies the _footprint $E$_, a quantity that—unlike $m$—is not determined by tree shape alone (§3.3).

### 3.3 The expert footprint vs tree shape and load

The token count $m$ is affine in $(D,W)$, but the footprint $E$ is not: it depends on the realized routing distribution of the specific tokens in the batch and, through $m$, on load. Two consequences follow for any token-only cost model. First, it must leave a residual on MoE, since Eq. (4) contains a term $L\gamma E$ that varies independently of $(D,W)$. Second, because $E$ grows with both $D$ and $W$, a least-squares fit of a token-only model loads part of the $E$ variance onto a $D\cdot W$ interaction, which partially patches the fit with no physical meaning. §6.1 confirms both, and that replacing the interaction with the measured $E$ removes the residual and collapses $C_w$. Consequently, $E$ should be treated as an execution-dependent state variable rather than as a deterministic function of tree shape. Equation (4) isolates $E$ as the load-sensitive term: under continuous batching, each verification step coalesces the in-flight requests’ draft tokens into one batch of $m$ tokens, and $m$ grows with arrival rate as requests overlap. We characterize how $E$ grows with $m$. We state the saturation law for a single MoE layer’s routing. Under the identically-distributed-across-layers routing assumption implicit in Eq. 3, $\mathbb{E}[E_\ell]$ is the same for every layer $\ell$, so by linearity of expectation the same bound governs $E$, the per-layer mean footprint, directly.

**Proposition 1** (Footprint saturation). _Consider $m$ tokens each routed to $k$ of $N$ experts, and let $p_e$ be the marginal probability that expert $e$ belongs to a given token’s top-$k$ set (so $\sum_e p_e = k$). We assume only that routing outcomes are independent across tokens for each expert’s activation indicator — i.e., whether token $i$ selects expert $e$ is independent of whether token $j \neq i$ does, for fixed $e$. We do not assume independence among the $k$ experts selected within a single token’s top-$k$ set, which is generally false under top-$k$ routing; the derivation below does not require it. Under this assumption, the expected footprint is_

$$\mathbb{E}[E] = \sum_{e=1}^{N}\left(1-(1-p_e)^m\right) \tag{6}$$

_Proof._ Expert $e$ is unactivated iff all $m$ tokens miss it. By the across-tokens independence assumption (for fixed $e$), this has probability $(1-p_e)^m$; Eq. (6) then follows by linearity of expectation over the indicators $1[e\in\mathcal{A}]$ — linearity holds regardless of any dependence _between different experts’_ indicators within a token, so the within-token top-$k$ dependence noted above does not affect this step. The map $x \mapsto 1-(1-x)^m$ is concave on $[0,1]$, so by Jensen, for fixed $\sum_e p_e = k$ the sum $\sum_e (1-(1-p_e)^m)$ is maximized when all $p_e$ are equal, i.e. at $p_e = k/N$, giving the stated bound. Monotonicity and concavity in $m$, and the limit $N$, follow from the uniform form. A full proof is given in the supplementary material (Appendix A). $\square$

**Corollary 1** (Density falls with load). _The experts-per-token density $\mathbb{E}[E]/m$ is strictly decreasing in $m$. Hence as load raises the coalesced token count, the footprint grows sublinearly and each additional token increasingly re-hits already-active experts._

Proposition 1 and Corollary 1 predict, before any measurement, the saturating $E$-versus-load curve and the falling density that §6.2 reports on all three models. The prediction is qualitative: real routers are non-uniform and correlated across tokens, so the constants differ and Proposition 1 is an upper bound rather than a point predictor. These results indicate that a useful cost model must account for the operating-point-dependent footprint rather than treating tree shape as sufficient to determine verification cost.

## 4 Cost-Model-Driven Tree Shaping

The corrected cost model turns draft-tree selection from a fixed hyperparameter into a profiling-guided configuration decision. This section describes the method that consumes the calibrated cost model of §3 and identifies, for a given operating point, the tree shape that maximizes serving throughput.

### 4.1 Objective

Per-request decode goodput is accepted tokens per unit time,

$$G(D,W) = \frac{\ell(D,W)}{T_{\text{step}}(D,W,E)} \tag{7}$$

where $\ell(D,W)$ is the shape-only mean accepted length of Eq. (11) in the numerator and $T_{\text{step}}(D,W,E)$ is the per-step verify cost of Eq. (5) in the denominator. The numerator is a property of tree shape alone; the denominator carries the operating point through the footprint $E$. At the current $(B,\lambda)$, the method selects the goodput-maximizing shape

$$(D^\star, W^\star) = \arg\max_{(D,W)} G(D,W) \tag{8}$$

### 4.2 Selection rule

The method separates an offline fitting step from an online selection step.

**_Offline: fitting the cost model._** The cost model of Eq. (5) has coefficients $(C_0,C_d,C_w,C_e)$ that depend on the operating point. We fit them once per operating point $(B,\lambda)$ by least squares over the measured depth×width sweep at that point, joining the footprint $E$ against hook-disabled timing (§5). This produces a small table of fitted coefficients indexed by $(B,\lambda)$; it is computed once, not at serving time.

**_Online: selecting the shape._** At run time the method does _not_ search the measured grid. For the current $(B,\lambda)$ it retrieves the fitted coefficients, then computes the goodput-maximizing shape directly from the closed-form objective Eq. (8) by a greedy marginal search: starting from the smallest tree (1, 1), it grows whichever axis—depth or width—yields the larger marginal accepted-length per marginal cost, and stops when neither axis’s marginal exceeds the current tree’s average goodput (Figure 2). This is a handful of arithmetic evaluations of $\ell(\cdot)$ and $T_{\text{step}}(\cdot)$—negligible next to a decode step—so the shape can be recomputed whenever the operating point changes. The objective is fixed but its optimum is not: because $E$ and $C_e$ shift with $(B,\lambda)$ (§3.3), the same rule returns a deeper, narrower, or wider tree as load changes. Under light load the expert term is small and the method favors larger trees; under heavy load the growing footprint raises the marginal cost of width first, so the method contracts toward narrow trees. The method also degrades gracefully to the token-count regime: when the expert term is constant ($N=1$, a dense target), Eq. (5) reduces to the affine model and Eq. (8) recovers the shape a token-budget policy would choose.

### 4.3 Predicting the footprint at serving time

The objective of Eq. (7) requires the footprint $E$, but $E$ is a property of a verify batch that exists only _after_ a tree shape has been chosen and executed. A deployable picker therefore cannot read $E$ from the batch it is about to select; it must predict it. We predict $E$ from quantities observable before the step, using the saturation structure established in Proposition 1 and the empirical finding of §6.2 that $E$ is governed by the coalesced verify-batch token count rather than by tree shape directly.

The predictor is a two-stage chain,

$$(D,W,B,\lambda) \;\longrightarrow\; \hat{m} \;\longrightarrow\; \hat{E}.$$

**_Stage 1: coalesced token count._** The token count of a single draft tree is affine in its shape, $m_{\text{tree}}(D,W) = a_0 + a_D D + a_W W$ (§3.2). Under continuous batching, a verify step coalesces the in-flight requests’ trees, so

$$\hat{m}(D,W,B,\lambda) = n(B,\lambda)\cdot m_{\text{tree}}(D,W), \tag{9}$$

where $n(B,\lambda)$ is the mean number of requests whose draft tokens share a verify step. We fit $n(\cdot)$ empirically on the calibration sweep as a saturating function of arrival rate capped by the batch cap, $n(B,\lambda) \approx \min(B, c\lambda)$ with a single fitted constant $c$; we make no queueing-theoretic claim beyond this empirical form.

**_Stage 2: footprint from token count._** Proposition 1 gives the functional form directly. Writing $N_{\text{eff}}$ and $k_{\text{eff}}$ for fitted effective routing parameters,

$$\hat{E}(m) = N_{\text{eff}}\left(1-\left(1-\frac{k_{\text{eff}}}{N_{\text{eff}}}\right)^m\right). \tag{10}$$

Because production routers are non-uniform and correlated across tokens, the fitted $N_{\text{eff}}$ lies below the model’s true expert count; Eq. (10) is used as a two-parameter empirical saturation law whose _form_ is supplied by Proposition 1, not as a first-principles point predictor.

**_Why not fit_** $E$ **_on shape directly._** A regression of $E$ on $(D,W,B,\lambda)$ would fit the calibration grid at least as well but would memorize that grid. Routing through $\hat{m}$ keeps the load-dependence in the one place it was shown to live (§6.2) and is what allows the predictor to extrapolate to operating points outside the fitted range (§6.4). Both stages are fit once, on the calibration sweep only, and frozen thereafter.

## 5 Experiment Setup

### 5.1 Serving stack

All experiments run on SGLang with EAGLE3 [16] speculative decoding across a single-GPU serving setup using NVIDIA A100 (80 GB), L40S (48 GB), and RTX Pro 6000 Ada (96 GB) GPUs, where the latter enables higher batch-size evaluation.

### 5.2 Models

We evaluate one dense control model and three MoE targets, each paired with its own publicly released EAGLE3 draft head, used without modification (Table 2; full provenance in the supplementary material). The three MoE targets span ∼7× in activated-expert count and strong-to-weak draft acceptance (Table 5), which lets us separate architectural effects from model-specific idiosyncrasy; the dense model serves as the control on which the token-count cost model is expected to hold.

**Figure 2.** Cost-model-driven tree shaping (Proposed Method).

**Table 2.** Target models and their type

| Target model | Type |
|---|---|
| meta-llama/Llama-3.1-8B-Instruct [8] | Dense |
| Qwen/Qwen3-30B-A3B-Instruct-2507 [25] | MoE |
| zai-org/GLM-4.7-Flash [33] | MoE |
| openai/gpt-oss-20b [23] | MoE |

### 5.3 Workloads

We evaluate three workloads chosen to differ in token-length distribution and domain: code (HumanEval function completion) [5], summarization (CNN/DailyMail) [9, 22], and contextual/extractive QA (SQuAD) [26]. Using workloads with distinct acceptance and length profiles guards against a cost-model result that reflects one corpus’s token statistics rather than an architectural effect.

### 5.4 Sweep design

We sweep the draft-tree shape over depth $D \in \{1,2,3,4,6,8\}$ (num_steps) and width $W \in \{1,2,4,8\}$ (eagle_topk), and the serving operating point over batch cap $B \in \{8-128\}$ and Poisson arrival rate $\lambda \in \{0.5-15\}$ req/s. The full grid is thus 6 × 4 tree shapes at each of operating points (max 288 cells) per model. Each grid cell is driven by independent Poisson arrival traces with distinct seeds; reported quantities are means over traces, with variability shown where it affects a comparison.

### 5.5 Baselines

We compare the proposed picker against four baselines spanning fixed, budget-based, and adaptive tree-selection strategies. Goodput is per-request decode throughput.

- **B0 (static default).** The best fixed Eagle3 [16] tree shape per model/hardware pairing, chosen offline by grid search over average goodput and then held fixed at runtime, regardless of load:

$$(D,W) = \arg\max_{D,W} G(D,W),$$

where $G(D,W)$ is goodput averaged across the evaluated load points for that model/hardware pairing.

- **B1 — architecture-blind budget:** the same greedy marginal rule as our method but driven by a $D+W$-only (token-count) cost model. This isolates the effect of the expert-footprint term from the effect of merely having an adaptive budget rule, and operationalizes the token-budget assumption of prior adaptive tree construction [17] on an MoE target.

- **B2 — SGLang adaptive:** the serving stack’s built-in adaptive speculative decoding [28], which adjusts speculation online from runtime signals.

- **EcoSpec.** A cost-aware draft-_token_ selection policy [31] that scores candidate draft tokens by acceptance probability against the marginal number of _new_ experts they would add to the verify batch, favoring paths that reuse already-activated experts.

### 5.6 Metrics and cost model

From each cell we record median per-token latency, mean accepted length, and (under instrumentation) the expert-activation footprint $E$. The per-step verify cost $T_{\text{step}}$—the latency of one verification iteration—is the quantity modeled in Eq. (5). Per-request decode _goodput_ is 1/(per-token latency) = $\ell/T_{\text{step}}$, where $\ell$ is the mean accepted length. Accepted length is a property of tree shape alone: it is independent of $B$ and $\lambda$ (coefficient of variation $< 1\%$) and is well described by

$$\ell(D,W) = L(1-r^D)(1+g\log_2 W), \tag{11}$$

where $D$ and $W$ are the tree depth and width, $L$ is the asymptotic accepted length, $r \in (0,1)$ sets how fast depth saturates, and $g$ scales the weak logarithmic gain from width. We use Eq. (11) to separate acceptance (shape-only) from cost (where load enters) when converting latency to a per-token quantity.

### 5.7 Artifact Availability

The code, configurations, and data used in this paper are available at https://zenodo.org/records/22942000.

**Table 3.** RQ1 at the anchor ($B=16$, rate=4).

| Model term | HumanEval | CNN/DailyMail | SQuAD |
|---|---|---|---|
| D+W (affine) | 0.798 | 0.876 | 0.893 |
| $+D\cdot W$ (interaction) | 0.868 | 0.879 | 0.942 |
| D+W+E (this work) | **0.947** | **0.978** | **0.99** |

## 6 Evaluation

Having derived the cost model (§3), we now validate it and its consequences empirically.

### 6.1 The Footprint Explains the Cost (RQ1)

Our hypothesis is that the missing cost variable is the expert-activation footprint $E$: adding $E$ to the affine model should both explain the MoE residual and shrink the fitted width coefficient $C_w$, because the apparent cost of width is the cost of the experts width activates. We test this by fitting the corrected model $T_{\text{step}} \sim D + W + E$ over the measured grid, joining $E$ against the hook-disabled timing grid.

Table 3 reports goodness-of-fit ($R^2$) for three increasingly expressive cost-model variants, each fit independently per workload at the anchor load point $B=16$, rate=4. The affine model D+W (Eq. 1) captures the bulk of the variance but leaves 10–20% unexplained. A mechanism-free interaction term $D\cdot W$ helps unevenly — recovering meaningful fit on code (0.798 → 0.868) and rag (0.893 → 0.942), but nearly inert on summarization (0.876 → 0.879) — as expected of a purely statistical term whose usefulness depends on how far a workload’s token statistics happen to correlate with $D\cdot W$.

D+W+E (this work), which adds the expert-activation footprint term $C_e E$ derived in §3.2, closes nearly all of the remaining gap on every workload ($R^2 \ge 0.947$, versus a maximum of 0.942 for the interaction model) and does so _uniformly_, including on summarization where the interaction term failed. That uniformity is the key evidence for our central claim: the residual is not workload-specific noise that any flexible term can absorb, but a structured, architecture-driven quantity the footprint measures directly. The result holds beyond this anchor point. Across the full 4 × 3 load grid (12 points, code), $E$ improves the fit at **all 12**, mean $R^2$ 0.78 → 0.92, with $C_w$ collapsing everywhere (median −76%); the gain is largest at high rate (up to +0.30 $R^2$, −94% on $C_w$), exactly where the token model is weakest and, as §6.3 shows, where correcting it most changes the serving decision (Table 4). Against alternative footprint statistics (busiest-expert token load, imbalance), distinct-expert count is the strongest single predictor on the clean-timing grid (mean $R^2 = 0.92$ vs 0.88), consistent with grouped-GEMM cost tracking the number of staged expert weight-blocks.

#### 6.1.1 Cross-model validation: three structurally different MoEs

To test whether the mechanism is specific to one model, we repeated the core measurement on GLM-4.7 and gpt-oss. The three targets differ by ∼7× in activated-expert count and cover strong-to-weak draft acceptance (Table 5). gpt-oss is the stress test: it activates the fewest experts and its draft is weakly accepted, so its trees are small and width barely diversifies routing ($E$ moves 23.7 → 27.3 across width). If the expert term still explains its cost, the mechanism is not an artifact of large expert pools or high acceptance.

**Table 4.** RQ1 across the full 4 × 3 load grid (code).

| $B$ | $\lambda$ | D+W | D+W+E | $C_w$ change |
|---|---|---|---|---|
| 8 | 2 | 0.879 | 0.971 | −76% |
| 8 | 4 | 0.607 | 0.750 | −72% |
| 8 | 12 | 0.846 | 0.948 | −70% |
| 16 | 2 | 0.901 | 0.985 | −75% |
| 16 | 4 | 0.798 | 0.947 | −61% |
| 16 | 12 | 0.674 | 0.880 | −87% |
| 24 | 2 | 0.897 | 0.984 | −73% |
| 24 | 4 | 0.808 | 0.930 | −74% |
| 24 | 12 | 0.656 | 0.873 | −78% |
| 32 | 2 | 0.877 | 0.968 | −80% |
| 32 | 4 | 0.782 | 0.919 | −79% |
| 32 | 12 | 0.587 | 0.882 | −94% |
| **mean** | | **0.776** | **0.920** | **−76% (med.)** |

**Table 5.** Three MoE targets varying in activated experts

| Target | distinct experts | draft accept length |
|---|---|---|
| Qwen3-30B-A3B | ∼45–92 | ∼2.6 (strong) |
| GLM-4.7-Flash | ∼19–56 | ∼1.6–2.3 (medium) |
| gpt-oss | ∼13–29 | ∼1.2–1.5 (weak) |

**Table 6.** RQ1 cross-model summary.

| Model (measured span) | D+W | D+W+E | $\Delta R^2$ |
|---|---|---|---|
| Qwen3-30B-A3B | 0.776 | **0.920** | +0.144 |
| GLM-4.7-Flash | 0.632 | **0.903** | +0.271 |
| gpt-oss | 0.765 | **0.913** | +0.148 |

The result holds on all three (Figure 3, Table 6): across each model’s measured load points, the affine token model leaves a large residual that the single expert-footprint term recovers to $R^2 \approx 0.90\text{–}0.95$, and the fitted width-cost coefficient collapses to ≈0 (or negative, from $W$–$E$ collinearity—width carries no independent cost once experts are counted) in every case. That the effect survives on gpt-oss—fewest experts, weakest acceptance, smallest trees—is the strongest single piece of evidence that it is architectural.

**Figure 3.** RQ1. Token-only cost-model fit across the dense and MoE targets.

**Finding 1.** The residual identified in §2 is explained by a single measured, physically-grounded variable—the distinct-expert footprint—which reveals that the MoE “width penalty” is largely expert-activation cost.

### 6.2 The Footprint is Load-Dependent (RQ2)

We assumed $E$ is a property of tree shape. It is not. Measured across the load grid, $E$ rises monotonically with load at _every_ $(D,W)$ cell—e.g. at $D=1,W=1$: 18.5 (light) → 22.4 (mid) → 57.7 (heavy) on Qwen.

The mechanism is **verify-batch coalescing, not routing diversification**, and Figure 4 establishes it in three views. The left panel plots the footprint $E$ against the number of tokens coalesced into a verify step: $E$ rises steeply at first and then flattens toward each model’s expert ceiling, and the points from all operating points collapse onto a single saturating curve (correlation 0.97 between $E$ and verify-batch tokens). This says the footprint is governed by _how many tokens share a verify step_, not by the tree shape that produced them. Load supplies those tokens: raising the arrival rate widens the admission window, so more concurrent requests’ verify steps batch together and the mean verify-batch token count climbs (e.g. 4.6 → 25.9 at a fixed $(D,W)$ cell), mechanically activating more experts.

The middle panel rules out the competing explanation—that higher load makes each token route to _new_ experts (diversification). If that were the cause, the experts-per-token density would stay flat; instead it falls monotonically with load (Qwen grid-mean 2.6 → 2.23 → 0.97). Each additional coalesced token increasingly re-hits an already-active expert, which is the signature of saturation toward the expert ceiling, not of per-token diversification. This is exactly the concave, ceiling-bounded behavior Proposition 1 predicts.

The right panel isolates _which_ load variable drives the footprint. On Qwen, where we sweep the batch cap independently, $E$ is essentially flat across batch caps at a fixed rate but steps up with rate: it correlates 0.80 with arrival rate and only 0.01 with the batch cap. The footprint is therefore _arrival-rate driven via coalescing_—set by how many requests are actually in flight, not by the admission ceiling.

**_Modeling consequence._** Because $E$ varies with load far more than with shape, a single global $T_{\text{step}} \sim D + W + E$ fit across all operating points lets the load-driven $E$ variance swamp the $D$ and $W$ terms, and—once coefficients are constrained non-negative to stay physical—one intercept cannot span the ∼4× range in absolute verify latency between light and heavy load. The cost model must therefore be fit _per operating point_, which is what the tree-shaping method does.

**_Cross-model replication._** The same coalescing signature—$E$ rising with rate and tracking verify-batch tokens, density falling toward the ceiling—appears on all three MoE targets (Figure 4, all panels), despite their absolute expert counts differing by ∼7×. The mechanism is thus architectural, not a property of one model’s expert pool.

**Figure 4.** The expert footprint is load-dependent, driven by verify-batch coalescing and saturating toward the expert ceiling

**Finding 2.** The footprint is governed by load as well as tree shape, through continuous-batching coalescence, on all three MoE targets. It is stable and monotone enough to model, but only per operating point—not as one global linear law.

### 6.3 Cost-Model-Driven Tree Shaping (RQ3)

We evaluate the method of §4, realized as pick_tree($B,\lambda$). We fit $T_{\text{step}} \sim D + W + E$ per load point (non-negative least squares at heavy load, where collinearity otherwise yields unphysical negative coefficients) and build pick_tree($B,\lambda$): start from the smallest tree and greedily grow whichever axis has the larger marginal accepted-length-per-marginal-cost under the load point’s fitted model, stopping when neither axis’s marginal exceeds the tree’s current average.

Figure 5 reports per-request decode goodput across the load grid for two MoE targets: Qwen3-30B-A3B (top row) and gpt-oss on an L40S (bottom row), one panel per batch cap $B$, with arrival rate on the $x$-axis. The two targets probe complementary regimes. On Qwen (top), the hardware has headroom for speculation, and the proposed cost-model-driven shaping (green) attains the highest goodput at nearly every operating point, with the margin widening as load grows: at $B=32,\lambda=12$ it reaches 46.2 tok/s against 29.1 for the architecture-blind budget (B1), 20.4 for the static default (B0), and 18.5 for SGLang’s built-in adaptive speculation. The only point where the proposed method trails is $B=16,\lambda=12$ (14.1 vs. B1’s 14.6, a 3% gap), where the per-operating-point fit mis-ranks two near-tied shapes under heavy-load timing noise. Notably, SGLang’s own adaptive speculation (gold) tracks the bottom of the grid throughout, indicating that the serving stack’s default adaptation does not recover the headroom an expert-aware cost model exposes. EcoSpec (purple) also trails on Qwen — at $B=32,\lambda=12$ it reaches only 10.8 tok/s, less than a quarter of the proposed method’s 46.2 — despite being expert-footprint-aware in its own right: it prunes draft tokens that would touch new experts, reusing experts already covered by the verify batch [31]. The gap is one of granularity, not footprint-blindness. EcoSpec’s cost-aware pruning operates _within_ a fixed tree shape and is not conditioned on serving load, so as $B$ and $\lambda$ grow it keeps pruning toward the same reused-expert set regardless of whether the operating point calls for a shallower/narrower tree altogether. D+W+E’s picker instead re-solves $(D,W)$ at each $(B,\lambda)$ operating point (§3.3), so it can shrink the tree under heavy load rather than merely economizing experts within a tree sized for a lighter one. This suggests token-level expert-reuse pruning and system-level tree-shape selection are complementary rather than substitutes

The bottom row stresses the opposite regime: on the smaller L40S, speculation has little headroom and admission delay dominates. At light load ($\lambda \le 1$) all policies converge—speculation neither helps nor hurts—and the proposed method matches the static default rather than degrading it. Only at $\lambda=2$ do the policies separate, and there the architecture-blind budget collapses (e.g. to 11.3 tok/s at $B=8$, roughly half the proposed method’s 24.3) because its token-count cost model over-sizes trees the hardware cannot serve, whereas the proposed method stays at the achievable frontier. Together the two rows show that expert-aware shaping captures the available speedup when headroom exists and does no harm when it does not, while a token-count budget mis-sizes trees precisely when resources are tight. EcoSpec again trails every baseline throughout, by a wider margin than on Qwen: at $B=8,\lambda=0.5$ it reaches 33.6 tok/s against 50–55 tok/s for the other four methods, and the gap persists at every load point. The granularity mismatch described in §6.2 is sharper here: gpt-oss’s smaller activated-expert count (§5) gives EcoSpec’s token-level expert-reuse pruning less to work with — there are simply fewer distinct experts to avoid touching — while it still lacks any load-conditioned $(D,W)$ selection to fall back on.

**Figure 5.** Per-request decode goodput (tokens/s) versus arrival rate for four tree-shaping policies. _Top:_ Qwen3-30B-A3B, _Bottom:_ gpt-oss on an L40S.

**Finding 3.** Selecting the draft-tree shape from the expert-footprint cost model improves per-request goodput at every load point—up to 2× over a static default and up to +63% over an architecture-blind token-count budget—with the gain widening under load and attributable to the expert term, not to adaptivity alone. Where hardware leaves no headroom for speculation, the same policy stays at the achievable frontier while the token-count budget over-sizes trees and collapses.

### 6.4 Generalization of the cost-model-driven Tree Shaping (RQ4)

To test whether the cost model is merely overfit to the batch sizes and rates used for calibration, we freeze every fitted quantity and reuse it, without refitting, at six previously unseen operating points: batch caps $B \in \{64,128\}$ — 2–4× larger than anything in the fitting data — crossed with arrival rates {5, 10, 15} req/s.

Figure 6 shows that the frozen-coefficient selection rule transfers cleanly across this 2–4× scale shift: Proposed matches or leads every other method at 8 of the 12 (model, load-point) combinations and ties for best at 2 more, with only two minor exceptions — B0 edges it out by 0.6–4.5 tok/s at the heaviest Qwen load ($B=64$, rate= 15) and at one moderate gpt-oss point ($B=128$, rate= 10), both cases where the static baseline’s fixed shape happens to already sit near-optimal for that specific point. B1 (arch-blind) and B2 (SGLang, genuinely live-adaptive) show no such consistency, trailing Proposed by a wide margin at low-to-moderate load on both models despite B2 actively re-tuning its depth online. B3 (EcoSpec) is competitive only at the lightest Qwen points and falls behind markedly on gpt-oss. Since none of these operating points were used to fit the cost model, this is direct evidence against the "online is illusion" concern: what generalizes is not a memorized $(D,W)$ setting for a specific batch size, but the structural cost–footprint relationship itself, which extrapolates well beyond the regime it was estimated in.

**Figure 6.** Goodput at six unseen operating points ($B=64, 128$ × rate {5, 10, 15}) for Qwen3-30B-A3B (top) and gpt-oss (bottom), using cost coefficients frozen.

**Finding 4.** Cost-model coefficients frozen from the original fitting regime transfer to unseen operating points 2–4× larger in batch size; Proposed leads or ties every baseline at 10 of 12 (model, load-point) combinations without any refitting, while B2 (SGLang), which _does_ re-optimize online, does not close the gap. Generalization comes from the cost–footprint structure, not from memorized $(D,W)$ settings.

## 7 Related Work

**_Adaptive draft-tree construction._** EAGLE-2 [15] replaces EAGLE’s static draft tree with a context-aware one, expanding branches greedily by the draft model’s own per-token confidence and pruning low-probability paths before verification; EAGLE-3 [16] extends this with multi-layer feature fusion to sharpen those confidence estimates. Sequoia [6] instead treats tree construction as an offline combinatorial optimization, using dynamic programming to size a tree to a given hardware’s compute/token budget and target acceptance-rate distribution. SpecInfer [20] builds trees from small draft models and verifies them jointly against the target model using a tree-based speculative sampling scheme, again under a fixed token budget. All four treat the draft tree as something to size well _within_ a token or compute budget that is itself taken as given, are agnostic to serving load, and — critically for our setting — price that budget purely in token count. None model how the tree’s shape changes the _set_ of experts a verify batch activates on an MoE target. We are complementary: our contribution is not a new tree-construction heuristic but a corrected cost model.

**_SLO- and load-aware speculative serving._** AdaServe [17] is the closest prior system: it performs SLO-customized speculative decoding, constructing per-request token trees under a global hardware _token_ budget to meet heterogeneous TPOT SLOs, adapting depth and width online as the number of active requests changes. SGLang’s built-in adaptive speculation (our B2 baseline, §5.5) similarly adjusts speculation parameters at runtime from observed acceptance rates and batch occupancy. Both share the assumption we target: their adaptation signal is expressed in tokens, and both are evaluated primarily on dense targets. §6.2 and §6.3 show this signal is insufficient once the target is MoE — it mis-prices a tree shape by exactly the amount its expert footprint diverges from what a token count predicts. An expert-footprint-aware term is a drop-in addition to either system’s adaptation loop, not a replacement for it.

**_Cost-aware speculative decoding for MoE._** Several recent works price expert activation in MoE speculation, differing from ours in _which_ quantity they adapt. EcoSpec [31] works at _token-selection_ granularity: within a fixed tree, it prunes candidate tokens whose acceptance probability does not justify the _new_ experts they would add to a per-batch expert buffer. Cascade [27] adapts the scalar speculation length $K$ online from a measured utility ratio. EVICT [24] truncating an already-drafted tree to the prefix maximizing estimated accepted length over an offline-profiled cost $C(k)$. All three adapt a scalar — pruned tokens, $K$, or tree size $k$ — against a cost indexed by that scalar alone, none conditioned on serving load: $C(k)$ is profiled per tree size and cannot track the verify-cost swing coalescing induces between light and heavy load (§6.2). Our contribution operates one level up: we model how the footprint depends on tree _shape_ $(D,W)$ (§3.2) and re-solve for $(D,W)$ at each operating point (§3.3). These are complementary; combining within-tree pruning with load-conditioned shape selection is natural future work.

## 8 Discussion

**_Cost models are load-bearing infrastructure._** Every adaptive speculation policy—dynamic tree construction, SLO-aware budgeting, confidence gating—is only as good as the verify-cost model it optimizes against, and that model has silently inherited a dense-era assumption. Our results show that on MoE the correct complexity variable is architectural (the activated-expert set) rather than data-structural (token count). Because the footprint is measurable and monotone in the coalesced verify-batch token count, the correction is a single additive term rather than a new framework: methods that today allocate a token budget can allocate a footprint budget with minimal change.

**_Why the correction matters most under load._** The three results compose into one operational statement. The token model’s error is largest at high arrival rate (§2); the footprint that explains that error is itself driven up by load through verify-batch coalescing (§6.2); and the corrected model’s benefit concentrates at heavy load (§6.3). These are not three coincidences but one mechanism seen from three angles: as load rises, more tokens coalesce into each verify step, activating more experts, and a cost model blind to experts mis-prices trees exactly when the system is most contended and the decision matters most.

**_Generality and scope of the claim._** The mechanism follows from the grouped-GEMM structure common to MoE implementations, and it replicates across three targets spanning ∼7× in activated-expert count and strong-to-weak draft acceptance, including a model (gpt-oss) whose small expert pool and weak drafter make it the least favorable case. This is evidence that the effect is architectural rather than an artifact of scale or drafter quality. We nonetheless treat the _magnitude_ under other expert counts, top-k settings, and hardware as open; the qualitative claim—token count is the wrong cost variable for MoE—is what we establish.

## 9 Threats to Validity

**_Unmodeled within-footprint variation._** $C_e E$ treats every activated expert as contributing an equal, fixed staging cost $\gamma$, independent of how many tokens it receives. Tokens-per-expert, load imbalance, and expert identity (weight-cache residency) may each modulate the true cost beyond what distinct-expert count captures. We did not isolate these confounds with controlled microbenchmarks — holding total token count fixed while varying tokens-per-expert or load skew — so we cannot rule out that a richer statistic, such as a histogram of per-expert token counts rather than the scalar cardinality $E$, would fit verify cost better. We adopt the scalar form because online $(D,W)$ selection requires a single fast-to-evaluate term (§3.3); any richer statistic would need to preserve that property to serve as a drop-in replacement.

## 10 Conclusion

Speculative-decoding serving systems price draft trees in tokens. We showed that this price is wrong for Mixture-of-Experts targets: the verify cost is set by the tree’s expert-activation footprint, not its token count. Measuring the footprint directly—including the rejected candidates existing telemetry discards—a single expert term explains the token model’s residual on three MoE architectures spanning ∼7× in activated-expert count, lifting within-operating-point $R^2$ to ≈ 0.90–0.95 and revealing the apparent “width penalty” as expert-activation cost. We further characterized the footprint as load-dependent through verify-batch coalescing, and used the corrected model to drive a tree-shaping method that, evaluated across MoE targets and hardware against static and adaptive baselines, improves goodput under load by up to 2× over a best static and 63% over an architecture-blind budget while doing no harm where hardware leaves no headroom. Cost models are load-bearing infrastructure for adaptive speculation; MoE needs an expert-aware one.

The cost model targets the common uniform-depth, uniform-width draft tree and single-GPU deployment — extending it to non-uniform trees, multi-GPU expert-parallel serving, and draft mechanisms beyond EAGLE3 are natural next steps, as is studying its interaction with the serving stack’s own batching and admission control.

## References

- [1] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. 2020. Language models are few-shot learners. _Advances in neural information processing systems_ 33 (2020), 1877–1901.

- [2] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple llm inference acceleration framework with multiple decoding heads. _arXiv preprint arXiv:2401.10774_ (2024).

- [3] Weilin Cai, Juyong Jiang, Fan Wang, Jing Tang, Sunghun Kim, and Jiayi Huang. 2025. A survey on mixture of experts in large language models. _IEEE Transactions on Knowledge and Data Engineering_ 37, 7 (2025), 3896–3915.

- [4] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating Large Language Model Decoding with Speculative Sampling. _arXiv preprint arXiv:2302.01318_ (2023).

- [5] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. 2021. Evaluating Large Language Models Trained on Code. _arXiv preprint arXiv:2107.03374_ (2021).

- [6] Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. 2024. Sequoia: Scalable and robust speculative decoding. _Advances in Neural Information Processing Systems_ 37 (2024), 129531–129563.

- [7] William Fedus, Barret Zoph, and Noam Shazeer. 2022. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. _Journal of Machine Learning Research (JMLR)_ (2022).

- [8] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, et al. 2024. The Llama 3 Herd of Models. _arXiv preprint arXiv:2407.21783_ (2024).

- [9] Karl Moritz Hermann, Tomáš Kočiský, Edward Grefenstette, Lasse Espeholt, Will Kay, Mustafa Suleyman, and Phil Blunsom. 2015. Teaching Machines to Read and Comprehend. In _Advances in Neural Information Processing Systems (NeurIPS)_.

- [10] Xinyi Hu, Yuhao Shen, Baolin Zhang, Hengxin Zhang, Jun Dai, Shuang Ge, Lei Chen, Yue Li, and Mingcheng Wan. 2026. ECHO: Elastic Speculative Decoding with Sparse Gating for High-Concurrency Scenarios. In _Proceedings of the 43rd International Conference on Machine Learning (ICML) (Proceedings of Machine Learning Research)_. PMLR. Spotlight presentation.

- [11] Yuyang Ji, Wenjian Xu, Xiaohong Qian, Lei Zhang, and Jian Wan. 2026. Towards Optimal Speculative Decoding: A Comprehensive Survey on Optimizations and Future Directions. _Comput. Surveys_ (2026).

- [12] Albert Q Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, et al. 2024. Mixtral of experts. _arXiv preprint arXiv:2401.04088_ (2024).

- [13] Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. 2021. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. In _International Conference on Learning Representations (ICLR)_.

- [14] Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In _International conference on machine learning_. PMLR, 19274–19286.

- [15] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. Eagle-2: Faster inference of language models with dynamic draft trees. In _Proceedings of the 2024 conference on empirical methods in natural language processing_. 7421–7432.

- [16] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2026. Eagle-3: Scaling up inference acceleration of large language models via training-time test. _Advances in Neural Information Processing Systems_ 38 (2026), 136737–136756.

- [17] Zikun Li, Zhuofu Chen, Remi Delacourt, Gabriele Oliaro, Zeyu Wang, Qinghan Chen, Shuhuai Lin, April Yang, Zhihao Zhang, Zhuoming Chen, et al. 2026. Adaserve: Accelerating multi-slo llm serving with slo-customized speculative decoding. In _Proceedings of the 21st European Conference on Computer Systems_. 36–54.

- [18] Xiaoxuan Liu, Jiaxiang Yu, Jongseok Park, Ion Stoica, and Alvin Cheung. 2026. Speculative Decoding: Performance or Illusion? _Proceedings of Machine Learning and Systems_ 8 (2026), 1719–1741.

- [19] Abed Matinpour, Farhoud Jafari Kaleibar, Sara Fehresti, Shaylin Ziaei, and Marin Litoiu. 2026. An Evaluation Study of Generative AI Systems: Framework-Aware Performance Under Real-World Constraints. In _Proceedings of the 17th ACM/SPEC International Conference on Performance Engineering_. 406–418.

- [20] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, et al. 2024. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3_. 932–949.

- [21] Siyuan Mu and Sen Lin. 2025. A comprehensive survey of mixture-of-experts: Algorithms, theory, and applications. _arXiv preprint arXiv:2503.07137_ (2025).

- [22] Ramesh Nallapati, Bowen Zhou, Cicero dos Santos, Çağlar Gülçehre, and Bing Xiang. 2016. Abstractive Text Summarization Using Sequence-to-Sequence RNNs and Beyond. In _Proceedings of the 20th SIGNLL Conference on Computational Natural Language Learning (CoNLL)_.

- [23] OpenAI. 2025. gpt-oss-120b & gpt-oss-20b Model Card. Model card released with the gpt-oss open-weight model family.

- [24] Lehan Pan, Ziyang Tao, Xiao Wang, Zhimeng Zhao, Meng Wang, and Yanyong Zhang. 2026. Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding. _arXiv preprint arXiv:2605.00342_ (2026).

- [25] Qwen Team. 2025. Qwen3 Technical Report. _arXiv preprint arXiv:2505.09388_ (2025).

- [26] Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang. 2016. SQuAD: 100,000+ Questions for Machine Comprehension of Text. In _Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing (EMNLP)_.

- [27] Anish Saxena, Po-An Tsai, Hritvik Taneja, Aamer Jaleel, and Moinuddin Qureshi. 2025. Utility-driven speculative decoding for mixture-of-experts. _arXiv preprint arXiv:2506.20675_ (2025).

- [28] SGLang Project. 2026. Adaptive Speculative Decoding. https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx. SGLang documentation.

- [29] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. 2017. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. In _International Conference on Learning Representations (ICLR)_.

- [30] Wenfeng Wang, Jiacheng Liu, Xiaofeng Hou, Xinfeng Xia, Peng Tang, Mingxuan Zhang, Chao Li, and Minyi Guo. 2025. Moe-speq: Speculative quantized decoding with proactive expert prefetching and offloading for mixture-of-experts. _arXiv preprint arXiv:2511.14102_ (2025).

- [31] Jincheng Xie, Runheng Liu, Heyan Huang, Yawen Ling, Hanbin Dai, Yu Zheng, and Wen Hu. 2026. Less Experts, Faster Decoding: Cost-Aware Speculative Decoding for Mixture-of-Experts. _arXiv preprint arXiv:2607.12696_ (2026).

- [32] Yunfan Xiong, Ruoyu Zhang, Yanzeng Li, and Lei Zou. 2025. Dyspec: Faster speculative decoding with dynamic token tree structure. _World Wide Web_ 28, 3 (2025), 36.

- [33] Zhipu AI / Z.ai. 2025. _GLM-4.7: Reasoning, Coding, and Agentic Abilities_. https://huggingface.co/zai-org/GLM-4.7

- [34] Yanqi Zhou, Tao Lei, Hanxiao Liu, Nan Du, Yanping Huang, Vincent Zhao, Andrew M Dai, Quoc V Le, James Laudon, et al. 2022. Mixture-of-experts with expert choice routing. _Advances in Neural Information Processing Systems_ 35 (2022), 7103–7114.
