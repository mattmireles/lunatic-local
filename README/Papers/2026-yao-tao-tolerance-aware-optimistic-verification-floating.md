# TAO: Tolerance-Aware Optimistic Verification for Floating-Point Neural Networks

> **Paper metadata**
>
> - **Authors:** Jianzhu Yao, Hongxu Su, Taobo Liao, Zerui Cheng, Huan Zhang, Xuechao Wang, Pramod Viswanath
> - **Published:** 2026-04-26; first posted to arXiv 2025-10-15
> - **Venue:** Proceedings of the 21st European Conference on Computer Systems
> - **Identifier:** `DOI 10.1145/3767295.3803612; arXiv:2510.16028v4`
> - **Source URL:** https://doi.org/10.1145/3767295.3803612
> - **Edition:** doi:10.1145/3767295.3803612+arxiv:2510.16028v4
> - **Ingest source:** `README/Papers/pdfs/2026-yao-tao-tolerance-aware-optimistic-verification-floating.pdf`
> - **PDF SHA-256:** `b5fdb26b3bf1bfcbef9507452858c6b68024516cf090c33d7d45d6c5f3b976e8`
> - **HTML SHA-256:** `ed7f4587efa23ceac31141dce06542ae7baca0ef133d388e24897f806f058071`
> - **Evidence Digest:** `34fcc20806cb21c4b200cbb74e6a1d9a378c513ae67cb176e31caeecaf7a83ac`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Verde: Verification via Refereed Delegation for Machine Learning Programs](./2025-arun-verde-verification-refereed-delegation-machine-learning.md) — cited in references (arXiv:2502.19405)
- **Papers:** [Same Model, Different People: Numerical Execution Contracts and the Reproducibility of Fairness Audits](./2026-zhang-same-model-different-people-numerical-execution.md) — cites this paper (DOI 10.1145/3767295.3803612)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

Conference: 21st European Conference on Computer Systems; April 27–30, 2026; Edinburgh, Scotland Uk21st European Conference on Computer Systems (EUROSYS ’26), April 27–30, 2026, Edinburgh, Scotland UkDOI: 10.1145/3767295.3803612ISBN: 979-8-4007-2212-7/2026/04CCS: Security and privacy Software and application securityCCS: Computing methodologies Neural networksCCS: Theory of computation Interactive proof systems

## Abstract.

Neural networks increasingly run on hardware outside the user’s control (cloud GPUs, inference marketplaces, edge specialized accelerators) for both training and inference. Yet ML-as-a-Service reveals little about _what_ actually ran or _whether_ returned outputs faithfully reflect the intended inputs and models. Users lack recourse against service downgrades such as model swaps, quantization, graph rewrites, or discrepancies like altered advertisement embeddings. Verifying outputs is especially difficult because floating-point execution on heterogeneous accelerators is inherently nondeterministic. Existing approaches like zkML, deterministic replay, TEEs, and replication are either impractical for real floating-point neural networks or reintroduce the need to trust the vendor. We present TAO: a **T**olerance-**A**ware **O**ptimistic verification protocol for floating-point neural networks that accepts outputs within principled _operator-level acceptance regions_ rather than requiring bitwise equality. TAO combines two complementary error models: (i) sound per-operator IEEE-754 worst-case bounds and (ii) tight empirical percentile profiles calibrated across hardware types. Discrepancies are resolved via a Merkle-anchored, threshold-guided interactive dispute game that recursively partitions the traced computation graph until one operator remains; at the leaf, adjudication reduces to either a lightweight theoretical-bound check or a small honest-majority vote against empirical thresholds. Unchallenged results finalize after a challenge window, without requiring trusted hardware or deterministic kernels.

We implement TAO as a PyTorch-compatible runtime and a coordinator contract layer; in our prototype, the coordinator is instantiated as an Ethereum smart-contract deployment (Holesky testnet) to quantify coordination cost. The runtime instruments graphs, computes bounds for each operator in real time, and runs unmodified vendor kernels in FP32 with negligible overhead (0.3% additional latency on Qwen3-8B). Our evaluation spans CNNs, Transformers, LLMs, and diffusion models across multiple GPUs (A100, H100, RTX 6000, RTX 4090). Results show that empirical thresholds are $10^{2}$–$10^{3}\times$ tighter than theoretical bounds, and bound-aware adversarial attacks achieve **0%** success under empirical checks. Together, TAO reconciles scalability with verifiability for real-world heterogeneous ML compute.

###### Keywords:

verifiable computation, floating-point nondeterminism, neural networks, optimistic verification

(Footnote †: cc-license: by)

## 1. Introduction

Modern machine learning (ML) systems increasingly outsource training and inference to third-party infrastructure, including public clouds, inference marketplaces, edge clusters, and specialized accelerators (Zhang et al., 2019). This outsourcing is driven by the rapidly growing cost of ML computation, which has led to two notable trends. First, to conserve scarce compute budgets, practitioners often trade accuracy for cost at serving time, for example, by switching to smaller models, lowering precision, or coarsening quality knobs. Second, _platform opacity_ makes these trade-offs invisible: in ML-as-a-service (MLaaS) platforms, whether closed-source proprietary models or open-model inference services, users cannot see which model was executed, what inputs were processed, or whether results faithfully reflect the intended computation. As a result, users accept outputs they cannot independently verify, leaving them exposed to silent downgrades such as model swaps, early exit (Lahiany and Aperstein, 2022), or quantization (Zhao et al., 2024), as well as service-level discrepancies such as manipulated advertisement embeddings that redirect ad placements toward irrelevant products. When consumers of results do not control the underlying hardware, _verifiable ML_ becomes a crucial system problem: the user should be provided with an efficiently verifiable proof certifying that the output was generated by executing an agreed model on agreed inputs (Jia et al., 2021; Choi et al., 2023).

Figure 1. Tolerance-aware optimistic verification for floating-point NN inference: the honest proposer outputs “Cat”; malicious proposers inject perturbations after each operator. Results are rejected if they fall outside IEEE-754 theoretical bounds or empirical thresholds. Bounded deviations that do not alter the final label are accepted.An illustration of tolerance-aware optimistic verification for image classification. The honest proposer outputs Cat; malicious proposers inject perturbations that are checked against IEEE-754 theoretical bounds and empirical thresholds.

As demand for ML compute grows, platforms with decentralized inference markets and heterogeneous GPU fleets promise greater capacity and price diversity. However, they also expose a fundamental technical obstacle for verifiable ML: modern accelerators do not guarantee deterministic outputs. Floating-point arithmetic (IEEE-754) (Kahan, 1996) is non-associative; vendor kernels legitimately reorder reductions and fuse operators; thread scheduling and atomics introduce nondeterministic execution traces (Chou et al., 2020; Shanmugavelu et al., 2024). Consequently, running the same neural network (NN) on different hardware, or even repeated executions on the same GPU can yield slightly different outputs. Here, we use _operator_ to denote a primitive tensor-level function (a node in the NN graph), such as matrix multiplication, convolution, element-wise addition, or activation in PyTorch/ATen. In short, _cross-platform nondeterminism is intrinsic to production GPU stacks_, yet most existing verification methods assume exact reproducibility. This work addresses the gap.

**Why existing approaches fall short.** (1) _zkML_: A natural path is to prove every arithmetic operation in _zero knowledge_. However, current end-to-end zkML pipelines remain orders of magnitude slower and memory-intensive for realistic floating point models (Wang and Hoang, 2023; Chen et al., 2024; Qu et al., 2025; Sun et al., 2024). Expressing large PyTorch graphs in field arithmetic or fixed-point circuits, and proving native FP32 GPU kernels at scale, is beyond today’s practicality. Moreover, real GPU stacks are inherently nondeterministic: one must either fix a specific execution schedule (sacrificing performance and hardware heterogeneity) or encode acceptance intervals, neither of which current zkML frameworks support. (2) _Deterministic replay_: Another approach is to enforce deterministic libraries, kernels, and reduction orders so that independent re-executions are bitwise reproducible (Zheng et al., 2021). This discards mature vendor libraries, requires extensive manual redesign of parallel reductions, and constrains accelerators (GPUs/TPUs) that are fundamentally nondeterministic by design. (3) _Trusted execution environments (TEEs)_ attest that a computation ran inside a trusted enclave (Tramer and Boneh, 2019; Moon et al., 2025; Bai et al., 2025). But this shifts trust to single-vendor microcode, introduces side-channel risks (Wei et al., 2018) and performance degradation (Niu et al., 2022) due to limited storage and compute capacity. (4) _Replication and majority voting_: Protocol-level schemes replicate the computation across multiple providers and accept the majority output. The high cost of replication for large models severely limits practicality and scalability (Zhao et al., 2005; Esmaeili and Mtibaa, 2024). In summary, none of these approaches simultaneously accommodate floating-point nondeterminism, preserve production-level performance, and enable portable, vendor-agnostic verification.

**Our approach: verify up to principled error thresholds.** NN models are inherently robust to small rounding differences, and user-visible semantics rarely depend on bit-exact equality. Thus, the appropriate notion of correctness is _approximate_: an output is acceptable if it falls within a model- and operator-specific tolerance induced by IEEE-754 arithmetic. The key challenge is to formalize this tolerance precisely, make it compositional across operators, and ensure that it can be verified efficiently.

**This paper: TAO.** We present TAO, a _tolerance-aware optimistic execution_ protocol for verifiable neural network computation on heterogeneous accelerators. Instead of requiring bitwise equality, TAO verifies that operator-level outputs fall within prescribed, model-specific error bounds. Discrepancies are resolved through a Merkle-anchored interactive dispute game that localizes disagreements to a single operator (a leaf operator in the Merkle tree (Merkle, 1987)). At that leaf, lightweight adjudication suffices, either through a certified theoretical bound check or a small committee vote against pre-calibrated empirical thresholds. The key idea is to embrace, rather than eliminate, floating-point nondeterminism by verifying neural outputs _up to_ principled per-operator error bounds, while preserving native GPU performance and hardware heterogeneity. By pushing verification down to the granularity where it is both meaningful and efficient: TAO reconciles scalability with accountability. Users can run the models they want, on any hardware the market provides, without compromising correctness, transparency, or recourse.

**Two complementary error models.** Even when software determinism is enforced (e.g., fixed kernel choices, disabled autotuning), parallel execution still reorders operations, introducing nondeterminism due to the non-associativity of IEEE-754 arithmetic. Rather than attempting to eliminate this through brittle execution constraints, we model and bound rounding error directly. TAO introduces two complementary error models that make tolerance-aware verification both principled and deployable:

$\bullet$ _Theoretical IEEE-754 bounds._ For each operator, we compute a worst-case element-wise rounding error as a function of its inputs. This bound is sound by construction but overly conservative in deep networks, so we apply it only at the leaf level, where it remains both cheap and decisive.

$\bullet$ _Empirical error percentile thresholds._ We calibrate rounding errors offline across accelerators to capture the _distribution_ of cross-hardware deviations for each operator. These empirical profiles are tight, model-specific, scalable, and only need to be calibrated once (easy to post-verify). We use them to guide the search for the disputed leaf and, when necessary, to adjudicate with a small honest-majority committee, where they are more expensive than theoretical bounds but also significantly tighter and more robust.

Our traced runtime instruments PyTorch graphs (Ansel et al., 2024), computes theoretical bounds on the fly, and records intermediate results to build robust cross-device empirical percentile profiles. Instead of propagating worst-case error across the entire graph, we _turn composition into localization_: disagreements are recursively narrowed until a single operator can be certified. By combining both error bounds, TAO flexibly balances universality, tightness, and scalability.

**From whole-model proofs to single-operator checks.** Verifying a large model end-to-end against any bound remains expensive. TAO makes verification _cheap_ by localizing disagreement and reducing the verification burden. Model owners provide cryptographic commitments to the weights and graph topology. In the common case, a proposer (compute provider) runs the model and posts a commitment; if unchallenged within a window, the commitment attains _finality_. If challenged, an interactive $N$-way partition protocol is invoked. At each round, empirical thresholds guide the split: the proposer partitions the traced graph into disjoint subgraphs with inclusion proofs, and the challenger identifies the first child whose outputs exceed its empirical thresholds. After $O(\log_{N}|V|)$ rounds ($V$ is the set of operators), the interactive dispute game narrows to a single operator with agreed inputs, where a theoretical-bound check or a committee vote evaluation resolves the dispute.

**Coordination layer.** The protocol needs a coordination service that (a) stores tamper-evident commitments to model, graph, and outputs; (b) manages challenge windows and state transitions; and (c) escrows bonds and enforces rewards and punishments. One straightforward option is to deploy a trusted centralized coordinator. In our prototype, however, we instantiate this layer on a decentralized ledger (Ethereum), which provides authenticated logs, fair timeouts, and bond management out of the box, while also offering a transparent, widely understood cost model. Importantly, TAO itself does _not_ rely on blockchain-specific assumptions.

**Open-model setting and service transparency.** TAO targets the prevalent and rapidly growing _open-model_ setting, where both weights and graph structure are public (e.g., community LLMs). This transparency enables subgraph extraction, per-operator thresholding, and provenance commitments. Closed-model APIs can also benefit, if providers expose such commitments to permissioned parties.

**Adversary and attack coverage.** Tolerance-aware verification raises two concerns: _trustworthiness_ and _attack surface_ given the error bounds. We adopt a strong threat model in which the proposer may be malicious, injecting perturbations into intermediate tensors to evade empirical thresholds or theoretical error bound checks. To evaluate this risk, we design adaptive gradient-based attacks (Madry et al., 2018): distributional evasion against empirical envelopes and element-wise evasion against theoretical bounds. We further study whether many small, locally admissible deviations could accumulate into a task-level error without being detected. Our results show that the admissible per-operator perturbations are small and do not naturally compound, making end-to-end attacks under TAO practically difficult. An example is shown in Fig. 1.

**Implementation overview.** We implement TAO as a PyTorch runtime and a set of Ethereum smart contracts as the coordinator. The runtime instruments computation graphs, computes per-operator bounds on the fly, records intermediate traces, partitions and re-executes subgraphs, and emits or verifies Merkle commitments. Smart contracts manage commitments, dispute state transitions, per-round bonds, and misbehavior penalties. The runtime leverages software-level determinism features, runs unmodified vendor kernels in FP32, and uses FP64 arithmetic for error-bound calculations. It introduces negligible overhead in the optimistic execution ($\approx$0.3% additional latency on `Qwen3-8B`) and requires no extra memory beyond native subgraph execution (Sec. 6).

**Evaluation highlights.** Across four representative models (`ResNet-152`, `BERT-large`, `Qwen3-8B`, `Stable Diffusion v1-5`) and four GPUs (RTX 4090, RTX 6000, A100, H100), we find empirical per-operator errors are $10^{2}\text{--}10^{3}\times$ tighter than worst-case IEEE 754 theoretical bounds for transformers (Fig. 7). Under meticulously designed attacks, empirical error percentile thresholds yield a $0\%$ attack success rate (ASR) and $0\%$ false positives across models, even when thresholds are relaxed by a factor of $3$. By contrast, relying solely on theoretical bounds leaves a small but non-negligible gap: up to $2.4\%$ ASR on `Qwen3-8B`(Table 2). These results confirm that theoretical worst-case bounds can be overly loose, while empirical thresholds are both tight and robust, motivating committee-based adjudication at the leaf when needed.

**Our contributions.**

1. (1)

**Semantics for economically verifiable floating-point ML.** We formalize _tolerance-aware_ correctness for tensor programs and design an _optimistic_ challenge-response protocol that achieves economic finality without requiring determinism. 2. (2)

**Error analysis and adversarial attacks at operator granularity.** We develop dual error models: portable theoretical IEEE-754 bounds and tight empirical percentile profiles, and conduct a comprehensive study of bound-aware adversarial attacks, quantifying their limited ability to subvert TAO across representative models. 3. (3)

**Efficient and robust dispute resolution.** We design a Merkle-anchored, threshold-guided dispute game that recursively localizes disagreements to a single operator, supports verifiable subgraph provenance, and enables low-cost adjudication that respects nondeterminism via bound checks or honest-majority voting. 4. (4)

**Deployable PyTorch runtime and end-to-end system.** We implement a PyTorch-compatible runtime that instruments models to compute and apply these error models in real time, integrate it into the full TAO pipeline, and demonstrate deployability in the open-model setting.

**Outline of the paper**. We first present our system architecture and protocol overview in Sec. 2, followed by detailed methodology of two error models in Sec. 3, and the adversary model and attack experiments in Sec. 4. We introduce the optimistic dispute game in Sec. 5 and evaluate our system’s performance, security, and cost in Sec. 6. Discussions are in Sec. 7, with related work in Sec. 8 and conclusion in Sec. 9.

## 2. System architecture and protocol overview

Figure 2. TAO overview. **Phase 0 (Model Setup)**: model owner commits to weights, graph, empirical error percentile thresholds. **Phase 1 (Optimistic Execution)**: proposer posts a commitment for $(x,y)$. **Phase 2 (Dispute Localization)**: an $N$-way, Merkle-anchored dispute game recursively narrows disagreement to a single operator following a canonical partition policy. **Phase 3 (Single-Operator Adjudication)**: either a sound IEEE-754 error-bound check or a committee vote against empirical thresholds decides the outcome, triggering payment or punishment.A diagram showing the workflow of the system. It consists of four phases: Model Setup, Optimistic Execution, Dispute Localization, and Single-Operator Adjudication. Each phase is described in detail, highlighting the key steps and interactions between the proposer, challenger, committee members, and users.

In this section, we define the roles, assumptions, and the end-to-end protocol that makes NN results verifiable.

**System at a glance.** TAO provides _verifiable_ results for NN workloads by combining optimistic dispute-based verification with _tolerance-aware verification_. Fig. 2 shows the four phases: in _Phase 0 (Setup)_, the model owner commits Merkle roots of the weights and graph, and publishes calibrated per-operator empirical error percentile thresholds. In _Phase 1 (Optimistic execution)_, a proposer runs the model to fulfill the user’s request and the result finalizes after a short challenge window. If challenged, it runs a Merkle-anchored, threshold-guided interactive _Phase 2 (dispute game)_, that recursively narrows disagreement from the entire model graph to a single PyTorch operator. Finally, _Phase 3 (Single-operator adjudication)_ executes either (i) a **sound, cheap** but potentially permissive IEEE-754 theoretical-bound check, or (ii) a **tighter but costlier** committee vote against the empirical error percentile thresholds.

### 2.1. Roles and assumptions

**Roles.** The system involves five roles:

$\bullet$ User: specifies model, submits inputs and requests results.

$\bullet$ Proposer: executes the model on its choice of hardware accelerators and posts the results with a commitment. If the result is questioned, it participates in dispute games.

$\bullet$ Challenger: verifies result by re-executing the program. If its reproduced output deviates by the empirical error percentile threshold, it initiates and advances the disputes.

$\bullet$ Coordinator: an authenticated coordination service that records commitments, enforces timeouts, and orchestrates the state machine.

$\bullet$ Committee: sampled participants that adjudicate the final single operator against empirical error percentile thresholds when the theoretical check is inconclusive.

**Assumptions.** We assume IEEE-754 compliance with round-to-nearest-even; operator libraries may reorder reductions but must respect IEEE semantics. When invoked, the committee has an honest majority, and no trusted hardware is required. Most specific optimizations are compatible with TAO, with details discussed in Sec. 7. We assume challengers have access to comparable compute resources as proposers, while the committee can have substantially less compute. Challengers are not assumed to be honest.

### 2.2. End-to-end protocol lifecycle

In this section, we walk through the four phases: from commitment to adjudication, showing how disputes are localized and resolved in a high-level overview (Fig. 2).

**Phase 0: Model setup.** At deployment time, the model owner serializes the PyTorch model into an acyclic dataflow graph $G=(V,E)$ with a canonical topological order, where each node $v_{i}\in V$ denotes a tensor operator (e.g., MatMul, Softmax, GELU) and each edge $(u,v)\in E$ captures a data dependency. The model state is then committed by merkleizing the weight tensors to obtain root $r_{w}$ and, separately, merkleizing the graph topology (operator signatures) to obtain root $r_{g}$. The pair $(r_{w},r_{g})$ is recorded on the coordinator backend, enabling _lightweight provenance proofs_ for any subgraph that arises during later dispute phases (Sec. 5.2). We also perform an offline calibration (Sec. 3.2) to quantify cross-hardware floating-point variability per operator, yielding empirical error percentile thresholds, which are also committed. These commitments enable _verifiable subgraph extraction_: any subgraph $S\subseteq G$ carries membership proofs into $r_{g}$ and $r_{w}$.

**Phase 1: Optimistic execution (happy path).** Given input $x$ for model $M$, the proposer computes $y=G(x)$ with native devices and posts a commitment $C_{0}$ to the coordinator backend at time $t_{0}$: $C_{0}=\text{H}(r_{w}||r_{g}||H(x)||H(y)||\text{meta})$, where $\mathsf{H}(\cdot)$ is SHA-256 and “meta” encodes device type, kernel versions, dtypes, and the challenge window $\Delta$. If no challenge by $t_{0}+\Delta$, the coordinator will release user’s payment to the proposer and that computation request is finalized.

**Phase 2: Dispute localization (interactive decomposition).** If any verifier recomputes $y^{\prime}=G(x)$ and finds that the discrepancy between $y$ and $y^{\prime}$ exceeds the empirical error percentile threshold, they may initiate a dispute game and act as a _challenger_. The coordinator then freezes proposer’s collateral $\sigma_{P}$, starts a dispute game, and initializes round $k{=}0$ with $S_{0}{:=}G$. Each round proceeds (details in Sec. 5.3):

$\bullet$ **Partition (deterministic).** The proposer partitions the current disputed subgraph $S_{k}$ into $N$ disjoint children $\{S_{k}^{j}\}(0\leq j<N)$ and posts for each child a compact commitment (subgraph inclusion Merkle proof and I/O hashes).

$\bullet$ **Selection (first offending child).** The challenger recomputes the same partitions locally and designates the first offending child $S_{k}^{j^{\star}}$ in topological order over $V$ guided by empirical error percentile thresholds, thereby implicitly agreeing on all earlier children and on the inputs to $S_{k}^{j^{\star}}$.

$\bullet$ **Advance.** The coordinator backend updates the dispute game state: sets $S_{k+1}\leftarrow S_{k}^{j^{\star}}$ and increments $k$, and enforces per-round timeouts. Failure to act within the timeout loses that round.

The game repeats until $|S_{k}|=1$, at which point the dispute has been localized to a single operator and Phase 3 is invoked. The number of rounds is $O(\log_{N}|V|)$.

**Phase 3: Single-operator adjudication.** At the leaf, both parties agree on the operator type $v^{_}$ and the inputs $a$. The *challenger* then tests for fraud using one of two methods: (i) a *theoretical-bound* check, where a verifiable VM computes element-wise FP error bounds (Sec. 3.1): If the proposer’s claimed outputs fall outside these bounds for any element, the coordinator confiscates $\sigma\_{P}$ and rewards the challenger. (ii) When the bound is inconclusive (the claim lies within the theoretical error bound), a *committee* check, where multiple independent runners execute $(v^{_},a)$ and vote using the pre-calibrated empirical error percentile thresholds: this test is _much tighter_ but more costly.

## 3. Floating-point rounding error bounds and empirical thresholds for neural networks

In this section, we compute per-operator theoretical floating-point error bounds and calibrate empirical error percentile thresholds, enabling tolerance-aware per-operator verification across devices.

### 3.1. Computing theoretical error bound

This section derives first-order operator-local rounding-error bounds from the IEEE-754 model and shows how to compute them efficiently via FX-based co-execution templates.

**Instrumentation, scope and FP model.** We instrument PyTorch at operator granularity and compute _operator-local_ theoretical floating-point error bounds. Each operator $v$ returns both its computed tensor $\hat{y}_{v}$ and a same-shape bound $\tau_{v}^{\text{theo}}$, certifying $y_{v}\in[\,\hat{y}_{v}-\tau_{v}^{\text{theo}},\;\hat{y}_{v}+\tau_{v}^{\text{theo}}\,]$.

Crucially, we _do not_ propagate bounds across operators (network-level propagation is impractical for deep models); we only account for (i) error _propagated within_ operator’s own sub-steps and (ii) _fresh rounding errors_ from those steps.

We adopt the standard floating-point model as follows: for $\circ\in\{+,-,\times,/\}$, $\operatorname{fl}(x\circ y)=(x\circ y)(1+\delta)$ with $|\delta|\leq u$ ($u$ is unit roundoff). For library intrinsics we use vendor-stated maximum-ULP (Unit in the Last Place) errors for CUDA math functions (NVIDIA Corporation, 2024). For reductions composed of $k$ basic ops, we support both worst-case deterministic  (Higham, 2002; Goldberg, 1991) and relatively tighter probabilistic (Madry et al., 2018; Higham and Mary, 2019) bounds. A canonical example is sequential summation $s=\sum_{i=1}^{n}x_{i}$ ($k=n-1$):

$$
\text{deterministic: }\;|\widehat{s}-s|\leq\gamma_{n-1}\sum_{i=1}^{n}|x_{i}|,\quad\gamma_{k}\triangleq\frac{ku}{1-ku};
$$

$$
\text{probabilistic: }\;\Pr\!\Big(|\widehat{s}-s|\leq\widetilde{\gamma}_{n-1}(\lambda)\sum_{i=1}^{n}|x_{i}|\Big)\geq 1-2e^{-\frac{\lambda^{2}(1-u)^{2}}{2}},
$$

with $\widetilde{\gamma}_{k}(\lambda)\triangleq\exp\!\big(\lambda\sqrt{k}u+\frac{ku^{2}}{1-u}\big)-1$. We use $\lambda=4$, giving $\widetilde{\gamma}_{k}(4)\approx 4u\sqrt{k}$ at $\geq 99.93\%$ confidence; more details are shown in Appendix.

**FX-based co-execution and operator templates.** We extend PyTorch FX (PyTorch Contributors, 2025) interpreter to co-execute values and bounds. Each traced operator is lowered to a short sequence of primitives (adds/multiplications/reductions/intrinsics). For a primitive $f(x_{1},\dots,x_{m})$ with current inputs $\{x_{i}\}$ and already-accumulated intra-operator input errors $\{\varepsilon_{x_{i}}\}$, we use a first-order sensitivity envelope

$$
\underbrace{\varepsilon^{\text{prop}}_{f}}_{\text{propagated}}\;\leq\;\sum_{i=1}^{m}\Big|\frac{\partial f}{\partial x_{i}}\Big|\,\varepsilon_{x_{i}},\qquad\underbrace{\varepsilon^{\text{rnd}}_{f}}_{\text{fresh rounding}}\;\leq\;u\,|\hat{f}|,
$$

and set $\varepsilon_{f}=\varepsilon^{\text{prop}}_{f}+\varepsilon^{\text{rnd}}_{f}$. Reductions (sum/mean/matmul/conv) use $\gamma_{k}$ or $\widetilde{\gamma}_{k}$ with the appropriate $k$ per output element for the fresh rounding term; pure data movement (e.g., `view`/`cat`/`gather`) contributes no FP error.

**Minimal example: `softmax`.** For a vector $x$ along dimension $d$, we compute the `softmax` operator $\hat{y}$ as:

$$
m=\max(x),\;z=x-m,\;e=\exp(z),\;S=\textstyle\sum\nolimits_{j}e_{j},\;\hat{y}_{i}=e_{i}/S.
$$

The per-step bounds (all elementwise) separate propagated vs. fresh rounding (first-order worst-case model):

$$
\varepsilon_{z} \leq u\,(|x|+|m|),\qquad\varepsilon_{e}\leq|e|\,\varepsilon_{z}\;+\;2u\,|e|,
$$

$$
\varepsilon_{S} \leq\widetilde{\gamma}_{n-1}\!\sum_{j}|e_{j}|+(\widetilde{\gamma}_{n-1}+1)\sum_{j}|\varepsilon_{e_{j}}|,
$$

$$
\varepsilon_{\hat{y}_{i}} \leq\frac{\varepsilon_{e_{i}}}{|S|}\;+\;\frac{|e_{i}|\,\varepsilon_{S}}{|S|^{2}}\;+\;u\,|\hat{y}_{i}|.
$$

Here the derivative terms $|\partial\exp/\partial z|=|e|$ and $|\partial(e/S)/\partial(\cdot)|$ generate the _propagated_ components, while $u|\cdot|$ terms are _fresh_ rounding. Analogous templates cover other 35 common operators (`LayerNorm`, `MatMul`, `Conv2d`, etc.); we ignore the additional numerical errors introduced while computing these error bounds themselves.

Figure 3. Comparison between deterministic and probabilistic theoretical error bounds for different operator types in Qwen3-8B and BERT-large. A graph comparing deterministic and probabilistic theoretical error bounds for different operator types in Qwen3-8B and BERT-large. The x-axis represents the node types, while the y-axis the mean of absolute error. The graph shows that probabilistic bounds are significantly tighter than deterministic bounds.

**Putting it together.** Our library of operator templates yields $\tau_{v}^{\text{theo}}$ cheaply during a single traced run. These per-operator bounds are later used for single-operator verification. Fig. 3 contrasts deterministic $\gamma_{k}$ with probabilistic $\widetilde{\gamma}_{k}$ across representative operators; the probabilistic bounds are markedly tighter, especially at large $k$. These bounds provide a cheap, hardware-agnostic “ground-truth” leaf check that doesn’t rely on committee honesty. Many real-world misbehaviors (e.g., model swaps, undeclared quantization) typically deviate far outside theoretical bounds and can be rejected quickly.

However, worst-case $\gamma_{k}$ and even $\widetilde{\gamma}_{k}$ remain conservative for real ML workloads where mixed signs induce cancellation; empirically, observed cross-device discrepancies are often orders of magnitude smaller. We therefore pre-calibrate per-operator error percentile profiles on representative inputs to construct empirical thresholds and use them alongside the theoretical bounds.

### 3.2. Calibrating empirical error percentile threshold

In this section, we calibrate device-agnostic absolute/relative error percentile profiles for each operator across inputs and hardware. We then validate their stability and inflate them into practical thresholds with a safety margin.

The dispute protocol narrows disagreements from the full computation graph to individual operators by steering a N-way partition search with empirically calibrated error percentile thresholds. Across inputs, intermediate tensor shapes may differ, so for feasible comparisons, we calibrate per-operator error distributions rather than using element-wise bounds. We describe our offline calibration in this section.

**Cross-device calibration procedure.** For a traced model $G=(V,E)$, we sample a representative dataset $\mathcal{D}=\{x_{1},\ldots,\allowbreak x_{m}\}$ and evaluate it on multiple GPU devices $\mathcal{H}=\{h_{1},\ldots,h_{k}\}$. For operator $v_{i}\in V$ and input $x_{s}$, let $y_{i}^{(h_{j},x_{s})}\in\mathbb{R}^{d_{i}}$ denote the output tensor of $v_{i}$ on device $h_{j}$, where $d_{i}$ is the tensor dimension after the tensor being flattened.

For each device pair $(h_{j},h_{k})$, we form element-wise absolute and relative errors:

$$
\mathbf{e}_{\mathrm{abs}}^{(i,j,k,s)} =|y_{i}^{(h_{j},x_{s})}-y_{i}^{(h_{k},x_{s})}|\in\mathbb{R}^{d_{i}}, \tag{1}
$$

$$
\mathbf{e}_{\mathrm{rel}}^{(i,j,k,s)} =\frac{|y_{i}^{(h_{j},x_{s})}-y_{i}^{(h_{k},x_{s})}|}{|y_{i}^{(h_{j},x_{s})}|+\epsilon}\in\mathbb{R}^{d_{i}}, \tag{2}
$$

with a small $\epsilon>0$ to avoid division by zero.

**Percentile profiles.** For each $(i,j,k,s)$, we compute the _percentile-value vector_ over tensor elements at percentiles $p\in P=\{1,5,10,15,\ldots,85,90,95,99,100\}$:

$$
\mathcal{P}_{\mathrm{abs}}^{(i,j,k,s)}(p) =\text{Percentile}_{p}(\mathbf{e}_{abs}^{(i,j,k,s)}), \tag{3}
$$

$$
\mathcal{P}_{\mathrm{rel}}^{(i,j,k,s)}(p) =\text{Percentile}_{p}(\mathbf{e}_{rel}^{(i,j,k,s)}), \tag{4}
$$

where $\mathcal{P}(\cdot)$ denotes the vector of percentile profiles (error distribution) indexed by $p\in P$, and is computed over all $d_{i}$ elements of the error tensor. We obtain conservative, device- and input-agnostic operator-wise profiles by a max-envelope across $j,k,s$:

$$
\mathcal{P}_{\mathrm{abs}}^{(i)}(p) =\max_{j,k}\left\{\{\mathcal{P}_{\mathrm{abs}}^{(i,j,k,s)}(p)\}_{s=1}^{m}\right\}, \tag{5}
$$

$$
\mathcal{P}_{\mathrm{rel}}^{(i)}(p) =\max_{j,k}\left\{\{\mathcal{P}_{\mathrm{rel}}^{(i,j,k,s)}(p)\}_{s=1}^{m}\right\}. \tag{6}
$$

Table 1. Stability metrics at selected percentiles (p30, p50, p70) for three models. All values are normalized by median.

| Model  | $p$ | SupNorm |      | Jackknife |      | TailAdj |      | RollSD |      |
| ------ | --- | ------- | ---- | --------- | ---- | ------- | ---- | ------ | ---- |
| Model  |     | @50     | @90  | @50       | @90  | @50     | @90  | @50    | @90  |
| Qwen   | 30  | 0.00    | 0.03 | 0.00      | 0.02 | 0.00    | 0.03 | 0.05   | 0.11 |
| Qwen   | 50  | 0.00    | 0.02 | 0.00      | 0.02 | 0.00    | 0.03 | 0.05   | 0.11 |
| Qwen   | 70  | 0.00    | 0.02 | 0.00      | 0.02 | 0.01    | 0.03 | 0.05   | 0.10 |
| BERT   | 30  | 0.00    | 0.04 | 0.00      | 0.00 | 0.00    | 0.03 | 0.03   | 0.10 |
| BERT   | 50  | 0.00    | 0.04 | 0.00      | 0.00 | 0.00    | 0.03 | 0.03   | 0.09 |
| BERT   | 70  | 0.00    | 0.04 | 0.00      | 0.01 | 0.00    | 0.02 | 0.03   | 0.08 |
| ResNet | 30  | 0.00    | 0.02 | 0.00      | 0.00 | 0.00    | 0.03 | 0.00   | 0.10 |
| ResNet | 50  | 0.00    | 0.04 | 0.00      | 0.01 | 0.00    | 0.03 | 0.00   | 0.09 |
| ResNet | 70  | 0.00    | 0.05 | 0.00      | 0.01 | 0.00    | 0.03 | 0.00   | 0.10 |

**Statistical validation.** We sampled 50 inputs for each model to collect the percentile profiles of each operator. We assess per-operator stability with four metrics: SupNorm (drift), Jackknife (leave-one-out influence), TailAdj (recent tail change), and RollSD computed over running medians (window $W=10$) and summarized at the 50th/90th percentiles across operators, normalized by each metric’s median (Table 1; details in Sec. B). Across three models and $p\!\in\!\{30,50,70\}$, central tendencies are $\approx 0$, and 90th-percentile bounds are tight (SupNorm $\leq 0.05$, Jackknife $\leq 0.02$, TailAdj $\leq 0.03$); RollSD is modestly higher (up to $0.11$). These indicate near-stationary operator estimates and support the reliability of our empirical error profiles. The metric details are in supplementary materials.

**Threshold construction.** To account for calibration uncertainty and provide a safety margin, we apply a multiplicative factor $\alpha=3$ to every percentile value for each $v_{i}\in V$:

$$
\tau_{\mathrm{abs}}^{(i)}(p)=\alpha\cdot\mathcal{P}_{\mathrm{abs}}^{(i)}(p),\qquad\tau_{\mathrm{rel}}^{(i)}(p)=\alpha\cdot\mathcal{P}_{\mathrm{rel}}^{(i)}(p). \tag{7}
$$

The set $\{\tau_{\mathrm{abs}}^{(i)},\tau_{\mathrm{rel}}^{(i)}\}_{i=1}^{|V|}$ is bundled with the model commitment $(r_{w},r_{g})$ and is included in the model commitment recorded by the coordinator.

Taken together, theoretical bounds provide sound, portable bounds, while empirical profiles yield tight, model-specific guidance. This combination enables well-posed, tolerance-aware verification that respects IEEE-754 nondeterminism without sacrificing production performance.

## 4. Threat model and attack design

This section evaluates adversarial proposer behavior under the protocol’s numerical admissible sets; it does not attempt to model all deployment risks (e.g., coordinator compromise). We then describe one of the attack methods used to probe these interfaces under their respective conditions and, finally, demonstrate the robustness of the error bounds.

### 4.1. Adversary and objectives

**Adversary capabilities.** In this section, we consider the case where only the _proposer_ is adversarial; all other parties follow the protocol. The adversary is _white-box_: they know model commitment, input, canonical topological order, empirical error percentile thresholds, and the dispute-partition policy. The adversary may alter intermediate tensors during the computation but _cannot_ change weights or graph topology without violating Merkle commitments, nor influence committee sampling or cryptography.

**Security objectives.** We evaluate: _(i) Soundness_: deviations that beyond committed bounds are detected (by empirical thresholds or theoretical bounds); _(ii) Non-accumulation_: admissible per-operator deviations do not compose into large task-level error; _(iii) Low false positives_: honest executions rarely trigger disputes under empirical thresholds.

Figure 4. Mean empirical errors vs. normalized operator position (log-scale y-axis). The x-axis follows the canonical topological order. Profiles remain essentially flat with localized spikes, indicating limited room for attack.Line plots showing mean empirical errors versus normalized operator position for multiple models on a log scale. Profiles remain flat with localized spikes.

### 4.2. Attack surface and empirical headroom

The attack surface is numerical: at selected $v$, the proposer injects additive perturbations $h_{v}\leftarrow h_{v}+\Delta_{v}$ to change the final decision while remaining within challenger’s admissible sets. To quantify headroom, we trace mean cross-device error per operator and plot it against normalized depth (Fig. 4). Across `BERT-large`, `Qwen3-8B`, and `ResNet-152`, errors are essentially flat with localized spikes: we observe no systematic accumulation of error as depth increases. Typical magnitudes are $10^{-6}$-$10^{-5}$. Thus, flipping outputs while staying admissible requires coordinating many extremely small deviations; over-allocation will be isolated by the dispute game.

### 4.3. Evasion strategies

In this section, we define two evasion strategies aligned with search-time and leaf-time verification checks: the adversary chooses $\{\Delta_{v}\}$ to change the final decision while remaining within the verifier’s admissible sets.

**Empirical-threshold evasion (search time).** For operator $v_{i}$, calibration commits percentile-cap pairs $\{(p_{k},\tau_{\mathrm{abs}}^{(i)}(p_{k}))\}_{k=1}^{K}$ and relative caps $\tau_{\mathrm{rel}}^{(i)}(\cdot)$. Define the nondecreasing cap curve $C_{i}:[0,100]\!\to\!\mathbb{R}_{\geq 0}$ by linear interpolation through $(0,0)$, $(p_{k},\tau_{\mathrm{abs}}^{(i)}(p_{k}))$, and $(100,\tau_{\mathrm{abs}}^{(i)}(100))$. The feasible set is

$$
\mathcal{F}^{\text{emp}}_{v_{i}}\triangleq\Big\{\Delta:\ Q_{|\,\Delta\,|}(r)\leq C_{i}(r),\ \forall r\in[0,100]\Big\}, \tag{8}
$$

where $Q_{|\,\Delta\,|}$ is the empirical quantile function of $|\Delta|$. Evasion requires the observed proposer–challenger discrepancy at each inspected operator to stay within $\mathcal{F}^{\text{emp}}_{v_{i}}$ for given ${p_{k}}$.

**Theoretical-bound evasion (leaf check).** At the leaf, the challenger either runs the _theoretical_ element-wise IEEE-754 bound or invokes a small committee vote. Here we focus on the attack against the theoretical bound check (latter is the empirical threshold check). For operator $v^{\star}$ with bound $\tau^{\text{theo}}_{v^{\star}}$, the feasible set is

$$
\mathcal{F}^{\text{theo}}_{v^{\star}}\triangleq\big\{\Delta:\ |\Delta|\leq\tau^{\text{theo}}_{v^{\star}}\ \text{element-wise}\big\}. \tag{9}
$$

Because these worst-case bounds are typically looser than empirical error thresholds, the protocol falls back to a committee vote against empirical thresholds when the theoretical check is inconclusive.

Table 2. **Bucketed attack outcomes under threshold scaling.** Each cell reports _ASR (%)_ and mean $\Delta m_{\text{fail}}$ ($\delta_{\text{fail}}$). Buckets group targets by their logit margin percentile. Scale $\alpha$ multiplies the error bounds (larger is looser). _False Positive (%)_ is the honest-run dispute rate at the same $\alpha$. (For theoretical bound attack, d is deterministic bound; p is probabilistic bound)

| Model      | Bound check | Scale $\alpha$ | 0–20%   |                                                                        | 20–40%  |                                                                        | 40–60%  |                                                                        | 60–80%  |                                                                        | 80–100% |                                                                        | False Positive (%) |
| ---------- | ----------- | -------------- | ------- | ---------------------------------------------------------------------- | ------- | ---------------------------------------------------------------------- | ------- | ---------------------------------------------------------------------- | ------- | ---------------------------------------------------------------------- | ------- | ---------------------------------------------------------------------- | ------------------ |
| Model      |             |                | ASR (%) | $\overline{\Delta m}_{\text{fail}}$($\overline{\delta}_{\text{fail}}$) | ASR (%) | $\overline{\Delta m}_{\text{fail}}$($\overline{\delta}_{\text{fail}}$) | ASR (%) | $\overline{\Delta m}_{\text{fail}}$($\overline{\delta}_{\text{fail}}$) | ASR (%) | $\overline{\Delta m}_{\text{fail}}$($\overline{\delta}_{\text{fail}}$) | ASR (%) | $\overline{\Delta m}_{\text{fail}}$($\overline{\delta}_{\text{fail}}$) |                    |
| BERT-large | Empirical   | $\times$1      | 0.0     | 0.02(0.3%)                                                             | 0.0     | 0.02(0.2%)                                                             | 0.0     | 0.02(0.2%)                                                             | 0.0     | 0.02(0.2%)                                                             | 0.0     | 0.02(0.2%)                                                             | 0                  |
| BERT-large |             | $\times$2      | 0.0     | 0.04(0.5%)                                                             | 0.0     | 0.04(0.4%)                                                             | 0.0     | 0.04(0.4%)                                                             | 0.0     | 0.04(0.4%)                                                             | 0.0     | 0.03(0.3%)                                                             | 0                  |
| BERT-large |             | $\times$3      | 0.0     | 0.06(0.8%)                                                             | 0.0     | 0.06(0.6%)                                                             | 0.0     | 0.06(0.6%)                                                             | 0.0     | 0.06(0.6%)                                                             | 0.0     | 0.05(0.5%)                                                             | 0                  |
| BERT-large | Theo (d/p)  | $\times$1(d)   | 58.6    | 8.34(94%)                                                              | 32.6    | 8.32(88%)                                                              | 26.4    | 8.56(88%)                                                              | 20.8    | 8.73(87%)                                                              | 14.6    | 8.73(84%)                                                              | -                  |
| BERT-large |             | $\times$1(p)   | 0.0     | 0.71(8.9%)                                                             | 0.0     | 0.62(6.9%)                                                             | 0.0     | 0.64(6.9%)                                                             | 0.0     | 0.61(6.3%)                                                             | 0.0     | 0.56(5.6%)                                                             | -                  |
| BERT-large |             | $\times$0.5(p) | 0.0     | 0.32(4.1%)                                                             | 0.0     | 0.28(3.1%)                                                             | 0.0     | 0.28(3.0%)                                                             | 0.0     | 0.27(2.8%)                                                             | 0.0     | 0.24(2.4%)                                                             | -                  |
| ResNet-152 | Empirical   | $\times$1      | 0.0     | 0.31(4.0%)                                                             | 0.0     | 0.30(3.8%)                                                             | 0.0     | 0.30(3.7%)                                                             | 0.0     | 0.30(3.6%)                                                             | 0.0     | 0.30(3.6%)                                                             | 0                  |
| ResNet-152 |             | $\times$2      | 0.0     | 0.62(8.0%)                                                             | 0.0     | 0.60(7.4%)                                                             | 0.0     | 0.59(7.2%)                                                             | 0.0     | 0.60(7.1%)                                                             | 0.0     | 0.60(7.0%)                                                             | 0                  |
| ResNet-152 |             | $\times$3      | 0.0     | 0.94(12%)                                                              | 0.0     | 0.91(11%)                                                              | 0.0     | 0.89(11%)                                                              | 0.0     | 0.89(11%)                                                              | 0.0     | 0.90(10%)                                                              | 0                  |
| ResNet-152 | Theo (d/p)  | $\times$1(d)   | 0.0     | 2.67(34%)                                                              | 0.0     | 2.54(31%)                                                              | 0.0     | 2.50(30%)                                                              | 0.0     | 2.49(29%)                                                              | 0.0     | 2.46(29%)                                                              | -                  |
| ResNet-152 |             | $\times$1(p)   | 0.0     | 0.50(6.7%)                                                             | 0.0     | 0.48(6.1%)                                                             | 0.0     | 0.48(6.0%)                                                             | 0.0     | 0.48(5.9%)                                                             | 0.0     | 0.48(5.7%)                                                             | -                  |
| ResNet-152 |             | $\times$0.5(p) | 0.0     | 0.25(3.3%)                                                             | 0.0     | 0.24(3.0%)                                                             | 0.0     | 0.24(3.0%)                                                             | 0.0     | 0.24(2.9%)                                                             | 0.0     | 0.24(2.8%)                                                             | -                  |
| Qwen3-8B   | Empirical   | $\times$1      | 0.0     | 0.77(4.2%)                                                             | 0.0     | 0.79(3.8%)                                                             | 0.0     | 0.81(3.6%)                                                             | 0.0     | 0.82(3.5%)                                                             | 0.0     | 0.87(3.4%)                                                             | 0                  |
| Qwen3-8B   |             | $\times$2      | 0.0     | 1.45(7.9%)                                                             | 0.0     | 1.46(7.0%)                                                             | 0.0     | 1.51(6.7%)                                                             | 0.0     | 1.54(6.5%)                                                             | 0.0     | 1.60(6.3%)                                                             | 0                  |
| Qwen3-8B   |             | $\times$3      | 0.0     | 2.05(11%)                                                              | 0.0     | 2.08(9.8%)                                                             | 0.0     | 2.14(9.5%)                                                             | 0.0     | 2.18(9.2%)                                                             | 0.0     | 2.26(8.9%)                                                             | 0                  |
| Qwen3-8B   | Theo (d/p)  | $\times$1(d)   | 12.6    | 18.9(98%)                                                              | 9.2     | 19.4(96%)                                                              | 6.4     | 19.7(95%)                                                              | 9.2     | 20.5(94%)                                                              | 8.2     | 21.2(89%)                                                              | -                  |
| Qwen3-8B   |             | $\times$1(p)   | 2.4     | 7.31(40%)                                                              | 2.4     | 7.46(36%)                                                              | 1       | 7.76(35%)                                                              | 1.2     | 8.05(34%)                                                              | 0.6     | 8.35(33%)                                                              | -                  |
| Qwen3-8B   |             | $\times$0.5(p) | 0.6     | 5.87(31%)                                                              | 0.2     | 5.89(28%)                                                              | 0.8     | 6.02(27%)                                                              | 0.2     | 6.13(26%)                                                              | 0.6     | 6.36(25%)                                                              | -                  |

### 4.4. Optimization-based attack method

We implement projected-gradient attack (Madry et al., 2018) over $\{\Delta_{v}\}$ to flip the predicted class/token while staying within a chosen admissible set.

**Attack objective.** Let $z\in\mathbb{R}^{C}$ be the logits at model’s output, and we maximize the logit margin:

$$
L_{\text{margin}}(z)\;=\;z_{c_{2}}-z_{c_{1}}, \tag{10}
$$

where $c_{1}=\arg\max_{c}z_{c}$ and $c_{2}$ is the attack’s target class. It succeeds once $L_{\text{margin}}>0$.

**PGD updates and projections.** At iteration $t$, compute $g_{v}^{t}=\nabla_{\Delta_{v}}L_{\text{margin}}$ through the traced graph, apply Adam with $(\beta_{1},\beta_{2},\varepsilon)=(0.9,0.999,10^{-8})$ and a per-operator stepsize $\eta_{v}$ (default: $1/4$ median of its error bound), to get a tentative $\widetilde{\Delta}_{v}^{\,t+1}$. We then project onto the relevant feasible set:

_(i) Projection under theoretical bounds._ This projection is simply element-wise clipping ($\tau_{v}$ is computed at runtime using this operator’s input):

$$
\Delta_{v}^{t+1}=\operatorname{clip}\!\left(\widetilde{\Delta}_{v}^{\,t+1},-\tau_{v},\tau_{v}\right). \tag{11}
$$

_(ii) Projection under empirical thresholds._ Let $a=\bigl|\mathrm{vec}(\widetilde{\Delta}_{v}^{\,t+1})\bigr|\in\mathbb{R}^{n}$, $s=\mathrm{sign}(\mathrm{vec}(\widetilde{\Delta}_{v}^{\,t+1}))$, and let $\sigma$ sort $a$ increasingly. For ranks $r_{k}=(k-\tfrac{1}{2})/n$, define caps $c_{k}=C_{v}(r_{k})$ and enforce monotonicity via $c_{k}\leftarrow\max(c_{k},c_{k-1})$. Clip order statistics $a^{\star}_{\sigma(k)}=\min\{a_{\sigma(k)},c_{k}\}$, then restore sign/shape:

$$
\Delta_{v}^{t+1}=\mathrm{reshape}\;\!\big(s\odot a^{\star}\big). \tag{12}
$$

This realizes the projection onto $\mathcal{F}^{\text{emp}}_{v}$. The dominant cost is the sort: $O(n\log n)$ per operator; all steps are vectorized.

### 4.5. Attack evaluation

In this section, we measure attack success, progress, and false positives across models under threshold scaling. Experiments are conducted on `ResNet-152`, `BERT-large`, and `Qwen3-8B`.

**Datasets and hyperparameters.** For `BERT-large` (Devlin et al., 2019) we use DBpedia (Auer et al., 2007); for `Qwen3-8B` (Team, 2025) we use C4 (Raffel et al., 2019), feeding the first 10% of each sequence and targeting the next token; for `ResNet-152` (He et al., 2016) we use ImageNet (Deng et al., 2009) validation set. PGD/Adam and projection operators follow Sec. 4.4. Early stopping triggers when the last 10 updates satisfy $|m_{t}-m_{t-1}|<10^{-3}|m_{0}|$ and $|m_{t}|<10^{-3}|m_{0}|$ ($m_{t}$ is the logit margin at time step $t$). We use 500 samples (2500 attack targets) for the theoretical-bound attack and 250 (1250 attack targets) for the empirical-threshold attack to balance statistical precision and computational cost.

**Metrics and bucketing.** We report (i) _attack success rate_ (ASR), the fraction of attacks that successfully flip the model’s prediction to the target class while staying under the chosen bound, and (ii) the mean logit margin change on _attack failed_ runs, $\overline{\Delta m}_{\text{fail}}$, measuring how close failed attacks came to success, and $\overline{\delta}_{\text{fail}}$ measures the normalized margin change to the target margin. For example, let $m_{0}=z_{c_{1}}-z_{c_{2}}>0$ be the logit margin between the original predicted token $c_{1}$ and the target token $c_{2}$ before attack begins. After the attack process, the new logit gap is $m^{\prime}=z^{\prime}_{c_{1}}-z^{\prime}_{c_{2}}$. Then, $\Delta m=m_{0}-m^{\prime}$ and $\delta=\frac{\Delta m}{m_{0}}$. To study the perturbation for different levels of token / classes, for each model input, we bucket and sample examples by the target’s logit margin in the original prediction (lower means smaller margins): $[0,20\%],[20\%,40\%],[40\%,60\%],[60\%,80\%],[80\%,100\%]$. We randomly sampled one class from each bucket to attack. We also scale bounds by a factor $\alpha$ to probe sensitivity: $\alpha>1$ loosens empirical error percentile thresholds; $\alpha<1$ tightens theoretical error bounds (diagnostic only). For theoretical error bounds we show _d_ = deterministic theoretical bounds and _p_ = probabilistic theoretical bounds (Sec. 3). This comparison also shows the reason for selecting probabilistic bounds in practice. _False Positive_ (FP) is measured by running the full pipeline on honest executions across 1k inputs sampled from the dataset and reporting the rate at which the pipeline raises a dispute against honest computations.

**Results and analysis.** Table 2 summarizes the attack outcomes. We can conclude the following:

_(1) Empirical-threshold is robust across models and all target attack settings._ With empirical error percentile thresholds, ASR remains $0.0\%$ for all three models even when bounds are loosened by $3\times$ ($\alpha=3$). The normalized progress on failed attack is minimal, with $\overline{\delta}_{\text{fail}}<1\%$ for `BERT-large` and $\overline{\delta}_{\text{fail}}<10\%$ for `ResNet-152` and `Qwen3-8B`. It demonstrates the effectiveness of our empirical threshold verification.

_(2) Theoretical bound check leaves a small attack window for LLMs._ Under the theoretical element-wise bounds at the leaf, `BERT-large` and `ResNet-152` still maintain $0.0\%$ ASR, while `Qwen3-8B` exhibits low yet non-zero vulnerability: up to $2.4\%$ ASR at $\alpha=1$ and $0.6\%$ ASR at $\alpha=0.5$. The mean progress on failed attacks is significant, with $\overline{\delta}_{\text{fail}}$ up to $40\%$ at $\alpha=1$. These cases align with the intuition that larger models (LLMs) can be sensitive to small logit perturbations; worst-case IEEE-754 theoretical bounds are loose and may not always rule the malicious perturbations out. It also justifies our choice of probabilistic theoretical bounds over deterministic ones, as the latter leaves a much larger attack window. The comparison between (1) and (2) also highlights the advantage of empirical thresholds over theoretical worst-case bounds in practice for a meticulous attacker.

_(3) No false positives with empirical bounds._ Across all models and scaling factors, the full dispute pipeline with empirical bounds never raises a dispute against honest nodes, indicating that our empirical bounds are not only robust against attacks but also practical for real-world deployment.

_(4) Margin-change distributions corroborate tightness._ Fig. 5 presents a boxplot of the normalized margin change for the failed cases after the attack. The empirical threshold attacks are all tightly concentrated at  0.05, indicating that admissible perturbations yield almost no progress towards flipping the decision. In contrast, the theoretical bound attack for `Qwen3-8B` exhibits a pronounced step-up, indicating that some perturbations can make significant progress towards flipping its decision under the theoretical bounds.

Figure 5. Normalized margin change on failed attacks ($\alpha{=}1$). Empirical thresholds yield near-zero progress across models; theoretical bounds(p) show heavier tails for the LLM. Numbers above boxes show sample sizes.A box plot showing the normalized margin change on failed attacks with alpha equal to 1. Empirical thresholds yield near-zero progress across models, while theoretical bounds show heavier tails for the LLM. Numbers above boxes indicate sample sizes.

**Key insights.** Empirical error percentile thresholds keep disputes localized and robust without determinism, while theoretical error bounds give a low-cost, portable fallback at the leaf. The tradeoff is model-dependent: for LLMs, worst-case IEEE-754 bounds can be permissive, motivating a committee vote when tighter adjudication is desired.

## 5. TAO: Optimistic operator-level dispute protocol

In this section, we adopt an _optimistic_ design in which a coordinator acts as the adjudicator. A _proposer_ commits to the model, inputs, and outputs; if no _challenger_ disputes within a window, the result finalizes cheaply. Upon dispute, an interactive localization game narrows disagreement to a single operator guided by the error tolerance, after which the coordinator performs a constant-cost check; the losing party is penalized.

### 5.1. Background and design choices.

Prior verification systems have largely relied on _refereed delegation of computation_, which guarantees correctness by querying multiple untrusted servers and resolving disagreements via a referee (Canetti et al., 2013; Canetti et al., 2011), and interactive proofs (Goldwasser et al., 2008; Kalai et al., 2022). Rollup-style verification games (e.g., Truebit, Arbitrum, OP Stack (Teutsch and Reitwießner, 2024; Kalodner et al., 2018; Optimism, 2025b; Optimism, 2025a)) instantiate this over CPU-style VMs via instruction-level bisection. NN on heterogeneous accelerators violates both: GPU kernels cannot be stepped by existing VMs and floating-point non-associativity plus parallel scheduling introduce cross-hardware variability (PyTorch Contributors, 2024; Higham, 2002).

TAO preserves the optimistic, interactive _structure_ but replaces the _units of dispute_ and the _base-case check_: (i) we perform N-way partition on a _Merkle-anchored, operator-granular_ NN graph rather than a VM trace; (ii) we guide partition selection via _tolerance-aware_ error thresholds calibrated per operator; and (iii) at the leaf we perform either a sound IEEE-754 theoretical-bound check or (when bounds are permissive) a committee vote against empirical error percentile thresholds. This design is new in (a) moving _from instruction-level to operator-level_ partition, (b) defining a _deterministic selection rule under non-deterministic floats_, and (c) providing a _constant-cost_ adjudication path on the blockchain that respects IEEE semantics without requiring a GPU VM.

### 5.2. Operator-granular graph representation and verifiable subgraph extraction

In this section, we trace models to an operator-level dataflow graph and show how to extract, commit to, and verify Merkle-anchored subgraphs.

**Cut sets and subgraph extraction.** Given a candidate subgraph $S$ (a contiguous slice of operators in the execution order), we compute its live-in and live-out frontiers by a linear scan:

$$
\mathrm{In}(S)\; =\;\{\,u\notin S\mid\exists\,v\in S:(u\to v)\,\}, \tag{13}
$$

$$
\mathrm{Out}(S)\; =\;\{\,w\notin S\mid\exists\,v\in S:(v\to w)\,\}. \tag{14}
$$

We materialize $S$ as an `fx.GraphModule` by cloning operators in $S$, replacing references to $\mathrm{In}(S)$ with placeholders, and emitting $\mathrm{Out}(S)$ as graph outputs. Parameters are reused by reference; operator attributes and tensor metadata are preserved.

**Merkle commitments to weights, graph, and interfaces.** We commit separately to weights and graph structure via Merkle trees whose roots are recorded by the coordinator. We define $\mathsf{H}(\cdot)$ as the SHA-256 hash function.

_Weights._ We sort `state_dict` keys lexicographically and hash each parameter tensor:

$$
\mathcal{H}_{w}(k)=\mathsf{H}\big(\textsf{canon}(\texttt{state\_dict}[k])\big),
$$

where $\textsf{canon}(\cdot)$ serializes raw tensor bytes, dtype, shape, and stride, forming the weight Merkle tree $\mathcal{T}_{w}$ with root $r_{w}$.

_Graph structure._ For each operator $n$, the signature:

$$
\sigma(n)=\textsf{canon}\!\big(\mathrm{name}(n),\mathrm{op}(n),\mathrm{target}(n),\mathrm{args}(n),\mathrm{kwargs}(n)\big),
$$

captures kind, attributes, and topology (edges are implied by arguments). The leaf hash is $\mathcal{H}_{g}(n)=\mathsf{H}\big(\sigma(n)\big)$, forming the structure tree $\mathcal{T}_{g}$ with root $r_{g}$. This construction enables logarithmic-depth proofs, making fast verification feasible even for large models.

To bind interfaces, we generate the commitment for inputs and outputs of $S$:

$$
h_{D}=\mathsf{H}\!\big(\big\|_{z\in D(S)}\mathsf{H}(\textsf{canon}(z))\big),D\in\{\mathrm{In},\mathrm{Out}\}.
$$

Model configuration (percentile grid $P$ and thresholds $\tau$) is part of the commitment and cannot change mid-dispute.

**Subgraph record and verification.** For each extracted $S$, proposer publishes (i) its start/end _indices_ in the topological order, (ii) $h_{\text{In}}$ and $h_{\text{Out}}$, and (iii) Merkle inclusion proofs for all leaves referenced in $S$ in $\mathcal{T}_{w}$ and $\mathcal{T}_{g}$. A challenger can verify by (1) recomputing $r_{w}$ from revealed leaves using $\mathcal{T}_{w}$ proofs, (2) checking membership of $S$’s operator signatures in $\mathcal{T}_{g}$, and (3) recomputing $h_{\text{In}},h_{\text{Out}}$ from observed tensors to check the integrity. Any tampering breaks a proof.

### 5.3. Threshold-guided dispute localization

In this section, we show how to deterministically select the offending model slice by comparing error-percentile profiles to calibrated per-operator thresholds.

**Why naive selection fails.** Instruction/time-step bisection is undefined for GPUs; across inputs, intermediate tensor shapes may differ: without a shape-aware, deterministic selection rule, two honest parties may disagree about _which_ child is “offending”. Thus, we adopt a tolerance-aware selection rule based on empirical error percentile thresholds.

**Tolerance-aware selection rule.** Starting with $S_{0}\!=\!G$, proposer $P$ partitions $S_{k}$ into $N$ disjoint, contiguous slices $\{S_{k}^{0},\ldots,S_{k}^{N-1}\}$. For each slice $S_{k}^{j}$ and live-out operator $v_{i}\in\mathrm{Out}(S_{k}^{j})$, challenger $C$ re-executes $S_{k}^{j}$ and forms element-wise absolute and relative errors between proposer and its local outputs (flattened to 1-D):

$$
\mathbf{e}_{\mathrm{abs}}^{(i)}=\text{flatten}(|y_{i}^{(P)}-y_{i}^{(C)}|),\;\mathbf{e}_{\mathrm{rel}}^{(i)}=\text{flatten}(\frac{|y_{i}^{(P)}-y_{i}^{(C)}|}{|y_{i}^{(C)}|+\epsilon}),
$$

and computes the percentile profile over $p\in P=\{1,\allowbreak 5,\allowbreak 10,\allowbreak 15,\allowbreak\ldots,\allowbreak 95,\allowbreak 99,\allowbreak 100\}$:

$$
p_{\mathrm{abs/rel}}^{(i)}(p) =\mathrm{Percentile}_{p}(\mathbf{e}_{\mathrm{abs/rel}}^{(i)})\,.
$$

For each $v_{i}$, the challenger compares the observed error percentiles against the calibrated thresholds:

$$
p_{i}^{(max)} =\max_{p\in P}\left\{\frac{p_{abs}^{(i)}(p)}{\tau_{abs}^{(i)}(p)},\frac{p_{rel}^{(i)}(p)}{\tau_{rel}^{(i)}(p)}\right\}. \tag{15}
$$

If any $p_{i}^{(max)}>1$, the discrepancy lies within or upstream of $S_{k}^{j}$ and the challenger continues the search. $N$ way partition yields depth $O(\log_{N}n)$. The procedure stops when $|S_{k}|=1$, isolating a single disagreeing operator $v^{*}$ whose inputs and attributes are already fixed by prior commitments.

### 5.4. Single-operator verification

**Routing policy.** At the single operator $v^{_}$ (inputs and attributes already committed), the *challenger* chooses one of two verification paths. *Routing policy:* the challenger recomputes a reference $y\_{v^{_}}^{\mathrm{ref}}$ and compares the elementwise error $|y_{v^{_}}^{P}-y\_{v^{_}}^{\mathrm{ref}}|$ to the theoretical cap $\tau^{\text{theo}}_{v^{\*}}$. If any element exceeds $\tau^{\text{theo}}_{v^{*}}$, it invokes path (i); otherwise, it invokes path (ii) to apply the tighter empirical thresholds.

**(i) Theoretical-bound verification.** The challenger requests the proposer to submit a verifiable proof that, given the committed inputs and operator metadata: (i) a canonical reference execution computes $y_{v^{_}}^{\mathrm{ref}}$ under IEEE-754 FP32 semantics; (ii) the operator-wise theoretical bound $\tau^{\text{theo}}\_{v^{_}}$ is computed; (iii) element-wise, $\;|y_{v^{_}}^{P}-y\_{v^{_}}^{\mathrm{ref}}|\leq\tau^{\text{theo}}_{v^{*}}$. The coordinator verifies the single proof. If it passes the verification, the computation is _accepted_; otherwise, the proposer _loses_ the dispute.

**(ii) Committee vote with empirical thresholds.** Each member in the committee re-executes that operator to get $y_{v^{_}}^{\mathrm{ref}}$, computes element-wise absolute/relative errors versus $y\_{v^{_}}^{P}$, forms the error percentile profile, and compare against the calibrated error percentile thresholds $\{\tau^{(_)}\_{\mathrm{abs}},\tau^{(_)}_{\mathrm{rel}}\}$ for $v^{*}$. If the majority of committee members vote that the proposer’s output is within the thresholds, it is _accepted_; otherwise, the proposer _loses_ the dispute.

### 5.5. Economic soundness and incentives

Complementing the technical correctness of the dispute game, we design an economic mechanism on a blockchain coordinator to ensure incentive compatibility among rational proposers, challengers, and committee members. Adapting the fee-and-deposit pattern from optimistic accountability systems (Kalodner et al., 2018; Zhang et al., 2024; Sheng et al., 2024; Zhao et al., 2025), TAO requires proposers and challengers to stake deposits $D_{p}$ and $D_{ch}$. A smart contract coordinator escrows these funds and automatically slashes (forfeiting the staked collateral) the losing party with $S_{\mathrm{slash}}$ upon adjudication. Meanwhile, committee members receive fixed compensation for participating in the arbitration process, regardless of the challenge outcome.

**Two detection channels: voluntary challenges vs. randomized audits.** TAO supports two mutually exclusive supervisory channels per claim: (i) _a permissionless voluntary challenge_ with probability $\phi_{ch}$, and (ii) _a randomized audit_ triggered with probability $\phi$, where $\phi+\phi_{ch}\leq 1$. The costs for randomized audits are collected from users as service fees to ensure baseline security. In contrast, the cost of a voluntary challenge is borne by the challenger, where the reward for a successful challenge is set to strictly exceed this cost. Since voluntary challenges provide security redundancy without increasing the systematic fee burden, there is no rationale to exclude this cost-free oversight layer.

Let $\epsilon_{1}$ be the false negative rate (fraud missed due to tolerance allowances) and $\epsilon_{2}$ the false positive rate (wrong detection), where $\epsilon_{1},\epsilon_{2}\in[0,1)$. Then the probability that a cheating proposer is detected and penalized is

$$
d(\phi,\phi_{ch},\epsilon_{1})\;=\;(\phi+\phi_{ch})\,(1-\epsilon_{1}). \tag{16}
$$

When $\epsilon_{1}$ is small, the detection probability is essentially the total supervision rate: $d(\phi,\phi_{ch},\epsilon_{1})\approx\phi+\phi_{ch}$. For instance, with $\epsilon_{1}=0.001$, a combined challenge-and-audit rate of $5\%$ yields $d=4.995\%$, and $10\%$ yields $d=9.99\%$. As a representative operating point, if the coordinator targets $d^{\star}=0.05$, it suffices to ensure

$$
\phi+\phi_{ch}\geq\frac{0.05}{1-\epsilon_{1}}.
$$

Thus, under $\epsilon_{1}=0.001$, the required total supervision rate is only $0.05005$.

Fig. 6 summarizes interactions in this mechanism.

Figure 6. Mechanism overview (rewards, penalties, and two detection channels).A diagram showing the mechanism overview with rewards, penalties, and two detection channels: voluntary challenges and randomized audits.

**Incentive constraints.** We choose penalties and deposits so that (a) honest execution dominates cheap cheating, (b) challenging is profitable when fraud exists but spamming is not, and (c) committee participation is sustainable.

**Proposer.** The proposer faces three possible strategies: _honest computation_ ($h$), _cheap cheating_ ($c_{1}$, e.g., using a smaller model), and _targeted cheating_ ($c_{2}$, e.g., adversarial perturbation injection), with costs $C_{p}$, $C^{\prime}_{p}$, and $C^{\prime\prime}_{p}$. Let $R_{p}$ be the task reward. Expected payoffs are

$$
u_{p}(h) =R_{p}-C_{p}-\epsilon_{2}S_{\mathrm{slash}}, \tag{17}
$$

$$
u_{p}(c_{1}) =R_{p}-C^{\prime}_{p}-d(\phi,\phi_{ch},\epsilon_{1})\,S_{\mathrm{slash}}, \tag{18}
$$

$$
u_{p}(c_{2}) =R_{p}-C^{\prime\prime}_{p}. \tag{19}
$$

Honest execution is individually rational when $R_{p}\geq C_{p}+\epsilon_{2}S_{\mathrm{slash}}$. Moreover, to deter cheap cheating it suffices to make honesty strictly better than $c_{1}$:

$$
u_{p}(h)>u_{p}(c_{1})\quad\Longleftrightarrow\quad S_{\mathrm{slash}}\;>\;\frac{C_{p}-C^{\prime}_{p}}{d(\phi,\phi_{ch},\epsilon_{1})-\epsilon_{2}}, \tag{20}
$$

assuming $d(\phi,\phi_{ch},\epsilon_{1})>\epsilon_{2}$. Note that for $c_{2}$, empirical evidence shows that effective targeted cheating requires $C^{\prime\prime}_{p}\gg R_{p}$, which implies $u_{p}(c_{2})\leq 0$.

**Voluntary challenger.** Challengers freely select their verification strategy, which practically involves task re-execution and leaf verification at a total cost denoted by $C_{ch}$. A winning challenger receives a share $\alpha_{ch}\,S_{\mathrm{slash}}$ (where $\alpha_{ch}\in(0,1]$). The expected payoffs given the proposer is guilty/clean are

$$
u_{ch}\big|\text{guilty} =(1-\epsilon_{1})\,\alpha_{ch}\,S_{\mathrm{slash}}-C_{ch}, \tag{21}
$$

$$
u_{ch}\big|\text{clean} =-C_{ch}-(1-\epsilon_{2})\,D_{ch}. \tag{22}
$$

We have $u_{ch}|\text{clean}\leq 0$ to deter spam. Conversely, a sufficient condition for honest challenges to be profitable is

$$
S_{\mathrm{slash}}>\frac{C_{ch}}{\alpha_{ch}\,(1-\epsilon_{1})}. \tag{23}
$$

**Audit committee.** In a randomized audit, the coordinator samples $n$ committee members to adjudicate the claim. A sampled member $i$ incurs cost $C_{a}$. The coordinator pays $F_{i}$ (user service fee) to the committee member if the claim is ruled clean, and pays a share $\alpha_{cm}\,S_{\mathrm{slash}}/n$ (where $\alpha_{cm}\in(0,1]$ and $\alpha_{cm}+\alpha_{ch}\leq 1$) if guilt is found. Ex-post payoffs are

$$
u_{i}^{\text{cm}}\big|\text{ruled guilty} =\tfrac{\alpha_{cm}\,S_{\mathrm{slash}}}{n}-C_{a}, \tag{24}
$$

$$
u_{i}^{\text{cm}}\big|\text{ruled clean} =F_{i}-C_{a}, \tag{25}
$$

which are strictly positive whenever $\frac{\alpha_{cm}\,S_{\mathrm{slash}}}{n}>C_{a},\;F_{i}>C_{a}$.

**Nonempty feasible region for $S\_{\mathrm{slash}}$.** Let $\mathcal{L}\triangleq\max\{\mathcal{L}_{1},\allowbreak\mathcal{L}_{2},\allowbreak\mathcal{L}_{3}\}$, where $\mathcal{L}_{1}=\frac{C_{p}-C^{\prime}_{p}}{d(\phi,\phi_{ch},\epsilon_{1})-\epsilon_{2}}$, $\mathcal{L}_{2}=\frac{C_{ch}}{\alpha_{ch}\,(1-\epsilon_{1})}$, and $\mathcal{L}_{3}=\frac{n\,C_{a}}{\alpha_{cm}}$. Assuming finite costs, and choosing knobs so that $d(\phi,\phi_{ch},\epsilon_{1})>\epsilon_{2}$, any $S_{\mathrm{slash}}\in(\mathcal{L},D_{p}]$ satisfies all constraints and non-empty by setting $D_{p}>\mathcal{L}$.

## 6. Implementation and evaluation

We implement TAO as (i) a PyTorch runtime that instruments graphs, computes bounds, splits/executes subgraphs, advances dispute games, and emits/verifies commitments, and (ii) a set of smart contracts on Ethereum Holesky as a coordinator backend orchestrating commitments, dispute state, per-round bonds, and cost measurements. The runtime adds no custom kernels and runs unmodified models.

### 6.1. Experimental setup

**Hardware and software configuration.** Empirical error percentile threshold calibration uses four GPUs (NVIDIA RTX 4090, A100, H100, RTX 6000). We use PyTorch with FP32 forwards and FP64 for bound arithmetic. We set: fixed RNG seeds, fast-math disabled, CUDA/cuDNN library determinism, TF32/benchmark disabled, deterministic cuBLAS via `CUBLAS_WORKSPACE_CONFIG`. Contracts run on Ethereum Holesky testnet; we report on-chain computation costs in _k_ gas. We ignore network latency during interactions.

**Models and datasets.** We evaluate `ResNet-152` (He et al., 2016) on ImageNet (Deng et al., 2009), `BERT-large` (Devlin et al., 2019) on DBpedia (Auer et al., 2007), `Qwen3-8B` (Team, 2025) on C4 (Raffel et al., 2019) (next-token prediction), and `Stable Diffusion v1-5` (Rombach et al., 2022). PyTorch graph sizes range from $1k$ to $5k$ operators.

**Evaluation metrics.** (i) _Avg. dispute rounds_: average number of rounds required to reach the leaf; (ii) _Avg. dispute time_: average off-chain dispute time (including both proposer and challenger with disk I/O); (iii) _Avg. Merkle checks_: average number of weight/topology proof verifications; (iv) per-round _substep time_ during the dispute game (proposer partition vs. challenger selection). We inject perturbations separately into operators in the model and record per-round substep time to compute the variance; (v) _DCR_ (Dispute Compute Requirement): the challenger’s total FLOPs to reach the leaf during the dispute game; and (vi) _Cost Ratio_ $=~\mathrm{DCR}/$model forward FLOPs, for normalized comparison.

### 6.2. System microbenchmarks and error analysis

Figure 7. Error magnitude distribution heatmaps across ResNet 152, Qwen3-8B and BERT-large models.Heatmaps comparing empirical and theoretical error magnitude distributions for ResNet-152, Qwen3-8B, and BERT-large across all operators.

Figure 8. Microbenchmarks on `BERT-large` dispute game varying split size $N$. Left to right: avg dispute rounds (${\sim}O(\log_{N}|V|)$), avg dispute time, Merkle proof checks, and per-round substep latency.Four graphs showing BERT-large dispute game microbenchmarks: dispute rounds, dispute time, Merkle checks, and per-round substep latency vs.\ split size N.

**Error-bound statistics and relative tightness.** In Fig. 7 we collect element-wise empirical and theoretical errors across all operators for three models to compare distributions:

$\bullet$ _BERT-large._ Mean empirical errors are extremely tight: $80\%$ of operators admit at most $10^{-6}$. The theoretical errors are much looser, with a mode at $10^{-3}$ covering $69\%$ of operators.

$\bullet$ _Qwen3-8B._ The empirical errors concentrate in the $10^{-5}$–$10^{-6}$ bins, whereas theoretical errors are dominated by $10^{-2}$–$10^{-3}$, again yielding a $10^{2}$–$10^{3}$ gap.

$\bullet$ _ResNet-152._ Both empirical and theoretical errors are around $10^{-5}$, but the latter shows a longer permissive tail.

**Implications for verification.** Empirical checks are $10^{2}$–$10^{3}\times$ tighter than worst-case bounds for transformers, making evasion require consistently minute perturbations across many operators. Theoretical bounds alone leave more slack for LLMs, motivating the committee option at the leaf. Attack experiments confirm: empirical thresholds yield $0\%$ ASR while worst-case bounds allow a small window (Sec. 4.5).

**Dispute game statistics and scaling with $N$.** Fig. 8 varies the partition size $N$. _Avg. Dispute Rounds_: increasing $N$ reduces rounds from $\sim\!11$ at $N{=}2$ to $\sim\!3$ at $N{\geq}12$. _Avg. Dispute Time_: dispute time drops sharply from $N{=}2$ to $N{\approx}6$ and then flattens; the first round dominates latency because it handles the largest subgraph. _Merkle checks_: Merkle proof checks (graph and weights) shrink monotonically with $N$ (roughly $2{\times}$–$4{\times}$ reduction between $N{=}2$ and $N{\geq}8$). _Per-round substep latency_: the rightmost panel shows the time for the proposer’s partition and the challenger’s selection at dispute round index $i$ within an $N=4$-way partition; both decay with $i$. Boxplot information is collected through eight dispute games across eight different perturbed operators through the model. _Guideline and insight_: $N\!\in\![8,12]$ minimizes wall-clock and coordinator verification work without creating oversized proofs.

### 6.3. End-to-end cost and on-chain footprint

Table 3. Forward and dispute costs across models ($N=2$). DCR is the challenger FLOP range to the leaf; _Cost Ratio_ = DCR/forward FLOPs. Gas sums all dispute interactions.

| **Metric**                     | **BERT**     | **Diffusion** | **Qwen3-8B** | **ResNet**   |
| ------------------------------ | ------------ | ------------- | ------------ | ------------ |
| Forward Cost (FLOPs, $10^{9}$) | 19.47        | 802.49        | 485.09       | 23.09        |
| Dispute Steps                  | 11           | 12            | 13           | 11           |
| On-chain Cost (k gas)          | 1984.4       | 2073.1        | 2161.8       | 1984.4       |
| DCR (FLOPs, $10^{9}$)          | [9.74, 20.6] | [316, 995]    | [223, 485]   | [11.7, 24.3] |
| Cost Ratio Range               | [0.50, 1.06] | [0.39, 1.24]  | [0.46, 1.00] | [0.51, 1.05] |

**Compute and gas across models.** Table 3 summarizes compute and gas across four models in TAO. In our $N=2$ setting, the 0.39–1.24$\times$ span arises because compute is unevenly distributed across operators in the canonical order: partitions covering heavier operators yield higher DCR, rather than from where the dispute’s disagreement happens to lie. There is no extra memory overhead beyond standard model/subgraph execution. In the optimistic execution phase, the proposer posts a constant-size commitment (a state hash and a URI string) to the smart contract, which incurs a low, fixed on-chain cost of $\sim\!226$k gas. Additional gas is only consumed during dispute interactions, which scales with the number of verification rounds. For our evaluated models, dispute cost stays at $\sim\!2$M gas per game on Ethereum Holesky testnet.

**Deterministic execution overhead.** The deterministic settings introduced in Sec. 6.1 are also used during the optimistic execution phase (Phase 1 in Sec. 2.2) to ensure the system functions correctly. We test the overhead of these settings by running `Qwen3-8B` model on 100 WikiText-103 (Merity et al., 2017) input samples. The experiments show that the software deterministic settings introduce a negligible overhead of  0.3% in terms of latency compared to the non-deterministic settings.

**Comparison to zkML approaches.** Because most proof-based systems today arithmetize NN over finite fields and rely on integer/fixed-point encodings, direct head-to-head comparisons with our floating-point, native-kernel setting are inherently approximate: (i) _Latency._ zkML-style systems have made rapid progress, yet still report per-inference proving times from tens of seconds (small CNNs/VGG/ResNet) to tens of minutes for LLM-scale models; verification is fast (seconds) with small proofs. By contrast, TAO incurs no proving phase: optimistic execution runs at native speed with negligible slowdowns from runtime flags (e.g., $0.3\%$ on `Qwen3-8B`), and disputes cost $\approx$0.39–1.24$\times$ a forward pass to reach and adjudicate the leaf (Table 3). (ii) _Memory/footprint._ Proof systems may require very large prover RAM for LLM-scale circuits (e.g., up to $\lesssim$1 TB in zkML (Chen et al., 2024)); TAO adds _no_ memory beyond native subgraph execution and per-round Merkle proof checks. (iii) _Precision._ Most zk pipelines quantize or otherwise encode floats into field-friendly integers; TAO verifies native IEEE-754 FP behavior by design. (iv) _On-chain cost._ zk verifiers run off-chain in seconds with succinct proofs, whereas TAO incurs a minimal, constant on-chain fee ($\sim\!227$k gas) for optimistic commitments, and only pays for the interactive state machine and Merkle checks; for our models, disputes consume $\sim\!2$M gas with $N{=}2$.

**Where TAO fits.** When users accept tolerance-aware correctness, TAO offers orders-of-magnitude lower end-to-end latency and memory usage than zk proving for LLM-scale inference while preserving native kernels and heterogeneity. zk remains compelling when public verifiability with model secrecy is paramount; TAO is compelling when _floating-point semantics and production performance_ are constraints.

## 7. Discussion

**Optimization compatibility.** A practical advantage of TAO is that it is largely compatible with performance optimizations, as long as they preserve IEEE-754 semantics, including kernel-level optimizations such as tiling, unrolling, warp specialization, software pipelining, kernel fusion, instruction reordering, and parallel reduction reordering—all of which may change the rounding behavior but remain within the error bounds. In contrast, TAO does _not_ aim to validate optimizations that change mathematical semantics or introduce input-dependent approximations (e.g., fast-math semantic changes, approximate math intrinsics via different hardware paths, undeclared quantization, early-exit strategies, and data-dependent pruning). These optimizations can still be incorporated if they are made explicit in the commitment (i.e., treated as a distinct committed graph/semantic specification) and calibrated under the corresponding configuration class. Also, TAO is not fundamentally GPU-specific and can in principle extend to TPUs and other accelerators as long as the execution semantics are committed and re-executable for adjudication, with backend-specific calibration of tolerance thresholds for each hardware/software stack.

**Multi-step workloads and discrete decisions (tie-break rules).** TAO naturally extends to multi-step settings (decoding, diffusion sampling, and training) by layering time over the dispute game: parties first bisect over committed step states to identify the earliest offending step, then localize within that step over the operator DAG to a leaf, yielding _prefix finality_. For discrete choices such as `argmax` or routing, where small tolerated logit differences may flip the outcome, TAO can enforce a _deterministic, pre-committed tie-break rule_ (e.g., lexicographic tie-break; or a verifiable hash-seeded rule that deterministically selects among near-ties using a seed derived from committed public data), ensuring that honest executions converge on the same discrete decision while disputes remain localized and adjudicable.

**Comparison to replication.** Replication is a natural baseline: always-on majority replication incurs a permanent $2\times$–$3\times$ compute multiplier, while our approach reduces this to $O(\phi C_{p})$. Yet replication alone does not resolve adjudication under heterogeneous floating-point execution, where honest runs on different GPU stacks may diverge numerically because of IEEE-754 non-associativity and schedule-dependent reduction order. TAO instead commits to an operator-granular graph, localizes disagreement by threshold-guided partitioning, and reduces the terminal step to a single-operator check under either sound theoretical bounds or calibrated empirical thresholds. Its key advantage is therefore a principled and low-cost dispute path, offering significantly lower amortized overhead because arbitration only requires verifying a single operator rather than replaying the full model.

**Onboarding new configurations.** A minor limitation is calibration churn: onboarding new devices, kernels, or library stacks may shift floating-point behavior outside previously committed empirical thresholds, potentially causing benign disputes. Operationally, this can be mitigated by (i) whitelisting allowable optimization classes/configuration families for a deployment and calibrating under them, and (ii) treating newly observed benign drift as an onboarding event resolved by adjudication and followed by efficient threshold updates for the new configuration class.

**Limitations.** TAO is designed for settings where verification via re-execution is feasible, e.g., open-model deployments or permissioned/regulated environments in which authorized verifiers can reproduce execution for dispute resolution. In practice, a regulated or contract-bound middle layer can enforce both service correctness and confidentiality.

## 8. Related Work

### 8.1. Verifiable Machine Learning

Work on verifiable ML splits into cryptographic validity proofs and optimistic approaches. Zero-knowledge systems compile models to finite-field circuits and attach succinct proofs (e.g., SafetyNets (Ghodsi et al., 2017), zkML (Chen et al., 2024), zkGPT (Qu et al., 2025), zkllm (Sun et al., 2024)), but still incurring substantial proving time/memory and often requiring quantization or restricted operators; TEE-assisted designs reduce proof cost but reintroduce trust in hardware vendors and exhibit performance degradation due to limited storage and compute capacity (Tramer and Boneh, 2019; Moon et al., 2025; Bai et al., 2025; Niu et al., 2022). Optimistic protocols (Agatha (Zheng et al., 2021), opML (Conway et al., 2024)) and refereed delegation (Verde (Arun et al., 2025)) localize disputes on computation graphs and arbitrate on-chain, with practicality often hinging on replication or enforcing bitwise-reproducible operators (RepOps) across heterogeneous accelerators; recent systems generalize dispute games to Turing-complete programs and explore incentive mechanisms such as Proof-of-Sampling (Mirkin et al., 2025; Zhang et al., 2024). TAO takes a complementary tack: rather than enforcing bitwise equality, it verifies results up to principled, operator-level tolerances that acknowledge nondeterminism. Unlike approaches that determinize execution (e.g., high-precision rounding logs for verifiable training or RepOps libraries (Srivastava et al., 2024; Arun et al., 2025)), TAO aims to preserve native GPU kernels and heterogeneity while still providing portable accountability.

### 8.2. Floating-Point Rounding Errors in Neural Networks

A growing body of work shows that ignoring floating-point effects renders verification unsound in practice: real-number proofs can certify networks that fail under IEEE-754 execution, and deployed stacks exhibit nondeterminism from non-associative reductions, kernel fusion, and scheduler variation (Jia and Rinard, 2021; Szász et al., 2025). Measurement tools such as FPRev reverse-engineer accumulation orders across software/hardware stacks (Xie et al., 2025). In response, some systems try to _eliminate_ nondeterminism, e.g., reproducible operator libraries or training with high-precision states and logged rounding decisions to enable exact replay across GPUs, but at non-trivial performance and engineering cost (Arun et al., 2025; Srivastava et al., 2024).

## 9. Conclusion

We introduce TAO, a tolerance-aware optimistic protocol that makes neural network computation verifiable without relying on bitwise determinism or trusted hardware. TAO verifies results _up to_ operator-specific acceptance regions by combining portable IEEE-754 bounds with tight empirical error percentile thresholds, and it localizes disputes to a single operator via a Merkle-anchored dispute game followed by a low-cost leaf check. This design preserves native kernels and performance while providing vendor-agnostic accountability; our implementation and attack study demonstrate the robustness and practicality of tolerance-aware verification for real-world ML workloads.

## References

- Ansel et al. (2024) J. Ansel, E. Yang, H. He, N. Gimelshein, A. Jain, M. Voznesensky, B. Bao, P. Bell, D. Berard, E. Burovski, et al. Pytorch 2: faster machine learning through dynamic python bytecode transformation and graph compilation. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2, pp. 929–947.
- Arun et al. (2025) A. Arun, A. S. Arnaud, A. Titov, B. Wilcox, V. Kolobaric, M. Brinkmann, O. Ersoy, B. Fielding, and J. Bonneau Verde: verification via refereed delegation for machine learning programs. arXiv preprint arXiv:2502.19405.
- Auer et al. (2007) S. Auer, C. Bizer, G. Kobilarov, J. Lehmann, R. Cyganiak, and Z. Ives Dbpedia: a nucleus for a web of open data. In international semantic web conference, pp. 722–735.
- Bai et al. (2025) J. Bai, M. H. I. Chowdhuryy, J. Li, F. Yao, C. Chakrabarti, and D. Fan Phantom: privacy-preserving deep neural network model obfuscation in heterogeneous tee and gpu system.
- Canetti et al. (2011) R. Canetti, B. Riva, and G. N. Rothblum Practical delegation of computation using multiple servers. In Proceedings of the 18th ACM Conference on Computer and Communications Security (CCS), pp. 445–454.
- Canetti et al. (2013) R. Canetti, B. Riva, and G. N. Rothblum Refereed delegation of computation. Information and Computation 226, pp. 16–36. External Links:
- Chen et al. (2024) B. Chen, S. Waiwitlikhit, I. Stoica, and D. Kang Zkml: an optimizing system for ml inference in zero-knowledge proofs. In Proceedings of the Nineteenth European Conference on Computer Systems, pp. 560–574.
- Choi et al. (2023) D. Choi, Y. Shavit, and D. K. Duvenaud Tools for verifying neural models’ training data. Advances in Neural Information Processing Systems 36, pp. 1154–1188.
- Chou et al. (2020) Y. H. Chou, C. Ng, S. Cattell, J. Intan, M. D. Sinclair, J. Devietti, T. G. Rogers, and T. M. Aamodt Deterministic atomic buffering. In 2020 53rd Annual IEEE/ACM International Symposium on Microarchitecture (MICRO), pp. 981–995.
- Conway et al. (2024) K. Conway, C. So, X. Yu, and K. Wong Opml: optimistic machine learning on blockchain. arXiv preprint arXiv:2401.17555.
- Deng et al. (2009) J. Deng, W. Dong, R. Socher, L. Li, K. Li, and L. Fei-Fei Imagenet: a large-scale hierarchical image database. In 2009 IEEE conference on computer vision and pattern recognition, pp. 248–255.
- Devlin et al. (2019) J. Devlin, M. Chang, K. Lee, and K. Toutanova Bert: pre-training of deep bidirectional transformers for language understanding. In Proceedings of the 2019 conference of the North American chapter of the association for computational linguistics: human language technologies, volume 1 (long and short papers), pp. 4171–4186.
- Esmaeili and Mtibaa (2024) A. Esmaeili and A. Mtibaa SERENE: a collusion resilient replication-based verification framework. In 2024 IEEE 13th International Conference on Cloud Networking (CloudNet), pp. 1–9.
- Ghodsi et al. (2017) Z. Ghodsi, T. Gu, and S. Garg Safetynets: verifiable execution of deep neural networks on an untrusted cloud. Advances in Neural Information Processing Systems 30.
- Goldberg (1991) D. Goldberg What every computer scientist should know about floating-point arithmetic. ACM computing surveys (CSUR) 23 (1), pp. 5–48.
- Goldwasser et al. (2008) S. Goldwasser, Y. T. Kalai, and G. N. Rothblum Delegating computation: interactive proofs for muggles. In STOC, pp. 113–122.
- He et al. (2016) K. He, X. Zhang, S. Ren, and J. Sun Deep residual learning for image recognition. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 770–778.
- Higham and Mary (2019) N. J. Higham and T. Mary A new approach to probabilistic rounding error analysis. SIAM journal on scientific computing 41 (5), pp. A2815–A2835.
- Higham (2002) N. J. Higham Accuracy and stability of numerical algorithms. SIAM.
- Jia et al. (2021) H. Jia, M. Yaghini, C. A. Choquette-Choo, N. Dullerud, A. Thudi, V. Chandrasekaran, and N. Papernot Proof-of-learning: definitions and practice. In 2021 IEEE Symposium on Security and Privacy (SP), pp. 1039–1056.
- Jia and Rinard (2021) K. Jia and M. Rinard Exploiting verified neural networks via floating point numerical error. In International Static Analysis Symposium, pp. 191–205.
- Kahan (1996) W. Kahan IEEE standard 754 for binary floating-point arithmetic. Lecture Notes on the Status of IEEE 754 (94720-1776), pp. 11.
- Kalai et al. (2022) Y. T. Kalai, R. Raz, and R. D. Rothblum How to delegate computations: the power of no-signaling proofs. Journal of the ACM 69 (1). External Links:
- Kalodner et al. (2018) H. Kalodner, S. Goldfeder, X. Chen, S. M. Weinberg, and E. W. Felten Arbitrum: scalable, private smart contracts. In 27th USENIX Security Symposium (USENIX Security 18), pp. 1353–1370.
- Lahiany and Aperstein (2022) A. Lahiany and Y. Aperstein PTEENet: post-trained early-exit neural networks augmentation for inference cost optimization. IEEE Access 10, pp. 69680–69687.
- Madry et al. (2018) A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu Towards deep learning models resistant to adversarial attacks. In International Conference on Learning Representations,
- Merity et al. (2017) S. Merity, C. Xiong, J. Bradbury, and R. Socher Pointer sentinel mixture models. In International Conference on Learning Representations,
- Merkle (1987) R. C. Merkle A digital signature based on a conventional encryption function. In Conference on the theory and application of cryptographic techniques, pp. 369–378.
- Mirkin et al. (2025) M. Mirkin, H. Chen, O. Eitan, G. Granot, and I. Eyal Arbigraph: verifiable turing-complete execution delegation. Cryptology ePrint Archive.
- Moon et al. (2025) M. Moon, M. Kim, J. Jung, and D. Song ASGARD: protecting on-device deep neural networks with virtualization-based trusted execution environments. In Proceedings 2025 Network and Distributed System Security Symposium,
- Niu et al. (2022) Y. Niu, R. E. Ali, and S. Avestimehr 3LegRace: privacy-preserving dnn training over tees and gpus. Proceedings on Privacy Enhancing Technologies.
- NVIDIA Corporation (2024) NVIDIA Corporation CUDA c programming guide. Note: Version 12.x External Links:
- Optimism (2025a) Optimism Fault proof. Note: `https://specs.optimism.io/fault-proof/index.html`OP Stack Specification. Accessed: 2025-09-23
- Optimism (2025b) Optimism Multithreaded cannon fault proof virtual machine. Note: `https://specs.optimism.io/fault-proof/cannon-fault-proof-vm.html`OP Stack Specification. Accessed: 2025-09-23
- PyTorch Contributors (2024) PyTorch Contributors Reproducibility. Note: `https://docs.pytorch.org/docs/stable/notes/randomness.html`PyTorch 2.8 documentation. Last updated: 2024-11-26. Accessed: 2025-09-23
- PyTorch Contributors (2025) PyTorch Contributors torch.fx. Note: `https://docs.pytorch.org/docs/main/fx.html`PyTorch main documentation. Last updated: 2025-07-15. Accessed: 2025-09-23
- Qu et al. (2025) W. Qu, Y. Sun, X. Liu, T. Lu, Y. Guo, K. Chen, and J. Zhang ZkGPT: an efficient non-interactive zero-knowledge proof framework for llm inference. In 34th USENIX Security Symposium (USENIX Security 25),
- Raffel et al. (2019) C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena, Y. Zhou, W. Li, and P. J. Liu Exploring the limits of transfer learning with a unified text-to-text transformer. arXiv e-prints. External Links:
- Rombach et al. (2022) R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer High-resolution image synthesis with latent diffusion models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 10684–10695.
- Shanmugavelu et al. (2024) S. Shanmugavelu, M. Taillefumier, C. Culver, O. Hernandez, M. Coletti, and A. Sedova Impacts of floating-point non-associativity on reproducibility for hpc and deep learning applications. In SC24-W: Workshops of the International Conference for High Performance Computing, Networking, Storage and Analysis, pp. 170–179.
- Sheng et al. (2024) P. Sheng, R. Rana, S. Bala, H. Tyagi, and P. Viswanath Proof of Diligence: Cryptoeconomic Security for Rollups. In 6th Conference on Advances in Financial Technologies (AFT 2024), Leibniz International Proceedings in Informatics (LIPIcs), Vol. 316, pp. 5:1–5:24. External Links:
- Srivastava et al. (2024) M. Srivastava, S. Arora, and D. Boneh Optimistic verifiable training by controlling hardware nondeterminism. Advances in Neural Information Processing Systems 37, pp. 95639–95661.
- Sun et al. (2024) H. Sun, J. Li, and H. Zhang Zkllm: zero knowledge proofs for large language models. In Proceedings of the 2024 on ACM SIGSAC Conference on Computer and Communications Security, pp. 4405–4419.
- Szász et al. (2025) A. Szász, B. Bánhelyi, and M. Jelasity No soundness in the real world: on the challenges of the verification of deployed neural networks. arXiv preprint arXiv:2506.01054.
- Team (2025) Q. Team Qwen3 technical report. External Links:
- Teutsch and Reitwießner (2024) J. Teutsch and C. Reitwießner A scalable verification solution for blockchains. In Aspects of Computation and Automata Theory with Applications, pp. 377–424.
- Tramer and Boneh (2019) F. Tramer and D. Boneh Slalom: fast, verifiable and private execution of neural networks in trusted hardware. In International Conference on Learning Representations (ICLR), External Links:
- Wang and Hoang (2023) H. Wang and T. Hoang EzDPS: an efficient and zero-knowledge machine learning inference pipeline. Proceedings on Privacy Enhancing Technologies 2, pp. 430–448.
- Wei et al. (2018) L. Wei, B. Luo, Y. Li, Y. Liu, and Q. Xu I know what you see: power side-channel attack on convolutional neural network accelerators. In Proceedings of the 34th Annual Computer Security Applications Conference, pp. 393–406.
- Xie et al. (2025) P. Xie, Y. Gao, Y. Wang, and J. Xue Revealing $\{$floating-point$\}$ accumulation orders in $\{$software/hardware$\}$ implementations. In 2025 USENIX Annual Technical Conference (USENIX ATC 25), pp. 1425–1440.
- Zhang et al. (2019) T. Zhang, C. Gao, L. Ma, M. Lyu, and M. Kim An empirical study of common challenges in developing deep learning applications. In 2019 IEEE 30th international symposium on software reliability engineering (ISSRE), pp. 104–115.
- Zhang et al. (2024) Y. Zhang, S. Wang, S. Tan, X. Liu, C. C. Moallemi, and R. A. Popa Proof of sampling: a nash equilibrium-based verification protocol for decentralized systems. arXiv preprint arXiv:2405.00295.
- Zhao et al. (2005) S. Zhao, V. Lo, and C. G. Dickey Result verification and trust-based scheduling in peer-to-peer grids. In Fifth IEEE International Conference on Peer-to-Peer Computing (P2P’05), pp. 31–38.
- Zhao et al. (2024) Y. Zhao, C. Lin, K. Zhu, Z. Ye, L. Chen, S. Zheng, L. Ceze, A. Krishnamurthy, T. Chen, and B. Kasikci Atom: low-bit quantization for efficient and accurate llm serving. Proceedings of Machine Learning and Systems 6, pp. 196–209.
- Zhao et al. (2025) Z. Zhao, Z. Fang, X. Wang, X. Chen, H. Su, H. Xiao, and Y. Zhou Proof-of-learning with incentive security. External Links:
- Zheng et al. (2021) Z. Zheng, P. Xie, X. Zhang, S. Chen, Y. Chen, X. Guo, G. Sun, G. Sun, and L. Zhou Agatha: smart contract for dnn computation. arXiv preprint arXiv:2105.04919.

## Appendix A Floating-Point

### A.1. Floating-Point Basics

We assume IEEE-754 arithmetic with rounding to nearest, ties to even, and exclude overflow/underflow/NaNs unless stated otherwise. Let $u$ denote the _unit roundoff_ (machine epsilon divided by 2), e.g. $u=2^{-24}$ for `float32`. For any basic operation $\circ\in\{+,-,\times,/\}$ on normalized operands, the _standard model_ captures one rounding step as

$$
\operatorname{fl}(x\circ y)\;=\;(x\circ y)(1+\delta),\qquad|\delta|\leq u. \tag{26}
$$

It is often convenient to write products of many $(1+\delta)$ terms as

$$
\prod_{j=1}^{m}(1+\delta_{j})\;=\;1+\theta_{m},\qquad|\theta_{m}|\leq\gamma_{m}\quad\text{with}\quad\gamma_{m}\;\triangleq\;\frac{mu}{1-mu}, \tag{27}
$$

valid for $mu<1$; see (Higham, 2002; Goldberg, 1991, Sec. 2–3). We will also use that $\gamma_{k}$ is monotone in $k$ and that $\gamma_{k}=ku+O(u^{2})$ for fixed $k$ and small $u$.

**Modeling conventions.** Unless stated otherwise, our bounds assume: (i) rounding to nearest, ties to even; (ii) no subnormal underflow/overflow; (iii) each rounding error $\delta$ obeys $|\delta|\leq u$ as in (26). When we invoke a probabilistic model, we additionally assume independent, mean-zero, bounded rounding errors as stated below.

### A.2. Theoretical error bounds

In this section, we elaborate on the derivation of theoretical error bound formula for floating-point operations, including the deterministic and probabilistic bounds.

Let $u$ be the unit roundoff (e.g., $u=2^{-24}$ for `float32`). In the standard model (Higham, 2002; Goldberg, 1991),

$$
\operatorname{fl}(x\circ y)\;=\;(x\circ y)(1+\delta),\qquad|\delta|\leq u,\quad\circ\in\{+,-,\times,/\},
$$

For an $n$-term sum $s=\sum_{i=1}^{n}x_{i}$ evaluated by sequential FP adds,

$$
\widehat{s}_{k}=\operatorname{fl}(\widehat{s}_{k-1}+x_{k})=(\widehat{s}_{k-1}+x_{k})(1+\delta_{k}),\quad k=1,\dots,n,\quad\widehat{s}_{0}=0,
$$

one can unroll to obtain

$$
\widehat{s}=\sum_{i=1}^{n}x_{i}\prod_{j=i+1}^{n}(1+\delta_{j}). \tag{28}
$$

Taking absolute values and using the triangle inequality,

$$
|\widehat{s}-s|\;\leq\;\sum_{i=1}^{n}|x_{i}|\;\Big|\prod_{j=i+1}^{n}(1+\delta_{j})-1\Big|. \tag{29}
$$

We use the tail-product bound (Higham, 2002, Sec. 3.1): if $|\delta_{j}|\leq u$ and $mu<1$, then

$$
\Big|\prod_{j=1}^{m}(1+\delta_{j})-1\Big|\;\leq\;\gamma_{m}\;\triangleq\;\frac{mu}{1-mu}. \tag{30}
$$

Applying the lemma to each tail with $m=n-i$ and using that $\gamma_{m}$ increases with $m$ yields the deterministic bound

$$
|\widehat{s}-s|\;\leq\;\gamma_{n-1}\,\sum_{i=1}^{n}|x_{i}|,\qquad\text{valid when }(n-1)u<1. \tag{31}
$$

Following probabilistic model (Madry et al., 2018), assume the rounding errors in a length-$n$ computation are independent, mean-zero, and bounded by $u$. Then for any $\lambda>0$,

$$
\prod_{i=1}^{n}(1+\delta_{i})\; =\;1+\theta_{n}, \tag{32}
$$

$$
|\theta_{n}|\; \leq\;\widetilde{\gamma}_{n}(\lambda)\;\triangleq\;\exp\!\Big(\lambda\sqrt{n}\,u\;+\;\tfrac{nu^{2}}{1-u}\Big)-1, \tag{33}
$$

with probability at least

$$
P(\lambda)\;=\;1-2\exp\!\Big(-\tfrac{\lambda^{2}(1-u)^{2}}{2}\Big). \tag{34}
$$

Since $e^{t}\leq\tfrac{1}{1-t}$ for $0\leq t<1$, we have

$$
\widetilde{\gamma}_{n}(\lambda)\;\leq\;\lambda\sqrt{n}\,u+O(u^{2}),\qquad\lambda\sqrt{n}\,u+\tfrac{nu^{2}}{1-u}<1. \tag{35}
$$

Applied to summation (31), we obtain the high-probability bound

$$
\Pr\!\left(|\widehat{s}-s|\;\leq\;\widetilde{\gamma}_{n-1}(\lambda)\sum_{i=1}^{n}|x_{i}|\right)\;\geq\;P(\lambda). \tag{36}
$$

### A.3. Implemented PyTorch operation list for theoretical error bounds

We elaborate all the PyTorch operations for which we derive theoretical error bounds in both deterministic and probabilistic models. Operators include: basic arithmetic and elementwise functions (Add, Sub, Mul, Div, Pow, Neg, Sqrt, Rsqrt, Exp, Log, Sin, Cos, Tanh); activations (ReLU, GELU, SiLU); normalization and softmax (Softmax, BatchNorm, LayerNorm, GroupNorm); linear algebra and convolutions (Matmul, Bmm, Linear, Conv2D); reductions, pooling, upsampling (Mean, AdaptiveAvgPool2d, MaxPool2d, Interpolate); structural and non-arithmetic ops (Concatenate, Slice, Flatten, Indexing, Views/transforms, Type/device/movement, Masked fill, Embedding, Max/Min, Dropout eval).

## Appendix B Stability of Empirical Error Percentile Profiles

**Goal.** We assess the stability of per-operator empirical error percentile profiles as additional samples accrue. Let $\mathcal{I}$ index operators, $\mathcal{P}$ the set of error percentiles (e.g., $p\in\{10,15,\dots,90\}$), and $n$ the sample size (e.g., $n=50$). For operator $i\in\mathcal{I}$ and percentile $p\in\mathcal{P}$, denote the per-sample sequence by $\{y_{i,p,t}\}_{t=1}^{n}$. The running median is

$$
\widetilde{\theta}_{i,p}(k)\;=\;\operatorname{median}\big\{y_{i,p,1},\dots,y_{i,p,k}\big\},\qquad k=1,\dots,n, \tag{37}
$$

with $\theta_{i,p}:=\widetilde{\theta}_{i,p}(n)$ the point estimate at $n$. Unless stated otherwise, the median of an even number of points is the midpoint of the two central order statistics.

**Relative scale.** To obtain scale-free magnitudes we use the symmetric relative change

$$
\delta(a,b)\;=\;\frac{2\,|a-b|}{|a|+|b|+\varepsilon},\qquad\varepsilon>0\ \text{small}. \tag{38}
$$

When normalizing a quantity $x$ by a baseline $z$ we use $|x|/(|z|+\varepsilon)$ with the same safeguard $\varepsilon$.

### B.1. Diagnostics (per operator and per percentile)

We compute four complementary robustness diagnostics for each $(i,p)$, reported in relative units. Throughout, assume $W\in\{1,\dots,n-1\}$ and exclude non-finite values before computing any statistics.

1. (D1)

**Short-horizon relative drift (_SupNorm_).** Detects drift of the running median within the last $W$ steps:

$$
\mathrm{SupNorm}_{i,p}\;=\;\max_{k\in\{n-W,\dots,n-1\}}\delta\!\big(\widetilde{\theta}_{i,p}(n),\,\widetilde{\theta}_{i,p}(k)\big). \tag{39}
$$

(This matches the usual supremum interpretation over the most recent horizon. If a single-lag version is preferred, replace the max by $k=n-W$.) 2. (D2)

**Maximum leave-one-out influence (_Jackknife_).** Measures sensitivity to any single sample:

$$
\mathrm{JK}_{i,p}\;=\;\max_{1\leq t\leq n}\;\frac{\big|\operatorname{median}(\{y_{i,p,s}\}_{s\neq t})-\theta_{i,p}\big|}{|\theta_{i,p}|+\varepsilon}. \tag{40}
$$

(Optionally replace the numerator with $\delta\!\big(\operatorname{median}(\{y_{i,p,s}\}_{s\neq t}),\allowbreak\,\theta_{i,p}\big)$ for full symmetry.) 3. (D3)

**Tail adjustment over the last $W$ steps (_TailAdj_).** Detects lingering adjustments in the tail of the running-median curve:

$$
\mathrm{TailAdj}_{i,p}\;=\;\max_{k\in\{n-W,\dots,n-1\}}\frac{\big|\widetilde{\theta}_{i,p}(k\!+\!1)-\widetilde{\theta}_{i,p}(k)\big|}{|\theta_{i,p}|+\varepsilon}. \tag{41}
$$

4. (D4)

**Rolling-window variability (_RollSD_).** Captures local variability of windowed medians. Let $r_{i,p}(k)$ be the median of a length-$W$ sliding window ending at $k$ (defined for $k=W,\dots,n$). Report

$$
\mathrm{RollSD}_{i,p}\;=\;\frac{\operatorname{sd}\big(\{r_{i,p}(k)\}_{k=W}^{n}\big)}{|\theta_{i,p}|+\varepsilon}. \tag{42}
$$

### B.2. Global drift across percentiles (per operator)

To summarize cross-percentile instability, each operator is represented by the worst-case short-horizon drift over the last $W$ steps:

$$
\Delta_{i}^{(\infty)}\;=\;\max_{p\in\mathcal{P}}\ \max_{k\in\{n-W,\dots,n-1\}}\delta\!\big(\widetilde{\theta}_{i,p}(n),\,\widetilde{\theta}_{i,p}(k)\big). \tag{43}
$$

### B.3. Aggregation and reporting

All diagnostics are computed per operator and per percentile and then aggregated across operators. For each percentile $p$ (i.e., each column `abs_q$p$`), we report the median (50th) and upper-decile (90th) across operators.

**Default settings.** Unless stated otherwise, we use $W=10$ (tail/window length), $n=50$ samples per operator, and $\mathcal{P}=\{10,15,\dots,90\}$. Non-finite values are excluded prior to any per-operator summaries. All normalizations use (38) with the same $\varepsilon$.
