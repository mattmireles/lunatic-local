# Randomized Spot Checks Certify Sparse Attention on Any Prompt Stream

> **Paper metadata**
>
> - **Authors:** Yiming He, Chenxi Guo, Kaiwen Zhou, Jiawen Ma, Lei Xu
> - **Published:** 2026-12-15
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.23953v1`
> - **Source URL:** https://arxiv.org/abs/2612.23953v1
> - **Edition:** arxiv:2612.23953v1
> - **Ingest source:** `README/Papers/pdfs/2026-he-randomized-spot-checks-certify-sparse-attention.pdf`
> - **PDF SHA-256:** `6737409cb28b45c4c1204712b62ea0c3c67530e6ea985c1328f1028a6ea72598`
> - **HTML SHA-256:** `ec249d999c7e886cb452cc34d87830627b3fcb50be38370e0fdacea2eb4ccd58`
> - **Evidence Digest:** `07edeab1af5c6ba4d1a9975eed050ed3ee4f0f957ad776e196fbcfb3218caf67`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

A risk guarantee for sparse prefill attention usually rests on a calibration set, and it holds only for prompts exchangeable with that set. We present Assay, which certifies sparse attention online from randomized spot checks. Once the mask of a unit, one head on one prefill chunk, is fixed, Assay recomputes a few uniformly sampled query rows exactly and records the fraction whose output error exceeds a tolerance. As the only randomness is this sampling, the checks give a time-uniform upper bound on the realized error rate, valid for any prompt stream and any bounded loss, including output error. The same checks adapt per-group thresholds, a guard keeps the certified rate below the target, and each tenant of a shared server can get its own guarantee. Checking four rows of each 4,096-query chunk costs 0.1% of dense attention. On Llama-3.1-8B-Instruct, Assay matches offline conformal calibration on a stationary stream (82.1 vs. 82.0 on RULER-64K, 2.18$\times$ vs. 1.99$\times$ speedup) without a calibration set. On a stream that shifts across domains and models, its cumulative row-error rate peaks at 4.4% under a certificate of at most 4.8%, while offline and adaptive conformal calibration reach 7.9% and 5.8% against a 5% target.

## 1 Introduction

**(a) Spot-check a few rows**

layers

heads of one chunk

16 rows, $m=4$ sampled at random

row error $e_{i}$

$\varepsilon=0.1$

$0.31$

$\hat{\ell}_{u}=1/4$, $Y_{u}=\hat{\ell}_{u}/\rho$

**(b) Certified risk over the stream**

dense

$10^{3}$

$10^{4}$

$10^{5}$

$10^{6}$

0

.02

.04

.05

.06

units processed $T$ (log scale)

target $\alpha=0.05$

one 64K prompt

certificate $U_{T}/T$

audited estimate $\hat{Y}_{T}/T$

**(c) One certificate per tenant**

0

.02

.04

.06

fraction of rows with $e_{i}>\varepsilon$

chat $T=2{\times}10^{5}$

code $T=5{\times}10^{4}$

legal $T=2{\times}10^{4}$

audited

certified

$\alpha_{k}$

Figure 1: Assay on the toy stream of Appendix A. **(a)** After the mask of a unit (one head on one chunk) is fixed, four of its query rows are drawn at random and recomputed exactly; one of them has relative output error $0.31$, above the tolerance $\varepsilon=0.1$, so the unit’s audited loss is $1/4$. **(b)** The certificate $U_{T}/T$ bounds the realized fraction of rows above tolerance over all units processed so far, for every $T$ at once. The guard runs the first 896 units densely, after which the certificate stays below the target $\alpha=0.05$ and approaches the audited estimate; one 64K-token prompt is 16,384 units. **(c)** The same audits certify each tenant of a shared server against its own target; the values are those of the three tenants in Table 4.

Long-context models read documents, code repositories, and retrieved evidence spanning hundreds of thousands of tokens, and the prefill pass over such a prompt dominates the time to first token (Fu, 2024). Dynamic sparse attention reduces this cost after training by computing only the query–key pairs likely to matter: MInference assigns structured patterns to heads (Jiang et al., 2024), FlexPrefill and XAttention set per-input budgets from estimated attention (Lai et al., 2025; Xu et al., 2025), SampleAttention samples important columns (Zhu et al., 2024), and DHSA routes query chunks to content-aware key chunks (Xiong et al.,). These methods stop adding keys when a probe estimate crosses a threshold, and nothing bounds how often the result is wrong.

A natural fix is to calibrate the threshold offline with conformal risk control (Angelopoulos et al., 2024): prefill a calibration set densely, record how often each threshold leaves too little attention mass, and pick the smallest threshold whose risk is at most $\alpha$. This guarantee has three costs. It needs a calibration set for every model and workload, prefilled densely. It holds only on average over prompts exchangeable with that set, so it fails under the shifts that serving routinely sees, and adaptive variants recover only a long-run rate without a finite-time bound (Gibbs and Candès, 2021). And it requires a loss that is monotone in the threshold, which retained mass is but the error of the attention output, the quantity that matters downstream, need not be.

Assay takes the randomness out of the data and puts it in the measurement. After the mask of a unit is fixed, it draws a few query rows of the unit uniformly at random, recomputes them with dense attention, and records the fraction whose relative output error exceeds a tolerance $\varepsilon$ (Figure 1a). Since the rows are drawn after the mask is chosen, the audited fraction is an unbiased estimate of the unit’s true fraction whatever the prompt was. The differences between true and audited losses then form a martingale, and a Freedman-type bound (Freedman, 1975) turns the running sum of audits into an upper bound on the realized error rate that holds at every time simultaneously (Figure 1b). No calibration set, exchangeability, or monotone loss is needed, because the guarantee is _design-based_: it rests only on how Assay samples rows, as in survey sampling (Horvitz and Thompson, 1952). The prompt stream can be arbitrary, and even chosen adaptively, as long as it does not anticipate future audits.

On a stationary stream, this buys no accuracy over offline calibration: Assay and offline conformal calibration differ by 0.1 points on RULER-64K and LongBench, with Assay somewhat faster. The difference appears when the stream shifts. On a stream that moves across domains and from one model to another, offline and adaptive conformal calibration let the cumulative row-error rate reach 7.9% and 5.8% against a 5% target, while that of Assay peaks at 4.4% under a certificate of at most 4.8%.

Our contributions are:

- •

**Design-based risk certificates.** Randomized row audits give an unbiased estimate of each unit’s loss, and a time-uniform martingale bound certifies the realized error rate of the whole stream, for any prompts and any bounded loss.

- •

**Output-error targets with row-level audits.** The loss is the fraction of query rows whose output error exceeds a tolerance, which calibration cannot target because it is not monotone; auditing $m$ rows costs a fraction $m/n_{q}$ of a unit’s dense attention.

- •

**Guarded online thresholds.** Per-group thresholds are adapted from the audits without a calibration set, with a bound on how closely they track the target, and a guard makes the certified rate respect the target at every step.

- •

**Per-tenant certificates for shared serving.** The bound holds on any predictable subset of units, so a server can certify every tenant, domain, or model against its own target at once.

## 2 Preliminaries

##### Units.

Prompts are prefilled in chunks of $n_{q}$ queries, as in chunked-prefill serving (Kwon et al., 2023; Agrawal et al., 2024). A _unit_ $u$ is one attention head of one layer on one chunk; it has query rows $Q_{u}$, $|Q_{u}|=n_{q}$, and attends to the $N_{u}$ keys visible to the chunk. Units belong to _groups_ $g(u)$ given by layer, head, and a bucket of $N_{u}$. The prefill of a prompt is a sequence of _steps_, one per layer and chunk, each covering the units of all heads of that layer on that chunk.

##### Row error and unit loss.

For row $i$ of unit $u$, let $o_{i}$ be the output of dense attention and $\tilde{o}_{i}$ that of the sparse mask, and let $e_{i}=\lVert o_{i}-\tilde{o}_{i}\rVert_{2}/\lVert o_{i}\rVert_{2}$. For a tolerance $\varepsilon$, the loss of the unit is the fraction of rows above tolerance,

$$
\ell_{u}=\frac{1}{n_{q}}\sum_{i\in Q_{u}}\mathbf{1}[e_{i}>\varepsilon]\in[0,1]. \tag{1}
$$

Any loss in $[0,1]$ computed from the exact and sparse rows can be used instead, for instance the fraction of rows that retain less than a share $\tau$ of their attention mass. A unit computed densely has $\ell_{u}=0$.

##### Realized risk.

After $T$ units, the realized risk is $R_{T}=L_{T}/T$ with $L_{T}=\sum_{u\leq T}\ell_{u}$. Assay aims to keep $R_{T}\leq\alpha$ for every $T$, with probability at least $1-\delta$ over its own sampling, for whatever prompts arrive. The losses are never observed in full, since computing them requires dense attention.

## 3 Assay

### 3.1 Composing Masks

Assay builds each unit’s mask from structured primitives aligned with sparse kernels (Jiang et al., 2024): the sink and local band, vertical groups of key positions, slash groups of diagonals, and key blocks. A probe of $r$ query rows of the chunk is computed densely, candidate primitives are read off its column, diagonal, and block sums, and primitives are added greedily in order of estimated mass per unit of kernel cost. The resulting nested sequence of masks is cut at the first prefix whose probe estimate $\widehat{F}_{u}$ of retained mass reaches the group’s threshold $\theta_{g(u)}$; a unit falls back to dense attention when no prefix reaches $\theta_{g(u)}$ before its cost exceeds the dense cost, and in particular whenever $\theta_{g(u)}>1$. All primitives of a step are rasterized into one block-and-residual index format and executed by one kernel. The rest of Assay treats the mask builder as a black box with one knob per group; only the thresholds are adapted online.

### 3.2 Row-Sampled Audits

Once the masks of a step are fixed, each unit $u$ is audited independently with probability $\rho$; let $A_{u}\sim\mathrm{Bernoulli}(\rho)$. An audited unit draws $m$ of its rows, $J_{u}\subseteq Q_{u}$, uniformly without replacement and independently of the mask and the probe, computes their exact outputs with dense attention, and compares them with the sparse outputs it has already computed. The audited loss and its importance-weighted contribution are

$$
\hat{\ell}_{u}=\frac{1}{m}\sum_{i\in J_{u}}\mathbf{1}[e_{i}>\varepsilon],\qquad Y_{u}=\frac{A_{u}}{\rho}\,\hat{\ell}_{u}, \tag{2}
$$

and Assay keeps the running sum $\widehat{Y}_{T}=\sum_{u\leq T}Y_{u}$. An audit costs $m$ rows of dense attention against the $n_{q}$ rows of the unit, so the expected audit work is a fraction $\rho m/n_{q}$ of dense attention. The exact rows of an audited unit replace the sparse ones in the output; this only lowers the realized error, and the loss is still charged to the mask as deployed. Appendix C describes the audit kernel and the source of randomness.

### 3.3 Time-Uniform Certificate

Let $v=\frac{1}{\rho m}+\frac{1}{\rho}-1$, $\psi(\nu)=\nu^{2}/(2(1-\nu/3))$, and fix a grid $\nu_{1},\dots,\nu_{K}$ in $(0,1]$ with $\nu_{k}-v\psi(\nu_{k})>0$. The certificate after $T$ units is

$$
U_{T}=U(\widehat{Y}_{T}),\quad U(y)=\min_{k\leq K}\frac{\nu_{k}y+\log(K/\delta)}{\nu_{k}-v\,\psi(\nu_{k})}. \tag{3}
$$

It depends on the audits only through $\widehat{Y}_{T}$, so it costs one scalar update per unit. Proposition 2 shows that $L_{T}\leq U_{T}$ for every $T$ at once with probability at least $1-\delta$, so $U_{T}/T$ certifies the realized risk of the stream at every moment, and a monitor may read it at any time it likes.

### 3.4 Guarded Thresholds

##### Controller.

Each group starts from a conservative threshold $\theta_{g,1}\leq 1$, with no calibration. After each sparse step, every group with units in the step updates

$$
\theta_{g}\leftarrow\max\bigl(\theta_{\min},\ \theta_{g}+\eta\,(\bar{Y}_{g}-\alpha^{\star})\bigr), \tag{4}
$$

where $\bar{Y}_{g}$ is the mean of $Y_{u}$ over the group’s units in the step, $\alpha^{\star}<\alpha$ is an operating target that leaves room for the certificate’s slack, and $\eta$ is a step size. Thresholds rise after audited violations and fall slowly otherwise, as in adaptive conformal inference (Gibbs and Candès, 2021), but the guarantee does not depend on the controller: any rule for choosing thresholds from past audits keeps Proposition 2 valid.

##### Guard.

Let $J=\rho^{-1}\max_{k}\nu_{k}/(\nu_{k}-v\psi(\nu_{k}))$, the largest increase of $U$ per unit. Before a step of $n$ units, Assay runs it sparsely only if

$$
U_{T}+nJ\leq\alpha(T+n), \tag{5}
$$

and densely otherwise. A dense step adds units without adding loss or audit mass, so the certified rate falls; at cold start, the guard runs steps densely until enough units have been seen to afford a sparse one.

### 3.5 Per-Tenant Certificates

A shared server may owe different guarantees to different tenants, domains, or models. Assay keeps a running sum $\widehat{Y}^{(k)}$, a count $T^{(k)}$, a target $\alpha_{k}$, and a guard for each of $G$ tenants, with $\delta/G$ in place of $\delta$ in Equation 3. Membership of a unit in a tenant must be known when the unit is scheduled, which holds for tenants, domains, and models. The audits are shared, so the extra cost is $G$ scalars per step.

**Algorithm 1** Assay for one prefill step of $n$ units.

1: **if** $U(\widehat{Y}_{T})+nJ>\alpha(T+n)$ **then** $\triangleright$ guard

2:   run the step densely; $T\leftarrow T+n$; **return**

3: **end** **if**

4: **for** each unit $u$ of the step **do**

5:   build the mask with threshold $\theta_{g(u)}$ (Sec. 3.1)

6: **end** **for**

7: run all masks with one sparse kernel launch

8: **for** each unit $u$ with $A_{u}=1$ **do**

9:   draw $m$ rows; recompute them exactly; compute $\hat{\ell}_{u}$

10: **end** **for**

11: $\widehat{Y}_{T}\leftarrow\widehat{Y}_{T}+\sum_{u}Y_{u}$; $T\leftarrow T+n$

12: update each $\theta_{g}$ by Equation 4

## 4 Analysis

##### Stream model.

Let $\mathcal{G}_{u}$ contain everything that has happened before the audit of unit $u$ is drawn: all prompts so far, the masks of $u$’s step, and the audit outcomes of earlier steps. Prompts may depend on past audit outcomes, as when an adversary or a feedback loop reacts to the server, but not on the coins $A_{u}$ and rows $J_{u}$ of the current and future steps. Then $\ell_{u}$ is fixed given $\mathcal{G}_{u}$. Proofs are in Appendix B.

###### Proposition 1 (Unbiased audits).

_For every unit, $\mathbb{E}[Y\_{u}\mid\mathcal{G}*{u}]=\ell*{u}$ and $\operatorname{Var}(Y\_{u}\mid\mathcal{G}*{u})\leq v\,\ell*{u}$._

The variance factor is $v=1/m$ when every unit is audited on $m$ rows ($\rho=1$). Auditing all $n_{q}$ rows of a fraction $m/n_{q}$ of the units costs the same but gives $v=(n_{q}+1)/m-1$, about $n_{q}$ times larger, so Assay audits few rows of many units rather than many rows of few.

###### Proposition 2 (Time-uniform certificate).

_For any prompt stream as above,_

$$
\Pr\bigl[\,L_{T}\leq U_{T}\ \text{for all }T\geq 1\,\bigr]\ \geq\ 1-\delta.
$$

The bound needs neither exchangeability nor a monotone loss, and it holds whatever rule chose the thresholds, as long as the rule uses only past audits. Optimizing $\nu$ in Equation 3 gives, up to the resolution of the grid,

$$
\frac{U_{T}}{T}\ \approx\ \frac{\widehat{Y}_{T}}{T}+\sqrt{\frac{2v\,\widehat{Y}_{T}\log(K/\delta)}{T^{2}}},
$$

so the certified rate approaches the audited rate at speed $O\bigl(\sqrt{v\log(K/\delta)/T}\bigr)$. A 64K-token prompt already contributes thousands of units, so the slack is small after a few prompts (Figure 1b).

###### Proposition 3 (Guarded risk).

_On the event of Proposition 2, the guard of Equation 5 ensures $L\_{T}\leq\alpha T$, that is $R\_{T}\leq\alpha$, at every step boundary $T$. Hence the realized risk respects the target at all step boundaries with probability at least $1-\delta$._

The guard is conservative by design: it charges each unit of a step its worst-case increase of the certificate. Its cost is visible only at cold start and after abrupt shifts; elsewhere the controller keeps the audited rate near $\alpha^{\star}$, as the next result shows.

###### Proposition 4 (Tracking).

_For every group, after $t$ sparse steps in which it has units,_

$$
\frac{1}{t}\sum_{s\leq t}\bar{Y}_{g,s}\ \leq\ \alpha^{\star}+\frac{1+\eta/\rho-\theta_{g,1}}{\eta\,t}.
$$

The bound is deterministic and holds for any prompts: when a group’s errors grow, its threshold rises until its units run densely, which stops the growth. The controller has no lower bound on cost; a group whose threshold reaches $\theta_{\min}$ while its audited rate stays below $\alpha^{\star}$ simply runs at the sparsest mask allowed.

###### Corollary 1 (Per-tenant certificates).

_With $G$ tenants, per-tenant sums, and $\delta/G$ in Equation 3, $L^{(k)}*{T}\leq U^{(k)}*{T}$ for all tenants $k$ and all $T$ simultaneously with probability at least $1-\delta$, and per-tenant guards give $R^{(k)}\leq\alpha\_{k}$ for all tenants at every step boundary._

##### Cost.

Relative to dense attention, a unit costs its sparse mask, the probe of $r$ rows, and the audit of $\rho m$ rows in expectation, so the overhead of probing and auditing is about $(r+\rho m)/n_{q}$ of the unit’s dense attention. The certificate, guard, and controller are scalar updates per step. Dense steps forced by the guard are the only other cost, and they occur only while $U_{T}$ is close to $\alpha T$.

| Method             | RULER-64K | LongBench | Row error$\downarrow$ | Certified$\downarrow$ | QK density$\downarrow$ | Speedup      |
| ------------------ | --------- | --------- | --------------------- | --------------------- | ---------------------- | ------------ |
| Dense              | 82.4      | 44.8      | 0.0%                  | 0.0%                  | 100%                   | 1.00$\times$ |
| MInference, 25%    | 79.8      | 43.3      | 11.6%                 | –                     | 27.1%                  | 2.62$\times$ |
| FlexPrefill        | 81.3      | 44.0      | 7.2%                  | –                     | 30.6%                  | 2.30$\times$ |
| Offline CRC        | 82.0      | 44.5      | 3.8%                  | –                     | 35.9%                  | 1.99$\times$ |
| Adaptive conformal | 81.9      | 44.5      | 4.9%                  | –                     | 33.5%                  | 2.11$\times$ |
| DHSA, 25%          | 80.8      | 43.9      | 8.6%                  | –                     | 26.4%                  | 2.48$\times$ |
| Assay              | 82.1      | 44.6      | 3.1%                  | 3.13%                 | 32.8%                  | 2.18$\times$ |

Table 1: Main results on Llama-3.1-8B-Instruct, at target $\alpha=0.05$. Row error is the realized fraction of query rows with relative output error above $\varepsilon=0.10$, and certified is the upper bound $U_{T}/T$ on it, which only Assay provides (largest final certificate over three seeds). Row error, QK density, and the certificate are measured on the RULER-64K stream; QK density is the effective density, including each method’s probes, routing, audits, and dense steps; speedup is in TTFT over dense attention at 64K tokens and batch size 1.

## 5 Experiments

### 5.1 Setup

##### Model and hardware.

We use Llama-3.1-8B-Instruct (Grattafiori et al., 2024) on one A100-80GB GPU, with prefill chunks of 4,096 tokens; the shifted stream switches to Qwen2.5-7B-Instruct (Qwen Team et al., 2024) midway.

##### Configuration.

The tolerance is $\varepsilon=0.10$, the target $\alpha=0.05$, the operating target $\alpha^{\star}=0.03$, and $\delta=0.05$. Every unit is audited ($\rho=1$) on $m=4$ rows, and the mask probe uses $r=32$ rows, so probing and auditing add $(r+\rho m)/n_{q}=36/4{,}096=0.88\%$ of dense work. Every group starts from $\theta_{g,1}=0.95$, a value not calibrated on development data, and the controller uses $\eta=0.02$ and $\theta_{\min}=0.60$, and the certificate uses the grid $\nu_{k}=2^{-(k-1)}$, $k=1,\dots,10$.

##### Streams.

The stationary stream consists of 100 RULER-64K prompts (Hsieh et al., 2024), or 1,638,400 units; row error, density, the certificate, and TTFT are measured on it. We also report LongBench (Bai et al., 2024) scores on its tasks at their native lengths. Three seeds control the order of prompts and the rows drawn for probes and audits; inputs and checkpoints are fixed. The shifted stream has 400 prompts: 100 RULER and 100 PG19 (Rae et al., 2020) prompts with Llama-3.1-8B-Instruct, then 100 code and 100 legal prompts with Qwen2.5-7B-Instruct, so the model switches at prompt 201.

##### Metrics.

The _row-error rate_ is the realized risk $R_{T}$ of the stream, the fraction of query rows whose relative output error exceeds $\varepsilon$, computed against dense attention. The _certificate_ is $U_{T}/T$. _Effective QK density_ is the share of causal query–key products computed, including each method’s probes, routing, or index estimation, Assay’s audits, and the steps its guard runs densely; offline calibration is not charged to inference. TTFT is measured at 64K tokens with batch size 1.

##### Baselines.

We compare with dense attention, MInference at 25% density (Jiang et al., 2024), FlexPrefill (Lai et al., 2025), and DHSA at 25% attention density (Xiong et al.,), whose effective density of 26.4% includes 1.4% for routing and selection. _Offline CRC_ calibrates the thresholds of the same mask builder by conformal risk control (Angelopoulos et al., 2024) on 50 held-out RULER-64K development prompts per model; its loss is the retained mass falling below 0.9, since the row-error loss is not monotone, so its row-error rate is observed rather than guaranteed. _Adaptive conformal_ starts from the CRC thresholds and applies the group update of Equation 4 with $\alpha^{\star}=\alpha=0.05$, $\eta=0.02$, and $\theta_{\min}=0.60$, in the manner of adaptive conformal inference (Gibbs and Candès, 2021), without the certificate and the guard. On the shifted stream we add a _fixed threshold_ of $\theta=0.90$ for all groups.

### 5.2 Main Results

Table 1 gives the results on the stationary stream. Assay and the two calibrated baselines all keep the row-error rate below $\alpha=0.05$, and their quality is close: Assay scores 82.1 on RULER-64K and 44.6 on LongBench, against 82.0 and 44.5 for offline CRC and 81.9 and 44.5 for adaptive conformal, 0.3 and 0.2 points below dense attention. Assay is also somewhat cheaper, at 32.8% effective density and a 2.18$\times$ speedup against 35.9% and 1.99$\times$ for offline CRC. Its realized rate, 3.1%, sits near the operating target $\alpha^{\star}=0.03$, and it is the only method that certifies a bound on that rate, 3.13%, without a calibration set. The uncalibrated baselines are faster, up to 2.62$\times$ for MInference and 2.48$\times$ for DHSA, but leave 7.2–11.6% of rows above tolerance and lose 1.1–2.6 points on RULER-64K. The effective density of Assay combines a mask density of 30.8% and 0.88% of probes and audits on sparse steps with the 1.7% of steps that the guard runs densely: $0.983\times(30.8\%+0.88\%)+0.017\times 100\%=32.8\%$. On a stationary stream, Assay thus matches offline calibration in quality and cost; its advantage lies in what it guarantees when the stream is not stationary.

### 5.3 Shifted Streams and New Models

| Method             | Risk | Cert. | Shift | Dens. |
| ------------------ | ---- | ----- | ----- | ----- |
| Fixed threshold    | 9.1% | –     | 13.4% | 29.7% |
| Offline CRC        | 7.9% | –     | 11.2% | 34.8% |
| Adaptive conformal | 5.8% | –     | 8.7%  | 35.4% |
| Assay              | 4.4% | 4.8%  | 10.2% | 37.5% |

Table 2: The shifted stream of 400 prompts (RULER and PG19 with Llama-3.1-8B-Instruct, then code and legal text with Qwen2.5-7B-Instruct). Risk is the largest cumulative row-error rate over the stream, cert. the largest certificate, shift the row-error rate of the first prompt after a shift, and dens. the final effective QK density.

Table 2 gives the shifted stream. Every baseline lets the cumulative row-error rate exceed $\alpha=0.05$ at some point: 9.1% for a fixed threshold, 7.9% for offline CRC, and 5.8% for adaptive conformal. The cumulative rate of Assay peaks at 4.4%, under a certificate that never exceeds 4.8%, as Propositions 2 and 3 require. The guarantee is on the rate accumulated from the start of the stream, not on every window: the first prompt after a shift has a row-error rate of 10.2% under Assay, more than adaptive conformal’s 8.7%, and the controller and guard pull the cumulative rate back afterwards. Holding the target costs density: Assay ends the stream at 37.5%, the highest of the four, against 35.4% for adaptive conformal and 34.8% for offline CRC, and its guard runs 6.1% of the steps densely (Table 5).

### 5.4 Certificate Tightness

| Units | Audit estimate | Certificate |
| ----- | -------------- | ----------- |
| 1K    | 2.9%           | 4.22%       |
| 10K   | 3.0%           | 3.33%       |
| 100K  | 3.1%           | 3.19%       |
| 1M    | 3.1%           | 3.13%       |

Table 3: Audited estimate $\widehat{Y}_{T}/T$ and certificate $U_{T}/T$ along the stationary stream.

Table 3 follows the certificate along the stationary stream. The certificate lies 1.3 points above the audited estimate after 1K units, fewer than a tenth of the units of one 64K-token prompt, 0.33 points above after 10K, 0.09 after 100K, and 0.03 after 1M, so its slack shrinks with the number of units as Section 4 predicts. Each value follows from Equation 3 with $v=1/4$ and $\log(K/\delta)=\log 200$; at 1M units, for instance, $\nu=1/32$ gives the bound.

### 5.5 Multi-Tenant Serving

| Tenant | $\alpha_{k}$ | Units | True | Audit | Cert. | Dens. |
| ------ | ------------ | ----- | ---- | ----- | ----- | ----- |
| Chat   | 5%           | 200K  | 3.0% | 3.1%  | 3.18% | 31.8% |
| Code   | 5%           | 50K   | 4.0% | 4.1%  | 4.27% | 39.5% |
| Legal  | 2%           | 20K   | 1.1% | 1.2%  | 1.37% | 48.2% |

Table 4: Three tenants certified with $\delta/3$ each from shared audits. True, audit, and cert. are the realized row-error rate, the audited estimate, and the certificate; dens. is the effective QK density.

Table 4 serves three tenants with their own targets, using $\delta/3$ for each certificate (Corollary 1) and one shared set of audits. Every tenant’s realized rate lies below its certificate, and every certificate below the tenant’s target: 3.18% for chat and 4.27% for code against 5%, and 1.37% for legal against 2%. A stricter target costs density: the legal tenant runs at 48.2%, against 31.8% for chat and 39.5% for code. Since the audits are shared, certifying three tenants needs no audit work beyond that of one.

### 5.6 Ablations

| Configuration           | Risk | Cert. | Dens. | Guard |
| ----------------------- | ---- | ----- | ----- | ----- |
| Assay                   | 4.4% | 4.8%  | 37.5% | 6.1%  |
| No guard                | 6.1% | 6.4%  | 32.2% | 0%    |
| No controller           | 2.6% | 4.8%  | 48.6% | 18.4% |
| $\alpha^{\star}=\alpha$ | 4.5% | 4.9%  | 42.0% | 11.7% |
| One global threshold    | 3.6% | 4.1%  | 38.9% | 7.8%  |
| $\rho=0.25$, $m=16$     | 4.2% | 4.9%  | 46.9% | 15.6% |

Table 5: Ablations on the shifted stream. Risk and cert. are the largest cumulative row-error rate and certificate, dens. the final effective QK density, and guard the share of steps the guard runs densely.

Table 5 removes one component at a time on the shifted stream. Without the guard, nothing enforces the target: the cumulative rate reaches 6.1% and the certificate 6.4%, both above $\alpha$, at a density of 32.2% instead of 37.5%. Without the controller, every group stays at its initial threshold $\theta_{g,t}=0.95$, while audits, certificate, and guard remain active; unlike the fixed-threshold baseline of Table 2 ($\theta=0.90$, no guard), the guard still enforces the target, but it does so alone, running 18.4% of the steps densely; the rate stays low, 2.6%, but density rises to 48.6%. Setting $\alpha^{\star}=\alpha$ leaves the controller no headroom below the target, so the guard intervenes on 11.7% of the steps and density rises to 42.0%. One global threshold instead of one per group raises density to 38.9%. Auditing 16 rows of a quarter of the units, with the same expected audit work as four rows of every unit, raises the variance factor $v$ from $0.25$ to $3.25$ (Proposition 1); the looser certificate makes the guard run 15.6% of the steps densely, for a density of 46.9%.

## 6 Related Work

##### Dynamic sparse prefill.

MInference assigns A-shape, vertical-slash, and block-sparse patterns to heads and estimates their indices online (Jiang et al., 2024); FlexPrefill sets per-head patterns and budgets by a cumulative-attention threshold (Lai et al., 2025); SampleAttention and XAttention estimate important columns and blocks from sampled or antidiagonal scores (Zhu et al., 2024; Xu et al., 2025); and DHSA routes query chunks to content-aware key chunks and expands them into tokens (Xiong et al.,). All stop at a heuristic threshold on an estimate and give no bound on how often the result falls short. Assay keeps a structured-primitive mask builder and adds a certified, online choice of its thresholds; it can wrap any of these builders whose budget is controlled by one knob per group.

##### Calibrated and corrected sparsity.

Thresholds can be calibrated offline by conformal risk control (Angelopoulos et al., 2024) or, for non-monotone losses, by Learn then Test (Angelopoulos et al., 2021), both of which require a calibration set exchangeable with deployment. TASC calibrates sparsity online to meet a speedup target in video diffusion, without a bound on error (Entezari Zarch et al., 2026); AMEND audits score margins at earlier decoding steps to predict which key–value blocks to skip, again without a guarantee (Tan et al., 2026); and Delta Attention corrects the shift of sparse outputs toward dense ones (Willette et al., 2025). Assay uses audits of the current outputs as the source of a finite-sample guarantee that needs no calibration set.

##### Sequential and design-based inference.

Freedman’s inequality bounds martingales with bounded increments and controlled variance (Freedman, 1975), Ville’s inequality makes such bounds hold over all times (Ville, 1939), and time-uniform confidence sequences build on both (Howard et al., 2021). Adaptive conformal inference and conformal PID control keep long-run error rates under shift (Gibbs and Candès, 2021; Angelopoulos et al., 2023); Assay adapts its thresholds in the same spirit but certifies the realized rate at every time from its own sampling, in the manner of design-based estimation in survey sampling (Horvitz and Thompson, 1952).

## 7 Conclusion

Assay replaces the calibration set of a risk-controlled sparse attention method with randomized spot checks. Recomputing a few random rows of each unit exactly gives an unbiased audit of its output error, a martingale bound turns the audits into a certificate of the realized error rate that holds at every time and for every prompt stream, a guard keeps that certificate below the target, and the same audits adapt thresholds and certify each tenant of a shared server separately. On a stationary stream it matches offline calibration in quality and cost; on a stream that shifts across domains and models, it is the only method whose cumulative error rate stays below the target, at the price of more computation after shifts.

## Limitations

The guarantee bounds the rate of rows above tolerance over the stream, not the error of any single prompt; a prompt that needs a per-prompt guarantee must be run with a dedicated tenant certificate or densely. The row error is measured per attention operation, and its effect on the final output depends on how errors propagate across layers. The bound assumes that prompts do not anticipate the audit draws, which holds when the draws come from a private random source. The guard charges worst-case increases, so it runs steps densely at cold start and right after abrupt shifts (1.7% of steps on a stationary stream). Because the guarantee is cumulative, a prompt right after a shift can exceed the target, 10.2% in our shifted stream, and holding the cumulative target after shifts raises density, to 37.5% against 35.4% for adaptive conformal calibration.

## References

- Agrawal et al. (2024) A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani, A. Tumanov, and R. Ramjee Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve. In 18th USENIX Symposium on Operating Systems Design and Implementation,
- Angelopoulos et al. (2021) A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, and L. Lei Learn then test: calibrating predictive algorithms to achieve risk control. arXiv preprint arXiv:2110.01052.
- Angelopoulos et al. (2024) A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster Conformal risk control. In International Conference on Learning Representations,
- Angelopoulos et al. (2023) A. N. Angelopoulos, E. J. Candès, and R. J. Tibshirani Conformal PID control for time series prediction. In Advances in Neural Information Processing Systems,
- Bai et al. (2024) Y. Bai, X. Lv, J. Zhang, H. Lyu, J. Tang, Z. Huang, Z. Du, X. Liu, A. Zeng, L. Hou, Y. Dong, J. Tang, and J. Li LongBench: a bilingual, multitask benchmark for long context understanding. arXiv preprint arXiv:2308.14508. External Links:
- Dao (2024) T. Dao FlashAttention-2: faster attention with better parallelism and work partitioning. In International Conference on Learning Representations, External Links:
- Entezari Zarch et al. (2026) H. Entezari Zarch, L. Liu, B. Tang, B. Li, S. Li, and M. Annavaram TASC: sparse attention for video diffusion with user-specified speedup targets. arXiv preprint arXiv:2612.09221.
- Freedman (1975) D. A. Freedman On tail probabilities for martingales. The Annals of Probability 3 (1), pp. 100–118.
- Fu (2024) Y. Fu Challenges in deploying long-context transformers: a theoretical peak performance analysis. arXiv preprint arXiv:2405.08944. External Links:
- Gibbs and Candès (2021) I. Gibbs and E. Candès Adaptive conformal inference under distribution shift. In Advances in Neural Information Processing Systems,
- Grattafiori et al. (2024) A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, et al. The Llama 3 herd of models. arXiv preprint arXiv:2407.21783.
- Horvitz and Thompson (1952) D. G. Horvitz and D. J. Thompson A generalization of sampling without replacement from a finite universe. Journal of the American Statistical Association 47 (260), pp. 663–685.
- Howard et al. (2021) S. R. Howard, A. Ramdas, J. McAuliffe, and J. Sekhon Time-uniform, nonparametric, nonasymptotic confidence sequences. The Annals of Statistics 49 (2), pp. 1055–1080.
- Hsieh et al. (2024) C. Hsieh, S. Sun, S. Kriman, S. Acharya, D. Rekesh, F. Jia, Y. Zhang, and B. Ginsburg RULER: what’s the real context size of your long-context language models?. arXiv preprint arXiv:2404.06654. External Links:
- Jiang et al. (2024) H. Jiang, Y. Li, C. Zhang, Q. Wu, X. Luo, S. Ahn, Z. Han, A. H. Abdi, D. Li, C. Lin, Y. Yang, and L. Qiu MInference 1.0: accelerating pre-filling for long-context LLMs via dynamic sparse attention. In Advances in Neural Information Processing Systems, External Links:
- Kwon et al. (2023) W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica Efficient memory management for large language model serving with PagedAttention. In Proceedings of the 29th Symposium on Operating Systems Principles, pp. 611–626. External Links:
- Lai et al. (2025) X. Lai, J. Lu, Y. Luo, Y. Ma, and X. Zhou FlexPrefill: a context-aware sparse attention mechanism for efficient long-sequence inference. In International Conference on Learning Representations,
- Qwen Team et al. (2024) Qwen Team, A. Yang, B. Yang, et al. Qwen2.5 technical report. arXiv preprint arXiv:2412.15115.
- Rae et al. (2020) J. W. Rae, A. Potapenko, S. M. Jayakumar, C. Hillier, and T. P. Lillicrap Compressive transformers for long-range sequence modelling. In International Conference on Learning Representations, External Links:
- Tan et al. (2026) Z. Tan, W. W. Wang, W. Shao, A. Karkehabadi, H. Homayoun, and A. Sasan AMEND: audited margins enable nonblocking drops in GPU-PIM LLM decoding. arXiv preprint arXiv:2609.09823.
- Ville (1939) J. Ville Étude critique de la notion de collectif. Gauthier-Villars, Paris.
- Willette et al. (2025) J. Willette, H. Lee, and S. J. Hwang Delta attention: fast and accurate sparse attention inference by delta correction. arXiv preprint arXiv:2505.11254.
  [23] S. Xiong, J. Zou, F. Fekri, and Y. J. Cho Long-context modeling with dynamic hierarchical sparse attention for memory-constrained llm inference. In Forty-third International Conference on Machine Learning,
- Xu et al. (2025) R. Xu, G. Xiao, H. Huang, J. Guo, and S. Han XAttention: block sparse attention with antidiagonal scoring. In International Conference on Machine Learning,
- Zhu et al. (2024) Q. Zhu, J. Duan, C. Chen, S. Liu, G. Feng, X. Lv, X. Chuanfu, D. Lin, et al. SampleAttention: near-lossless acceleration of long context LLM inference with adaptive structured sparse attention. arXiv preprint arXiv:2406.15486.

## Appendix A Worked Example

This appendix recomputes Figure 1. The toy model has 32 layers and 32 heads, and chunks have 4,096 tokens, so a 64K-token prompt has 16 chunks and $32\cdot 32\cdot 16=16{,}384$ units, and a step is one layer on one chunk, $n=32$ units. Every unit is audited ($\rho=1$) on $m=4$ rows, with $\varepsilon=0.1$, $\alpha=0.05$, and $\delta=0.05$.

##### One audit.

The four sampled rows of the unit in panel (a) have relative errors 0.02, 0.05, 0.31, and 0.04. One exceeds $\varepsilon$, so $\hat{\ell}_{u}=1/4$ and, with $\rho=1$, $Y_{u}=1/4$.

##### Certificate constants.

With $\rho=1$ and $m=4$, $v=1/4$. The grid is $\nu_{k}=2^{-(k-1)}$ for $k=1,\dots,10$, so $\log(K/\delta)=\log 200=5.298$. The denominators $\nu_{k}-v\psi(\nu_{k})$ are 0.8125, 0.4625, 0.2415, 0.1230, and 0.0620 for $\nu=1,\frac{1}{2},\frac{1}{4},\frac{1}{8},\frac{1}{16}$, and the largest ratio $\nu_{k}/(\nu_{k}-v\psi(\nu_{k}))$ is $1/0.8125=1.231=J$.

##### Cold start.

With no audits, $U_{0}=5.298/0.8125=6.52$. A sparse step needs $6.52+32\cdot 1.231=45.9\leq 0.05\,(T+32)$, that is $T\geq 886$, so the guard runs the first 28 steps, 896 units, densely.

##### After one prompt.

In the toy stream, every sparse unit has audited loss 0.03 on average. At the end of the first prompt, $T=16{,}384$ and $\widehat{Y}_{T}=0.03\cdot(16{,}384-896)=464.6$. The grid values $\nu=\frac{1}{2},\frac{1}{4},\frac{1}{8}$ give $513.8$, $503.0$, and $515.4$, so $U_{T}=503.0$ and the certified rate is $0.0307$, against the audited rate $0.0284$. The guard admits the next step, since $503.0+39.4=542.4\leq 0.05\cdot 16{,}416=820.8$. After about $10^{6}$ units, the certified rate is $0.0303$ against an audited rate of $0.0300$.

##### Tenants.

Panel (c) uses the audited totals of the $G=3$ tenants of Table 4, so $\log(KG/\delta)=\log 600=6.397$:

- •

_chat_: $T=2\cdot 10^{5}$ units with $\widehat{Y}=6{,}200$ (rate 0.031); $\nu=\frac{1}{16}$ gives $U=6{,}353$, a certified rate of 0.0318 against $\alpha_{1}=0.05$;

- •

_code_: $T=5\cdot 10^{4}$ with $\widehat{Y}=2{,}050$ (0.041); $\nu=\frac{1}{8}$ gives $U=2{,}136$, or 0.0427 against $\alpha_{2}=0.05$;

- •

_legal_: $T=2\cdot 10^{4}$ with $\widehat{Y}=240$ (0.012); $\nu=\frac{1}{2}$ gives $U=273.3$, or 0.0137 against $\alpha_{3}=0.02$.

All three certificates hold simultaneously with probability at least 0.95.

## Appendix B Proofs

##### Proposition 1.

Given $\mathcal{G}_{u}$, the mask and hence the errors $e_{i}$ of all rows of $u$ are fixed, and $J_{u}$ is a uniform sample of $m$ rows without replacement, so $\mathbb{E}[\hat{\ell}_{u}\mid\mathcal{G}_{u}]=\ell_{u}$ and $\operatorname{Var}(\hat{\ell}_{u}\mid\mathcal{G}_{u})=\frac{\ell_{u}(1-\ell_{u})}{m}\cdot\frac{n_{q}-m}{n_{q}-1}\leq\frac{\ell_{u}}{m}$. Since $A_{u}$ is independent of $J_{u}$, $\mathbb{E}[Y_{u}\mid\mathcal{G}_{u}]=\ell_{u}$ and

$$
\mathbb{E}[Y_{u}^{2}\mid\mathcal{G}_{u}] =\frac{\mathbb{E}[\hat{\ell}_{u}^{2}]}{\rho}\leq\frac{1}{\rho}\Bigl(\frac{\ell_{u}}{m}+\ell_{u}^{2}\Bigr),
$$

$$
\operatorname{Var}(Y_{u}\mid\mathcal{G}_{u}) \leq\frac{\ell_{u}}{\rho m}+\ell_{u}^{2}\Bigl(\frac{1}{\rho}-1\Bigr)\leq v\,\ell_{u},
$$

using $\ell_{u}\leq 1$.

##### Proposition 2.

Let $X_{u}=\ell_{u}-Y_{u}$. Given $\mathcal{G}_{u}$, $X_{u}$ has mean zero, $X_{u}\leq\ell_{u}\leq 1$, and variance at most $v\ell_{u}$. For a random variable $X\leq 1$ with mean zero and variance $\sigma^{2}$, and $0\leq\nu<3$, $\mathbb{E}e^{\nu X}\leq\exp\bigl(\sigma^{2}(e^{\nu}-1-\nu)\bigr)\leq\exp\bigl(\sigma^{2}\psi(\nu)\bigr)$ (Freedman, 1975). Hence, for each $k$,

$$
M^{(k)}_{T}=\exp\Bigl(\nu_{k}\sum_{u\leq T}X_{u}-v\,\psi(\nu_{k})\,L_{T}\Bigr)
$$

is a nonnegative supermartingale with $M^{(k)}_{0}=1$, and Ville’s inequality (Ville, 1939) gives $\Pr[\exists T:M^{(k)}_{T}\geq K/\delta]\leq\delta/K$. On the complement of the union of these $K$ events, for every $T$ and $k$, $\nu_{k}(L_{T}-\widehat{Y}_{T})-v\psi(\nu_{k})L_{T}<\log(K/\delta)$, that is $L_{T}<(\nu_{k}\widehat{Y}_{T}+\log(K/\delta))/(\nu_{k}-v\psi(\nu_{k}))$; taking the minimum over $k$ gives $L_{T}\leq U_{T}$. Units of a step are audited in parallel, but their coins and rows are independent given $\mathcal{G}$, so ordering them arbitrarily within the step preserves the supermartingale property.

##### Proposition 3.

Each term of $U$ is affine in $y$ with slope $\nu_{k}/(\nu_{k}-v\psi(\nu_{k}))$, so $U(y+y^{\prime})-U(y)\leq y^{\prime}\max_{k}\nu_{k}/(\nu_{k}-v\psi(\nu_{k}))$. A sparse step of $n$ units adds at most $n/\rho$ to $\widehat{Y}$, so it raises $U$ by at most $nJ$. Before the first sparse step, every unit is dense and $L_{T}=0$. If a step starting at $T$ runs sparsely, the guard gives $U_{T+n}\leq U_{T}+nJ\leq\alpha(T+n)$; if it runs densely, $U_{T+n}=U_{T}$. By induction from the first sparse step, $U_{T}\leq\alpha T$ at every later step boundary, and on the event of Proposition 2, $L_{T}\leq U_{T}\leq\alpha T$.

##### Proposition 4.

Write $\theta_{s}$ for the group’s threshold before its $s$-th sparse step. The update gives $\theta_{s+1}\geq\theta_{s}+\eta(\bar{Y}_{s}-\alpha^{\star})$, so $\theta_{t+1}\geq\theta_{1}+\eta\sum_{s\leq t}(\bar{Y}_{s}-\alpha^{\star})$. If $\theta_{s}>1$, every unit of the group runs densely, its audited rows have zero error, and $\bar{Y}_{s}=0$, so the threshold decreases; if $\theta_{s}\leq 1$, it increases by at most $\eta/\rho$, because $\bar{Y}_{s}\leq 1/\rho$. Hence $\theta_{s}\leq 1+\eta/\rho$ for all $s$, and $\sum_{s\leq t}(\bar{Y}_{s}-\alpha^{\star})\leq(1+\eta/\rho-\theta_{1})/\eta$. Dividing by $t$ gives the claim.

##### Corollary 1.

Restricting the sums to units of tenant $k$ keeps the supermartingale property, because membership is fixed given $\mathcal{G}_{u}$; this is the argument of Proposition 2 with $X_{u}$ replaced by $\mathbf{1}[u\in k]X_{u}$. A union bound over the $G$ tenants at level $\delta/G$ each, and the argument of Proposition 3 per tenant, give the claim.

## Appendix C Implementation

##### Audit kernel.

For each step, the sampled rows of all audited units are gathered into one batch per layer, and their exact outputs are computed with FlashAttention-2 (Dao, 2024) over all visible keys. A fused epilogue compares each exact row with the sparse row of the same position, computes $e_{i}$, and reduces the indicators to one $\hat{\ell}_{u}$ per unit. The audit runs after the sparse kernel of the step and before the next layer, so its output can replace the sampled sparse rows.

##### Randomness.

Coins and rows are drawn from a private generator seeded per server process and never exposed to clients, which is what the stream model of Section 4 requires. Rows are drawn after the masks of the step are fixed.

##### Certificate and guard.

$\widehat{Y}$, $T$, and the per-tenant sums are kept in double precision. Since $U$ is the minimum of $K$ affine functions of $\widehat{Y}$, evaluating it costs $K$ multiply–adds per step. The guard of Equation 5 is evaluated once per step on the host, before the step’s masks are built.
