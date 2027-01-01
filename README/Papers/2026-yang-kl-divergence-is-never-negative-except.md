# The KL Divergence Is Never Negative, Except in PyTorch

> **Paper metadata**
>
> - **Authors:** Zhen Yang, Wei Tang, Chu Chen, Rui Qian, Jeonseong Kim, Yixuan Chen, Jean-Michel Morel, Victor Pauca, Fan Yang, Kangning Cui
> - **Published:** 2026-11-23
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2611.30835v3`
> - **Source URL:** https://arxiv.org/abs/2611.30835v3
> - **Edition:** arxiv:2611.30835v3
> - **Ingest source:** `README/Papers/pdfs/2026-yang-kl-divergence-is-never-negative-except.pdf`
> - **PDF SHA-256:** `0389f12300b27ac71806020cd30fa2ad9481d13282cda7d9c785587c2a80ecc3`
> - **HTML SHA-256:** `d0d3b3d1ce7aee405af8506cada5b67f9cd68d44b13b0fcd83f39d09aabcea5c`
> - **Evidence Digest:** `b13663bf087f43c07d616fc44f5d0c98219d518d8bc60fe5e9ad09c17906f663`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](./understanding-and-mitigating-numerical-sources-of-nondeterminism-in-llm-inference.md) — cited in references (arXiv:2506.09501)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

A Kullback–Leibler (KL) divergence is never negative, yet PyTorch users have reported negative values for years and have often been advised to clamp them to zero. When distributions are close, the same computations can also produce inaccurate positive values and gradients that affect optimisation and KL-based decisions. We evaluate both PyTorch KL interfaces on 8.5 million inputs against certified references, including 18 closed-form distribution families. Errors are widespread near equality and often persist when the original closed forms are evaluated at higher precision. We derive stable reformulations, compensated arithmetic, and analytic gradients that remove over 97% of significant errors in the working precision. Strict repairs eliminate significant errors on the scored closed-form benchmark and correctly round all scored `F.kl_div` components; computing KL directly from logits avoids errors introduced by rounded probabilities. In downstream experiments, inaccurate KL computations can stall distribution fitting, change Bayesian observation selection, and cause drift in distillation from an identical start. They also alter layer rankings in quantized language models, circuit-edge scores, passage-pruning decisions in retrieval-augmented generation, and posterior-collapse diagnostics in variational autoencoders. Code and data: `https://github.com/xi-xiaoran/stablekl`.

###### Keywords:

KL divergence, floating point, numerical stability, PyTorch, distillation, quantization

## 1 Introduction

The Kullback–Leibler (KL) divergence (Kullback and Leibler, 1951) is non-negative, yet PyTorch (Paszke et al., 2019) sometimes returns negative values. Clamping these values to zero leaves inaccurate positive KL values and gradients untouched, especially for nearby distributions.

KL is used in machine learning: it trains student models to match their teachers (Hinton et al., 2015; Agarwal et al., 2024), regularises variational autoencoders (VAEs) (Kingma and Welling, 2014), and constrains policy updates (Schulman et al., 2015; Schulman et al., 2017; Shao et al., 2024). It guides Bayesian observation selection, quantized-model comparisons, and passage attribution in retrieval-augmented generation (RAG) (Lindley, 1956; Chaloner and Verdinelli, 1995; Nagel et al., 2021; Xin et al., 2026; Cohen-Wang et al., 2024). Many tasks compare closely related distributions. In such cases, KL errors can stall parameter fitting, favour less informative observations, or change model-component rankings.

Figure 1: **Stable KL preserves accuracy and prevents drift.** **(a)** Near equality, PyTorch’s Exponential KL loses accuracy; ours remains accurate (median relative error over 3,000 pairs; FP16 excludes subnormal references). **(b)** With identical teacher–student weights, KL-only training causes top-1 disagreement under PyTorch; our logits-based loss leaves weights and predictions unchanged (vocabulary $V=151{,}936$, Adam, learning rate $10^{-2}$; lines: median; bands: min–max over 10 seeds).

Cancellation can persist when the original formulas are evaluated at higher precision. For many smooth distributions, a relative parameter change of size $\delta$ produces a KL of order $\delta^{2}$, while conventional closed forms subtract terms of order $1$ or $\delta$. Rounding errors in these larger terms can overwhelm the result (see Figure 1a). For neural-network outputs, converting logits to rounded probabilities introduces errors that an accurate KL operator cannot remove.

Stable numerical methods have long addressed related problems in probability calculations (DiDonato and Morris, 1992; Loader, 2000), and recent work has identified errors in `softmax` and cross-entropy that affect training (Prieto et al., 2025; Barron et al., 2026). The accuracy of KL computations across distribution families and their consequences for downstream tasks remain less well understood. We examine both PyTorch interfaces: torch.distributions.kl_divergence, which uses distribution-specific closed forms, and torch.nn.functional.kl_div, which computes tensor-based losses. Our contributions are summarized as follows:

- •

We measure errors in KL values and gradients across both PyTorch interfaces and 18 distribution families using certified references.

- •

We develop stable formulas and gradients that remove over 97% of significant closed-form errors; strict repairs eliminate the rest on our benchmark and correctly round all tested `F.kl_div` components.

- •

We identify errors introduced before KL is computed and avoid them by computing KL directly from logits.

- •

We show how these errors affect optimisation, Bayesian decisions, and model analysis, including RAG passage selection and VAE diagnostics.

## 2 Background and Error Model

We consider binary16 (FP16), binary32 (FP32), binary64 (FP64) (IEEE, 2019), and bfloat16 (BF16). Away from overflow and underflow, the relative rounding error of a basic operation is bounded by the unit roundoff $u$ (Higham, 2002). We write $\mathrm{fl}(z)$ for $z$ rounded to the chosen format. A _correctly rounded_ result is the exact value rounded to the nearest representable number. Errors are measured in units in the last place (ULPs); one ULP is the spacing between adjacent numbers near the reference value.

For nearby Exponential distributions, KL decreases quadratically with the relative rate difference, while the usual closed form subtracts terms near one. Rounding errors in these larger terms can overwhelm the result, an effect called cancellation (Goldberg, 1991). In FP32, rates $1$ and $\mathrm{fl}(1.0001)$ have true KL $5.0013\times 10^{-9}$, yet PyTorch returns zero (Figure 1a). Using higher precision for the unchanged formula reduces this error but need not eliminate it.

PyTorch provides two KL interfaces. Interface A, `kl_divergence`, evaluates distribution-specific closed forms from distribution objects, whose parameters may be converted or clamped; gradients are obtained by automatic differentiation. Interface B, `F.kl_div`, reduces element-wise losses using input log-probabilities and probability or log-probability targets. These inputs typically come from logits through `softmax` or `log_softmax`.

For interface B, errors may arise inside the KL operator or earlier when logits are converted to rounded probabilities. We define $T_{\mathrm{op}}$ as the exact loss on the stored operator inputs and $T_{\mathrm{e2e}}$ as the exact KL of the original logits, with the same reduction. The _operator error_ compares the reported loss with $T_{\mathrm{op}}$; the _input-representation error_ is the difference between $T_{\mathrm{op}}$ and $T_{\mathrm{e2e}}$. Thus even a correctly rounded operator cannot recover information lost before the call. Rounding may also affect gradients: `log_softmax` backward can give a non-zero gradient for identical teacher and student logits (Barron et al., 2026).

Figure 2: **Higher precision alone does not resolve KL instability.** Across 16 scalar configurations, (a–d) show percentages with KL relative error $\geq 1\%$, negative KL, gradient relative error $\geq 1\%$, and gradient cosine $<0.99$. Official+ evaluates the same formulas one precision higher. FP16 KL relative errors exclude subnormal references.

## 3 Numerical Errors in PyTorch

We examine when PyTorch’s KL values and gradients become unreliable, using certified references for the floating-point inputs the library actually receives.

##### Evaluation.

For interface A, we test 18 distribution families in 23 configurations, including ordinary, extreme, nearby, and identical parameter pairs. The data contain 7.54 million pairs, of which 7.23 million are scored, with true KL values from roughly $1$ to $10^{-15}$. For interface B, we test 942,200 batches with more than 567 million scored loss and gradient components. Arb ball arithmetic provides certified reference values and gradients (Johansson, 2017), rounded to the output format. We compare PyTorch (Official) with Official+, which evaluates the unchanged closed forms one precision higher. An error is _significant_ if it is at least 8 ULP or qualitatively wrong, such as a negative KL, a spurious zero, or a reversed gradient sign.

##### Errors near equality.

Errors worsen sharply as KL approaches zero (Figure 2). In FP32, values with at least 1% relative error rise to 86% near $10^{-7}$ and almost 100% below it; below $10^{-10}$, about 30% are negative. FP16 fails at larger KL values. Gradients eventually fail too: near $10^{-15}$, 6.8% point over $90^{\circ}$ away from the true direction. Small KL can therefore corrupt not only a reported divergence but also the direction of an update.

##### Higher precision.

Promoting the original closed forms shifts but does not cure the failure. For FP32 inputs, Official+ still has significant errors in all 23 configurations (7–51% in 22). This persistence exposes cancellation in the formula, not merely inadequate precision.

##### Tensor-based losses.

Interface B fails both inside `F.kl_div` and before it, when logits become rounded probabilities. Probability targets yield at least 1% error in 35–70% of tested FP32 summed losses; some FP16 gradients reverse sign. Higher precision reduces operator error, but input-representation error still exceeds 1% in 40–99% of batches. Our repair therefore combines a stable operator with logits-based KL rather than simply promoting arithmetic precision.

The same pattern appears on an NVIDIA A100 graphics processing unit (GPU), though individual results differ from those on the central processing unit (CPU) (Appendix D).

Table 1: **Strict repair eliminates significant KL errors.** Error rates (%; $\geq 8$ ULP or qualitative failure) across all KL bins and parameter regions. Official: PyTorch; Official+: the original formulas in the next precision; Rewrite: stable formulas in the input precision; Ours: strict repair. $N$ counts scored inputs; superscripts p/l denote probability/logit parameterisations. Ranges span $K\in\{2,4,16\}$ categories or concentration components, $d\in\{2,4\}$ dimensions for multivariate Normals (MVNs), and ranks $r\in\{1,2\}$ for low-rank MVN. Gray dashes indicate that PyTorch does not support FP16 for either MVN. Light blue highlights our method. Bold marks the best values, including ties.

|                   |         | FP16 inputs |           |            |       | FP32 inputs |           |            |       |
| ----------------- | ------- | ----------- | --------- | ---------- | ----- | ----------- | --------- | ---------- | ----- |
| Distribution      | $N$     | Official    | Official+ | Rewrite    | Ours  | Official    | Official+ | Rewrite    | Ours  |
| Cauchy            | 345,028 | 64.05       | 10.60     | 0.003      | **0** | 88.88       | 34.84     | **0**      | **0** |
| Uniform           | 181,798 | 51.62       | **0**     | **0**      | **0** | 75.08       | 0.012     | **0**      | **0** |
| Exponential       | 308,000 | 72.57       | **0**     | **0**      | **0** | 85.64       | 33.49     | **0**      | **0** |
| Poisson           | 323,498 | 75.64       | 9.75      | 0.002      | **0** | 85.82       | 34.44     | **0**      | **0** |
| Normal            | 339,499 | 42.40       | **0**     | **0**      | **0** | 82.18       | 13.84     | **0**      | **0** |
| Laplace           | 339,692 | 58.32       | 2.24      | 1.46       | **0** | 85.87       | 31.95     | **0**      | **0** |
| Pareto            | 206,950 | 73.52       | **0**     | **0**      | **0** | 83.76       | 6.99      | **0**      | **0** |
| Bernoulli^p       | 327,099 | 61.43       | 0.29      | 0.41       | **0** | 81.06       | 27.15     | **0**      | **0** |
| Bernoulli^l       | 353,392 | 49.92       | 1.29      | 0.012      | **0** | 75.95       | 25.48     | 0.012      | **0** |
| Binomial^p        | 329,885 | 83.86       | 10.43     | 0.32       | **0** | 85.60       | 37.51     | **0**      | **0** |
| Binomial^l        | 345,715 | 69.69       | 34.93     | 0.020      | **0** | 86.95       | 43.79     | 0.031      | **0** |
| Geometric^p       | 304,861 | 91.17       | 36.53     | **0**      | **0** | 94.19       | 48.35     | **0**      | **0** |
| Geometric^l       | 352,178 | 94.35       | 42.77     | 0.17       | **0** | 96.62       | 51.47     | $<$0.001   | **0** |
| Gumbel            | 339,249 | 66.18       | 13.78     | 0.007      | **0** | 90.02       | 38.42     | **0**      | **0** |
| Gamma             | 331,067 | 78.47       | 9.09      | 0.003      | **0** | 88.67       | 36.92     | 0.002      | **0** |
| Beta              | 329,156 | 85.38       | 40.32     | 2.11       | **0** | 92.62       | 43.77     | 0.65       | **0** |
| Dirichlet         | 314,451 | 84.3–89.0   | 29.6–55.9 | 0.009–2.45 | **0** | 92.1–93.8   | 41.6–49.8 | 0.003–0.69 | **0** |
| Categorical^p     | 372,429 | 46.6–47.6   | 3.4–4.6   | $\leq$0.01 | **0** | 86.0–86.9   | 32.2–32.5 | $\leq$0.01 | **0** |
| Categorical^l     | 367,746 | 59.4–62.7   | 12.4–18.3 | $<$0.01    | **0** | 88.3–90.5   | 35.8–38.4 | **0**      | **0** |
| Cont. Bernoulli^p | 342,070 | 78.37       | 6.27      | 0.09       | **0** | 89.75       | 38.92     | 0.04       | **0** |
| Cont. Bernoulli^l | 376,691 | 86.17       | 27.81     | $<$0.01    | **0** | 90.89       | 42.56     | $<$0.01    | **0** |
| MVN               | 202,000 | —           | —         | —          | —     | 88.6–88.9   | 35.8      | **0**      | **0** |
| Low-rank MVN      | 202,000 | —           | —         | —          | —     | 91.1–93.4   | 39.5–41.9 | **0**      | **0** |

## 4 Stable KL Computation

We preserve small parameter differences in closed-form KL, repair element-wise arithmetic and reductions in tensor-based KL, and compute directly from logits for neural outputs. These changes target inaccurate values and gradients, not merely negative losses.

##### Stable reformulations.

We use $\operatorname{log1p}(x)=\log(1+x)$, evaluated by `log1p` to preserve small arguments. For Exponential distributions $P$ and $Q$ with rates $\lambda_{p}$ and $\lambda_{q}$, define the relative rate difference $x=(\lambda_{q}-\lambda_{p})/\lambda_{p}$. Their KL is

$$
\mathrm{KL}(P\|Q)=\varphi(x)=x-\operatorname{log1p}(x)\geq 0,\quad x>-1. \tag{1}
$$

This function also appears in the KL of other distributions. For example, consider Normal distributions $P$ and $Q$ with means $\mu_{p},\mu_{q}$ and standard deviations $\sigma_{p},\sigma_{q}$. Writing $e=(\sigma_{p}-\sigma_{q})/\sigma_{q}$ and $w=(\mu_{p}-\mu_{q})/\sigma_{q}$ gives

$$
\mathrm{KL}(P\|Q)=\varphi(e)+\tfrac{1}{2}e^{2}+\tfrac{1}{2}w^{2}. \tag{2}
$$

Unlike the original formula, Equation 2 preserves the squared mean difference as an independent non-negative term. Across families, we remove cancelling linear terms (Bernoulli, Categorical), preserve covariance differences (multivariate Normals), and reorganise Gamma, Beta, and Dirichlet around stable special-function remainders (Appendix B).

The function $\varphi$ itself still suffers cancellation near zero. To evaluate it accurately, we set $s=x/(2+x)$ and, for $-\tfrac{3}{4}\leq x\leq 3$, use the convergent series

$$
\varphi(x)=\frac{x^{2}}{2+x}-2s^{3}\sum_{k\geq 1}\frac{s^{2(k-1)}}{2k+1}. \tag{3}
$$

With 9/17/36 terms for FP16/FP32/FP64, the relative truncation error is below $u/16$. The same expansion appears in the binomial deviance computation of Loader (2000).

##### Accurate differences and gradients.

A stable identity is not enough if its parameter differences have already been rounded away. We subtract stored parameters before division; nearby floating-point subtraction can be exact (Sterbenz, 1974), while error-free arithmetic retains low-order bits in product differences (Dekker, 1971; Ogita et al., 2005). The same construction preserves exact zero KL for equivalent parameterisations, including common shifts of logits.

Automatic differentiation can reproduce cancellation in unstable closed forms. We instead derive analytic gradients from the stable identities: for Normal, $\partial\mathrm{KL}/\partial\sigma_{p}=e(e+2)/\sigma_{p}$. This preserves small gradients near equality.

##### Tensor-based KL and rounding.

For `F.kl_div`, we evaluate the difference between log-probabilities accurately, use compensated summation for the resulting element-wise terms, and compute gradients analytically rather than differentiating an unstable expression.

Rewrite evaluates stable formulas in the input precision; Ours evaluates them in FP64, rounds once, and applies safeguards where needed. The former isolates formula errors; the latter resolves difficult rounding cases. For `F.kl_div`, interval arithmetic certifies results near rounding boundaries (Ziv, 1991).

##### KL from logits.

Repairing `F.kl_div` cannot recover information already lost when logits are converted into probabilities. We therefore compute the KL between teacher and student outputs directly from their logits. Let $V$ be the number of classes, and let $a,c\in\mathbb{R}^{V}$ be the teacher and student logits. Define their probabilities as $p_{j}=\operatorname{softmax}(a)_{j}$ and $q_{j}=\operatorname{softmax}(c)_{j}$, with $q_{j}$ computed in FP64. We choose $r=\arg\max_{j}c_{j}$ and centre the logit differences as $\delta_{j}=(a_{j}-c_{j})-(a_{r}-c_{r})$. We use $\operatorname{expm1}(z)=e^{z}-1$, evaluated by `expm1`. The forward KL, $\mathrm{KL}(p\|q)$, and its gradient with respect to student logit $c_{j}$ are

$$
\begin{aligned}
\Delta =\operatorname{log1p}\Big(\sum\nolimits_{j}q_{j}\,\operatorname{expm1}(\delta_{j})\Big), \\
w_{j} =\delta_{j}-\Delta, \\
\mathrm{KL} =\sum\nolimits_{j}q_{j}\big(w_{j}e^{w_{j}}-\operatorname{expm1}(w_{j})\big), \\
\partial\mathrm{KL}/\partial c_{j} =-q_{j}\,\operatorname{expm1}(w_{j}),
\end{aligned} \tag{4}
$$

Here $\Delta$ corrects for normalisation, so $w_{j}=\log(p_{j}/q_{j})$. Each summand of the KL is non-negative and is evaluated by a series near zero. Identical teacher and student logits therefore give exactly zero loss and gradients.

Distillation and language-model experiments use the strict logits path; an adaptive version recomputes difficult rows (Table 10). Its forward KL is algebraically equivalent to the expression of Amos (2026), while its gradient agrees with the fused soft-target loss of Barron et al. (2026) (Section C.4).

##### Results.

Table 1 shows that Rewrite removes over 97% of significant errors in every closed-form configuration at input precision. Remaining errors arise mainly in special functions and gradients near true zeros.

Ours removes all significant value and gradient errors on 7.23 million scored closed-form inputs, returning exact zeros for identical distributions. For interface B, it correctly rounds all 83.9 million forward and 483.3 million backward components, versus 52.5% and 74.9% for PyTorch.

Figure 3: **Logits-based KL prevents identical-start drift.** Student–teacher top-1 disagreement (percentage of inputs with different most-likely tokens) after 300 KL-only steps under Adam (median over 10 seeds). Panels show vocabulary sizes $V=1{,}024$, $32{,}768$, and $151{,}936$; bars show the official `F.kl_div` loss in FP32, FP16, and BF16. Our logits-based loss gives zero disagreement in every setting. Results for Adam and stochastic gradient descent (SGD) with official `F.kl_div` appear in Table 14.

## 5 Downstream Experiments

We trace how KL errors change optimisation, selection, and diagnostics under matched protocols that differ only in the KL computation.

### 5.1 Parameter Fitting

We fit a Geometric distribution $\mathrm{Geo}(p)$ with success probability $p$ to a target $\mathrm{Geo}(p^{\star})$, optimising $\theta=\operatorname{logit}(p)=\log[p/(1-p)]$ with Adam. At $p=p^{\star}$, the true KL and its gradient vanish. We test four targets, FP16 and FP32, both KL directions, and both PyTorch parameterisations (`probs` and `logits`), using 12 shared initialisations (32 settings).

##### Result.

PyTorch can prevent convergence even at a representable optimum. For FP16 `probs` with $p^{\star}=0.001$, none of 12 official runs reaches the target (95% median relative deviation), while every repaired run reaches its exact bit pattern. The underlying cause is not optimiser tuning: even at the true optimum, the official loss or gradient is non-zero in 28 of 32 settings, with a spurious $\partial\mathrm{KL}/\partial p=-100$ in one FP16 case. The repair returns exact zeros in all 32 settings. With two trainable parameters, official gradients can oppose true descent while the optimiser keeps moving (Figure 8). Our repair restores a meaningful descent signal near the optimum.

### 5.2 Sequential Bayesian Design

##### Setup.

Bayesian experimental design chooses observations by expected information gain (EIG), the expected KL between updated and current posteriors (Lindley, 1956; Chaloner and Verdinelli, 1995). We use $K=10$ Bernoulli arms with Beta posteriors; each round the highest-EIG arm receives a batch of $m\in\{1,100,1000,10^{4}\}$ observations. We collect 100,000 observations over five seeds, from cold starts (no data) and warm starts ($10^{2}$–$10^{5}$ prior observations per arm). We compare official FP32 `kl_divergence(Beta, Beta)`, our FP32 rewrite, and an exact reference. A choice is wrong when its exact EIG is more than 0.1% below the maximum.

##### Result.

Information gain shrinks as observations accumulate, driving the design policy directly into the unstable KL regime: PyTorch reports $0.31$ for a Beta-posterior KL whose true value is $2.5\times 10^{-6}$. The resulting EIG scores choose a wrong arm in 40–91% of rounds in seven of eight settings (Table 13); our rewrite makes no wrong choices across 40 runs. With $m=1$, feedback quickly limits the cost of a wrong choice, whereas at $m=10^{4}$ one error commits an entire batch and leaves the worst arm with up to 11 times the reference variance. The repair therefore restores the decisions made with KL, not just the numerical value reported for it.

### 5.3 Identical-Start Distillation

##### Setup.

A student multilayer perceptron (MLP; $32\to 256\to V$, where $V$ is vocabulary size) starts from identical teacher weights and trains for 300 forward-KL steps. True initial loss and gradient are zero, so any update is spurious. Top-1 disagreement is the fraction of inputs with different most-likely tokens. We vary three vocabularies, FP32/FP16/BF16, Adam and stochastic gradient descent (SGD), four losses and 10 seeds (2,880 runs). Official baselines use `F.kl_div` with probability or log-probability targets or `Categorical(logits)`; ours computes KL directly from logits.

##### Result.

PyTorch changes student weights in all 2,160 baseline runs despite the zero true initial gradient; our logits path preserves the weights in all 720 runs. In FP32, an initial spurious gradient of only about $5\times 10^{-8}$ is amplified by Adam (Kingma and Ba, 2015), creating substantial top-1 disagreement; SGD changes much less. At the largest FP16 vocabulary, disagreement reaches 97.4% and true KL 3.6 nats (Figures 3 and 14). The failure also appears in Qwen2.5-1.5B BF16 identical-start distillation: official KL yields 13% disagreement after 320 steps, while our path leaves weights unchanged in every seed (Appendix F). Here numerical error becomes an optimisation signal even though the teacher and student already agree.

##### Attribution.

The three official variants drift similarly. Replacing `F.kl_div` alone leaves paired FP16/FP32 training trajectories bit-identical: the spurious parameter gradient originates upstream, in `log_softmax` backward (Barron et al., 2026, see also). Casting logits to FP64 lowers the gradient to around $10^{-16}$ but still permits Adam drift at learning rate $10^{-2}$ (Table 15). The logits path prevents this failure by avoiding the unstable conversion and its backward pass, not merely by repairing the final KL operator.

Table 2: **KL accuracy and ranking.** FP16, 8-bit; 28 layers. Mean errors are signed; $\tau_{b}=1$ is perfect agreement. Official: `F.kl_div`; ^l: `log_target=True`; ^m: mean reduction (zero KL, all layers tied). B fix repairs KL on the same rounded probabilities; Ours uses logits. Light blue highlights our method. Bold marks the best values, including ties.

| A: Mean KL error and token rates (%) |                            |          |                            |       |                        |       |
| ------------------------------------ | -------------------------- | -------- | -------------------------- | ----- | ---------------------- | ----- |
| Method                               | Mean error                 |          | Negative                   |       | Infinite               |       |
|                                      | GPTQ                       | RTN      | GPTQ                       | RTN   | GPTQ                   | RTN   |
| Official                             | $-19.0$                    | $-4.4$   | 30.2                       | 12.3  | **0**                  | **0** |
| Categorical                          | $\infty$                   | $\infty$ | 1.3                        | 1.8   | 98.0                   | 97.1  |
| B fix                                | $+16.5$                    | $+4.4$   | 16.9                       | 7.5   | **0**                  | **0** |
| Ours                                 | **0.0**                    | **0.0**  | **0**                      | **0** | **0**                  | **0** |
| B: Layer ranking                     |                            |          |                            |       |                        |       |
| Method                               | Kendall $\tau_{b}\uparrow$ |          | Reversed pairs$\downarrow$ |       | Tied pairs$\downarrow$ |       |
| Official                             | 0.898                      |          | 19                         |       | 1                      |       |
| Official^l                           | 0.815                      |          | 35                         |       | **0**                  |       |
| Official^m                           | —                          |          | —                          |       | 378                    |       |
| B fix                                | 0.894                      |          | 20                         |       | **0**                  |       |
| Ours                                 | **1.000**                  |          | **0**                      |       | **0**                  |       |

### 5.4 KL in Language Models

##### Setup.

We test whether KL errors change five language-model measurements or decisions, using FP64 references throughout. For Part A we compare six quantized Qwen2.5-1.5B-Instruct models (Yang et al., 2024) produced by round-to-nearest (RTN), GPTQ (Frantar et al., 2023), and activation-aware weight quantization (AWQ) (Lin et al., 2024) on 16,384 WikiText-2 tokens (Merity et al., 2017). Part B uses KL to rank layers for mixed-precision quantization; Part C compares execution modes of one model. Part D scores circuit edges in GPT-2 and a smaller transformer, and Part E uses KL to attribute answers to retrieved passages on 200 HotpotQA questions (Yang et al., 2018).

##### Part A: KL Accuracy.

PyTorch’s largest relative KL errors occur precisely for nearly lossless quantization, when the divergence is smallest and the measurement matters most (Table 2). The official loss can become negative or vanish under `reduction="mean"`; `Categorical(logits)` can instead become infinite after FP16 softmax underflow. Crucially, correctly rounding `F.kl_div` on the stored probabilities still cannot recover the original logits’ KL: the information has already been lost before the operator. Our logits path matches the rounded FP64 reference on every tested token in FP16 and FP32. Fixing the input representation, not just the final subtraction, is what makes near-lossless model comparisons reliable.

##### Part B: Layer Ranking.

We rank 28 layers by quantization-induced KL and keep the $k\in\{4,8\}$ most sensitive in FP16 (Dong et al., 2019; Cai et al., 2020). At 8 bits, the KL differences between layers are so small that rounding can invert the sensitivity ordering, rather than merely perturb its values (Table 2). The logits path restores the FP64 ordering in FP16 and FP32. On WikiText-2 validation and Llama-3.2-1B (Meta, 2024), wrong official $k=8$ selections raise held-out KL by 2.18% and 0.88% (Table 19); BF16 `Categorical` raises it by 9.8% (Appendix E). BF16 can still alter the logits themselves, a loss no KL operator can undo. Although one changed selection improves held-out KL by 0.25%, our FP16/FP32 scores recover the reference ordering and prevent arithmetic artifacts from driving precision allocation.

Table 3: **KL across executions.** Cached versus full forward, with FP64 reference KL and signed errors (%) at model precision. Official: `F.kl_div`; ^l: `log_target=True`; Ours: logits path. $\times$: non-finite output. Light blue highlights our method. Bold marks the smallest absolute errors, including ties.

|        |                      | Relative Error (%) |            |             |         |
| ------ | -------------------- | ------------------ | ---------- | ----------- | ------- |
| Format | FP64 KL              | Official           | Official^l | Categorical | Ours    |
| FP32   | $8.1\times 10^{-11}$ | $-2304$            | $+1967$    | $-1413$     | **0.0** |
| FP16   | $1.8\times 10^{-5}$  | $-684$             | $-17$      | $\times$    | **0.0** |
| BF16   | $1.1\times 10^{-3}$  | $-19$              | $-2.1$     | $+79$       | **0.0** |

##### Part C: Execution Gaps.

Cached decoding and a full forward pass produce slightly different logits for the same model, as in reinforcement-learning (RL) fine-tuning (Qi et al., 2025). Their true KL is small enough that `F.kl_div` can misreport its magnitude by several times, while our logits path stays within 0.05% across all 11 pairs (Table 3). Even with fixed logits, FP16 `mean` reduction can change the reported divergence when the number of rows per call changes; our path remains stable (Table 21). These are measurement artifacts, not additional model differences: an apparently large execution gap can be created by how KL is computed.

##### Part D: Circuit Scores.

Circuit discovery ranks connections by KL changes under edge ablation (Conmy et al., 2023). For small scores, rounding can change which edges survive pruning. We test `auto-circuit` (Miller et al., 2024) on GPT-2 indirect object identification (IOI) (Wang et al., 2023) and Greater-than (Hanna et al., 2023), and Docstring on a four-layer attention-only transformer (Heimersheim and Janiak, 2023).

In FP32, many library edge scores are inaccurate or negative, whereas our logits path has no wrong FP32 scores in the tested GPT-2 settings (Table 5). Because the errors cluster below $10^{-6}$, they can change threshold-based circuit selection even when top-ranked edges are unchanged. The effect is sharper for GPT-2 medium, whose reference edge scores are smaller. In FP16, only 38% of its top 1,000 official edges match the reference, versus 99.9% with ours. Error rates alone do not predict ranking damage: a few errors near the selection boundary can be more consequential than many errors elsewhere. Thus our repair makes circuit scoring faithful to the model’s computed logits; half-precision forward-pass noise remains a separate issue (Table 22).

##### Part E: Passage Attribution.

In retrieval-augmented generation (RAG), we score passages by next-token KL with and without each passage, averaged along the reference answer (Cohen-Wang et al., 2024; Li et al., 2026). Many scores are small, so BF16 rounding can make otherwise minor passages appear more or less influential (Table 4). The single highest-ranked passage stays unchanged across all 200 questions; the practical error lies in selecting marginal passages. Official KL changes the three-passage pruning set in 19.5% of questions, versus 1.5% with our logits path. This distinction explains why top-1 agreement alone misses the effect: accurate KL chiefly restores decisions among passages near the inclusion boundary.

Table 4: **HotpotQA attribution.** 200 questions, ten passages each. Wrong: percentage of 2,000 scores with relative error $>10\%$; $\tau$: mean Kendall correlation with FP64 rankings. Set match: questions whose top 3, top 5, or bottom 3 passages match the reference set. Official: `F.kl_div`; Ours: logits path. FP32 omitted (both methods: Wrong $=0$, $\tau=1.000$, all three set matches $=100\%$). Light blue highlights our method. Bold marks the best values, including ties. Full set-match results: Table 23.

|        |          |                   |                | Set match (%) $\uparrow$ |           |           |
| ------ | -------- | ----------------- | -------------- | ------------------------ | --------- | --------- |
| Format | Method   | Wrong$\downarrow$ | $\tau\uparrow$ | Top 3                    | Top 5     | Prune 3   |
| BF16   | Official | 27.4%             | 0.956          | 96.0                     | 88.5      | 80.5      |
| BF16   | Ours     | **0**             | **0.999**      | **100.0**                | **99.5**  | **98.5**  |
| FP16   | Official | 3.4%              | 0.992          | 99.0                     | 99.0      | 97.0      |
| FP16   | Ours     | **0**             | **1.000**      | **99.5**                 | **100.0** | **100.0** |

Table 5: **Circuit score accuracy.** Library scores and our logits-based KL are compared with FP64 KL on the same logit pairs. $N$ counts positive-reference edges; Wrong reports negative scores or $>10\%$ relative error. Light blue highlights our method. Bold marks the best displayed values, including ties. GPT-2 Medium uses a stratified 13% sample. Additional threshold-decision and top-5,000 ranking results appear in Table 22.

| Task         | Model          | Format | $N$    | Wrong (%)$\downarrow$ |          | Negative (#)$\downarrow$ |       | Spearman$\uparrow$ |          | Top-1k overlap$\uparrow$ |           |
| ------------ | -------------- | ------ | ------ | --------------------- | -------- | ------------------------ | ----- | ------------------ | -------- | ------------------------ | --------- |
| Task         |                |        |        | Library               | Ours     | Library                  | Ours  | Library            | Ours     | Library                  | Ours      |
| IOI          | GPT-2 Small    | FP32   | 32,477 | 19.3                  | **0**    | 1,449                    | **0** | **1.00**           | **1.00** | **1.000**                | **1.000** |
| IOI          |                | FP16   | 32,477 | 81.4                  | **0**    | 3                        | **0** | 0.74               | **1.00** | 0.963                    | **1.000** |
| IOI          |                | BF16   | 32,477 | 2.5                   | **0**    | 3                        | **0** | 0.99               | **1.00** | 0.849                    | **0.976** |
| Greater-than | GPT-2 Small    | FP32   | 32,477 | 45.8                  | **0**    | 3,271                    | **0** | 0.97               | **1.00** | **1.000**                | **1.000** |
| Greater-than |                | FP16   | 32,476 | 6.8                   | **0.02** | 2                        | **0** | 0.95               | **1.00** | 0.698                    | **0.999** |
| Docstring    | Attn-Only (4L) | FP32   | 1,272  | 2.4                   | **0**    | **0**                    | **0** | **1.00**           | **1.00** | **1.000**                | **1.000** |
| Docstring    |                | FP16   | 1,272  | 54.2                  | **0**    | 10                       | **0** | 0.98               | **1.00** | 0.959                    | **1.000** |
| IOI          | GPT-2 Medium   | FP32   | 29,999 | 58.8                  | **0**    | 4,401                    | **0** | 0.94               | **1.00** | **1.000**                | **1.000** |
| IOI          |                | FP16   | 29,999 | 81.1                  | **0.01** | 338                      | **0** | 0.47               | **1.00** | 0.375                    | **0.999** |

### 5.5 Posterior-Collapse Diagnostics

Posterior collapse in variational autoencoders (VAEs) is diagnosed by per-dimension posterior–prior KL (Lucas et al., 2019). We distinguish dimensions with mean reference KL below $10^{-2}$, used for accuracy analysis, from $(\epsilon,0.05)$-collapsed dimensions, whose KL is below $\epsilon$ on at least 95% of test inputs. We train 144 FP32 models on MNIST and Fashion-MNIST, varying latent dimension, KL weight $\beta\in\{1,4,16\}$, and prior (Higgins et al., 2017), then evaluate their Normal–Normal KL in FP16 and FP32. In FP16, official KL has at least 1% error on 64–99% of entries in the low-mean-KL dimensions and underestimates their summed KL in every model, by as much as 26%. As small positive values round to zero, the official count of $(\epsilon,0.05)$-collapsed dimensions becomes 32 times the reference at $\epsilon=10^{-5}$. Our repair misclassifies at most 8 of 104,832 dimensions at any tested threshold. Accurate KL therefore restores the interpretation of a model’s latent usage, even when the model weights are unchanged.

## 6 Related Work

Barron et al. (2026) identify _Softmax Collapse_ (also studied by Prieto et al. (2025)) and _Softmax Cancellation_, and fuse gradients to prevent identical-start drift; ours agrees with their logits gradient. Amos (2026) derives a stable logits-based forward KL equivalent to the value identity in Equation 4, and a logits-based KL of the same form has since been adopted in Optax (DeepMind et al., 2020). Section C.4 compares both methods and the Optax implementation with ours. We contribute certified error analysis and stable value–gradient repairs for both PyTorch KL interfaces and 18 closed-form families, together with evidence that numerical errors alter optimisation, rankings, and downstream decisions.

Our repairs build on error-free transforms, correct rounding, and stable probability evaluation (Higham, 2002; Sterbenz, 1974; Dekker, 1971; Ogita et al., 2005; Ziv, 1991; Johansson, 2017). DiDonato and Morris (1992) and Loader (2000) use related kernels for probability evaluation; we extend them to full KL closed forms and analytic gradients. Local expression rewriting (Panchekha et al., 2015) does not directly produce these global identities. Related studies document floating-point and software failures in machine learning (Blanchard et al., 2021; Mishne et al., 2023; Wortsman et al., 2023; Zhang et al., 2018; Kloberdanz et al., 2022; Yan et al., 2021); see Appendix G.

## 7 Limitations and Conclusion

##### Limitations.

We deliberately oversample small KL values and stress regions; aggregate benchmark error rates are not workload frequencies. The repairs are reference implementations rather than tuned kernels. On an A100, simple closed-form rewrites cost 2.4–5.9 times the official call; Gamma, Beta, and `F.kl_div` cost more. The strict logits path costs 4.1–26 times; compiling the adaptive path reduces its overhead to 1.1–4.6 times a compiled official call (Sections C.5 and 10). We evaluate PyTorch 2.15.0 on CPU and 2.4.0 on GPU; BF16 results remain exploratory. Parameter fitting and Bayesian design are simulated, alongside real-model distillation and analysis. Our VAE study concerns diagnosis rather than training, while Appendix F identifies settings where other signals outweigh KL errors.

##### Conclusion.

Negative KL exposes a deeper failure: plausible positive KL values and gradients can be wrong enough to change optimisation and decisions. The root cause is structural cancellation when a second-order divergence is assembled from larger terms; simply promoting precision does not fix it. Our working-precision rewrites remove over 97% of significant closed-form errors, and strict repairs eliminate the remaining significant errors on the scored benchmark. Computing directly from logits prevents the KL information loss caused by rounded probabilities. Together, these repairs preserve the small differences on which fitting, observation selection, and model analysis depend.

## Impact Statement

This work studies the numerical reliability of KL divergence computations used in probabilistic modelling, optimisation, and model evaluation. Inaccurate KL values and gradients can affect scientific measurements and downstream decisions without producing obvious numerical failures. By identifying these errors and developing more stable computations, our work may improve the reproducibility of experiments and the reliability of KL-based methods in applications such as Bayesian experimental design, model compression, and interpretability.

The more accurate implementations can also incur substantial computational overhead, which may increase resource consumption. Their use therefore requires an appropriate balance between accuracy and efficiency, particularly in applications where incorrect measurements or decisions could have significant consequences.

## AI Disclosure Statement

ChatGPT and Claude were used to assist with coding, debugging, technical discussions, and grammar checking. All mathematical derivations, implementations, and experimental results were verified by the authors, who take full responsibility for the work.

## References

- Agarwal et al. (2024) R. Agarwal, N. Vieillard, Y. Zhou, P. Stanczyk, S. Ramos, M. Geist, and O. Bachem On-policy distillation of language models: learning from self-generated mistakes. In International Conference on Learning Representations (ICLR),
- Amos (2026) B. Amos On numerical issues of divergences between nearly equal distributions. arXiv preprint arXiv:2611.18511.
- Barron et al. (2026) J. T. Barron, D. Gnanapragasam, and M. Tschannen A fix for softmax and cross-entropy. arXiv preprint arXiv:2610.31642.
- Blanchard et al. (2021) P. Blanchard, D. J. Higham, and N. J. Higham Accurately computing the log-sum-exp and softmax functions. IMA Journal of Numerical Analysis 41 (4), pp. 2311–2330.
- Bradbury et al. (2018) J. Bradbury, R. Frostig, P. Hawkins, M. J. Johnson, C. Leary, D. Maclaurin, G. Necula, A. Paszke, J. VanderPlas, S. Wanderman-Milne, and Q. Zhang JAX: composable transformations of Python+NumPy programs. Note: `http://github.com/jax-ml/jax`
- Cai et al. (2020) Y. Cai, Z. Yao, Z. Dong, A. Gholami, M. W. Mahoney, and K. Keutzer ZeroQ: a novel zero shot quantization framework. In IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR),
- Chaloner and Verdinelli (1995) K. Chaloner and I. Verdinelli Bayesian experimental design: a review. Statistical Science 10 (3), pp. 273–304.
- Cohen-Wang et al. (2024) B. Cohen-Wang, H. Shah, K. Georgiev, and A. Madry ContextCite: attributing model generation to context. In Advances in Neural Information Processing Systems,
- Conmy et al. (2023) A. Conmy, A. N. Mavor-Parker, A. Lynch, S. Heimersheim, and A. Garriga-Alonso Towards automated circuit discovery for mechanistic interpretability. In Advances in Neural Information Processing Systems,
- DeepMind et al. (2020) The DeepMind JAX Ecosystem External Links:
- Dekker (1971) T. J. Dekker A floating-point technique for extending the available precision. Numerische Mathematik 18 (3), pp. 224–242.
- DiDonato and Morris (1992) A. R. DiDonato and A. H. Morris Algorithm 708: significant digit computation of the incomplete beta function ratios. ACM Transactions on Mathematical Software 18 (3), pp. 360–373.
- Dong et al. (2019) Z. Dong, Z. Yao, A. Gholami, M. Mahoney, and K. Keutzer HAWQ: hessian aware quantization of neural networks with mixed-precision. In IEEE/CVF International Conference on Computer Vision (ICCV),
- Frantar et al. (2023) E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh GPTQ: accurate post-training quantization for generative pre-trained transformers. In International Conference on Learning Representations (ICLR),
- Goldberg (1991) D. Goldberg What every computer scientist should know about floating-point arithmetic. ACM Computing Surveys 23 (1), pp. 5–48.
- Hanna et al. (2023) M. Hanna, O. Liu, and A. Variengien How does GPT-2 compute greater-than?: interpreting mathematical abilities in a pre-trained language model. In Advances in Neural Information Processing Systems,
- Heimersheim and Janiak (2023) S. Heimersheim and J. Janiak A circuit for Python docstrings in a 4-layer attention-only transformer. Note: AI Alignment Forum, `https://www.alignmentforum.org/posts/u6KXXmKFbXfWzoAXn`
- Higgins et al. (2017) I. Higgins, L. Matthey, A. Pal, C. Burgess, X. Glorot, M. Botvinick, S. Mohamed, and A. Lerchner Beta-VAE: learning basic visual concepts with a constrained variational framework. In International Conference on Learning Representations (ICLR),
- Higham (2002) N. J. Higham Accuracy and stability of numerical algorithms. 2nd edition, SIAM.
- Hinton et al. (2015) G. Hinton, O. Vinyals, and J. Dean Distilling the knowledge in a neural network. arXiv preprint arXiv:1503.02531.
- Hu et al. (2022) E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen LoRA: low-rank adaptation of large language models. In International Conference on Learning Representations (ICLR),
- IEEE (2019) IEEE IEEE standard for floating-point arithmetic. Note: IEEE Std 754-2019
- Johansson (2017) F. Johansson Arb: efficient arbitrary-precision midpoint-radius interval arithmetic. IEEE Transactions on Computers 66 (8), pp. 1281–1292.
- Kahan (1965) W. Kahan Pracniques: further remarks on reducing truncation errors. Communications of the ACM 8 (1), pp. 40.
- Kalamkar et al. (2019) D. Kalamkar, D. Mudigere, N. Mellempudi, D. Das, K. Banerjee, S. Avancha, D. T. Vooturi, N. Jammalamadaka, J. Huang, H. Yuen, et al. A study of BFLOAT16 for deep learning training. arXiv preprint arXiv:1905.12322.
- Kingma and Ba (2015) D. P. Kingma and J. Ba Adam: a method for stochastic optimization. In International Conference on Learning Representations (ICLR),
- Kingma and Welling (2014) D. P. Kingma and M. Welling Auto-encoding variational Bayes. In International Conference on Learning Representations (ICLR),
- Kloberdanz et al. (2022) E. Kloberdanz, K. G. Kloberdanz, and W. Le DeepStability: a study of unstable numerical methods and their solutions in deep learning. In International Conference on Software Engineering (ICSE),
- Knuth (1997) D. E. Knuth The art of computer programming, volume 2: seminumerical algorithms. 3rd edition, Addison-Wesley.
- Kullback and Leibler (1951) S. Kullback and R. A. Leibler On information and sufficiency. The Annals of Mathematical Statistics 22 (1), pp. 79–86.
- LeCun et al. (1998) Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner Gradient-based learning applied to document recognition. Proceedings of the IEEE 86 (11), pp. 2278–2324.
- Li et al. (2026) R. Li, C. Chen, Y. Hu, Y. Gao, X. Wang, and E. Yilmaz Attributing response to context: a Jensen–Shannon divergence driven mechanistic study of context attribution in retrieval-augmented generation. In International Conference on Learning Representations (ICLR),
- Lin et al. (2024) J. Lin, J. Tang, H. Tang, S. Yang, W. Chen, W. Wang, G. Xiao, X. Dang, C. Gan, and S. Han AWQ: activation-aware weight quantization for LLM compression and acceleration. In Proceedings of Machine Learning and Systems (MLSys),
- Lindley (1956) D. V. Lindley On a measure of the information provided by an experiment. The Annals of Mathematical Statistics 27 (4), pp. 986–1005.
- Loader (2000) C. Loader Fast and accurate computation of binomial probabilities. Note: Technical note, Lucent Technologies (Bell Laboratories). `https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf`
- Lucas et al. (2019) J. Lucas, G. Tucker, R. Grosse, and M. Norouzi Don’t blame the ELBO! A linear VAE perspective on posterior collapse. In Advances in Neural Information Processing Systems,
- Merity et al. (2017) S. Merity, C. Xiong, J. Bradbury, and R. Socher Pointer sentinel mixture models. In International Conference on Learning Representations (ICLR),
- Meta (2024) Meta Llama 3.2: model cards and prompt formats. Note: `https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct`
- Micikevicius et al. (2018) P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, O. Kuchaiev, G. Venkatesh, and H. Wu Mixed precision training. In International Conference on Learning Representations (ICLR),
- Miller et al. (2024) J. Miller, B. Chughtai, and W. Saunders Transformer circuit faithfulness metrics are not robust. In Conference on Language Modeling (COLM),
- Mishne et al. (2023) G. Mishne, Z. Wan, Y. Wang, and S. Yang The numerical stability of hyperbolic representation learning. In International Conference on Machine Learning (ICML),
- Muller et al. (2018) J. Muller, N. Brunie, F. de Dinechin, C. Jeannerod, M. Joldes, V. Lefèvre, G. Melquiond, N. Revol, and S. Torres Handbook of floating-point arithmetic. 2nd edition, Birkhäuser.
- Nagel et al. (2021) M. Nagel, M. Fournarakis, R. A. Amjad, Y. Bondarenko, M. van Baalen, and T. Blankevoort A white paper on neural network quantization. arXiv preprint arXiv:2106.08295.
- Ogita et al. (2005) T. Ogita, S. M. Rump, and S. Oishi Accurate sum and dot product. SIAM Journal on Scientific Computing 26 (6), pp. 1955–1988.
- Panchekha et al. (2015) P. Panchekha, A. Sanchez-Stern, J. R. Wilcox, and Z. Tatlock Automatically improving accuracy for floating point expressions. In ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI),
- Paszke et al. (2019) A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, et al. PyTorch: an imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems (NeurIPS),
- Prieto et al. (2025) L. Prieto, M. Barsbey, P. A. M. Mediano, and T. Birdal Grokking at the edge of numerical stability. In International Conference on Learning Representations (ICLR),
- Qi et al. (2025) P. Qi, Z. Liu, X. Zhou, T. Pang, C. Du, W. S. Lee, and M. Lin Defeating the training-inference mismatch via FP16. arXiv preprint arXiv:2510.26788.
- Schulman et al. (2015) J. Schulman, S. Levine, P. Abbeel, M. Jordan, and P. Moritz Trust region policy optimization. In International Conference on Machine Learning (ICML),
- Schulman et al. (2017) J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347.
- Shao et al. (2024) Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. K. Li, Y. Wu, and D. Guo DeepSeekMath: pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300.
- Shewchuk (1997) J. R. Shewchuk Adaptive precision floating-point arithmetic and fast robust geometric predicates. Discrete & Computational Geometry 18 (3), pp. 305–363.
- Sibidanov et al. (2022) A. Sibidanov, P. Zimmermann, and S. Glondu The CORE-MATH project. In IEEE Symposium on Computer Arithmetic (ARITH),
- Sohn et al. (2015) K. Sohn, H. Lee, and X. Yan Learning structured output representation using deep conditional generative models. In Advances in Neural Information Processing Systems,
- Sterbenz (1974) P. H. Sterbenz Floating-point computation. Prentice-Hall.
- The mpmath development team (2023) The mpmath development team Mpmath: a Python library for arbitrary-precision floating-point arithmetic. Note: `https://mpmath.org/`
- von Werra et al. (2020) L. von Werra, Y. Belkada, L. Tunstall, et al. TRL: transformer reinforcement learning. Note: `https://github.com/huggingface/trl`
- Wang et al. (2023) K. Wang, A. Variengien, A. Conmy, B. Shlegeris, and J. Steinhardt Interpretability in the wild: a circuit for indirect object identification in GPT-2 small. In International Conference on Learning Representations,
- Wortsman et al. (2023) M. Wortsman, T. Dettmers, L. Zettlemoyer, A. Morcos, A. Farhadi, and L. Schmidt Stable and low-precision training for large-scale vision-language models. In Advances in Neural Information Processing Systems (NeurIPS),
- Xiao et al. (2017) H. Xiao, K. Rasul, and R. Vollgraf Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. arXiv preprint arXiv:1708.07747.
- Xin et al. (2026) M. Xin, S. Priyadarshi, J. Xin, B. Kartal, A. Vavre, et al. Quantization-aware distillation for NVFP4 inference accuracy recovery. arXiv preprint arXiv:2601.20088.
- Yan et al. (2021) M. Yan, J. Chen, X. Zhang, L. Tan, G. Wang, and Z. Wang Exposing numerical bugs in deep learning via gradient back-propagation. In ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering (ESEC/FSE),
- Yang et al. (2024) A. Yang, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Li, D. Liu, F. Huang, et al. Qwen2.5 technical report. arXiv preprint arXiv:2412.15115.
- Yang et al. (2018) Z. Yang, P. Qi, S. Zhang, Y. Bengio, W. W. Cohen, R. Salakhutdinov, and C. D. Manning HotpotQA: a dataset for diverse, explainable multi-hop question answering. In Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 2369–2380.
- Yuan et al. (2025) J. Yuan, H. Li, X. Ding, W. Xie, Y. Li, W. Zhao, K. Wan, J. Shi, X. Hu, and Z. Liu Give me FP32 or give me death? Challenges and solutions for reproducible reasoning. arXiv preprint arXiv:2506.09501.
- Zamirai et al. (2020) P. Zamirai, J. Zhang, C. R. Aberger, and C. De Sa Revisiting BFloat16 training. arXiv preprint arXiv:2010.06192.
- Zhang et al. (2018) Y. Zhang, Y. Chen, S. Cheung, Y. Xiong, and L. Zhang An empirical study on TensorFlow program bugs. In ACM SIGSOFT International Symposium on Software Testing and Analysis (ISSTA),
- Ziv (1991) A. Ziv Fast evaluation of elementary mathematical functions with correctly rounded last bit. ACM Transactions on Mathematical Software 17 (3), pp. 410–423.

## Appendix A Measurement and Validation Protocol

##### Sampling (interface A).

We exclude five generic or delegated registrations: ExponentialFamily, HalfNormal, Independent, OneHotCategorical, and TransformedDistribution. Each family is sampled across an ordinary parameter region (R0), extreme-parameter regions (R1–R3 where applicable), and KL strata: a control interval $[10^{-1},1)$, fourteen logarithmic intervals down to $10^{-15}$, 1–8-ULP perturbations, and identical inputs. For example, Dirichlet concentrations span $[10^{-4},10^{4}]$ across the regions. We seek 10,000 inputs per ordinary or ULP stratum and 1,000 per stress stratum; some near-equality strata are unattainable on the FP16 grid because distinct parameters round to equality. Of 7,542,469 generated pairs, 7,234,454 are scored. The excluded 308,015 FP16 multivariate-Normal pairs cannot be evaluated by the official implementation (Table 1); a failure on an otherwise supported valid input is scored as significant.

##### Truth and scoring.

We evaluate the exact KL of distributions defined by the stored constructor arguments, and gradients with respect to those arguments, so the reference describes the inputs PyTorch actually receives. Arb certifies each value’s rounding to the target format; six uncertifiable candidates are excluded. An independent mpmath check of 26 million interface-B values found no disagreement (The mpmath development team, 2023). A significant error is at least 8 ULP or qualitatively wrong (for example, negative KL, an incorrect zero, non-finite output, or reversed gradient sign). A spurious zero is counted only if the correctly rounded reference is non-zero; undefined derivatives are not scored. We additionally report gradient-vector $L_{2}$ error and cosine. CPU measurements use PyTorch 2.15.0, Python 3.11.8, python-flint 0.9.0, and mpmath 1.4.1.

##### Methods.

We compare PyTorch (Official), the unchanged formula at the next precision (Official+), the stable rewrite at input precision (Rewrite), and the FP64 strict repair rounded once to the requested output format (Ours).

##### Validation.

All methods are evaluated on the same frozen inputs for correct rounding, significant errors, structural zeros, and regressions against the official baselines. The diagnostic error estimate $E$ uses first-order rounding-error propagation with an empirical safety factor (Higham, 2002); series and quadrature truncation bounds are rigorous. A series may be used on a segment only if it comes from an exact identity, converges on the whole segment, and has a rigorous truncation bound of at most $u/16$ relative to the final result (or, for gradients that can cancel, relative to the approximated term).

##### Interface B.

The 20 configurations vary target representation (`log_target` true/false), FP16/FP32, and vocabulary size $K\in\{2,4,16,256\}$, with four $K=1024$ stress configurations. We test batch sizes 1 and 8, all four reductions, and gradients for both arguments. Logits span ordinary, concentrated, and extreme regions, including zeros and $-\infty$. The data contain 942,200 batches and over 567 million scored value/gradient components. References distinguish the exact loss on stored operator inputs, $T_{\mathrm{op}}$, from KL on the original logits, $T_{\mathrm{e2e}}$; this separation identifies errors the operator can and cannot repair.

### A.1 Error by KL interval

Table 6 gives the numbers behind Figure 2: the 16 scalar-family configurations pooled, region R0, per decade of the true KL. Figures 4 and 5 resolve the first metric by configuration for all 33 configurations and sub-configurations (the 23 configurations of Table 1 with their dimension variants listed separately), for the official implementation on CPU and on GPU and for Ours. In FP32 every configuration is above 90% by $\mathrm{KL}\approx 10^{-8}$, with Normal as the only partial exception (50–99%); the families that fail earliest are Dirichlet, Binomial and Beta. The Official+ rows of Table 6 show that higher precision shifts the failure to smaller KL values, without eliminating it.

Table 6: **Errors across KL magnitudes.** Percentage of samples in region R0 across 16 scalar configurations. Column labels give the lower bound of each KL interval. Gray cells indicate insufficient samples or subnormal FP16 references. Gradient metrics use the full gradient vector.

|                 |                           | True KL interval (lower bound) |           |           |           |           |           |           |           |           |            |            |            |            |            |            |
| --------------- | ------------------------- | ------------------------------ | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| Evaluation      | Metric                    | $10^{-1}$                      | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ | $10^{-6}$ | $10^{-7}$ | $10^{-8}$ | $10^{-9}$ | $10^{-10}$ | $10^{-11}$ | $10^{-12}$ | $10^{-13}$ | $10^{-14}$ | $10^{-15}$ |
| **FP32 inputs** |                           |                                |           |           |           |           |           |           |           |           |            |            |            |            |            |            |
| Official        | KL error $\geq 1\%$       | 0.1                            | 0.5       | 2.4       | 9.2       | 23.7      | 56.0      | 86.4      | 96.2      | 96.9      | 97.0       | 98.0       | 99.1       | 99.6       | 99.8       | 99.9       |
| Official        | Negative KL               | 0.0                            | 0.0       | 0.0       | 0.2       | 0.8       | 3.4       | 8.2       | 14.6      | 23.6      | 28.4       | 29.1       | 29.5       | 29.3       | 28.9       | 29.1       |
| Official        | Gradient error $\geq 1\%$ | 0.0                            | 0.0       | 0.0       | 0.0       | 0.0       | 0.1       | 0.8       | 3.2       | 8.6       | 20.1       | 41.8       | 72.8       | 89.7       | 94.5       | 95.8       |
| Official        | Gradient cosine $<0.99$   | 0.0                            | 0.0       | 0.0       | 0.0       | 0.0       | 0.0       | 0.0       | 0.0       | 0.3       | 1.6        | 4.4        | 9.4        | 19.6       | 37.0       | 51.2       |
| Official+       | KL error $\geq 1\%$       | 0.0                            | 0.0       | 0.0       | 0.0       | 0.0       | 0.0       | 0.0       | 0.0       | 0.0       | 0.2        | 0.8        | 3.2        | 10.7       | 24.7       | 56.2       |
| Official+       | Negative KL               | 0.0                            | 0.0       | 0.0       | 0.0       | 0.0       | 0.0       | 0.0       | 0.0       | 0.0       | 0.0        | 0.0        | 0.1        | 0.1        | 0.6        | 2.7        |
| **FP16 inputs** |                           |                                |           |           |           |           |           |           |           |           |            |            |            |            |            |            |
| Official        | KL error $\geq 1\%$       | 22.7                           | 53.4      | 86.8      | 97.2      | 99.3      | —         | —         | —         | —         | —          | —          | —          | —          | —          | —          |
| Official        | Negative KL               | 0.5                            | 2.7       | 7.1       | 13.3      | 22.3      | 28.6      | 30.3      | 27.8      | 16.9      | 7.4        | 4.6        | 2.0        | 3.7        | —          | —          |
| Official        | Gradient error $\geq 1\%$ | 6.7                            | 13.7      | 28.8      | 59.0      | 83.6      | 93.3      | 95.5      | 87.0      | 80.3      | 67.7       | 66.5       | 72.8       | 82.5       | —          | —          |
| Official        | Gradient cosine $<0.99$   | 0.0                            | 0.8       | 2.8       | 6.4       | 14.2      | 28.5      | 43.9      | 64.5      | 65.2      | 49.5       | 48.1       | 49.1       | 67.2       | —          | —          |
| Official+       | KL error $\geq 1\%$       | 0.1                            | 0.5       | 2.2       | 8.0       | 13.1      | —         | —         | —         | —         | —          | —          | —          | —          | —          | —          |
| Official+       | Negative KL               | 0.0                            | 0.0       | 0.0       | 0.2       | 0.6       | 2.6       | 6.0       | 7.3       | 10.5      | 7.7        | 7.2        | 5.6        | 5.7        | —          | —          |

Figure 4: Interface A, FP32 inputs, region R0. Share of samples whose KL has relative error $\geq 1\%$, per configuration and KL interval. The left panel shows the official implementation on CPU (PyTorch 2.15.0), the middle panel the official implementation on an A100 GPU (PyTorch 2.4.0), and the right panel Ours, whose CPU and GPU results are identical (all zero). Blank cells have fewer than 100 samples (not constructible on the FP32 grid).

Figure 5: Interface A, FP16 inputs, region R0, as Figure 4. The relative error is defined only while the true KL is a normal FP16 number (above about $6\times 10^{-5}$). MultivariateNormal and LowRankMultivariateNormal have no FP16 results because the official implementation does not run.

## Appendix B Interface A: Analysis and Repair of Each Closed Form

We organise the repairs by distribution. Each case states the official computation, why it fails, how the new expression avoids that failure, and what remains imperfect in the working-precision rewrite. The full significant-KL-error rates are already in Table 1; we repeat only family-specific gradient evidence and important exceptions. Across all 18 families, the strict repair has no significant KL or gradient errors on the scored benchmark, including cases with identical distributions.

### B.1 Common numerical building blocks

##### Small-difference kernels.

We use $\operatorname{log1p}(x)=\log(1+x)$, $\operatorname{expm1}(x)=e^{x}-1$, and

$$
\varphi(x)=x-\operatorname{log1p}(x)\geq 0\quad(x>-1),\qquad\xi(x)=e^{x}-1-x\geq 0.
$$

For $-\tfrac{3}{4}\leq x\leq 3$ let $s=x/(2+x)$ and $z=s^{2}$. The expansion in Equation 3 uses $Q_{K}(z)=\sum_{k=1}^{K}z^{k-1}/(2k+1)$, abbreviated $Q(z)$ when $K$ is fixed by the precision. With $K=9,17,36$ for FP16/FP32/FP64, the relative remainder is bounded by $4(0.6)^{2K+1}/(2K+3)<u/16$. Outside this interval, direct well-conditioned forms are used. Small parameter differences such as $b-a$ are formed from stored inputs before division, rather than as $b/a-1$.

##### Preserving low-order bits.

TwoSum and TwoProduct represent an arithmetic result by a rounded leading value and an exact residual, with underflow handled explicitly (Dekker, 1971; Ogita et al., 2005). Grow-Expansion combines such terms. We also use double-length arithmetic, representing a number by high and low working-precision parts, and mantissa–exponent scaling to avoid intermediate overflow or underflow (Shewchuk, 1997).

##### Special functions and notation.

Write $\psi(x)=\frac{d}{dx}\log\Gamma(x)$ for the digamma function and

$$
B_{f}(x,y)=f(x)-f(y)-f^{\prime}(y)(x-y)
$$

for the Bregman divergence of a differentiable convex function $f$. We use the Binet remainder $w(a)=\log\Gamma(a)-(a-\tfrac{1}{2})\log a+a-\tfrac{1}{2}\log(2\pi)$, together with stable series, exact integer shifts, and Gauss–Legendre quadrature (5/7/13 nodes for FP16/FP32/FP64). The quadrature has rigorous error bounds and avoids differences of nearly equal special-function values (DiDonato and Morris, 1992). We write $\partial_{\theta}$ for $\partial\mathrm{KL}/\partial\theta$, $\sigma$ for the sigmoid, and $\operatorname{logit}$ for its inverse. The unit roundoff is $u$, $c_{\log}u$ bounds the relative error in `log` and `log1p`, and $e_{\max},x_{\max}$ denote the largest exponent and finite value of the format. PyTorch constructors may clamp probabilities at the machine-epsilon constant `eps`.

##### Exact zeros and final rounding.

Repairs use raw stored parameters and do not inherit probability clamps. For some near-zero logit gradients, an FP64 result can fall exactly on a lower-precision rounding midpoint while the true value lies just to one side. There we represent the leading term and a small correction separately, recover the rounded residual with Fast2Sum, and use midpoint-aware final rounding. This is needed, for example, for Bernoulli and Geometric gradients near equal logits.

**B.2  Cauchy**

**Official.**  With locations $\mu_{p},\mu_{q}$, scales $\gamma_{p},\gamma_{q}$ and $N=(\gamma_{p}+\gamma_{q})^{2}+(\mu_{p}-\mu_{q})^{2}$: $\mathrm{KL}=\log N-\log(4\gamma_{p}\gamma_{q})$. We write $\Sigma\gamma=\gamma_{p}+\gamma_{q}$, $\Delta\gamma=\gamma_{p}-\gamma_{q}$ and $\Delta\mu=\mu_{p}-\mu_{q}$.

**Failure.**  Near equality, two logarithms of almost the same large number are subtracted, so their rounding errors can overwhelm KL. The scale gradient similarly subtracts terms of order $1/\gamma$. In FP16, small scales can also make the gradient evaluate $\infty-\infty$, yielding NaN even when $P=Q$.

**Repair.**  From $(\gamma_{p}+\gamma_{q})^{2}-4\gamma_{p}\gamma_{q}=(\gamma_{p}-\gamma_{q})^{2}$,

$$
\mathrm{KL}=\operatorname{log1p}(r),\qquad r=\frac{(\gamma_{p}-\gamma_{q})^{2}+(\mu_{p}-\mu_{q})^{2}}{4\gamma_{p}\gamma_{q}}\geq 0.
$$

Since $r$ is scale-invariant, we rescale the inputs by powers of two to keep intermediate products representable. If $r$ overflows, a logarithmic fallback is safe because KL is then large. Gradients are analytic: $\partial_{\mu_{p}}=2\Delta\mu/N=-\partial_{\mu_{q}}$, $\partial_{\gamma_{p}}=(\Delta\gamma\,\Sigma\gamma-\Delta\mu^{2})/(\gamma_{p}N)$, $\partial_{\gamma_{q}}=(-\Delta\gamma\,\Sigma\gamma-\Delta\mu^{2})/(\gamma_{q}N)$, evaluated on the scaled quantities.

**Why stable.**  The numerator uses squares of direct parameter differences and is non-negative, while `log1p` preserves small $r$. Power-of-two scaling keeps intermediates representable. Only genuine scale-gradient zero crossings retain cancellation; exact equality gives zero loss and gradients.

**Evidence and limits.**  Scale gradients benefit most: removing cancellation repairs errors that a plausible KL value can hide. Residual failures lie near true gradient zeros.

**B.3  Uniform**

**Official.**  With supports $[p_{l},p_{h}]$ and $[q_{l},q_{h}]$: $\mathrm{KL}=\log\dfrac{q_{h}-q_{l}}{p_{h}-p_{l}}$ for nested supports, $+\infty$ otherwise. We write $w_{p}=p_{h}-p_{l}$ and $w_{q}=q_{h}-q_{l}$ for the widths.

**Failure.**  The widths are rounded separately before their ratio is formed. For nested, nearly equal supports the ratio rounds to one, producing a spurious zero; the relative KL error grows as the true KL shrinks. The official width gradients do not exhibit this cancellation.

**Repair.**  On nested supports $w_{q}-w_{p}=(q_{h}-p_{h})+(p_{l}-q_{l})$ with both terms non-negative, so

$$
\mathrm{KL}=\operatorname{log1p}(r),\qquad r=\frac{d_{1}+d_{2}}{w_{p}},\quad d_{1}=q_{h}-p_{h}\geq 0,\quad d_{2}=p_{l}-q_{l}\geq 0.
$$

All inputs are halved if the largest absolute input is $\geq 2^{e_{\max}-1}$; if the ratio overflows, $\mathrm{KL}=\log w_{q}-\log w_{p}$. Gradients are $\pm 1/w_{p}$, $\mp 1/w_{q}$.

**Why stable.**  The nested-support differences $d_{1},d_{2}$ are non-negative and computed directly, so neither their sum nor `log1p` must recover a small number by subtracting large values. Identical supports give exactly zero KL.

**Evidence and limits.**  The rewrite has no significant KL or gradient errors; its maximum KL error is 2 ULP.

**B.4  Exponential**

**Official.**  With $r=\lambda_{q}/\lambda_{p}$: $\mathrm{KL}=-\log r+r-1$. **Failure.**  The official formula first rounds $r-\log r$ near one and then subtracts one. When $r\approx 1$, this loses the second-order KL; its gradient $1-1/r$ also cancels. In FP32, promoting this same expression to FP64 still leaves 33.5% significant KL errors on the benchmark. **Repair.**  $d=\lambda_{q}-\lambda_{p}$ (direct), $x=d/\lambda_{p}$, $\mathrm{KL}=\varphi(x)$ as in Section B.1; analytic gradients $\partial_{\lambda_{p}}=-x/\lambda_{p}$, $\partial_{\lambda_{q}}=x/\lambda_{q}$. **Why stable.**  The direct rate difference is preserved before forming $x$, and the series for $\varphi(x)$ resolves its quadratic behaviour near zero. The analytic gradients use the same small $x$, yielding zero at identical rates. **Evidence and limits.**  The rewrite removes all significant KL and rate-gradient errors on the benchmark. A near-exhaustive sweep of $3.6\times 10^{7}$ FP16 rate pairs finds at most 7 ULP error.

**B.5  Poisson**

**Official.**  With rates $a=\lambda_{p}$, $b=\lambda_{q}$: $\mathrm{KL}=a(\log a-\log b)-(a-b)$. Let $x=(b-a)/a$.

**Failure.**  The logarithmic difference loses precision before it is combined with $a-b$. Both terms are first order in the rate change but their difference is second order, so KL can turn negative; rounding also makes the gradient vanish spuriously.

**Repair.**  $\mathrm{KL}=a\,\varphi(x)$, written so that the small $\varphi$ is never formed and then multiplied by a large $a$: with $d=b-a$, $s=d/(a+b)$, $z=s^{2}$,

$$
\mathrm{KL}=d\,s-2\,(a\,s)\,z\,Q(z)\qquad(-\tfrac{3}{4}\leq x\leq 3),
$$

and $a\max(x-L,0)$ or $\max(d-aL,0)$ with $L=\log(b/a)$ outside. Gradients: $\partial_{\lambda_{p}}=-L$, $\partial_{\lambda_{q}}=d/b$.

**Why stable.**  The rewrite evaluates the small kernel before cancellation can erase it. Algebraically factoring out the rate avoids prematurely underflowing $\varphi(x)$, and the non-negative result cannot change sign under exact evaluation.

**Evidence and limits.**  Significant official gradient errors affect 54.8–78.3% of inputs. The rewrite removes these and the negative KL outputs.

**B.6  Normal**

**Official.**  With means $\mu_{p},\mu_{q}$, standard deviations $\sigma_{p},\sigma_{q}$, $\delta=\mu_{p}-\mu_{q}$, $r=\sigma_{p}/\sigma_{q}$ and $w=\delta/\sigma_{q}$: $\mathrm{KL}=\tfrac{1}{2}\big(r^{2}+w^{2}-1-\log r^{2}\big)$. **Failure.**  The scale term suffers the same cancellation as the Exponential case. The mean term $w^{2}$ can be lost when added to $r^{2}\approx 1$, yielding zero KL despite different means. The scale gradient has genuine zero crossings, so subtracting rounded square terms can also change its sign. **Repair.**  Equation 2: $\mathrm{KL}=\varphi(e)+\tfrac{1}{2}e^{2}+\tfrac{1}{2}w^{2}$, with $\varphi(e)$ from Section B.1 ($s=(\sigma_{p}-\sigma_{q})/(\sigma_{p}+\sigma_{q})$) and $w^{2}/2=(w\cdot\tfrac{1}{2})\,w$. Gradients: $\partial_{\mu_{p}}=w/\sigma_{q}=-\partial_{\mu_{q}}$, $\partial_{\sigma_{p}}=e(e+2)/\sigma_{p}$, $\partial_{\sigma_{q}}=N/\sigma_{q}^{3}$ with $N=\sigma_{q}^{2}-\sigma_{p}^{2}-\delta^{2}$. Where cancellation in $N$ is possible ($\sigma_{q}\geq\max(\sigma_{p},|\delta|)/2$), $N$ is computed _exactly_ in the working precision: $\delta$ by TwoSum, power-of-two scaling, five Dekker products, and a ten-term Grow-Expansion. **Why stable.**  The KL is a sum of three non-negative terms, so a small mean change cannot disappear into a term near one. The potentially cancelling scale-gradient numerator $N$ is accumulated by error-free products and sums, including when the exact gradient is zero. **Evidence and limits.**  The rewrite eliminates significant KL errors and introduces only one new FP16 scale-gradient case. The original scale-gradient error rates are 32.9–61.0%.

**B.7  Laplace**

**Official.**  With locations $\mu_{p},\mu_{q}$, scales $a=\sigma_{p}$, $b=\sigma_{q}$, $r=a/b$ and $d=|\mu_{p}-\mu_{q}|$: $\mathrm{KL}=-\log r+d/b+r\,e^{-d/a}-1$.

**Failure.**  Four large terms cancel in the near-equality KL. The location gradient contains $1-e^{-t}$ and may vanish when the exponential rounds to one, while scale gradients can change sign. Tiny FP16 scales can additionally produce $0/0$ intermediates.

**Repair.**  With $x=(a-b)/b$ and $t=d/a$,

$$
\mathrm{KL}=\varphi(x)+r\,\xi(-t),\qquad\xi(-t)=e^{-t}-1+t\geq 0.
$$

$\xi(-t)$ and $\chi(t)=1-(1+t)e^{-t}$ use alternating series for $t\leq 1$ (7/11/18 and 8/12/19 terms) and $\operatorname{expm1}$ beyond. Gradients: $\partial_{\mu_{p}}=-\mathrm{sgn}(\mu_{p}-\mu_{q})\,\operatorname{expm1}(-t)/b$, $\partial_{a}=(a-b)/(ab)-\chi(t)/b$, $\partial_{b}=-(x+r\,\xi(-t))/b$. Products of the form $t^{2}X/b$ are evaluated as $(t\cdot X)(t/b)$ to avoid underflow.

**Why stable.**  Both KL terms are non-negative and are evaluated with series when their arguments are small. The alternating-series tails are bounded by the first neglected term, below $u/16$ at the chosen orders; true gradient zero crossings still require greater precision.

**Evidence and limits.**  FP16 retains errors near true scale-gradient zeros; strict repair removes significant errors on the scored inputs.

**B.8  Pareto**

**Official.**  For $s_{p}\geq s_{q}$ (scales) and shapes $a_{p},a_{q}$: $\mathrm{KL}=a_{q}\log\dfrac{s_{p}}{s_{q}}-\log\dfrac{a_{q}}{a_{p}}+\dfrac{a_{q}}{a_{p}}-1$.

**Failure.**  The shape-dependent terms cancel to a small KL when the shapes are close, leading to spurious zeros and inaccurate shape gradients. The scale-dependent term is less affected. Evaluating the original closed form in FP64 does not remove all FP32-input failures.

**Repair.**  With $x=(s_{p}-s_{q})/s_{q}\geq 0$ and $y=(a_{q}-a_{p})/a_{p}$,

$$
\mathrm{KL}=a_{q}\,\operatorname{log1p}(x)+\varphi(y).
$$

Gradients: $\partial_{s_{p}}=a_{q}/s_{p}$, $\partial_{s_{q}}=-a_{q}/s_{q}$, $\partial_{a_{p}}=((a_{p}-a_{q})/a_{p})/a_{p}$, $\partial_{a_{q}}=\operatorname{log1p}(x)+(a_{q}-a_{p})/(a_{p}a_{q})$; when the second, negative, term of $\partial_{a_{q}}$ overflows alone while the sum is finite, the merged numerator $(a_{q}\operatorname{log1p}(x)+(a_{q}-a_{p})/a_{p})/a_{q}$ is used.

**Why stable.**  The scale and shape contributions are evaluated separately as non-negative terms. Direct differences and `log1p` prevent cancellation of a small shape change; remaining issues concern true zero crossings of $\partial_{a_{q}}$.

**Evidence and limits.**  No significant KL errors remain under the rewrite. Its $\partial_{a_{q}}$ significant-error rate is 0.40/0.50% (FP16/FP32), including 14 new cases near its zero crossing.

**B.9  Bernoulli (probs and logits)**

**Official.**  With logits $l_{p},l_{q}$ and probabilities $p=\sigma(l_{p})$, $q=\sigma(l_{q})$: $\mathrm{KL}=p\,(\mathrm{softplus}(-l_{q})-\mathrm{softplus}(-l_{p}))+(1-p)\,(\mathrm{softplus}(l_{q})-\mathrm{softplus}(l_{p}))$. The `probs` constructor first forms $l=\log c-\operatorname{log1p}(-c)$ from $c=\mathrm{clamp}(p,\texttt{eps},1-\texttt{eps})$.

**Failure.**  PyTorch subtracts nearly equal softplus values and then combines terms of opposite sign, although the true KL is second order in $p-q$. The probability constructor can also clamp input values, changing the represented distribution and its gradient. Extreme logits may produce subnormal probabilities.

**Repair (both parameterisations).**  With $x_{1}=q/p-1$ and $x_{2}=(1-q)/(1-p)-1$,

$$
\mathrm{KL}=p\,\varphi(x_{1})+(1-p)\,\varphi(x_{2}),
$$

with series arguments $s_{1}=(q-p)/(p+q)$, $s_{2}=(p-q)/((1-p)+(1-q))$. _Probs_: no clamp; $\partial_{p}=\operatorname{log1p}(x_{2})-\operatorname{log1p}(x_{1})$, $\partial_{q}=(q-p)/(q(1-q))$; closed forms at $p,q\in\{0,1\}$. _Logits_ ($z=l_{p}$, $w=l_{q}$): $\partial_{z}=p(1-p)(z-w)$, $\partial_{w}=q-p$; probabilities, log-ratios and $p-q$ are written in logit space ($\sigma$ through $e^{-|z|}$; a softplus difference written by hand, because `torch.nn.functional.softplus` returns its argument $y$ for $y>20$ and thereby drops $\operatorname{log1p}(e^{-y})$ in FP64; $p-q=p(1-q)(1-e^{w-z})$ for $|z-w|\leq 2$). Where a probability is subnormal ($|\mathrm{logit}|>9.70$, $87.34$, $708.40$ for FP16, FP32, FP64), every “probability $\times$ factor” is evaluated as a product of two or four normal factors $e^{z/2}$, $e^{z/4}$ with one rounding. Ours uses the midpoint-aware final rounding of Section B.1 for $|z|,|w|\leq 1/16$.

**Why stable.**  The KL is a sum of non-negative $\varphi$ terms. The probability path avoids constructor clamps, and the logit path works with log-ratios and split exponential factors instead of prematurely rounded probabilities. Midpoint-aware final rounding handles near-zero gradients.

**Evidence and limits.**  The rewrite leaves at most 0.41% significant KL errors across the parameterisations. Across all $2.36\times 10^{8}$ FP16 probability pairs, its KL error is at most 6 ULP (at most 1 ULP with FP32 evaluation).

**B.10  Binomial (probs and logits)**

**Official.**  Let $n$ be the common trial count, $p,q$ the success probabilities, and $l_{p}=\mathrm{logit}(p)$, $l_{q}=\mathrm{logit}(q)$. Then $\mathrm{KL}=n\big(p\,(l_{p}-l_{q})+\operatorname{log1p}(-p)-\operatorname{log1p}(-q)\big)$, with $n\in\{1,10,100,1000\}$ in our data. **Failure.**  The Bernoulli cancellation is multiplied by the trial count $n$. At extreme logits, converting to a probability of one makes $\operatorname{log1p}(-q)$ infinite even when the original logit represents a finite probability. Multiplying the repaired Bernoulli result by $n$ only at the end can lose subnormal contributions. **Repair.**  $\mathrm{KL}=n\cdot\mathrm{KL}_{\mathrm{Bernoulli}}$ with the Bernoulli algorithm, but $n$ must enter _before_ any subnormal intermediate is formed and never in a product with an intermediate that can overflow: e.g. inside the series segment $n\varphi=((n\,x)\,s)-((((2n)\,s)\,s)\,s)\,Q(z)$, then multiplied by $p$ or $1-p$; in logit space $n$ multiplies only normal factors; the midpoint rule includes $n$ in its exact leading term. **Why stable.**  The Bernoulli identity remains exact, but the count $n$ is incorporated before subnormal values are formed. This prevents multiplication from erasing a non-zero loss or misrounding a small gradient. **Evidence and limits.**  The rewrite reduces significant KL error rates to at most 0.32% in FP16 and 0.031% in FP32; official $P$-gradient error rates are 73.7–87.8%.

**B.11  Geometric (probs and logits)**

**Official.**  For failure-count Geometric distributions $P(k)=p(1-p)^{k}$ and $Q(k)=q(1-q)^{k}$: $\mathrm{KL}=-H(p)-\operatorname{log1p}(-q)/p-\mathrm{logit}(q)$, where the entropy $H(p)$ of $P$ is computed as `binary_cross_entropy_with_logits$(\text{logits},\text{probs})/p$`.

**Failure.**  The official expression combines logarithms, some divided by a small $p$, so tiny differences are overwhelmed. With logits, rounding $q$ to one can make an otherwise finite loss infinite or NaN. This is the highest-error family in our closed-form benchmark.

**Repair.**  The Geometric KL equals the Bernoulli KL divided by $p$. With $x_{1}=q/p-1$, $x_{2}=(1-q)/(1-p)-1$, $\bar{\varphi}(x)=\varphi(x)/x$ and $g(x)=\operatorname{log1p}(x)/x$ (with $\bar{\varphi}(0)=0$ and $g(0)=1$), all outputs are single products:

$$
\mathrm{KL}=x_{1}\big(\bar{\varphi}(x_{1})-\bar{\varphi}(x_{2})\big),
$$

where $\bar{\varphi}(x_{1})$ and $\bar{\varphi}(x_{2})$ have opposite signs, so their difference does not cancel; inside the series segment $\bar{\varphi}=s-a(1-s)$ and $g=(1-s)(1+a)$ with $a=s^{2}Q(s^{2})$. _Probs_: $\partial_{p}=((-x_{1})\,g(x_{2}))/p/(1-p)$, $\partial_{q}=(x_{1}/q)/(1-q)$. _Logits_ ($z$ and $w$ the logits of $P$ and $Q$): $\partial_{w}=x_{1}$, $\partial_{z}=-x_{1}g(x_{2})$, with $x_{1}=\sigma(-w)\,\operatorname{expm1}(w-z)$ evaluated in three branches by the signs of $w-z$ and $w$ (the difference $z-w$ exact by TwoSum where Sterbenz’s lemma does not apply) and small or large factors ($\sigma(-w)$, $e^{-z}$) multiplied last through split exponents. Midpoint-aware rounding for $|z|,|w|\leq 1/16$ (leading term $(w-z)/2$).

**Why stable.**  Rewriting the KL as one product removes the cancellation between log terms. Stable ratios and split exponential factors avoid premature underflow and overflow; near-zero logit gradients use midpoint-aware rounding.

**B.12  Gumbel**

**Official.**  With $P=(m,b)$, $Q=(n,c)$ (location, scale) and Euler’s constant $\gamma$: $\mathrm{KL}=-\log\frac{b}{c}-\frac{n}{c}+\frac{m}{c}+\gamma\frac{b}{c}+\exp\!\big(\frac{n}{c}+\log\Gamma(1+\frac{b}{c})-\frac{m}{c}\big)-(1+\gamma)$.

**Failure.**  The original code rounds location-to-scale ratios separately and then combines several first-order terms to obtain a small second-order KL. Large location-to-scale ratios therefore make both values and gradients unreliable; some FP16 scale gradients become NaN.

**Repair.**  With $t=(m-n)/c$, $r=b/c$, $y=\log\Gamma(1+r)-t$ and $x=\operatorname{expm1}(y)$,

$$
\mathrm{KL}=\varphi(x)+H(r),\qquad H(r)=\log\Gamma(r)+\gamma\,(r-1)\geq 0,
$$

where $H$ is convex with $H(1)=H^{\prime}(1)=0$. Gradients: $\partial_{m}=-x/c$, $\partial_{n}=x/c$; $c\,\partial_{b}$ has two exactly equivalent forms, $x\,\psi(1+r)+(\psi(r)+\gamma)$ and $e^{y}\psi(1+r)+(\gamma-1/r)$, of which the one with the smaller terms is chosen; $c\,\partial_{c}=-(t\,c\,\partial_{m}+r\,c\,\partial_{b})$ by scale invariance. $\log\Gamma$ and $\psi$ are implemented from exact-coefficient zeta series in four ranges of $r$ (Section B.1). FP16 guards prevent overflow in the location difference and intermediate products.

**Why stable.**  The KL is expressed as a sum of two non-negative functions, with the difficult gamma-function difference evaluated by stable special-function routines. Residual gradient sensitivity occurs near genuine zero crossings.

**Evidence and limits.**  Remaining working-precision errors cluster near true gradient zeros; strict repair resolves them on the scored data.

**B.13  Gamma**

**Official.**  With $P=(a_{p},b_{p})$, $Q=(a_{q},b_{q})$ (concentration, rate): $\mathrm{KL}=a_{q}\log\frac{b_{p}}{b_{q}}+\log\Gamma(a_{q})-\log\Gamma(a_{p})+(a_{p}-a_{q})\,\psi(a_{p})+(b_{q}-b_{p})\frac{a_{p}}{b_{p}}$.

**Failure.**  Several terms of order $a$ or $a\log a$ cancel to a small KL, particularly for large concentration parameters. Differentiation through `digamma` and overflow in FP16 `lgamma` further damage gradients. Higher precision alone leaves substantial errors.

**Repair.**  With $\alpha=a_{q}/a_{p}-1$ and $z=\dfrac{a_{p}b_{q}}{a_{q}b_{p}}-1$ (ratio of the two means minus one),

$$
\mathrm{KL}=a_{q}\,\varphi(z)+\tfrac{1}{2}\varphi(\alpha)+B_{w}(a_{q},a_{p}),
$$

where $B_{w}$ is the Bregman divergence of the convex Binet function $w$; all three terms are non-negative. Gradients: $\partial_{a_{p}}=(a_{q}/a_{p})z-\alpha(\tfrac{1}{2}+g(a_{p}))/a_{p}$ with $g(s)=s^{2}w^{\prime\prime}(s)$; $\partial_{b_{p}}=-a_{q}z/b_{p}$; $\partial_{a_{q}}=\Delta L-\operatorname{log1p}(z)$ with $L=\psi-\log$ and $\Delta L=L(a_{q})-L(a_{p})$; $\partial_{b_{q}}=a_{q}z/b_{q}$. The product difference in $z$ is formed exactly using scaled TwoProduct and TwoSum before division, so equal means give $z=0$ exactly. For near pairs $B_{w}$ and $\Delta L$ are same-sign integrals evaluated by Gauss–Legendre quadrature; for far pairs $w$ is evaluated by shifts and series. FP16 uses mantissa–exponent guards to avoid overflow.

**Why stable.**  Three non-negative terms replace the alternating large terms. The mean-ratio numerator is computed from error-free products, and Binet-function differences use same-sign quadrature near equality.

**Evidence and limits.**  The rewrite leaves at most 0.003% significant KL errors and 0.21% gradient errors, including 21 new cases near true zeros.

**B.14  Beta**

**Official.**  With concentrations $P=(a,b)$, $Q=(c,d)$ and the Beta function $B$: $\mathrm{KL}=\log B(c,d)-\log B(a,b)+(a-c)\psi(a)+(b-d)\psi(b)+(c-a+d-b)\psi(a+b)$, i.e. six `lgamma` and three `digamma` terms.

**Failure.**  Six log-gamma and three digamma contributions combine to form a small divergence. Their cancellation is strongest at extreme or highly unequal concentrations, and the gradients can lose first-order differences. This family also exposes limits of the working-precision rewrite.

**Repair.**  Let $s=a+b$, $s_{q}=c+d$, $\alpha=c/a-1$, $\beta=d/b-1$, $z=ad/(bc)-1$, $v(x)=\log\Gamma(x)-x\log x+x$ and $\omega(x)=x\,v^{\prime\prime}(x)$ (decreasing). Then

$$
\mathrm{KL}=c\,\varphi(r_{1})+d\,\varphi(r_{0})+B_{V},\qquad r_{1}=\tfrac{b}{s}\,z,\quad r_{0}=-\tfrac{a}{s}\,\tfrac{z}{1+z},
$$

where $B_{V}=B_{v}(c,a)+B_{v}(d,b)-B_{v}(s_{q},s)$ is the Bregman divergence of the convex function $V(a,b)=v(a)+v(b)-v(a+b)$. Adding three $B_{v}$ directly cancels when one parameter is much smaller than the other (by a factor of about 100 in our samples), so for near pairs

$$
B_{V}=\tfrac{1}{2}\mathcal{Q}+T_{3}(c,a)+T_{3}(d,b)-T_{3}(s_{q},s),\qquad\mathcal{Q}=a\big(\omega(a)-\omega(s)\big)\alpha^{2}+b\big(\omega(b)-\omega(s)\big)\beta^{2}+\omega(s)\tfrac{ab}{s}(\beta-\alpha)^{2},
$$

with three non-negative terms in $\mathcal{Q}$ and the third-order remainders $T_{3}(x,y)=B_{v}(x,y)-\tfrac{1}{2}(x-y)^{2}v^{\prime\prime}(y)=\int_{y}^{x}\tfrac{1}{2}(x-t)^{2}v^{\prime\prime\prime}(t)\,dt$, evaluated through $t^{3}v^{\prime\prime\prime}(t)=t^{3}w^{\prime\prime\prime}(t)-1$ with the Binet function $w$; for far pairs the three $B_{v}$ are used directly. Gradients use identities that are exact for arbitrary shifts, e.g. $\partial_{a}=-\alpha\,(\omega(a)-\omega(s))+\tfrac{b}{s}(\beta-\alpha)(1+\omega(s))$. The shared numerator $ad-bc$ is formed exactly from scaled mantissas before evaluating $z$, $r_{1}$, $r_{0}$ and $\beta-\alpha$.

**Why stable.**  The two $\varphi$ terms are non-negative. For nearby pairs, a quadratic form with non-negative components replaces direct subtraction of Bregman terms, with remaining third-order corrections evaluated separately. Small-parameter gradients still limit the input-precision variant.

**Evidence and limits.**  Beta is the hardest family for the working-precision rewrite: significant KL errors remain at 2.11% (FP16) and 0.65% (FP32), and gradient errors reach 1.57%. Strict repair removes significant errors on the scored data.

**B.15  Dirichlet ($K=2,4,16$)**

**Official.**  With concentrations $a_{1},\dots,a_{K}$ of $P$ and $c_{1},\dots,c_{K}$ of $Q$: $\mathrm{KL}=\log\Gamma(s)-\sum_{j}\log\Gamma(a_{j})-\log\Gamma(s_{q})+\sum_{j}\log\Gamma(c_{j})+\sum_{j}(a_{j}-c_{j})\big(\psi(a_{j})-\psi(s)\big)$, $s=\sum a_{j}$, $s_{q}=\sum c_{j}$.

**Failure.**  The multivariate extension inherits Beta’s cancellation in sums of log-gamma and digamma terms. The error can change KL’s sign and even reverse the gradient direction; FP16 can also overflow for large summed concentrations.

**Repair.**  The Beta construction generalises. With $\alpha_{j}=c_{j}/a_{j}-1$, $\gamma=(s_{q}-s)/s$, $\delta_{j}=\alpha_{j}-\gamma$, $r_{j}=a_{j}s_{q}/(c_{j}s)-1$,

$$
\mathrm{KL}=\sum_{j}c_{j}\,\varphi(r_{j})+\tfrac{1}{2}\mathcal{Q}+\sum_{j}T_{3}(c_{j},a_{j})-T_{3}(s_{q},s),\qquad\mathcal{Q}=\sum_{j}a_{j}\big(\omega(a_{j})-\omega(s)\big)\alpha_{j}^{2}+\omega(s)\sum_{j}a_{j}\delta_{j}^{2},
$$

with every term of $\mathcal{Q}$ non-negative and $T_{3}$ as for Beta; with a far pair, $\mathrm{KL}=\sum_{j}c_{j}\varphi(r_{j})+\sum_{j}B_{v}(c_{j},a_{j})-B_{v}(s_{q},s)$. $\delta_{j}$ and $r_{j}$ are formed from double-length ratios, never as $\alpha_{j}-\gamma$. When $\sum a_{j}$ overflows in FP16, $s$ is represented as $16\bar{s}$ with $\bar{s}$ an exact expansion of $\sum_{j}a_{j}/16$.

**Why stable.**  The Beta construction extends componentwise. Small differences and sums use double-length arithmetic, and the quadratic leading terms are non-negative; this avoids first forming two large, nearly equal gamma-function sums.

**Evidence and limits.**  Difficult concentrations leave some input-precision errors (Table 1); strict multivariate repair removes them on the scored data.

**B.16  Categorical (probs and logits; $K=2,4,16$)**

**Official.**  Over $K$ categories with probabilities $p_{k}$ ($P$) and $q_{k}$ ($Q$): $\mathrm{KL}=\sum_{k}p_{k}(\log p_{k}-\log q_{k})$, term by term, with $+\infty$ for $p_{k}>0=q_{k}$ and $0$ for $p_{k}=0$. The constructor produces probabilities and log-probabilities first: `probs` uses $p=x/\sum x$ for the raw parameters $x$ and $\log(\mathrm{clamp}(p,\texttt{eps},1-\texttt{eps}))$; `logits` uses $z-\mathrm{logsumexp}(z)$ and `softmax` for the raw logits $z$.

**Failure.**  For nearby distributions, each $p_{k}(\log p_{k}-\log q_{k})$ term is first order but their sum is second order. Additional failures arise from probability clamping, underflow to zero after softmax, rounded normalisation, and FP16 simplex validation. Thus even a more accurate sum cannot recover logits information already discarded by the constructor.

**Repair, probs.**  (raw parameters $x$ of $P$ and $y$ of $Q$; $S_{x}=\sum x$, $S_{y}=\sum y$). With $\rho_{k}=q_{k}/p_{k}-1$ and the linear term removed by $\sum_{k}p_{k}\rho_{k}=0$,

$$
\mathrm{KL}=\sum_{k}p_{k}\,\varphi(\rho_{k}),\qquad\rho_{k}=\frac{N_{k}}{x_{k}S_{y}},\qquad N_{k}=y_{k}S_{x}-x_{k}S_{y},
$$

$$
\frac{\partial\mathrm{KL}}{\partial y_{k}}=\frac{N_{k}}{y_{k}S_{x}S_{y}},\qquad\frac{\partial\mathrm{KL}}{\partial x_{k}}=-\frac{\operatorname{log1p}(\rho_{k})+\mathrm{KL}}{S_{x}}=\frac{1}{S_{x}}\sum_{j\neq k}p_{j}\log\frac{y_{j}x_{k}}{x_{j}y_{k}}.
$$

$S_{x},S_{y}$ are exact expansions; $N_{k}$ is computed exactly from $4K$ Dekker products. Of the two equivalent forms of $\partial_{x_{k}}$ the one with the smaller sum of absolute terms is used.

**Repair, logits.**  (raw logits $z$ of $P$ and $w$ of $Q$; $d_{k}=w_{k}-z_{k}$). For any constant $a$ and $t_{k}=d_{k}-a$,

$$
\mathrm{KL}=\operatorname{log1p}(E)-M=\sum_{k}p_{k}\,\xi(t_{k})-\varphi(E),\quad E=\sum_{k}p_{k}\,\operatorname{expm1}(t_{k}),\quad M=\sum_{k}p_{k}t_{k},
$$

$$
\frac{\partial\mathrm{KL}}{\partial z_{k}}=-p_{k}\,(t_{k}-M),\qquad\frac{\partial\mathrm{KL}}{\partial w_{k}}=p_{k}\big(e^{t_{k}-L}-1\big),\quad L=\operatorname{log1p}(E).
$$

The centre is chosen as follows: with $r=\arg\max z$ and $s_{k}=d_{k}-d_{r}$, $c=\mathrm{fl}(\sum p_{k}s_{k})$ and $t_{k}=s_{k}-c$, so that $M$ is of rounding size. $p_{k}=e^{z_{k}-z_{\max}}/Z$, with $z_{\max}=\max_{j}z_{j}$ and $Z=\sum_{j}e^{z_{j}-z_{\max}}$, is carried as (mantissa, exponent) and cannot underflow to zero; $s_{k},t_{k}$ are exact expansions of the inputs. For $E>1$ the form $\log(\sum p_{k}e^{t_{k}})-M$ is used. Neither `softmax`, `log_softmax` nor a clamp is called. The vectorised form used downstream (Equation 4) is an equivalent arrangement of this identity, with the weights taken from the second argument, and is tested against the certified implementation. It is evaluated in FP64 and rounded once. The difference $a_{j}-c_{j}$ is centred at the largest student logit, so that a common offset between $a$ and $c$ gives exactly zero value and gradient; its rounding error, if any, is recovered by TwoSum and added back; and where $\delta_{j}$ is large, $q_{j}e^{\delta_{j}}$ is formed as $\exp(\log q_{j}+\delta_{j})$.

**Zero probabilities. A category with $p\_{k}=0<q\_{k}$ contributes $\lim\_{p\downarrow 0}p\,\varphi(q\_{k}/p-1)=q\_{k}$. Such inputs are reduced to the support $\mathcal{S}$ of $P$: $\mathrm{KL}(P\|Q)=\mathrm{KL}(P\_{\mathcal{S}}\|Q\_{\mathcal{S}}/Q(\mathcal{S}))-\log Q(\mathcal{S})$, a sum of two non-negative terms; $q\_{k}=0<p\_{k}$ gives $+\infty$.**

**Why stable.**  For probability inputs the linear term is cancelled algebraically, leaving non-negative $p_{k}\varphi(\rho_{k})$ terms. For logits, centering the differences and retaining exponent information avoids softmax underflow; exact parameter expansions preserve zero KL for proportional probabilities or shift-equivalent logits. Gradient components near true zeros remain delicate in working precision.

**Evidence and limits.**  The rewrite leaves at most 0.01% significant KL errors but up to 0.81% in the FP32 $Q$-side logit gradient for $K=16$. Eight $K=2$ probability inputs give spurious infinities near overflow; the strict variant correctly rounds those cases.

**B.17  ContinuousBernoulli (probs and logits)**

**Official.**  With probability parameters $\lambda_{p},\lambda_{q}$, natural parameters $\eta=\mathrm{logit}(\lambda)$, mean $\mu_{p}$ of $P$ and log-normaliser $C(\lambda)$: $\mathrm{KL}=\mu_{p}(\eta_{p}-\eta_{q})+[C(\lambda_{p})+\operatorname{log1p}(-\lambda_{p})]-[C(\lambda_{q})+\operatorname{log1p}(-\lambda_{q})]$. The constructor clamps $\lambda$ to $[\texttt{eps},1-\texttt{eps}]$ (for `logits` after a sigmoid, while $\eta$ keeps the raw value); $C$ and the mean use a truncated Taylor polynomial for $\lambda\in(0.499,0.501]$ and closed forms elsewhere.

**Failure.**  The constructor clamps probabilities and combines raw logits with clamped normalisers, so some inputs describe inconsistent distributions. Near equality, first-order terms cancel; near $\lambda=1/2$, the original mean formula is also ill-conditioned. The truncated Taylor window and FP16 branch derivatives introduce further errors.

**Repair.**  Write the log-partition function as $A(\eta)=\eta/2+g(\eta)$ with

$$
g(x)=\log\frac{\sinh(x/2)}{x/2}=\sum_{k\geq 1}c_{k}x^{2k},\qquad c_{k}=\frac{B_{2k}}{2k\,(2k)!},
$$

where $B_{2k}$ are the Bernoulli numbers, so that the linear part cancels exactly and, with $p=\eta_{p}$, $q=\eta_{q}$, $d=q-p$,

$$
\mathrm{KL}=g(q)-g(p)-d\,g^{\prime}(p),\qquad\partial_{p}\mathrm{KL}=-d\,g^{\prime\prime}(p),\qquad\partial_{q}\mathrm{KL}=g^{\prime}(q)-g^{\prime}(p).
$$

Three regions in $(|p|,|q|)$, each with an exact identity: (A) both $\leq 4$: $\mathrm{KL}=d^{2}\sum_{k}c_{k}H_{2k-2}(p,q)$ with the polynomials $H_{n-2}$ defined by $q^{n}-p^{n}-np^{n-1}d=d^{2}H_{n-2}(p,q)$, leading term $d^{2}/24$, with 17/27/50 terms; (B) same sign, both away from 0: $\mathrm{KL}=\varphi(\rho)-\varphi(\tau)-h_{p}\,\xi(-D)$ with $D=|q|-|p|$, $\rho=D/|p|$, $E_{p}=e^{-|p|}$, $E_{q}=e^{-|q|}$, $\tau=(E_{p}-E_{q})/(1-E_{p})$ and $h_{p}=E_{p}/(1-E_{p})$; (C) far pairs: $g(|q|)+[|p|g^{\prime}(|p|)-g(|p|)]-\mathrm{sgn}(pq)\,|q|\,g^{\prime}(|p|)$, whose three terms are non-negative for opposite signs. For `probs`, $d=\log(\lambda_{q}/\lambda_{p})+\log(\bar{\lambda}_{p}/\bar{\lambda}_{q})$ with $\bar{\lambda}=1-\lambda$ by TwoSum; the two logarithms have the same sign, and the factor $1/(\lambda(1-\lambda))$ of the gradient is merged into one product with one rounding. Midpoint-aware final rounding on the `logits` path.

**Why stable.**  The linear term is removed symbolically from the log-partition function. Exact identities and bounded series cover small, intermediate, and far-apart natural parameters without a clamp or a fragile approximation window.

**Evidence and limits.**  The rewrite leaves at most 0.09% significant KL errors. For 938 probability gradients, the true result exceeds the output range and the rewrite returns infinity; these have no finite-error guarantee.

**B.18  MultivariateNormal ($d=2,4$; `scale_tril`)**

**Official.**  With dimension $d$, means $\mu_{p},\mu_{q}$, lower-triangular Cholesky factors $L_{p},L_{q}$ of the covariances (`scale_tril`), $M=L_{q}^{-1}L_{p}$ and $v=L_{q}^{-1}(\mu_{p}-\mu_{q})$: $\mathrm{KL}=\big[\sum_{i}\log L_{q,ii}-\sum_{i}\log L_{p,ii}\big]+\tfrac{1}{2}\big(\|M\|_{F}^{2}+\|v\|^{2}-d\big)$.

**Failure.**  The log-determinant difference and $\|M\|_{F}^{2}-d$ are first-order quantities whose sum is second order near equality. Their cancellation creates negative KL even for reasonably conditioned covariances, while differences of squared terms destabilise some scale gradients.

**Repair.**  $M$ is lower triangular with positive diagonal. With $N=M-I$ and, for each diagonal entry $n=N_{ii}$, $(1+n)^{2}-1-2\log(1+n)=n^{2}+2\varphi(n)$,

$$
\mathrm{KL}=\sum_{i}\varphi(N_{ii})+\tfrac{1}{2}\|N\|_{F}^{2}+\tfrac{1}{2}\|v\|^{2},\qquad N=L_{q}^{-1}(L_{p}-L_{q}),
$$

$$
\partial_{\mu_{p}}=-\partial_{\mu_{q}}=L_{q}^{-\top}v,\quad\partial_{L_{p}}=\mathrm{tril}\big(L_{q}^{-\top}N\big)+\mathrm{diag}\big(N_{ii}/L_{p,ii}\big),\quad\partial_{L_{q}}=-\mathrm{tril}\big(L_{q}^{-\top}(N+N^{\top}+NN^{\top}+vv^{\top})\big).
$$

$N$ is obtained by forward substitution from the exact difference $L_{p}-L_{q}$ (TwoSum), never as $M-I$. All matrix operations are element-wise in double-length arithmetic ($d\leq 4$; no call to `torch.linalg`).

**Why stable.**  The matrix KL becomes a sum of non-negative diagonal, covariance-difference, and mean-difference terms. Solving directly from $L_{p}-L_{q}$ preserves a small perturbation that would be lost in $M-I$; double-length arithmetic controls the triangular solves.

**Evidence and limits.**  On FP32 inputs, the rewrite has no significant KL error (at most 2 ULP) and correctly rounds all scored gradients. Official FP16 multivariate-Normal evaluation is unsupported.

**B.19  LowRankMultivariateNormal ($d=2,4$; $r=1,2$)**

**Official.**  With covariances $\Sigma=WW^{\top}+\mathrm{diag}(D)$, where $W\in\mathbb{R}^{d\times r}$ is the factor of rank $r$ and $D$ the positive diagonal, the Woodbury identity and capacitance matrices give $\mathrm{KL}=\tfrac{1}{2}\big[\log\det\Sigma_{q}-\log\det\Sigma_{p}+\mathrm{tr}(\Sigma_{q}^{-1}\Sigma_{p})+(\mu_{q}-\mu_{p})^{\top}\Sigma_{q}^{-1}(\mu_{q}-\mu_{p})-d\big]$, each part computed separately.

**Failure.**  The full-covariance cancellation remains, and assembling $WW^{\top}$ can absorb the diagonal correction $D$. Different factors can represent the same covariance, so entrywise parameter equality is insufficient to recognize zero KL.

**Repair.**  We return to the form of the previous subsection without forming the Cholesky factor of $\Sigma_{p}$. With $L_{q}=\mathrm{chol}(\Sigma_{q})$, $\delta=\mu_{p}-\mu_{q}$, $v=L_{q}^{-1}\delta$, $\Delta W=W_{p}-W_{q}$ and $\Delta D=D_{p}-D_{q}$,

$$
E=\Sigma_{p}-\Sigma_{q}=\Delta W\,W_{p}^{\top}+W_{q}\,\Delta W^{\top}+\mathrm{diag}(\Delta D),\qquad X=L_{q}^{-1}EL_{q}^{-\top},\qquad I+X=GG^{\top},
$$

and $N=G-I$ is computed by a _differential_ Cholesky recursion,

$$
s_{j}=X_{jj}-\sum_{t<j}G_{jt}^{2},\qquad N_{jj}=\frac{s_{j}}{1+\sqrt{1+s_{j}}},\qquad G_{ij}=\frac{X_{ij}-\sum_{t<j}G_{it}G_{jt}}{G_{jj}},
$$

after which $\mathrm{KL}=\sum_{i}\varphi(N_{ii})+\tfrac{1}{2}\|N\|_{F}^{2}+\tfrac{1}{2}\|v\|^{2}$. Gradients: $H_{p}=L_{q}^{-\top}X(I+X)^{-1}L_{q}^{-1}$, $H_{q}=L_{q}^{-\top}\big[L_{q}^{-1}(E+\delta\delta^{\top})L_{q}^{-\top}\big]L_{q}^{-1}$, and $\partial_{W_{p}}=H_{p}W_{p}$, $\partial_{D_{p}}=\tfrac{1}{2}\mathrm{diag}(H_{p})$, $\partial_{W_{q}}=-H_{q}W_{q}$, $\partial_{D_{q}}=-\tfrac{1}{2}\mathrm{diag}(H_{q})$, $\partial_{\mu_{p}}=L_{q}^{-\top}v=-\partial_{\mu_{q}}$. $E$ is built from the exact parameter differences. Three refinements are necessary: the double-length square root is corrected to be correctly rounded (the vectorised platform square root differed by 1 ULP from the correctly rounded one on 17.2% of FP32 and 1.3% of FP64 results); $H_{q}$ adds $E+\delta\delta^{\top}$ _before_ solving, so that an exactly vanishing sum gives an exact zero; and semantic identity is decided exactly: if $\mu_{p}=\mu_{q}$ and $W_{p}W_{p}^{\top}+\mathrm{diag}(D_{p})=W_{q}W_{q}^{\top}+\mathrm{diag}(D_{q})$ as rational numbers (tested with error-free expansions, no tolerance), all outputs are $+0$.

**Why stable.**  The covariance difference is formed directly from factor differences and then used in a differential Cholesky recursion. This avoids subtracting two rounded covariances and handles exact semantic equality even when the low-rank factors differ.

**Evidence and limits.**  The working-precision rewrite has no significant FP32 KL errors (at most 3 ULP). Among roughly 4.24 million gradients, 72 are not correctly rounded and one has a significant error, also present in PyTorch; the strict repair has no significant errors on the scored benchmark.

## Appendix C Interface B: `torch.nn.functional.kl_div`

### C.1 Official implementation and its errors

Let $x$ be the input log-probability and $t$ the target, given as a probability when `log_target=False` and a log-probability otherwise. Element-wise, the official code computes $\ell=\mathrm{xlogy}(t,t)-t\,x$, where $\mathrm{xlogy}(t,t)=t\log t$ and $0$ at $t=0$ (`log_target=False`), or $\ell=e^{t}(t-x)$ (`log_target=True`), then sums and divides by a factor _den_ that depends on the reduction (1 for `sum`, the batch size for `batchmean`, the number of elements for `mean`). Gradients are produced by autograd. We found six classes of behaviour; the first five are operator errors that a better implementation removes, and the first four of them also disappear in FP64.

1. 1.

**Element-wise cancellation (`log_target=False`).** When $t\approx e^{x}$, $\log t$ and $x$ are nearly equal, and the rounding error $u|\log t|$ of the logarithm is amplified by the subtraction. In FP32, 65–99% of `sum` outputs are off by $\geq 8$ ULP and 35–70% by $\geq 1\%$, the more so the smaller the KL. With `log_target=True` the element-wise error is small ($\leq 0.3\%$ at $\geq 8$ ULP). 2. 2.

**Gradient with respect to the target under scaling.** Autograd writes the derivative of `xlogy` in its second argument as $(g\,t)/t$, where $g$ is the upstream factor ($1/(BK)$ for `mean`, with batch size $B$ and $K$ classes). The exact value of this term is $g$, but the product is formed first: when $g\,t$ is subnormal it loses precision and when it underflows the term vanishes. With FP16 and $K=256$, 99.6% of gradient rows have relative $L_{2}$ error $\geq 1\%$ and 95.4% contain a component of the wrong sign; with $K=1024$ every row has cosine below 0.9. At $t=0$ the target derivative is undefined and is not scored. Reproducing the autograd evaluation order confirms that premature rounding of $g\,t$, rather than the mathematical gradient, causes the error. 3. 3.

**Components rounded to zero under `mean` (`log_target=True`).** $e^{t}$ is rounded once and its product with $g$ then lands on a midpoint of the subnormal grid and is rounded to 0 (20.1% of target-gradient rows and 14.6% of input-gradient rows for FP16, $K=256$). 4. 4.

**Overflow before scaling.** The exact `mean`/`batchmean` is finite but the sum overflows first (extreme strata only). 5. 5.

**NaN at boundary inputs.** With zero-probability targets, the official expression can form undefined products such as $0\cdot\infty$ and return NaN despite a well-defined KL contribution. The issue is boundary semantics, so raising the precision does not fix it. 6. 6.

**Input-representation error.** $T_{\mathrm{op}}$ differs from $T_{\mathrm{e2e}}$ by $\geq 1\%$ on 40–99% of the batches; evaluating the operator in FP64 changes the total error by less than 3 percentage points; with `log_target=False` two identical distributions give a non-zero $T_{\mathrm{op}}$. This cannot be repaired inside the function.

### C.2 Repair

The repair preserves the original inputs and reduction options, adds a `method` argument, and uses FP64 arithmetic with a single final rounding.

##### Forward, `log_target=False`.

Write $t=m\,2^{k}$ with integer $k$ and $m\in[\sqrt{1/2},\sqrt{2})$. We evaluate $\log t-x$ as $(k\,\ln 2_{\mathrm{hi}}-x)+\log m+k\,\ln 2_{\mathrm{lo}}$, using a two-part FP64 approximation to $\ln 2$. The leading constant has few enough significant bits to make $k\,\ln 2_{\mathrm{hi}}$ exact. TwoSum accumulates the four terms, and the logarithm is evaluated only at $m$, where $|\log m|<0.35$.

##### Forward, `log_target=True`.

$e^{t}$ and $t-x$ are multiplied in FP64; if $t-x=0$ the result is 0 regardless of $e^{t}$.

##### Reduction.

Compensated pairwise summation of the unrounded element values, division by _den_, one rounding.

##### Backward.

Merged analytic gradients replace autograd’s term-by-term evaluation ($G$ is the incoming gradient of the reduced loss, so that $g=G/\mathit{den}$ above):

| `log_target` | $\partial/\partial x$    | $\partial/\partial t$            |
| ------------ | ------------------------ | -------------------------------- |
| False        | $-G\,t/\mathit{den}$     | $G\,(\log t+1-x)/\mathit{den}$   |
| True         | $-G\,e^{t}/\mathit{den}$ | $G\,e^{t}\,(t-x+1)/\mathit{den}$ |

The bracket $\log t+1-x$ uses the forward decomposition; $t-x+1$ is an error-free three-term sum, which also decides exactly whether it is zero. Each component is resolved in a fixed order: outside the domain $\to$ non-finite $G$ $\to$ $G=0$ $\to$ undefined cell (NaN) $\to$ exact zero factor $\to$ formula.

##### Certified rounding.

When an intermediate of the fast path is not finite (e.g. $e^{t}$ overflows although the result is finite), or when the FP64 value is closer to a rounding boundary of the target format than the a-priori error bound of the fast path, the sum is rewritten as $R+\sum_{\tau}c_{\tau}f(\tau)$, where $\tau$ runs over the distinct target values, $f$ is $\exp$ (`log_target=True`) or $\log$ (`log_target=False`) and $R,c_{\tau}$ are exact rationals, and evaluated by interval arithmetic on a precision ladder from 128 to 16,384 bits until both end points round to the same value. If they still differ at 16,384 bits, the implementation raises an error and returns no value; this did not occur on the benchmark. The guard is necessary, e.g. with `log_target=True` for $t=(0,0,-1000)$, $x=(-1,-2^{-24},-1001)$, whose exact value $1+2^{-24}+e^{-1000}$ sits next to a rounding midpoint that the dropped $e^{-1000}$ decides. FP64$\to$FP16 rounding goes through a round-to-odd FP32 value, which is equivalent to a single rounding.

##### Why it works.

The logarithm is evaluated near one; the backward pass never forms $(g\,t)/t$; the unit roundoff of FP64 is $2^{29}$ (FP32) or $2^{42}$ (FP16) times smaller than that of the target, and the few results too close to a rounding boundary are certified by interval arithmetic. The guard uses an a-priori error bound of the fast path that assumes FP64 `log` and `exp` accurate to 1 ULP; on the benchmark, every scored component equals the certified rounding. Zeros ($t=x$, $t-x+1=0$, $G=0$) are decided exactly.

### C.3 Results on the frozen data

|                                       | forward    | backward    |
| ------------------------------------- | ---------- | ----------- |
| scored components                     | 83,899,496 | 483,279,156 |
| official: correctly rounded           | 52.5%      | 74.9%       |
| ours (FP64 method): correctly rounded | 100%       | 100%        |

##### Subnormal gradients.

For 233 FP16 vectors with subnormal reference gradients, componentwise correct rounding improves relative $L_{2}$ error but can reduce cosine similarity. All corresponding components are correctly rounded.

##### Comparison methods.

Stable formulas alone do not ensure correctly rounded low-precision outputs: subnormal results and reductions may still round twice. The FP64 strict path, together with its boundary check, eliminates this last source of operator error rather than simply reducing average relative error.

##### Cost and scope.

The reference implementation is 28–48$\times$ slower on CPU ($B=64$, $K=1024$); Table 9 reports CPU and GPU costs, reaching 222$\times$ for larger inputs. The full benchmark was repeated on an A100 with identical correctly rounded component counts (Appendix D).

##### Operator and input errors.

In the distillation experiment (Section 5.3), replacing `F.kl_div` alone gives bit-identical training trajectories; the spurious gradient arises in `log_softmax` backward. In the language-model experiment (Section 5.4), the dominant error comes from rounded probability inputs. The logits path of Equation 4 addresses both sources.

### C.4 Other methods that compute from logits

Two recent methods also start from the difference of the logits. Barron et al. (2026) repair the gradient of the soft-target cross-entropy, and Amos (2026) gives a cancellation-free forward KL. We compare both with PyTorch, Optax, and our logits path on the same inputs. The comparison concerns the categorical KL computed from logits only; neither work addresses the closed forms of Appendix B or `F.kl_div` itself.

##### Methods.

We keep the notation of Equation 4: $a$ and $c$ are the teacher and student logits over $V$ classes, $p=\operatorname{softmax}(a)$, $q=\operatorname{softmax}(c)$, and $F$ is the format of the logits. Let $\delta_{j}=c_{j}-a_{j}$, $d_{j}=\delta_{j}-\sum_{k}p_{k}\delta_{k}$ and

$$
s_{j}=d_{j}-\operatorname{log1p}\Big(\sum\nolimits_{k}p_{k}\,\operatorname{expm1}(d_{k})\Big)=\log\frac{q_{j}}{p_{j}}.
$$

_Official_: `F.kl_div` on `log_softmax` outputs with `log_target=True`. _Barron et al. (2026)_: the loss is the cross-entropy $-\sum_{j}p_{j}\log q_{j}$ with the gradient $g_{j}=u_{j}-q_{j}\sum_{k}u_{k}$, where $u_{j}=p_{j}\,\operatorname{expm1}(s_{j})$ if $|s_{j}|<1$ and $u_{j}=q_{j}-p_{j}$ otherwise. Their paper does not define a KL value; we report the cross-entropy minus the teacher entropy, both computed with their `log_softmax`. _Amos (2026)_: $\mathrm{KL}=\sum_{j}p_{j}\,\xi(s_{j})$ with $\xi(t)=e^{t}-1-t$ (Section B.1), evaluated by a polynomial of degree 12 for $|t|<\tfrac{1}{2}$, and the gradient $g_{j}=u_{j}-q_{j}\sum_{k}u_{k}$ with $u_{j}=p_{j}\,\operatorname{expm1}(s_{j})$. The paper validates the method in FP32 for up to 16 classes and for $\max_{j}\delta_{j}-\min_{j}\delta_{j}\leq\tfrac{1}{2}$, and states that larger separations need a fallback; we apply it to all inputs without that guard. _Ours_: Equation 4, strict mode. The formulas differ in their arithmetic precision and supported input range. We re-implement the published Barron and Amos algorithms in PyTorch at input precision $F$; our strict path evaluates in FP64 and rounds once, allowing comparison of both value and gradient accuracy.

##### Inputs.

Let $z,z^{\prime},\zeta\in\mathbb{R}^{V}$ have independent standard normal entries, and let $\mathrm{fl}_{F}$ round to $F$.

1. (i)

_Identical_: $a=\mathrm{fl}_{F}(3z)$, $c=a$. 2. (ii)

_Perturbed_: $a=\mathrm{fl}_{F}(3z)$, $c=\mathrm{fl}_{F}(a+\varepsilon\zeta)$, $\varepsilon\in\{10^{-4},10^{-3},10^{-2},0.03,0.1,1,3\}$. 3. (iii)

_Independent_: $a=\mathrm{fl}_{F}(\sigma_{a}z)$, $c=\mathrm{fl}_{F}(\sigma_{c}z^{\prime})$, $(\sigma_{a},\sigma_{c})\in\{(3,3),(3,10),(30,30),(300,300)\}$. 4. (iv)

_Common offset_: $c=\mathrm{fl}_{F}\big(\mathrm{fl}_{F}(a+0.05\,\zeta)+\beta\big)$ with $\beta=5$ added to every class; the exact KL is that of the stored logits and is close to the one without the offset. 5. (v)

_Masked classes_: as (ii) with $\varepsilon=0.05$, then $a_{j}=c_{j}=-\infty$ for $j>V/2$. 6. (vi)

_Concentrated_: as (ii) with $\varepsilon=0.05$, after setting $a_{1}=m$, $m\in\{10,20,40,60\}$, so that $1-p_{1}$ is of order $10^{-5}$ for $m=20$ and $10^{-14}$ for $m=40$.

(ii) and (iii) with $\sigma_{a}=3$ use $V\in\{16,1024,32768\}$ with 48, 48 and 6 rows, and $V=151{,}936$ with 3 rows for $\varepsilon\in\{0.03,1\}$; the other inputs use $V=64$ with 16 rows.

##### Reference and metrics.

For every row, $K$ is the exact KL of the stored logits and $g=q-p$ its gradient with respect to $c$, both from 50-digit arithmetic. We report the largest value error $|\hat{K}-K|/K$ and the largest gradient error $\|\hat{g}-g\|_{2}/\|g\|_{2}$ over the rows. Rows with $K$ below the smallest normal number of $F$ are skipped, except in (i). Correct rounding bounds relative error by unit roundoff only for nonzero normal results; subnormal results require an absolute-error bound. All runs are on CPU with PyTorch 2.15.0.

Table 7: **KL from logits: values and gradients.** Maximum relative errors against high-precision references; identical logits use absolute errors. Negative counts and non-finite results are shown explicitly. Barron values are cross-entropy minus teacher entropy. Light blue highlights our method. Bold marks the lowest errors for each metric, including ties.

|              |                       |        |         |      | Official          |                   | Barron et al.     |                   | Amos              |                   | Ours              |                   |
| ------------ | --------------------- | ------ | ------- | ---- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- |
| Setting      | Parameter             | Format | $V$     | Rows | KL                | Grad.             | KL                | Grad.             | KL                | Grad.             | KL                | Grad.             |
| Identical    | $c=a$                 | FP32   | 64      | 16   | **0**             | $2\times 10^{-7}$ | **0**             | **0**             | **0**             | **0**             | **0**             | **0**             |
| Perturbed    | $\varepsilon=10^{-4}$ | FP32   | 1,024   | 48   | $<0$ (24/48)      | $2\times 10^{-2}$ | $<0$ (16/48)      | $2\times 10^{-7}$ | $2\times 10^{-7}$ | $2\times 10^{-7}$ | $5\times 10^{-8}$ | $5\times 10^{-8}$ |
| Perturbed    | $\varepsilon=10^{-2}$ | FP32   | 1,024   | 48   | $3\times 10^{-2}$ | $10^{-4}$         | $3\times 10^{-2}$ | $2\times 10^{-7}$ | $4\times 10^{-7}$ | $3\times 10^{-7}$ | $5\times 10^{-8}$ | $4\times 10^{-8}$ |
| Perturbed    | $\varepsilon=1$       | FP32   | 1,024   | 48   | $10^{-6}$         | $10^{-6}$         | $2\times 10^{-6}$ | $2\times 10^{-7}$ | $3\times 10^{-7}$ | $2\times 10^{-7}$ | $5\times 10^{-8}$ | $4\times 10^{-8}$ |
| Perturbed    | $\varepsilon=0.03$    | FP32   | 151,936 | 3    | $3\times 10^{-3}$ | $3\times 10^{-4}$ | $2\times 10^{-3}$ | $3\times 10^{-7}$ | $6\times 10^{-6}$ | $6\times 10^{-6}$ | $3\times 10^{-8}$ | $2\times 10^{-8}$ |
| Perturbed    | $\varepsilon=0.03$    | BF16   | 151,936 | 3    | $<0$ (1/3)        | $8\times 10^{-1}$ | $<0$ (1/3)        | $2\times 10^{-2}$ | $2\times 10^{-2}$ | $2\times 10^{-2}$ | $2\times 10^{-3}$ | $2\times 10^{-3}$ |
| Perturbed    | $\varepsilon=0.03$    | FP16   | 151,936 | 3    | $<0$ (2/3)        | $5\times 10^{-2}$ | 10                | $4\times 10^{-3}$ | $2\times 10^{-1}$ | $3\times 10^{-3}$ | $2\times 10^{-4}$ | $2\times 10^{-3}$ |
| Independent  | $(3,10)$              | FP32   | 1,024   | 48   | $3\times 10^{-7}$ | $4\times 10^{-7}$ | $2\times 10^{-7}$ | $2\times 10^{-7}$ | $4\times 10^{-7}$ | $2\times 10^{-6}$ | $5\times 10^{-8}$ | $4\times 10^{-8}$ |
| Independent  | $(3,10)$              | FP16   | 1,024   | 48   | $2\times 10^{-3}$ | $2\times 10^{-3}$ | $10^{-3}$         | $2\times 10^{-3}$ | n.f.              | n.f.              | $4\times 10^{-4}$ | $3\times 10^{-4}$ |
| Independent  | $(30,30)$             | FP32   | 64      | 16   | $2\times 10^{-7}$ | $10^{-7}$         | $10^{-7}$         | $10^{-7}$         | n.f.              | n.f.              | $4\times 10^{-8}$ | $2\times 10^{-8}$ |
| Offset       | $\beta=5$             | FP32   | 64      | 16   | $7\times 10^{-3}$ | $10^{-4}$         | $10^{-3}$         | $2\times 10^{-6}$ | $10^{-6}$         | $2\times 10^{-6}$ | $5\times 10^{-8}$ | $3\times 10^{-8}$ |
| Offset       | $\beta=5$             | BF16   | 64      | 16   | $<0$ (5/16)       | 1                 | $<0$ (2/16)       | $10^{-1}$         | $10^{-1}$         | $10^{-1}$         | $3\times 10^{-3}$ | $2\times 10^{-3}$ |
| Masked       | $\varepsilon=0.05$    | FP32   | 64      | 16   | n.f.              | n.f.              | n.f.              | n.f.              | n.f.              | n.f.              | $3\times 10^{-8}$ | $5\times 10^{-8}$ |
| Concentrated | $m=20$                | FP32   | 64      | 16   | $<0$ (8/16)       | 1                 | $4\times 10^{-3}$ | $10^{-6}$         | $6\times 10^{-7}$ | $10^{-6}$         | $5\times 10^{-8}$ | $5\times 10^{-8}$ |
| Concentrated | $m=40$                | FP32   | 64      | 16   | $<0$ (10/16)      | $9\times 10^{-1}$ | $2\times 10^{-2}$ | $2\times 10^{-6}$ | $10^{-6}$         | $2\times 10^{-6}$ | $4\times 10^{-8}$ | $4\times 10^{-8}$ |
| Concentrated | $m=40$                | BF16   | 64      | 16   | $<0$ (5/16)       | 3                 | 1                 | $10^{-1}$         | $9\times 10^{-2}$ | $10^{-1}$         | $3\times 10^{-3}$ | $3\times 10^{-3}$ |

##### Results.

Table 7 shows representative settings; the discussion covers all 114 tested cells, including Optax. _Gradient._ All three repairs preserve zero gradients at identical logits. Barron and Amos closely match the FP32 reference where finite; in BF16 their input-precision gradients can deviate by 14%. Fixing softmax cancellation therefore does not remove all low-precision rounding error. _Value._ Barron’s cross-entropy-minus-entropy KL still cancels and can turn negative. Amos’s expression is accurate on finite FP32 inputs but, used without its out-of-range fallback, can become non-finite for extreme logits and lose accuracy at large FP16 vocabularies. Our strict path evaluates the equivalent KL identity with additional precision and range handling. _Masked classes._ With $-\infty$ in both arguments the official call and both methods as written return non-finite values. _Optax._ On the same inputs, `optax.losses.kl_divergence_with_logits` (DeepMind et al., 2020), run in JAX on CPU in the precision of the logits, is never negative and is finite in every cell, including masked classes; in FP32 its value and gradient are within $1.8\times 10^{-6}$ and $3.9\times 10^{-5}$ of the reference, while for BF16 logits the value is off by up to 15% and the gradient by up to 20%, and for FP16 logits with $V\geq 32{,}768$ the value by up to 19%. _Ours._ The largest value error over all cells is $5.8\times 10^{-8}$ in FP32, $4.8\times 10^{-4}$ in FP16 and $3.9\times 10^{-3}$ in BF16, and the largest gradient error $5.0\times 10^{-8}$, $2.4\times 10^{-3}$ and $3.3\times 10^{-3}$; the FP16 gradient error exceeds the unit roundoff only for $V\geq 32{,}768$, where many gradient components are subnormal. The adaptive mode agrees with the strict mode to the digits shown in every cell.

##### Limits.

The inputs are synthetic, with few rows for the large vocabularies, and the two methods are our re-implementations, run outside the precision and range that Amos (2026) validates. The table shows the range of inputs each formulation covers as written; it does not rank the methods on the inputs they were designed for.

### C.5 Cost of the reference implementations

Tables 8, 9 and 10 give running times relative to the official call (forward plus backward; median of 7 repetitions, each the mean of several calls) on one A100 GPU and on four CPU threads of the same node (PyTorch 2.4.0). The node was shared with other jobs, so the CPU columns are less reliable than the GPU columns. Apart from the adaptive mode of the logits path, none of the repairs has been optimised.

##### Closed forms.

Simply promoting the original expressions to FP64 is inexpensive, but leaves cancellation errors. Our stable rewrites instead pay for error-free differences, special-function series, analytic gradients and, for Gamma and Beta, quadrature (Table 8). These Python tensor implementations are not fused kernels.

##### Interface B.

The strict repair pays for compensated element-wise arithmetic, reductions and guarded final rounding, rather than precision promotion alone. Removing the rounding-boundary check saves 24–31% on GPU but loses its certification (Table 9).

##### Logits path.

Strict mode evaluates a compensated FP64 expression and a 16-term series for every element. Adaptive mode uses a four-term series for $|w_{j}|<10^{-3}$ and recomputes rows with non-finite intermediates, heavy cancellation, a logit-difference span above 30, or a student-logit span above 690. With `torch.compile`, adaptive costs 1.1–4.6$\times$ a compiled official call (Table 10). On the Part B logits it recomputes only 275 of 3,670,016 rows while preserving the strict layer ranking. At $512\times 151{,}936$ FP32 logits, compiled adaptive peak memory is 1.8 GB versus 8.1 GB for strict. All downstream experiments use strict mode.

Table 8: **Closed-form runtime.** Forward and backward cost relative to Official FP32, for two input sizes. FP64 evaluates the original formula at higher precision. All measured results are retained.

|                    |           | GPU (A100) |         |          | CPU (4 threads) |         |          |
| ------------------ | --------- | ---------- | ------- | -------- | --------------- | ------- | -------- |
| Distribution       | Pairs     | FP64       | Rewrite | **Ours** | FP64            | Rewrite | **Ours** |
| Exponential        | 65,536    | 1.1        | 2.5     | 3.5      | 1.6             | 3.3     | 6.9      |
| Exponential        | 1,048,576 | 1.0        | 2.9     | 8.0      | 3.1             | 7.2     | 17       |
| Laplace            | 65,536    | 1.0        | 2.6     | 3.6      | 1.7             | 4.3     | 8.8      |
| Laplace            | 1,048,576 | 1.1        | 3.1     | 5.4      | 2.4             | 5.4     | 12       |
| Poisson            | 65,536    | 1.0        | 2.4     | 3.4      | 1.8             | 2.7     | 5.4      |
| Poisson            | 1,048,576 | 1.1        | 2.7     | 5.0      | 2.8             | 7.3     | 18       |
| Normal             | 65,536    | 1.0        | 4.7     | 5.4      | 1.4             | 11      | 27       |
| Normal             | 1,048,576 | 1.0        | 2.6     | 7.0      | 2.9             | 22      | 40       |
| Bernoulli (logits) | 65,536    | 1.0        | 5.9     | 7.8      | 1.7             | 20      | 56       |
| Bernoulli (logits) | 1,048,576 | 1.0        | 4.8     | 12       | 2.5             | 19      | 43       |
| Gamma              | 65,536    | 1.0        | 14      | 32       | 1.5             | 12      | 38       |
| Gamma              | 1,048,576 | 1.0        | 7.3     | 30       | 1.6             | 12      | 41       |
| Beta               | 65,536    | 1.1        | 116     | 326      | 1.6             | 41      | 150      |
| Beta               | 1,048,576 | 1.6        | 54      | 322      | 1.4             | 51      | 393      |

Table 9: **Tensor-based KL runtime.** Forward and backward cost relative to Official `F.kl_div` at the input precision, using `batchmean`. No check omits the final-rounding boundary guard.

|        |              |                     | GPU (A100) |          |          | CPU (4 threads) |          |          |
| ------ | ------------ | ------------------- | ---------- | -------- | -------- | --------------- | -------- | -------- |
| Format | `log_target` | $B\times K$         | FP64       | No check | **Ours** | FP64            | No check | **Ours** |
| FP32   | False        | $64\times 1{,}024$  | 1.1        | 22       | 29       | 1.3             | 27       | 33       |
| FP32   | True         | $64\times 1{,}024$  | 1.1        | 20       | 27       | 3.0             | 22       | 28       |
| FP32   | False        | $64\times 32{,}768$ | 1.4        | 39       | 52       | 1.9             | 36       | 48       |
| FP32   | True         | $64\times 32{,}768$ | 1.3        | 32       | 44       | 3.6             | 69       | 93       |
| FP16   | False        | $64\times 1{,}024$  | 1.1        | 24       | 33       | 1.0             | 23       | 30       |
| FP16   | True         | $64\times 1{,}024$  | 1.1        | 23       | 32       | 3.9             | 34       | 48       |
| FP16   | False        | $64\times 32{,}768$ | 1.3        | 43       | 59       | 1.7             | 38       | 54       |
| FP16   | True         | $64\times 32{,}768$ | 1.3        | 35       | 51       | 8.2             | 147      | 222      |

Table 10: **Logits-path runtime.** Forward and backward on an A100 GPU and four CPU threads. All ratios are relative to uncompiled Official, except C/C (compiled Adaptive / compiled Official). Bold marks the fastest Ours variant on each device. Gray denotes unmeasured CPU configurations.

|        |                       | GPU (A100)    |      |          |          |          |                   |     | CPU (4 threads) |          |          |
| ------ | --------------------- | ------------- | ---- | -------- | -------- | -------- | ----------------- | --- | --------------- | -------- | -------- |
|        |                       |               |      | **Ours** |          |          |                   |     |                 | **Ours** |          |
| Format | $B\times V$           | Official (ms) | FP64 | Strict   | Adaptive | Compiled | Official compiled | C/C | FP64            | Strict   | Adaptive |
| FP32   | $64\times 1{,}024$    | 0.19          | 1.2  | 4.1      | 3.6      | **1.6**  | 1.45              | 1.1 | 2.1             | 12       | **3.8**  |
| FP32   | $64\times 32{,}768$   | 0.23          | 2.5  | 12       | 7.1      | **2.1**  | 1.67              | 1.2 | 2.4             | 13       | **6.6**  |
| FP32   | $32\times 151{,}936$  | 0.49          | 2.6  | 11       | 5.8      | **1.8**  | 0.82              | 2.2 | 3.5             | 17       | **8.2**  |
| FP32   | $512\times 151{,}936$ | 6.21          | 2.3  | 12       | 5.7      | **1.1**  | 0.44              | 2.5 | —               | —        | —        |
| BF16   | $64\times 1{,}024$    | 0.20          | 1.2  | 5.5      | 4.3      | **2.3**  | 1.37              | 1.7 | 2.4             | 9.0      | **4.7**  |
| BF16   | $64\times 32{,}768$   | 0.21          | 1.9  | 11       | 6.5      | **3.0**  | 1.88              | 1.6 | 3.3             | 18       | **8.3**  |
| BF16   | $32\times 151{,}936$  | 0.25          | 4.9  | 23       | 12       | **4.2**  | 1.54              | 2.7 | 4.6             | 28       | **12**   |
| BF16   | $512\times 151{,}936$ | 3.24          | 4.3  | 26       | 11       | **2.0**  | 0.43              | 4.6 | —               | —        | —        |
| FP16   | $64\times 1{,}024$    | 0.20          | 1.2  | 5.5      | 4.3      | **2.3**  | 1.35              | 1.7 | —               | —        | —        |
| FP16   | $64\times 32{,}768$   | 0.21          | 1.9  | 11       | 6.5      | **3.0**  | 1.89              | 1.6 | —               | —        | —        |
| FP16   | $32\times 151{,}936$  | 0.25          | 5.0  | 24       | 12       | **4.3**  | 1.57              | 2.7 | —               | —        | —        |
| FP16   | $512\times 151{,}936$ | 3.24          | 4.2  | 26       | 11       | **2.0**  | 0.43              | 4.6 | —               | —        | —        |

## Appendix D Repetition on a GPU

##### Setup.

All measurements of Section 3 and all repairs were repeated on one NVIDIA A100 (40 GB) with PyTorch 2.4.0+cu124, on the same frozen inputs and against the same reference values, with the scoring code of the CPU study. Interface A: the 33 configurations and sub-configurations (2,707,000 scored FP16 and 4,527,454 scored FP32 samples); the official implementation and the repairs were run on the GPU and, in the same PyTorch build, on the CPU for a bit-wise comparison. Interface B: the 20 configurations (942,200 batches, 83.9 million forward and 483.3 million backward components). The CPU run of interface B used PyTorch 2.15.0, so its official CPU–GPU differences combine device and version. The multivariate-normal repairs were evaluated on the A100 using the same frozen inputs and references; both devices showed no significant errors.

##### Results.

Table 11 and Figures 4, 5, 6 and 7 show the same near-equality failure pattern on CPU and GPU. Error rates can differ substantially for particular distributions or `log_target` settings, and neither device consistently dominates the other. The official results also depend on PyTorch version where builds differ. In contrast, our repair removes every significant interface-A error on the scored inputs on both devices; interface-B outputs have the same correctly rounded component counts across devices. The central result is a portable numerical repair, not an implementation that happens to work on one backend.

Table 11: **CPU and GPU accuracy.** Error rates (%): significant KL errors for interface A and incorrectly rounded components for interface B. Light blue highlights our method. Bold marks the lowest error rates, including ties.

|           |          |        | Official |       | Ours  |       |
| --------- | -------- | ------ | -------- | ----- | ----- | ----- |
| Interface | Quantity | Format | CPU      | GPU   | CPU   | GPU   |
| A         | KL value | FP16   | 70.08    | 71.47 | **0** | **0** |
| A         |          | FP32   | 87.67    | 87.66 | **0** | **0** |
| B         | Forward  | FP16   | 38.74    | 38.79 | **0** | **0** |
| B         |          | FP32   | 56.19    | 61.15 | **0** | **0** |
| B         | Backward | FP16   | 21.95    | 21.95 | **0** | **0** |
| B         |          | FP32   | 25.16    | 35.69 | **0** | **0** |

Figure 6: Interface B, FP32 inputs, region R0, batches of one row, `reduction="sum"`. Share of samples whose output has relative error $\geq 1\%$, per configuration and KL interval. The left and middle panels show the official `F.kl_div` on CPU and on GPU, and the right panel Ours, whose CPU and GPU results are identical (all zero).

Figure 7: Interface B, FP16 inputs, as Figure 6. Blank cells have fewer than 100 samples.

## Appendix E Downstream Experiments: Details

### E.1 Parameter Fitting

##### Protocol.

We fit failure-count Geometric models using both `probs` ($p=\sigma(\theta)$) and `logits` ($\theta$), with either KL argument trainable. Targets are rounded to the computation precision, so their stored values are exact optima. On CPU (PyTorch 2.15.0), we compare the official KL, our working-precision rewrite and our FP64 strict repair from the same 12 starts. Adam runs for 3,000 steps at $10^{-2}$; robustness tests use Adam at $10^{-3}$ or SGD at 0.1 with momentum 0.9, for 10,000 steps. True KL uses 60-digit arithmetic.

Table 12: **Geometric parameter fitting.** Relative deviation from the target (%, median and maximum) after 3,000 Adam steps from 12 starts. Three Official FP16-logit runs are non-finite; five reverse-KL runs collapse toward zero. Light blue highlights our stable KL computation (Repair). Bold marks the lowest deviations, including ties.

|        |        |                  |             | Official   |         |             | Repair               |             |
| ------ | ------ | ---------------- | ----------- | ---------- | ------- | ----------- | -------------------- | ----------- |
| Format | Param. | Direction        | $p^{\star}$ | Median (%) | Max (%) | Max true KL | Median (%)           | Max (%)     |
| FP16   | probs  | $\mathrm{KL}(P\\ | Q)$         | 0.01       | 3.7     | 9.8         | $4.3\times 10^{-3}$  | **0.08**    | **0.31**    |
| FP16   | probs  | $\mathrm{KL}(P\\ | Q)$         | 0.001      | 95      | 96          | 1.7                  | **0**       | **0**       |
| FP16   | logits | $\mathrm{KL}(P\\ | Q)$         | 0.001      | 95      | 96          | 0.18                 | **0**       | **0**       |
| FP16   | probs  | $\mathrm{KL}(Q\\ | P)$         | 0.001      | **0**   | 100         | 6.0                  | **0**       | **0**       |
| FP32   | probs  | $\mathrm{KL}(P\\ | Q)$         | 0.001      | 0.014   | 0.027       | $3.7\times 10^{-8}$  | **0.00007** | **0.00045** |
| FP32   | logits | $\mathrm{KL}(P\\ | Q)$         | 0.01       | 0.0012  | 0.0032      | $5.1\times 10^{-10}$ | **0.00005** | **0.0004**  |

##### Further observations.

The failure persists with reverse KL, logits parameterisation and SGD (Table 12). In the two-parameter experiment, the official optimiser keeps updating even after true KL stops improving: beyond step 500, 82% of its worst-run gradients oppose true descent. The repaired trajectories instead approach the representable optimum (Figure 8), showing why fixing negative loss values alone cannot restore convergence.

Figure 8: Parameter fitting in FP16 with two Geometric targets ($p^{\star}=0.01$ and $0.002$) and Adam with learning rate $10^{-2}$. The curves show the exact KL to the target along the fit, from the same 12 starts for both losses (thin lines), and their median (thick). With the official loss (red) the runs stop improving after about 200 steps, at a median true loss of $0.074$, whereas with the repaired loss (blue) they reach the resolution of FP16.

### E.2 Sequential Bayesian Design

##### Setup.

Bayesian experimental design chooses the next observation by its expected information gain, the expected KL between the posterior after the observation and the current one (Lindley, 1956; Chaloner and Verdinelli, 1995). We take $K=10$ Bernoulli arms with unknown rates and Beta posteriors; an arm with posterior $\mathrm{Beta}(a,b)$ has

$$
\mathrm{EIG}(a,b)={} \tfrac{a}{a+b}\,\mathrm{KL}\bigl(\mathrm{Beta}(a{+}1,b)\,\|\,\mathrm{Beta}(a,b)\bigr)
$$

$$
+\tfrac{b}{a+b}\,\mathrm{KL}\bigl(\mathrm{Beta}(a,b{+}1)\,\|\,\mathrm{Beta}(a,b)\bigr),
$$

and in every round the arm with the largest EIG receives the next $m$ observations, for a total of 100,000. The KL is computed with the official FP32 `kl_divergence(Beta, Beta)` or with our rewrite, also in FP32; the reference policy uses the exact EIG. We run batch sizes $m\in\{1,100,1000,10^{4}\}$ from a cold start (no observations) and from a warm start (each arm already has $10^{2}$ to $10^{5}$ observations), with 5 seeds and the same outcomes for all policies.

##### Summary of the result.

With the official KL, 40–91% of the rounds choose a wrong arm in seven of the eight settings (Table 13), and 35–60% of the EIG values it computes there are zero or negative. With the rewrite no round is wrong in any of the 40 runs: its EIG is within a relative $4.4\times 10^{-7}$ of the exact value, and its allocation of observations is that of the exact policy (identical in 39 runs, one observation apart in the other). The consequence for the experiment depends on the feedback. When the posterior is updated after every observation ($m=1$), a wrong choice costs one observation, and the total posterior variance at the end is only 1–10% higher than with the exact policy. When a choice commits a batch, the loss can be much larger: for $m=1000$ the worst arm ends with up to 2.5 times the variance, and for $m=10^{4}$ from a warm start the total variance is 1.2 to 5.2 times and the worst arm up to 11 times that of the exact policy, because an arm with few observations is passed over in most rounds. From a cold start with $m=10^{4}$ every round goes to an arm without observations, where the official value is accurate, and nothing changes.

##### Protocol.

Arm rates are drawn uniformly from $[0.05,0.95]$; the prior is $\mathrm{Beta}(1,1)$, so an arm with $s$ successes and $f$ failures has the posterior $\mathrm{Beta}(1+s,1+f)$. In the warm start arm $k$ has $\mathrm{round}(10^{y_{k}})$ earlier observations with $y_{k}$ drawn uniformly from $[2,5]$. The outcome of the $j$-th observation of an arm is the same for all policies, and ties are broken by the lowest index. The policies differ only in the two KL values of the EIG: `torch.distributions.kl_divergence(Beta, Beta)` in FP32 (official), the rewrite of Appendix B evaluated in FP32 (ours), and the identity $\mathrm{KL}(\mathrm{Beta}(a{+}1,b)\,\|\,\mathrm{Beta}(a,b))=\log\frac{a+b}{a}+\psi(a+1)-\psi(a+b+1)$, with the digamma function $\psi$, in FP64 (exact), which agrees with 60-digit arithmetic to $1.1\times 10^{-8}$ on posteriors with up to $5\times 10^{6}$ observations. The weights $a/(a+b)$ and $b/(a+b)$ and the combination are computed in FP32 for the official code and for ours. A round counts as wrong if the exact EIG of the chosen arm is below $(1-10^{-3})$ times the largest exact EIG. The posterior variance of an arm rate is $ab/((a+b)^{2}(a+b+1))$, the expected squared error of its estimate.

Table 13: **Sequential Bayesian design.** Official FP32 over five seeds and 100,000 observations. Wrong and Lost quantify selection errors; variance ratios compare with the exact policy. Our FP32 rewrite makes no wrong choice in any of the 40 runs.

|       |        |         | Official: selection |             |          |                  | Variance ($\times$ exact) |            | Min. observations |        |
| ----- | ------ | ------- | ------------------- | ----------- | -------- | ---------------- | ------------------------- | ---------- | ----------------- | ------ |
| Start | $m$    | Rounds  | Wrong (%)           | First wrong | Lost (%) | EIG $\leq 0$ (%) | Total                     | Worst arm  | Official          | Exact  |
| Cold  | 1      | 100,000 | 91                  | 380–422     | 20–22    | 41–44            | 1.01–1.05                 | 1.08–1.17  | 8,308             | 9,998  |
| Cold  | 100    | 1,000   | 84–88               | 11–14       | 25–31    | 43–46            | 1.02–1.08                 | 1.12–1.79  | 5,600             | 10,000 |
| Cold  | 1,000  | 100     | 63–75               | 13–15       | 28–45    | 36–48            | 1.06–1.27                 | 1.20–2.50  | 4,000             | 10,000 |
| Cold  | 10,000 | 10      | 0                   | —           | 0        | 15–30            | 1.00                      | 1.00       | 10,000            | 10,000 |
| Warm  | 1      | 100,000 | 84–91               | 1–97        | 20–24    | 43–50            | 1.01–1.10                 | 0.98–1.67  | 8,749             | 14,836 |
| Warm  | 100    | 1,000   | 84–90               | 1–5         | 22–31    | 44–52            | 1.03–1.11                 | 1.09–1.61  | 8,901             | 14,802 |
| Warm  | 1,000  | 100     | 83–85               | 1–4         | 36–47    | 40–52            | 1.06–1.26                 | 1.15–1.85  | 8,206             | 14,271 |
| Warm  | 10,000 | 10      | 40–70               | 1–3         | 31–58    | 35–60            | 1.17–5.16                 | 1.12–10.96 | 576               | 10,291 |

##### Outcome.

In the worst warm-start, large-batch run, the official policy skips an under-sampled arm while the reference allocates it a full batch (Table 13). This shows how inaccurate KL scores compound through sequential allocation; our rewrite restores the reference decisions.

### E.3 Identical-Start Distillation

##### Protocol.

Identically initialised MLP teacher and student ($32\to 256\to V$) train for 300 steps using batch-mean forward KL on fixed inputs. We test $V\in\{1024,32768,151936\}$, three logit formats (FP32, FP16, BF16), four losses, five Adam rates ($10^{-4},3\times 10^{-4},10^{-3},3\times 10^{-3},10^{-2}$), three SGD rates ($0.01,0.1,1$), and 10 seeds (2,880 runs). Adam uses $\beta=(0.9,0.999)$ and `eps$=10^{-8}$`. Weights, optimiser states and network forward passes stay in FP32; logits are cast to the test format for the loss and the start of backpropagation, without autocast or gradient scaling. We measure final top-1 disagreement, FP64 KL and relative weight change. All runs have finite updates; paired comparisons use identical inputs and seeds on an A100 (PyTorch 2.4.0).

Table 14: **Identical-start distillation.** Student–teacher top-1 disagreement (%) after 300 steps, median over 10 seeds. Official results are grouped by optimizer and learning rate; Ours gives zero disagreement at every tested learning rate. Light blue highlights our method. Bold marks the best values, including ties.

|         |        | Official: Adam |                    |           |                    |           | Official: SGD |         |         | Ours    |
| ------- | ------ | -------------- | ------------------ | --------- | ------------------ | --------- | ------------- | ------- | ------- | ------- |
| $V$     | Format | $10^{-4}$      | $3{\times}10^{-4}$ | $10^{-3}$ | $3{\times}10^{-3}$ | $10^{-2}$ | $0.01$        | $0.1$   | $1$     | All LRs |
| 1,024   | FP32   | 0.3            | 1.0                | 4.1       | 11.9               | 31.4      | **0.0**       | **0.0** | **0.0** | **0.0** |
| 1,024   | FP16   | 0.5            | 1.4                | 3.8       | 11.5               | 29.9      | **0.0**       | **0.0** | **0.0** | **0.0** |
| 1,024   | BF16   | 0.7            | 1.4                | 4.1       | 12.1               | 30.0      | **0.0**       | **0.0** | 0.2     | **0.0** |
| 32,768  | FP32   | 0.7            | 1.7                | 6.9       | 16.7               | 40.5      | **0.0**       | **0.0** | **0.0** | **0.0** |
| 32,768  | FP16   | 2.1            | 4.3                | 9.8       | 19.3               | 41.0      | **0.0**       | **0.0** | 0.4     | **0.0** |
| 32,768  | BF16   | 1.7            | 2.5                | 6.7       | 17.0               | 39.7      | **0.0**       | **0.0** | 0.2     | **0.0** |
| 151,936 | FP32   | 0.8            | 1.6                | 6.4       | 19.0               | 47.2      | **0.0**       | **0.0** | **0.0** | **0.0** |
| 151,936 | FP16   | 6.2            | 15.1               | 36.7      | 76.3               | 97.4      | 0.2           | 1.5     | 2.1     | **0.0** |
| 151,936 | BF16   | 1.5            | 2.7                | 7.5       | 19.1               | 46.1      | **0.0**       | **0.0** | 0.1     | **0.0** |

##### Additional results.

Across the official Adam variants, disagreement rises with learning rate (Tables 14 and 9), confirming that the optimiser amplifies rather than creates the underlying numerical gradient. The effect generally grows with vocabulary size, while SGD produces far less drift. About a quarter of official runs report a negative loss at the identical start; even FP32 begins with a small non-zero gradient of order $10^{-8}$. Our logits-based loss keeps this gradient exactly zero, so neither learning rate nor vocabulary size can amplify it.

Figure 9: Identical-start distillation. Top-1 disagreement between student and teacher after 300 steps as a function of the learning rate (median over 10 seeds). The official `F.kl_div` is shown in red, with line style and marker indicating the precision, and ours in blue (identically zero in every cell).

##### Higher-precision baselines.

We test $V\in\{1024,32768,151936\}$, FP32/FP16/BF16 logits, Adam at three learning rates and SGD at one, with 10 seeds. Across 1,680 runs, we compare the official loss at the original precision, casts to FP32 or FP64 before `softmax` and `F.kl_div`, and the strict and adaptive logits paths. Casting BF16 logits to FP32 does not prevent drift: under Adam at $10^{-2}$, all 10 seeds show top-1 disagreement above 1% (Table 15). Casting to FP64 lowers the initial gradient norm to about $10^{-16}$, and at the smaller Adam learning rates and under SGD the weights change by at most a relative $1.5\times 10^{-12}$. At Adam $10^{-2}$ the student still drifts in part of the seeds (Table 15). For FP16 logits neither cast moves the student: the gradient that returns through the FP16 cast is exactly zero. The logits path does not move in any of its 360 runs, nor does its adaptive mode (Section C.5).

Table 15: **Precision-cast distillation.** Adam at $10^{-2}$, ten seeds per setting. Drift counts seeds with top-1 disagreement above 1%. Top-1 gives the median for Official/FP32 casts and the range among drifting seeds for FP64 casts. Gray denotes a redundant cast. Light blue highlights our method. Bold marks the best values, including ties.

|         |        | Official |           | Cast to FP32 |           | Cast to FP64 |           | Ours  |           |
| ------- | ------ | -------- | --------- | ------------ | --------- | ------------ | --------- | ----- | --------- |
| $V$     | Format | Drift    | Top-1 (%) | Drift        | Top-1 (%) | Drift        | Top-1 (%) | Drift | Top-1 (%) |
| 1,024   | FP32   | 10       | 31.4      | —            | —         | 5            | 15.8–46.9 | **0** | **0**     |
| 1,024   | BF16   | 10       | 30.0      | 10           | 29.5      | **0**        | —         | **0** | **0**     |
| 32,768  | FP32   | 10       | 40.5      | —            | —         | 4            | 38.5–51.8 | **0** | **0**     |
| 32,768  | BF16   | 10       | 39.7      | 10           | 40.5      | 3            | 40.4–55.1 | **0** | **0**     |
| 151,936 | FP32   | 10       | 47.2      | —            | —         | 6            | 45.1–57.8 | **0** | **0**     |
| 151,936 | BF16   | 10       | 46.1      | 10           | 45.5      | 4            | 44.5–65.2 | **0** | **0**     |

##### Limits.

Synthetic MLP, identical initialisation, 300 steps. The logits path in BF16 is exploratory (BF16 is not covered by the certified evaluation).

### E.4 KL in Language Models

##### Models.

Qwen2.5-1.5B-Instruct, FP16 forward pass; perplexity of the original model 11.66 on the 16,384 selection tokens. Quantized versions and their perplexity: RTN 8-bit per channel 11.68; GPTQ 8-bit 11.67; AWQ 4-bit 12.74; GPTQ 4-bit 13.32; RTN 4-bit (group 128) 13.23; RTN 3-bit (group 128) 31.14. Published GPTQ/AWQ weights were dequantized to FP16 and run through ordinary linear layers. Only the KL computation changes precision.

Table 16: **Model-level KL accuracy.** FP64 reference KL and signed relative errors (%) for six quantized models. Light blue highlights our method. Bold marks the smallest displayed absolute errors, including ties.

| Model   | Reference              | Official FP16 | Categorical FP16 | B fix FP16 | Ours FP16 | Official FP32 |
| ------- | ---------------------- | ------------- | ---------------- | ---------- | --------- | ------------- |
| GPTQ W8 | $4.4929\times 10^{-4}$ | $-19.0\%$     | inf              | $+16.5\%$  | **0.0%**  | **0.0%**      |
| RTN W8  | $1.7765\times 10^{-3}$ | $-4.4\%$      | inf              | $+4.4\%$   | **0.0%**  | **0.0%**      |
| AWQ W4  | 0.10139                | $0.1\%$       | inf              | $0.1\%$    | **0.0%**  | **0.0%**      |
| GPTQ W4 | 0.13633                | **0.0%**      | inf              | $0.1\%$    | **0.0%**  | **0.0%**      |
| RTN W4  | 0.15677                | **0.0%**      | inf              | **0.0%**   | **0.0%**  | **0.0%**      |
| RTN W3  | 0.99191                | **0.0%**      | inf              | **0.0%**   | **0.0%**  | **0.0%**      |

Table 17: **Token-level KL errors.** Results on 16,384 tokens per 8-bit model. Negative outputs use percentages in FP16 and counts in FP32. Total error is relative to the KL from logits; operator accuracy uses the stored loss inputs. Light blue highlights our method. Bold marks the best values within each model and precision, including ties. ^∗These tokens have exact KL below the smallest normal FP16 number; their outputs are correctly rounded.

| Model   | Method           | Negative  | Infinite (%) | Total $\geq 1\%$ | Total $\geq 100\%$ | Operator rounded |
| ------- | ---------------- | --------- | ------------ | ---------------- | ------------------ | ---------------- |
| GPTQ W8 | Official FP16    | 30.2%     | **0**        | 99.0%            | 49.2%              | 0.1%             |
| GPTQ W8 | Categorical FP16 | 1.3%      | 98.0%        | 100%             | 100%               | —                |
| GPTQ W8 | B fix FP16       | 16.9%     | **0**        | 98.8%            | 45.6%              | **100%**         |
| GPTQ W8 | Ours FP16        | **0**     | **0**        | **2.0%^∗**       | **0.1%**           | **100%**         |
| GPTQ W8 | Official FP32    | 16 tokens | **0**        | 7.5%             | 0.2%               | —                |
| GPTQ W8 | Categorical FP32 | 87 tokens | **0**        | 20.1%            | 1.0%               | —                |
| GPTQ W8 | Ours FP32        | **0**     | **0**        | **0**            | **0**              | **100%**         |
| RTN W8  | Official FP16    | 12.3%     | **0**        | 97.0%            | 21.6%              | 0.2%             |
| RTN W8  | Categorical FP16 | 1.8%      | 97.1%        | 100%             | 99.9%              | —                |
| RTN W8  | B fix FP16       | 7.5%      | **0**        | 96.8%            | 20.0%              | **100%**         |
| RTN W8  | Ours FP16        | **0**     | **0**        | **1.1%^∗**       | **0**              | **100%**         |
| RTN W8  | Official FP32    | 4 tokens  | **0**        | 4.3%             | **0**              | —                |
| RTN W8  | Categorical FP32 | 40 tokens | **0**        | 10.9%            | 0.5%               | —                |
| RTN W8  | Ours FP32        | **0**     | **0**        | **0**            | **0**              | **100%**         |

##### Part A, further observations.

When quantization is coarse (3–4 bits), models are far enough apart that ordinary KL errors have little effect on their ordering (Table 16). The near-lossless 8-bit case is different: the repaired `F.kl_div` greatly improves operator accuracy but leaves nearly all input-representation errors, while our logits path removes that additional source (Table 17). Casting FP16 logits to BF16 before KL computation changes the distributions themselves; even a correctly rounded KL then measures the BF16, not FP16, models. Thus the repair must act on the logits at the precision in which the model produced them. The original `Categorical` result is often infinite because a rounded softmax zero is mistaken for a true zero probability.

Table 18: **Quantization-layer rankings.** Ranking agreement across 28 layers (378 pairs). Inv. and Ties count inverted and tied pairs; $\tau_{b}$ is Kendall correlation with FP64. Light blue highlights our method. Bold marks the best values among valid rankings for each metric, including ties.

|        |                       |           | 8-bit per channel |       |            | 4-bit, group 128 |       |            |
| ------ | --------------------- | --------- | ----------------- | ----- | ---------- | ---------------- | ----- | ---------- |
| Format | Method                | Reduction | Inv.              | Ties  | $\tau_{b}$ | Inv.             | Ties  | $\tau_{b}$ |
| FP16   | Official              | batchmean | 19                | 1     | 0.898      | 1                | **0** | 0.995      |
| FP16   | Official              | mean      | 0                 | 378   | —          | 11               | 32    | 0.896      |
| FP16   | Official (log-target) | batchmean | 35                | **0** | 0.815      | 2                | **0** | 0.989      |
| FP16   | Categorical           | —         | non-finite        |       |            | non-finite       |       |            |
| FP16   | B fix                 | batchmean | 20                | **0** | 0.894      | 1                | **0** | 0.995      |
| FP16   | Ours (logits)         | —         | **0**             | **0** | **1.000**  | **0**            | **0** | **1.000**  |
| BF16   | Official              | batchmean | 41                | **0** | 0.783      | **1**            | **0** | **0.995**  |
| BF16   | Categorical           | —         | 158               | **0** | 0.164      | 25               | **0** | 0.868      |
| BF16   | Ours (logits)         | —         | **23**            | **0** | **0.878**  | **1**            | **0** | **0.995**  |
| FP32   | All methods           | —         | **0**             | **0** | **1.000**  | **0**            | **0** | **1.000**  |

##### Part B, decisions.

At 4 bits, the KL signal is larger and rankings are largely insensitive to numerical error (Table 18). At 8 bits, errors can cross the decision boundary. Our logits path correctly rounds the KL for the BF16 logits it receives; the 23 remaining inversions arise from logits rounding, not KL evaluation. One resulting layer change improves held-out KL by 0.25%, showing that ranking fidelity and downstream quality are distinct metrics. By contrast, BF16 `Categorical` changes four protected layers and increases held-out KL by 9.78%. These outcomes show where numerical score errors do, and do not, translate into a harmful precision-allocation decision.

##### Part B, another split and another model.

The same 8-bit ranking protocol is applied to the WikiText-2 validation split and, on the test split, to Llama-3.2-1B-Instruct (16 layers, 120 pairs; perplexity of the original model 18.09). Table 19 gives the FP16 results. On the validation split the official `F.kl_div` with `batchmean` protects layer 4 instead of layer 5 for $k=8$; for Llama it protects two wrong layers. At 4 bits, no FP16 method has more than one inversion in either setting, and the layer selections are unchanged.

Table 19: **Layer selection across models and splits.** FP16, 8-bit quantization, $k=8$. Different counts selected layers differing from FP64; $\Delta$KL is the signed held-out KL change (%). Light blue highlights our method. Bold marks the best values, including ties.

| Model / split     | Method                | Inv.  | Kendall $\tau_{b}$ | Different | $\Delta$KL (%) |
| ----------------- | --------------------- | ----- | ------------------ | --------- | -------------- |
| Qwen / test       | Official              | 19    | 0.898              | **0**     | 0              |
| Qwen / test       | Official (log-target) | 35    | 0.815              | 1         | $-0.25$        |
| Qwen / test       | B fix                 | 20    | 0.894              | **0**     | 0              |
| Qwen / test       | Ours (logits)         | **0** | **1.000**          | **0**     | 0              |
| Qwen / validation | Official              | 24    | 0.873              | 1         | $+2.18$        |
| Qwen / validation | Official (log-target) | 45    | 0.762              | 1         | $-0.48$        |
| Qwen / validation | B fix                 | 31    | 0.836              | 1         | $+2.18$        |
| Qwen / validation | Ours (logits)         | **0** | **1.000**          | **0**     | 0              |
| Llama / test      | Official              | 15    | 0.750              | 2         | $+0.88$        |
| Llama / test      | Official (log-target) | 19    | 0.683              | 2         | $+3.00$        |
| Llama / test      | B fix                 | 16    | 0.733              | 2         | $+0.88$        |
| Llama / test      | Ours (logits)         | **0** | **1.000**          | **0**     | **0**          |

##### Limits.

Two models, two splits of one dataset, round-to-nearest quantizers, two values of $k$; references are FP64 (not interval-certified), spot-checked at 150 digits. FP16 `F.kl_div` with `batchmean` selects the correct layers on the test split but not on the validation split or for Llama-3.2-1B ($k=8$). The wrong selections change the true KL of the mixed model by at most 3.0% with the FP16 official losses, and perplexity differences are within $\pm 0.014$ throughout.

##### Part C, protocol.

Qwen2.5-1.5B-Instruct with the default scaled dot-product attention (`sdpa`) in `transformers`; WikiText-2 training text; nothing is trained. _Executions._ For each of FP32, FP16 and BF16 the same weights are run in four ways: one full forward pass with batch size 8 (the reference execution), batch size 1, token-by-token decoding with a key–value cache (what a rollout engine does), and the `eager` attention implementation; $8\times 256=2{,}048$ positions. Each alternative is compared with the reference execution of the same precision, and the three reference executions with each other. The official calls are evaluated in the precision of the model (in FP32 for pairs of different precisions), 128 rows per call, `batchmean`; the sampled estimators use tokens drawn from the first execution and FP32 log-probabilities, as the RL fine-tuning frameworks we inspected do (`k3_kl` of verl, the KL estimators of OpenRLHF). _Reproducibility._ The logits of the model and of five round-to-nearest copies (8, 7, 6 and 5 bits per output channel, 4 bits with group size 128) are computed once on $8\times 512=4{,}096$ positions in FP16 and in BF16. The mean KL is then computed under settings that cannot change its value: 1, 16, 128, 512 or all rows per call; five reductions (`batchmean`, `sum` divided by the rows, `mean` times $V$, `none` summed in the same precision or in FP32); two random row orders; CPU instead of GPU.

Table 20: **KL across execution modes.** FP64 reference KL, top-1 differences and signed relative errors (%) between executions of the same model weights. Sampled estimators are compared with their FP64 values. Light blue highlights our method. Bold marks the smallest displayed absolute errors, including ties.

| Format    | Execution | Reference KL                                      | Top-1 (%) | Official | log-target | Categorical | Ours    | Sampled orig. | Sampled stable |
| --------- | --------- | ------------------------------------------------- | --------- | -------- | ---------- | ----------- | ------- | ------------- | -------------- |
| FP32      | Cached    | $8.1\times 10^{-11}$                              | 0.00      | $-2304$  | $+1967$    | $-1413$     | **0.0** | $-1761$       | **0.0**        |
| FP16      | Cached    | $1.8\times 10^{-5}$                               | 0.34      | $-684$   | $-17$      | non-finite  | **0.0** | **0.0**       | **0.0**        |
| BF16      | Cached    | $1.1\times 10^{-3}$                               | 1.90      | $-19$    | $-2.1$     | $+79$       | **0.0** | **0.0**       | **0.0**        |
| FP32      | Batch 1   | $5.8\times 10^{-11}$                              | 0.00      | $+2928$  | $+4485$    | $-4000$     | **0.0** | $-1827$       | **0.0**        |
| FP16      | Batch 1   | $1.8\times 10^{-5}$                               | 0.29      | $-691$   | $-30$      | non-finite  | **0.0** | **0.0**       | **0.0**        |
| BF16      | Batch 1   | $1.1\times 10^{-3}$                               | 2.00      | $-12$    | $+3.6$     | $-31$       | **0.0** | **0.0**       | **0.0**        |
| FP32      | Eager     | $6.1\times 10^{-11}$                              | 0.00      | $-4397$  | $-3077$    | $-292$      | **0.0** | $-3032$       | **0.0**        |
| FP16      | Eager     | Non-finite forward output; comparison unavailable |           |          |            |             |         |               |                |
| BF16      | Eager     | $3.9\times 10^{-2}$                               | 8.01      | $-0.3$   | $-0.2$     | $-1.1$      | **0.0** | **0.0**       | **0.0**        |
| FP32/FP16 | Full      | $2.7\times 10^{-5}$                               | 0.44      | **0.0**  | **0.0**    | $+0.1$      | **0.0** | **0.0**       | **0.0**        |
| FP32/BF16 | Full      | $1.0\times 10^{-3}$                               | 2.93      | **0.0**  | **0.0**    | **0.0**     | **0.0** | **0.0**       | **0.0**        |
| FP16/BF16 | Full      | $1.1\times 10^{-3}$                               | 2.59      | **0.0**  | **0.0**    | **0.0**     | **0.0** | **0.0**       | **0.0**        |

Table 21: **Batch-size dependence of KL.** Reported KL as a percentage of the FP64 reference. The five central columns use FP16 `mean` with different row counts; the final columns give ranges across other reductions and our logits path. Light blue highlights our method. Bold marks the ranges closest to 100%, including ties.

|               |                     | Official: rows per call |     |     |     |       |                  |                  |
| ------------- | ------------------- | ----------------------- | --- | --- | --- | ----- | ---------------- | ---------------- |
| Quantization  | Reference KL        | 1                       | 16  | 128 | 512 | 4,096 | Other reductions | Ours             |
| 8 bits        | $1.9\times 10^{-3}$ | 57                      | 49  | 58  | 0   | 0     | 94.7–95.7        | **99.98–100.01** |
| 7 bits        | $5.7\times 10^{-3}$ | 82                      | 76  | 60  | 140 | 160   | 97.7–98.2        | **99.99–100.03** |
| 6 bits        | $3.1\times 10^{-2}$ | 99                      | 99  | 101 | 91  | 87    | 99.6–99.7        | **99.99–100.02** |
| 5 bits        | $8.2\times 10^{-2}$ | 100                     | 100 | 99  | 99  | 99    | 99.9–100.0       | **99.99–100.01** |
| 4 bits (g128) | $1.5\times 10^{-1}$ | 100                     | 100 | 101 | 100 | 98    | 99.9–100.0       | **99.97–100.01** |

##### Part C, results.

Table 20 shows that execution-mode differences are genuine but often very small, and the official KL at the model’s precision can mismeasure them. In FP16 the separate `mean` reduction is particularly fragile: its result depends on the number of rows because the per-element KL becomes subnormal before the final scale factor is restored (Table 21). Other reductions avoid most of this dependence, yet retain bias for near-lossless models. Our logits path is stable under batching, row order, and device changes, separating a genuine change in predictions from a change in how the KL is measured.

##### Part C, scope.

These within-framework execution gaps are measured on one model and text, not between a rollout engine and a trainer. Batch-size dependence appears specifically with FP16 `mean` reduction; the FP16 `eager` forward pass was non-finite.

##### Part D, protocol.

`auto-circuit` 1.0.1 (Miller et al., 2024), with `transformer-lens` 2.4.0; models without weight processing; the prompts shipped with the library; first batch, last token position; factorised graph with separate query, key and value inputs. The settings are IOI (Wang et al., 2023) on GPT-2 small (batch of 64, 32,491 edges) and on GPT-2 medium (batch of 64; 29,999 of 231,877 edges, sampled at random with the same fraction from each of the 97 destination modules), Greater-than (Hanna et al., 2023) on GPT-2 small (batch of 64, 32,491 edges), and Docstring (Heimersheim and Janiak, 2023) on the 4-layer attention-only model of that study (batch of 128, 1,281 edges, $V=48{,}262$). The loop follows automated circuit discovery (ACDC) (Conmy et al., 2023) (same ablation tensors, patch mode, forward call and output slice) with one change: every edge is restored after it has been scored, so that the scores are independent of each other. For each edge we record, on the same output logits, the library’s score (`F.kl_div` with `log_target`, `reduction="sum"`, divided by the number of rows, in the precision of the model), the logits path, and as the reference the KL of the two logit tensors evaluated in FP64. A score counts as wrong if it is negative or deviates from the reference by more than 10%. BF16 was run for the first setting only. The edge counts in Tables 5 and 22 are the edges with a positive reference score (32,477, 32,477, 1,272 and 29,999 of the 32,491, 32,491, 1,281 and 29,999 edges; 32,476 for Greater-than in FP16); the others have a reference of exactly zero.

Table 22: **Circuit selection and ranking.** Edges selected differently from FP64 at three thresholds, and overlap with the reference top-5,000 edges. Light blue highlights our method. Bold marks the fewest mismatches or highest overlap, including ties. Gray denotes unavailable results.

|                            |        | $\tau=10^{-6}$ |       | $\tau=10^{-4}$ |       | $\tau=10^{-3}$ |       | Top-5k overlap |           |
| -------------------------- | ------ | -------------- | ----- | -------------- | ----- | -------------- | ----- | -------------- | --------- |
| Task / Model               | Format | Library        | Ours  | Library        | Ours  | Library        | Ours  | Library        | Ours      |
| IOI / GPT-2 Small          | FP32   | 84             | **0** | **0**          | **0** | **0**          | **0** | **1.000**      | **1.000** |
| IOI / GPT-2 Small          | FP16   | 3              | **0** | 587            | **1** | 29             | **0** | 0.637          | **0.998** |
| IOI / GPT-2 Small          | BF16   | 5              | **0** | 9              | **0** | 20             | **1** | 0.888          | **0.998** |
| Greater-than / GPT-2 Small | FP32   | 25             | **0** | **0**          | **0** | **0**          | **0** | **1.000**      | **1.000** |
| Greater-than / GPT-2 Small | FP16   | 1              | **0** | 7              | **0** | 1150           | **0** | 0.733          | **0.998** |
| Docstring / Attn-Only      | FP32   | **0**          | **0** | **0**          | **0** | **0**          | **0** | —              | —         |
| Docstring / Attn-Only      | FP16   | 12             | **0** | 107            | **0** | 4              | **0** | —              | —         |
| IOI / GPT-2 Medium         | FP32   | 23             | **0** | **0**          | **0** | **0**          | **0** | 0.995          | **1.000** |
| IOI / GPT-2 Medium         | FP16   | 354            | **0** | 9829           | **3** | **0**          | **0** | 0.356          | **0.999** |

##### Part D, results.

The impact of circuit-score error depends on the threshold rather than the overall wrong-score rate (Table 22). In FP32 the library’s errors concentrate at very small KL; they change some threshold decisions but not the highest-ranked edges. In FP16, the same problem reaches more consequential scores: for GPT-2 medium at $\tau=10^{-4}$, the library disagrees with the reference on 9,829 edges, versus three with our logits path. The repair restores virtually all reference edge-selection decisions on the same logits. It does not remove additional noise introduced by the half-precision forward pass itself, which is a distinct source of circuit variation.

##### Part D, scope.

Each setting uses one batch, and GPT-2 medium uses a stratified 13% sample of its edges. Our logits path recovers KL for the model’s actual half-precision logits but cannot undo forward-pass differences. This explains why the sequential ACDC run did not consistently recover the FP32 circuit despite far more accurate individual edge scores.

##### Part E, protocol.

Qwen2.5-1.5B-Instruct on one A100 GPU (PyTorch 2.4.0), loaded and run in BF16, FP16 and FP32 in turn; nothing is cast after the forward pass. Data: the first 200 questions of the HotpotQA validation set in the distractor setting (Yang et al., 2018), each with ten passages, two of which support the answer. The prompt is an instruction line, the ten passages (title and text), the question and “Answer:”, followed by the reference answer (4.1 tokens on average), which is teacher-forced; contexts have 629 to 2,975 tokens (mean 1,406). The score of passage $i$ is $\mathrm{KL}(p_{\text{all}}\,\|\,p_{-i})$, the divergence between the next-token distributions with all passages and with passage $i$ removed, averaged over the answer positions. The official score is `F.kl_div` on `log_softmax` and `softmax` outputs in the model precision with `batchmean`; ours is the logits path on the same logits; the reference is the logits path in FP64 on the same logits, which agrees with a plain FP64 evaluation to a relative $6.4\times 10^{-12}$. Contribution-based attribution usually compares response probabilities (Cohen-Wang et al., 2024) or uses the Jensen–Shannon divergence (Li et al., 2026); we use the KL.

Table 23: **HotpotQA passage selection.** Percentage of 200 questions whose top-$k$ passage set matches the FP64 reference. Retaining the top $k$ corresponds to pruning the bottom $10-k$. Light blue highlights our method. Bold marks the highest agreement, including ties.

|        |          | Number of retained passages ($k$) |           |           |           |           |           |           |           |           |
| ------ | -------- | --------------------------------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- |
| Format | Method   | 1                                 | 2         | 3         | 4         | 5         | 6         | 7         | 8         | 9         |
| BF16   | Official | **100.0**                         | 97.5      | 96.0      | 94.5      | 88.5      | 88.0      | 80.5      | 82.5      | 85.0      |
| BF16   | Ours     | **100.0**                         | **99.5**  | **100.0** | **100.0** | **99.5**  | **99.5**  | **98.5**  | **99.5**  | **100.0** |
| FP16   | Official | **100.0**                         | **100.0** | 99.0      | 98.5      | 99.0      | 96.0      | 97.0      | 96.5      | 95.5      |
| FP16   | Ours     | **100.0**                         | **100.0** | **99.5**  | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** |
| FP32   | Official | **100.0**                         | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | 99.5      |
| FP32   | Ours     | **100.0**                         | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** |

##### Part E, results.

Supporting passages have much larger KL attribution scores than distractors, so numerical errors seldom displace the single most influential passage. They do, however, reorder passages close to a pruning boundary: official BF16 scores reverse or tie some passage pairs, while our logits path nearly matches the FP64 ordering (Table 23). The repair therefore improves the stability of which marginal passages are retained, without claiming to change the identity of the leading passage or the model’s generated answer.

### E.5 Posterior-Collapse Diagnostics

##### Models.

Encoder and decoder are MLPs with hidden widths 512 and 256 and a Bernoulli likelihood, trained in FP32 on CPU with Adam (learning rate $10^{-3}$, batch size 128, 20 epochs) on MNIST (LeCun et al., 1998) and Fashion-MNIST (Xiao et al., 2017). Standard prior: $q(z|x)$ against $\mathcal{N}(0,I)$, with 32, 64, 256, 1,024 and 4,096 latent dimensions. Learned prior: a conditional VAE (Sohn et al., 2015) whose prior $\mathcal{N}(\mu_{y},\sigma_{y}^{2})$ is learned per class, with 32, 64 and 256 latent dimensions. Each configuration is trained with $\beta\in\{1,4,16\}$ and three seeds, 144 models and 104,832 latent dimensions in total. The KL in the training loss is not the object of the comparison.

##### Evaluation.

For the 10,000 test images the encoder outputs (and the prior parameters) are cast to FP16 or kept in FP32, and `kl_divergence(Normal, Normal)` is evaluated per image and dimension with the official code and with Ours. The reference is Equation 2 in FP64 on the same rounded inputs. A dimension is called collapsed if its reference KL, averaged over the test set, is below $10^{-2}$ (95.8% of all dimensions). We report three diagnostics: the summed KL of the collapsed dimensions; the number of dimensions whose mean KL exceeds a threshold; and the number of $(\epsilon,\delta)$-collapsed dimensions of Lucas et al. (2019), those with $\mathrm{KL}(q(z_{i}|x)\,\|\,p(z_{i}))<\epsilon$ for at least a fraction $1-\delta$ of the images.

Table 24: **Posterior-collapse counts.** Number of $(\epsilon,0.05)$-collapsed dimensions across 144 FP16 VAEs (104,832 dimensions). Mislabelled counts are relative to the FP64 reference. Light blue highlights our method. Bold marks the fewest misclassifications, including ties.

|                      |           |                | Mislabelled |       |
| -------------------- | --------- | -------------- | ----------- | ----- |
| Threshold $\epsilon$ | Reference | Official count | Official    | Ours  |
| $10^{-5}$            | 167       | 5,310          | 5,143       | **1** |
| $3\times 10^{-5}$    | 851       | 5,327          | 4,476       | **0** |
| $10^{-4}$            | 3,223     | 5,351          | 2,128       | **0** |
| $3\times 10^{-4}$    | 8,414     | 8,335          | 791         | **0** |
| $10^{-3}$            | 19,352    | 20,947         | 1,651       | **3** |
| $3\times 10^{-3}$    | 34,198    | 34,919         | 721         | **5** |
| $10^{-2}$            | 64,502    | 64,582         | 80          | **8** |
| $3\times 10^{-2}$    | 96,970    | 97,016         | 46          | **3** |
| $10^{-1}$            | 103,969   | 103,969        | **0**       | **0** |

Table 25: **Mean-KL threshold errors.** Percentage of dimensions misclassified by Official FP16, grouped by prior and latent dimension. Ours has zero errors in all cells.

|          |       | Mean-KL threshold |                   |           |                   |           |                   |                |
| -------- | ----- | ----------------- | ----------------- | --------- | ----------------- | --------- | ----------------- | -------------- |
| Prior    | Dims  | $10^{-5}$         | $3\times 10^{-5}$ | $10^{-4}$ | $3\times 10^{-4}$ | $10^{-3}$ | $3\times 10^{-3}$ | $\geq 10^{-2}$ |
| Standard | 32    | 0                 | 0.35              | 3.30      | 3.30              | 0.17      | 0                 | 0              |
| Standard | 64    | 0                 | 1.04              | 6.25      | 3.47              | 0.09      | 0                 | 0              |
| Standard | 256   | 0.11              | 0.52              | 2.34      | 2.15              | 0.33      | 0                 | 0              |
| Standard | 1,024 | 1.31              | 1.48              | 1.06      | 0.41              | 0.08      | 0.04              | 0              |
| Standard | 4,096 | 3.42              | 3.66              | 1.90      | 0.63              | 0.23      | 0.05              | $<0.01$        |
| Learned  | 32    | 0                 | 0                 | 1.91      | 1.39              | 0.69      | 0                 | 0              |
| Learned  | 64    | 0                 | 0.09              | 3.47      | 1.91              | 0.26      | 0.09              | 0              |
| Learned  | 256   | 0                 | 0                 | 1.71      | 1.37              | 0.39      | 0.09              | 0              |

##### Results.

The error changes how a trained VAE is diagnosed, not its weights. When small positive KL values round to zero, official FP16 scores understate aggregate latent usage and inflate $(\epsilon,0.05)$-collapse counts (Table 24). Our repair nearly restores those counts and removes the mean-KL thresholding errors (Table 25); FP32 errors are negligible. Accurate KL therefore distinguishes genuinely inactive dimensions from numerical zeros.

## Appendix F Additional Outcome Checks

##### Identical versus nearby starts.

We also tested Qwen2.5-1.5B distillation over 320 steps and ten seeds using TRL (von Werra et al., 2020). Starting from identical weights, official BF16 KL produces about 13% top-1 disagreement, while our logits path leaves the model unchanged. Starting instead from 8-bit or 4-bit quantized weights, final KL differences remain within seed variability. Rank-16 low-rank adaptation (LoRA) (Hu et al., 2022) shows the same contrast: our path prevents updates from an identical start, whereas perturbed starts and KL anchoring show no consistent difference in final outcomes. This isolates the mechanism: when the true KL gradient is zero, a numerical gradient can become the entire update; with a nonzero training signal, its effect depends on the relative size of the error.

##### Policy decisions.

In two real proximal policy optimisation (PPO) configurations using `rsl-rl-lib` (8,000 learning-rate decisions each), official and FP64 KL make the same decisions. The same holds for 960 categorical KL threshold tests; Trust-region policy optimisation (TRPO) Fisher-vector products and sampled KL estimators also show small errors. Unlike Bayesian design, which naturally pushes expected information gain toward zero, these controllers operate around nonzero KL targets where the observed error does not cross the tested decision boundaries. Numerical stability matters most when KL itself is a small quantity used for comparison or when the true training gradient vanishes, see Sections 5.1, 5.2, 5.3, 5.4 and 5.5.

## Appendix G Extended Related Work

##### Softmax, cross-entropy and soft targets.

The work closest to ours is that of Barron et al. (2026), who identify two bugs in standard `softmax`/cross-entropy code: _Softmax Collapse_, first diagnosed by Prieto et al. (2025) in the context of grokking, and _Softmax Cancellation_, a non-zero gradient for identical student and teacher logits; they give fused implementations in JAX (Bradbury et al., 2018) and show that the fix stops distillation drift. Our distillation experiment (Section 5.3) also observes this drift, and the gradient of our logits path coincides with that of their soft-target loss. Amos (2026) studies divergences between nearly equal categorical distributions (forward and reverse KL, Jensen–Shannon, sampled estimators and entropy), gives cancellation-free expressions in JAX and tests them in FP32 against high-precision arithmetic; its forward KL is the identity of Equation 4 with the teacher probabilities as weights. A computation of the same form, centred at the largest student logit and with an analytic gradient, has since been adopted in Optax as `kl_divergence_with_logits`, evaluated in the working precision (DeepMind et al., 2020). Section C.4 compares the two published methods with ours. These works are otherwise complementary to ours: they treat categorical losses computed from logits and, in the case of Barron et al. (2026), their training dynamics; we measure and repair the KL interfaces themselves, across 18 families, with certified ground truth, separate the operator error of `F.kl_div` from the input-representation error, and study evaluation and decision making as well as training. More broadly, a line of work traces an occasional training failure to one floating-point mechanism: absorption in the `softmax` (Prieto et al., 2025), the representation limits of hyperbolic embeddings (Mishne et al., 2023), and instabilities of low-precision training of large models (Wortsman et al., 2023). Blanchard et al. (2021) analyse the rounding error of the log-sum-exp and softmax _function values_; our results concern second-order quantities built from two such evaluations, which those bounds do not cover.

##### Numerical analysis.

We use the rounding-error model and running error bounds of Higham (2002), Sterbenz’s lemma (Sterbenz, 1974), error-free transformations and double-length arithmetic (Knuth, 1997; Dekker, 1971; Shewchuk, 1997; Ogita et al., 2005; Muller et al., 2018), compensated summation (Kahan, 1965), and Ziv’s strategy for correct rounding (Ziv, 1991), also used by correctly rounded mathematical libraries (Sibidanov et al., 2022); ground truth relies on ball arithmetic (Johansson, 2017). The function $x-\log(1+x)$, the Stirling remainder of $\log\Gamma$ (our Binet function $w$) and the combination $w(a)+w(b)-w(a+b)$ are auxiliary routines of the incomplete beta algorithm of DiDonato and Morris (1992). Loader (2000) computes binomial and Poisson probabilities from a deviance and a Stirling error to avoid the same cancellation. Her deviance is $n$ times the KL divergence between two Bernoulli distributions, and her series for it is Equation 3 multiplied by $x$. Both works compute probability values, without gradients. Herbie (Panchekha et al., 2015) searches for accurate rewrites automatically; the rewrites needed here go beyond local algebraic rewriting and must also deliver gradients.

##### Low-precision training and inference.

Mixed-precision training (Micikevicius et al., 2018) and BF16 (Kalamkar et al., 2019; Zamirai et al., 2020) are now defaults for large models. Qi et al. (2025) trace the training–inference mismatch in reinforcement-learning fine-tuning of language models to BF16 rounding and recommend FP16; Yuan et al. (2025) show that limited precision makes model outputs depend on batch size and hardware. Part C of Section 5.4 measures such gaps exactly.
