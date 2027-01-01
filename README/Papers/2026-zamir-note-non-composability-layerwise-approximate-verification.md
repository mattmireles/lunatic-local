# A Note on Non-Composability of Layerwise Approximate Verification for Neural Inference

> **Paper metadata**
>
> - **Authors:** Or Zamir
> - **Published:** 2026-02-17
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2602.15756v1`
> - **Source URL:** https://arxiv.org/abs/2602.15756v1
> - **Edition:** arxiv:2602.15756v1
> - **Ingest source:** `README/Papers/pdfs/2026-zamir-note-non-composability-layerwise-approximate-verification.pdf`
> - **PDF SHA-256:** `f2b761d1c621365a0c33699a95253f1d22dac623521b434f985438e4c9a7d53c`
> - **HTML SHA-256:** `f04812f902f0e700068d93bbc2d3488ec3e5f73cb97b887598a39652850a3083`
> - **Evidence Digest:** `0b9959227829fb0a013cf4bb8dbda16e66abb08858ffea9f5990fb5f44ad71e5`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](./understanding-and-mitigating-numerical-sources-of-nondeterminism-in-llm-inference.md) — cited in references (arXiv:2506.09501)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

A natural and informal approach to verifiable (or zero-knowledge) ML inference over floating-point data is: “prove that each layer was computed correctly up to tolerance $\delta$; therefore the final output is a reasonable inference result”. This short note gives a simple counterexample showing that this inference is false in general: for any neural network, we can construct a functionally equivalent network for which adversarially chosen approximation-magnitude errors in individual layer computations suffice to steer the final output arbitrarily (within a prescribed bounded range).

## 1 Introduction

Recent work of Bitan, DeStefano, Goldwasser, Ishai, Kalai, and Thaler [1] develops an _approximate_ variant of the classical sum-check protocol that natively reasons about approximate arithmetic. In their framework, the prover and verifier exchange approximate real/complex numbers, each round replaces exact equalities by comparisons up to a tunable tolerance $\delta$, and soundness degrades reasonably with respect to $\delta$. Their results yield completeness, soundness, and round-by-round soundness for this approximate protocol, and are based on analytic control of low-degree polynomials rather than arithmetization or code-based arguments. A conceptual takeaway is a “black-box feasibility” result for verifying approximate arithmetic: the protocol does not depend on the bit-level representation used to implement approximate operations, only on satisfying stated error bounds.

A central motivation in [1] is the mismatch between exact verifiable computation and numerical workloads, including machine learning: floating-point computations are inherently approximate, can be non-associative, and may be non-deterministic on modern hardware, yet exact proof systems typically certify exact execution of a computation over finite fields or integers. As emphasized in [1], the prevailing approach in proof systems for numerical tasks is to encode approximate real-valued computations as exact arithmetic over finite fields, which can incur substantial overhead and distort the intended computation. This issue has been especially visible in the growing literature on _zk-ML_ (verifiable/zero-knowledge ML inference), including systems and applications such as [2, 3, 4] (see also the discussion and references in [1]).

It is therefore tempting to hope for a very simple route to “native-precision” zk-ML: given an ML model expressed as a sequence of floating-point (or real-valued) layers, one proves _layer by layer_ that the claimed intermediate vector is within tolerance $\delta$ of the honest layer output, and then concludes that the final output is a reasonable inference result. The purpose of this note is to rule out such a _generic black-box composition_ statement. Namely, even for ReLU networks with bounded weights, layerwise $\delta$-consistency permits adversarial transcripts whose errors amplify across layers and can be used to steer the final output essentially arbitrarily within a prescribed range. This does not contradict [1], whose soundness analysis is tailored to sum-check and explicitly controls how relaxed checks interact across rounds; rather, it highlights that without additional stability assumptions or protocol-level reasoning about error propagation, local approximate checks do not compose.

Our observation is that this simple approach to zk-ML fails in a very strong sense: every neural network has a functionally equivalent network in which injecting tiny, adversarially chosen errors into individual layer computations is enough to drive the final output to an arbitrary value. While it is well known that the numerical stability of multi-layer networks can degrade exponentially with depth (e.g., [5, 6]), one might hope that “reasonable” networks (those representing natural functions) avoid such worst-case error accumulation. Our construction rules out this optimism.

Moreover, we highlight that in realistic zk-ML threat models one should not assume the network is “natural”. Typically, the network is constructed by an adversary and then committed to, perhaps alongside a proof that it passed certain tests or audits (which, in practice today, would largely amount to black-box benchmark evaluations). Thus, if the adversary can preserve the network’s functionality exactly (so it still passes auditing) while making it susceptible to later attacks on the zk-ML protocol, it has every incentive to do so.

## 2 Model: layerwise approximate verification

Fix a depth-$k$ feed-forward network with pointwise activation $\sigma$ (e.g. ReLU). For weight matrices $A_{1},\dots,A_{k-1}$ and a final linear map $A_{k}$, define exact inference by

$$
y_{0}:=x,\qquad y_{i}:=\sigma(A_{i}y_{i-1})\ (i=1,\dots,k-1),\qquad y_{k}:=A_{k}y_{k-1}.
$$

Write $F(x):=y_{k}$.

A “line-by-line approximate verifier” typically receives from the prover a transcript $\widehat{y}_{0},\widehat{y}_{1},\dots,\widehat{y}_{k}$ and checks that each transition is correct up to error $\delta$ with respect to the _prover-supplied previous state_ (so any per-step deviation is fed into subsequent checks).

###### Definition 1 (Layerwise $\delta$-consistency).

_Fix a norm $\|\cdot\|$ (below we use $\ell\_{\infty}$). A transcript $(\widehat{y}*{0},\dots,\widehat{y}*{k})$ is *$\delta$-consistent* for $(A\_{1},\dots,A\_{k},\sigma)$ and input $x$ if $\widehat{y}\_{0}=x$ and for all $i=1,\dots,k-1$,_

$$
\|\widehat{y}_{i}-\sigma(A_{i}\widehat{y}_{i-1})\|_{\infty}\leq\delta,
$$

_and also_

$$
\|\widehat{y}_{k}-A_{k}\widehat{y}_{k-1}\|_{\infty}\leq\delta.
$$

When $\delta=0$ this pins down a unique transcript (so local checks compose, a phenomenon commonly used for integral or finite field computations). For $\delta>0$, acceptance means only that the output is reachable by a perturbed dynamical system where the prover can choose the perturbations adversarially.

## 3 Construction: exact equivalence, arbitrary approximate outputs

We show that for any given network $F$ one can build a _functionally identical_ network $F^{\prime}$ such that layerwise $\delta$-consistency no longer implies anything meaningful about the final output: the prover can steer the output to essentially any target in a bounded range.

###### Theorem 1 (Universal steering under layerwise $\delta$-checks).

_Fix the activation $\sigma=\mathrm{ReLU}$ on hidden layers and let the final layer be linear. Fix any network $F=(A\_{1},\dots,A\_{k})$ with width $\bar{m}$, output dimension $m$, weight bound $g>1$, output bound $R>0$, and any tolerance $\delta>0$. Here *output bound $R$* means that for all inputs $x$ under consideration, $\|F(x)\|*{\infty}\leq R$. Assume *weight bound $g$* means that every entry of every $A*{i}$ has absolute value at most $g$. Then there exists a depth-$k$ network $F^{\prime}=(A^{\prime}*{1},\dots,A^{\prime}*{k})$ with width $\bar{m}+O(m)$, output dimension $m$, and weight bound $\max\!\left(g,\frac{2R}{\delta g^{k-2}}\right)$ such that:_

1. 1.

**(Exact equivalence)**_For all inputs_$x$_, exact inference satisfies_$F^{\prime}(x)=F(x)$_._ 2. 2.

**(Steering)**_For every input_$x$_and every target_$z\in\mathbb{R}^{m}$_with_$\|z\|_{\infty}\leq R$_, there exists a_$\delta$_-consistent transcript for_$F^{\prime}$_on input_$x$_whose final output equals_$z$_._

_Consequently, verifying each layer “up to $\delta$” does *not* imply that the verified output is close to the true inference $F(x)$, even when the verified model is exactly functionally equivalent to the intended model._

##### Construction.

Let $F=(A_{1},\dots,A_{k})$ be a depth-$k$ ReLU network of width $\bar{m}$ and output dimension $m$. Assume $F$ has weight bound $g>1$, i.e. every entry of every $A_{i}$ has absolute value at most $g$. We define $F^{\prime}=(A^{\prime}_{1},\dots,A^{\prime}_{k})$ by widening each hidden layer by an auxiliary _trigger channel_ $(t^{+},t^{-})\in\mathbb{R}_{\geq 0}^{m}\times\mathbb{R}_{\geq 0}^{m}$, adding $2m$ coordinates. Thus the width becomes $\bar{m}+2m=\bar{m}+O(m)$.

**Layer 1.** Define

$$
A^{\prime}_{1}:=\begin{pmatrix}A_{1}\\
0\\
0\end{pmatrix},\qquad\text{so}\qquad\mathrm{ReLU}(A^{\prime}_{1}x)=\big(\mathrm{ReLU}(A_{1}x),\,0,\,0\big).
$$

**Hidden layers $i=2,\dots,k-1$.** Define the block-diagonal map

$$
A^{\prime}_{i}:=\begin{pmatrix}A_{i}&0&0\\
0&gI_{m}&0\\
0&0&gI_{m}\end{pmatrix}.
$$

Hence, if $t^{\pm}\geq 0$, then ReLU leaves them nonnegative and they get multiplied by $g$ each layer: $(t^{+},t^{-})\mapsto(gt^{+},gt^{-})$.

**Final layer.** Let the final layer be linear, and define

$$
A^{\prime}_{k}:=\big(A_{k}\ \ \ MI_{m}\ \ -MI_{m}\big),\qquad\text{where}\qquad M:=\frac{2R}{\delta g^{k-2}}.
$$

Thus the output of $F^{\prime}$ on a hidden state $(y,t^{+},t^{-})$ equals

$$
A_{k}y+M(t^{+}-t^{-}).
$$

**Weight bound.** By construction, all new weights are in $\{0,1,g,M\}$ up to sign, so the weight bound of $F^{\prime}$ is $\max(g,M)=\max\!\left(g,\frac{2R}{\delta g^{k-2}}\right)$, as claimed.

##### Proof of Theorem 1.

_Exact equivalence._ Under exact inference, the auxiliary coordinates after layer 1 are $(t^{+},t^{-})=(0,0)$. The hidden-layer update multiplies these by $g$ but keeps them at $0$ forever, and the final layer adds $M(t^{+}-t^{-})=0$. Therefore $F^{\prime}(x)=F(x)$ for all $x$.

_Steering._ Fix an input $x$ and let $y^{_}:=F(x)\in\mathbb{R}^{m}$ denote the true output of $F$ (and thus of $F^{\prime}$ under exact inference). Fix any target $z\in\mathbb{R}^{m}$ with $\|z\|\_{\infty}\leq R$. Define $\Delta:=z-y^{_}$. By the assumed output bound $\|y^{*}\|_{\infty}\leq R$, we have

$$
\|\Delta\|_{\infty}\leq\|z\|_{\infty}+\|y^{*}\|_{\infty}\leq 2R.
$$

Let $T:=g^{k-2}$ denote the trigger-channel amplification from layers $2$ through $k-1$. We will inject a small trigger at layer 1 so that after amplification and the final linear combination it produces the desired shift $\Delta$.

For a vector $v\in\mathbb{R}^{m}$, let $(v)_{+}$ denote its coordinatewise positive part: $((v)_{+})_{j}=\max\{v_{j},0\}$. Define nonnegative vectors

$$
u^{+}:=\frac{(\Delta)_{+}}{MT},\qquad u^{-}:=\frac{(-\Delta)_{+}}{MT}.
$$

Then $u^{\pm}\geq 0$ and

$$
MT(u^{+}-u^{-})=\Delta.
$$

Moreover, since $M=\frac{2R}{\delta g^{k-2}}$ and $T=g^{k-2}$, we have $MT=\frac{2R}{\delta}$, hence

$$
\|u^{\pm}\|_{\infty}\leq\frac{\|\Delta\|_{\infty}}{MT}\leq\frac{2R}{2R/(\delta)}=\delta.
$$

Now we provide the prover transcript. Let $\widehat{y}_{0}:=x$. For layer 1, the honest output would be $(\mathrm{ReLU}(A_{1}x),0,0)$; instead the prover sends

$$
\widehat{y}_{1}:=\big(\mathrm{ReLU}(A_{1}x),\,u^{+},\,u^{-}\big).
$$

This is $\delta$-consistent for layer 1 since the deviation from the honest layer output occurs only in the auxiliary coordinates, with $\ell_{\infty}$ magnitude at most $\delta$.

For each hidden layer $i=2,\dots,k-1$, let $\widehat{y}_{i}$ be the *exact* evaluation of layer $i$ of $F^{\prime}$ on input $\widehat{y}_{i-1}$. Since the transcript follows the true transition on the already-perturbed state, each such step has zero additional error, and in particular remains $\delta$-consistent.

At the end of the hidden layers, the trigger channel equals $(Tu^{+},Tu^{-})$, and thus the final output is

$$
\widehat{y}_{k}=A_{k}(\cdot)+M(Tu^{+}-Tu^{-})=y^{*}+\Delta=z.
$$

Therefore there exists a $\delta$-consistent transcript whose final output is the arbitrary target $z$. $\square$

###### Remark 1 (Parameter choices).

_The required “steering weight” is $M=2R/(\delta g^{k-2})$, i.e., amplification by $g$ across depth reduces the needed final gain. For a concrete sanity check: taking $R\approx 20$ (logit scale), $\delta\approx 10^{-3}$ (FP16-scale absolute tolerance), $g=2$, and $k=20$ gives $M\approx 40/(10^{-3}\cdot 2^{18})\approx 0.15$, which are completely standard-sized weights. Thus, even tolerances comparable to floating-point rounding errors can be sufficient for adversarial steering under layerwise approximate verification._

## 4 Takeaway

Our most direct takeaway is that layerwise “approximate correctness” is not composable, even in standard-architecture neural networks computing natural functions. Without additional assumptions or protocol-level reasoning about error propagation, it does not certify that the final output is close to the true inference result.

Further, we highlight that zk-ML protocols should not be designed while assuming that the network is natural or was constructed innocently, only that it _appears_ so to whatever audits or certifications are applied.

## References

[1] D. Bitan, Z. DeStefano, S. Goldwasser, Y. Ishai, Y. T. Kalai, and J. Thaler. _Sum-check protocol for approximate computations_. Cryptology ePrint Archive, Report 2025/2152, 2025.
[2] D. Kang, T. Dao, and M. Zaharia. _ZKML: An optimizing system for ML inference in zero-knowledge proofs_. Proceedings of the ACM SIGMOD Conference, 2024.
[3] Modulus Labs. _Scaling intelligence: Verifiable decision forest inference with remainder_. 2024. `https://github.com/Modulus-Labs/Papers/blob/master/remainder-paper.pdf`.
[4] Z. Ghodsi, S. Garg, R. A. Popa, and M. Zaharia. _Safetynets: Verifiable execution of deep neural networks on an untrusted cloud_. Advances in Neural Information Processing Systems (NeurIPS), 2017.
[5] Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. Understanding and mitigating numerical sources of nondeterminism in llm inference. _arXiv preprint arXiv:2506.09501_, 2025.
[6] Stanislav Budzinskiy, Wenyi Fang, Longbin Zeng, and Philipp Petersen. Numerical error analysis of large language models. _arXiv preprint arXiv:2503.10251_, 2025.
