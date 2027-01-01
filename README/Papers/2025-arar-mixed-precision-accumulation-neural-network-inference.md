# Mixed precision accumulation for neural network inference guided by componentwise forward error analysis

> **Paper metadata**
>
> - **Authors:** El-Mehdi El Arar, Silviu-Ioan Filip, Theo Mary, Elisa Riccietti
> - **Published:** 2025-03-19
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2503.15568v2`
> - **Source URL:** https://arxiv.org/abs/2503.15568v2
> - **Edition:** arxiv:2503.15568v2
> - **Ingest source:** `README/Papers/pdfs/2025-arar-mixed-precision-accumulation-neural-network-inference.pdf`
> - **PDF SHA-256:** `50600c616544ee36492b549b190765fc82ab743e2f8fffa7e6a5cf59c1e01356`
> - **HTML SHA-256:** `1761aed4f05bf2a6e7e184a2dca3f8559c6ce0ba3b96ac23542d6bbd65754b81`
> - **Evidence Digest:** `3a925ed9fe64d4f350aefa6d9555bd0a030f741d383b4675064f1e05a6db06a7`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Operator-Aware Mixed-Precision Tolerance Calibration for Tensor Kernels](./2026-sarkar-operator-aware-mixed-precision-tolerance-calibration.md) — cites this paper (arXiv:2503.15568)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

This work proposes a mathematically founded mixed precision accumulation strategy for the inference of neural networks. Our strategy is based on a new componentwise forward error analysis that explains the propagation of errors in the forward pass of neural networks. Specifically, our analysis shows that the error in each component of the output of a linear layer is proportional to the condition number of the inner product between the weights and the input, multiplied by the condition number of the activation function. These condition numbers can vary widely from one component to the other, thus creating a significant opportunity to introduce mixed precision: each component should be accumulated in a precision inversely proportional to the product of these condition numbers. We propose a numerical algorithm that exploits this observation: it first computes all components in low precision, uses this output to estimate the condition numbers, and recomputes in higher precision only the components associated with large condition numbers. We test our algorithm on various networks and datasets and confirm experimentally that it can significantly improve the cost–accuracy tradeoff compared with uniform precision accumulation baselines.

**Keywords:** Neural network, inference, error analysis, mixed precision, multiply–accumulate

## 1 Introduction

Modern applications in artificial intelligence require increasingly complex models and thus increasing memory, time, and energy costs for storing and deploying large-scale deep learning models with parameter counts ranging in the millions and billions. This is a limiting factor both in the context of training and of inference. While the growing training costs can be tackled by the power of modern computing resources, notably GPU accelerators, the deployment of large-scale models leads to serious limitations in inference contexts with limited resources, such as embedded systems or applications that require real-time processing.

In recent years, the use of low precision arithmetic has emerged as a successful strategy to decrease these costs, motivated by the development of specialized hardware for machine learning, such as Google’s TPUs [23], NVIDIA tensor cores [1], and others [31], which provide fast mixed precision matrix multiply–accumulate (MMA) operations. Low precision is usually introduced in trained neural networks through the quantization of weights and activations, that is, by storing the network parameters and intermediate signals in low precision [15]. Indeed, inference compute workloads are dominated by MMA operations, which can be accelerated by using lower precision arithmetic. Quantization therefore significantly reduces the inference cost, usually in exchange for minor reductions in model accuracy. It has indeed been empirically shown that neural network inference can be done effectively even when weights and activations are stored using 8 bits [28, 15].

While weights and activations are commonly stored in low precision, the accumulation is usually done in high precision. This is partly because most specialized MMA hardware mentioned above provide the capability of accumulating in high precision with little or no performance penalty [3], and partly because accumulating in low precision can create significant numerical issues, ranging from overflow to excessive rounding error accumulation [18]. Nevertheless, reducing the accumulation precision can be an effective strategy to increase performance for general-purpose processors [10, 29, 37]. This motivates further research on how to reduce this precision as much as possible while avoiding numerical issues and preserving the model accuracy. This is the main goal of this work.

There exist several approaches to reduce the accumulation of errors in finite precision, and many of them have been considered for improving the accuracy of the training and/or the inference workflows of deep neural networks. For example, stochastic rounding [8, 9, 14] prevents errors from accumulating all in the same direction and thus improves the average accuracy; it has been used to accelerate training [17, 13]. Blocked summation methods [18, Chap. 4], [4] reduce the worst-case error bounds by constraining the summation order, and have also been used for training acceleration [36]. Scaling techniques can help to avoid overflow and minimize underflow [25], and have especially received focus in the context of fixed-point arithmetic [30, 37, 29, 7, 6].

All previously mentioned approaches only consider _uniform precision_ accumulation, that is, the accumulation precision is the same across all inner products (multiply–accumulate operations). In this work, we will instead focus on _mixed precision_ accumulation, that is, we will allow different inner products to be performed in different precisions. The main advantage of mixed precision approaches is that they can leverage the possible differences in sensitivity of different parts of the computation: whereas a uniform precision scheme would be limited by the most sensitive parts that require the highest precision, a mixed precision scheme can adaptively keep only these parts in high precision, while switching the less sensitive parts to lower precision—ideally without (significantly) impacting the model accuracy.

While mixed precision approaches have been extensively investigated for _quantization_ [24, 11, 12, 39, 16, 33, 35, 38], to the best of our knowledge, they have not been previously considered for _accumulation_. This work is therefore completely complementary to existing studies. On the one hand, our approach is agnostic with respect to the quantization method (that is, it applies to any network, regardless of how it has been quantized). On the other hand, it considers two different accumulation precisions with unit roundoffs $u_{\mathrm{low}}$ and $u_{\mathrm{high}}$, but does not otherwise make any specific assumptions on how this accumulation is performed: that is, our approach may be combined with stochastic rounding, blocked summation, etc.; the specific choice of accumulation method will simply determine just how low $u_{\mathrm{low}}$ can be, and how high $u_{\mathrm{high}}$ needs to be.

The key question that our work addresses is: how should we decide which inner products to perform in which precision? Our approach aims at answering this question in a mathematically founded way by basing the precision choice criterion on a rigorous error analysis. We develop such an analysis that considers inexact inference using a multilayer perceptron architecture with a very generic error model. Our analysis is in spirit quite similar to the recent work of Beuzeville et al. [2], which also analyzes the inference of neural networks in presence of errors. However, there are some key differences between the two analyses. Indeed, Beuzeville et al. perform a _backward_ error analysis, whereas we will focus on the _forward_ error. There are advantages to both types of analyses: backward error analysis yields bounds that are mostly independent of the neural network parameters (they depend on the number and size of the layers, but not on the actual values of the weights), and allows for establishing the numerical stability of inference—the main goal and result of [2]. In contrast, the goal of our forward error analysis is completely different: we seek bounds that directly relate the errors incurred in each inner product to the accuracy of the final output of the network, in order to identify possible mixed precision opportunities; thus, our bounds strongly depend on the network parameter values, and this is precisely what we exploit to develop a mixed precision strategy. Most importantly, the analysis of Beuzeville et al. bounds the _normwise_ error, that is, the error is only bounded in (some) norm; this does not allow to distinguish the impact of errors incurred in different components of each layer of the network: the errors across different components are “smudged” together in norm. In contrast, our analysis bounds the _componentwise_ error; this allows us to precisely identify the size of the errors in each component. In particular, we make the key observation that the error incurred in each component is proportional to both the condition number of the inner product and the condition number of the activation function evaluated at that component. In order to balance the errors across all components, we should therefore set the precision of each inner product to be inversely proportional to the associated condition number. Because the magnitude of these condition numbers can vary widely from one component to the other, this creates a significant opportunity for mixed precision.

To summarize, the first main contribution of this work is to perform a componentwise forward error analysis that guides us towards a mixed precision inference evaluation strategy. The second main contribution of this work is to develop a practical mixed precision algorithm that is guided by this analysis. In order to make the algorithm practical, we must introduce some approximations: computing the exact condition numbers would indeed be too expensive. Motivated by some empirical observations, we however show that the condition numbers can be cheaply estimated as a by-product of the output of each layer computed in low precision. Therefore, we propose the following approach, summarized in Figure 1.1: at each layer $\ell$, we first compute the output $h_{\ell}=\phi_{\ell}(W_{\ell}h_{\ell-1})$ entirely (uniformly) in a low precision $u_{\mathrm{low}}$. Then, we estimate the condition number $\kappa_{\ell}$ and check each of its components $(\kappa_{\ell})_{i}$: components for which the condition number is small enough ($(\kappa_{\ell})_{i}\leq\tau$, for some tolerance $\tau$) are kept in precision $u_{\mathrm{low}}$, whereas those for which the condition number is too large ($(\kappa_{\ell})_{i}>\tau$) are recomputed using a higher precision $u_{\mathrm{high}}$.

We test the proposed algorithm on multilayer perceptron networks of various depth, trained on the MNIST and Fashion MNIST datasets. Our experiments show that the algorithm can achieve a flexible cost–accuracy tradeoff, tunable via the tolerance parameter $\tau$. Crucially, the achieved tradeoff is in many cases significantly better than with uniform precision accumulation: that is, our mixed precision accumulation approach can significantly improve the model accuracy compared with a uniform low precision approach, for a significantly lower cost than the uniform high precision approach.

The rest of the paper is organized as follows: in section 2 we carry out our error analysis and discuss its significance. In section 3, we develop an inference algorithm with mixed precision accumulation. We test the algorithm experimentally in section 4. Finally, we conclude in section 5.

Figure 1.1: Illustration of our inference approach with mixed precision accumulation (Algorithm 3.1). At each layer $\ell$ we first compute the MMA $v_{\ell}=W_{\ell}h_{\ell-1}$ (where $h_{\ell-1}$ is the output of the previous layer) and the activation $h_{\ell}=\phi_{\ell}(v_{\ell})$ (where $\phi_{\ell}$ is the activation function) in uniform low precision $u_{\mathrm{low}}$ (blue). We estimate the condition number $\kappa_{\ell}$ and use it to decide which components can be kept in low precision (those for which $(\kappa_{\ell})_{i}\leq\tau$, for some tolerance $\tau$) and which must be recomputed in higher precision $u_{\mathrm{high}}$ (red); the latter are then requantized to low precision and recombined with the components kept in low precision to produce the final output of the layer, which is passed to the next layer.

## 2 Componentwise error analysis

### 2.1 Setting, notations, and error model

We consider feedforward networks with $L$ layers, where each layer is indexed by $\ell=1,\dots,L$ and composed of $n_{\ell}$ neurons. We denote by $W_{\ell}\in\mathbb{R}^{n_{\ell}\times n_{\ell-1}}$ the matrices of weights and by $\phi_{\ell}:\mathbb{R}\mapsto\mathbb{R}$ the activation functions applied componentwise. For an input $x\in\mathbb{R}^{n_{0}}$, we denote $h_{0}=x$ and for each layer $\ell$, the output of the layer $h_{\ell}\in\mathbb{R}^{n_{\ell}}$ is computed as

$$
h_{\ell}=\phi_{\ell}(W_{\ell}h_{\ell-1}).
$$

While we do use bias terms in the experiments in section 4, we do not include them explicitly in the presented analysis for simplicity. The bias terms $b_{\ell}$ could be easily included by redefining the weight matrices as $\overline{W}_{\ell}=\begin{bmatrix}{W}_{\ell}&{b}_{\ell}\end{bmatrix}$ and the output of the $(\ell-1)$th layer as $\overline{h}_{\ell-1}=\begin{bmatrix}h_{\ell-1}&1\end{bmatrix}^{T}$. We then have

$$
{W}_{\ell}{h}_{\ell-1}+{b}_{\ell}=\begin{bmatrix}W_{\ell}&b_{\ell}\end{bmatrix}\begin{bmatrix}h_{\ell-1}\\
1\end{bmatrix}=\overline{W}_{\ell}\overline{h}_{\ell-1}.
$$

We will use the following notations. Quantities affected by an error are marked by a hat. We denote by $\circ$ the Hadamard (componentwise) product and by $\oslash$ the Hadamard division; the Hadamard product of a matrix with a vector multiplies the rows of the matrix by the components of the vector. We denote by $|\cdot|$ the absolute value, which is applied componentwise for vectors and matrices. Inequalities between vectors $x\leq y$ or matrices $A\leq B$ of identical dimensions also apply componentwise; moreover, an inequality $A\leq x$ between a matrix $A\in\mathbb{R}^{m\times n}$ and a vector $x\in\mathbb{R}^{m}$ applies to each row of $A$ componentwise, that is, $a_{ij}\leq x_{i}$ for all $i,j$. We denote by $\mathbf{1}$ the matrix or vector of all ones, and by $\|\cdot\|_{\infty}$ the infinity norm.

We seek to analyze the effect of errors in the computation of $h_{\ell}$. To do so, we will use the following generic error model.

###### Model 2.1 .

_We assume that $\widehat{h}*{0}=h*{0}=x$ and that each computed $\widehat{h}\_{\ell}$ satisfies_

$$
\widehat{h}_{\ell}=\phi_{\ell}\big((W_{\ell}\circ(\mathbf{1}+\Delta W_{\ell}))\widehat{h}_{\ell-1}\big)\circ(\mathbf{1}+\Delta\phi_{\ell}),\quad|\Delta W_{\ell}|\leq\varepsilon_{\ell}^{W},\quad|\Delta\phi_{\ell}|\leq\varepsilon_{\ell}^{\phi}, \tag{2.1}
$$

_where $\Delta W\_{\ell}\in\mathbb{R}^{n\_{\ell}\times n\_{\ell-1}}$, $\Delta\phi\_{\ell}\in\mathbb{R}^{n\_{\ell}}$, $\varepsilon\_{\ell}^{W}\in\mathbb{R}^{n\_{\ell}}$ is a nonnegative vector whose components bound the backward errors incurred in the evaluation of the matrix–vector product with $W\_{\ell}$, so that $(\varepsilon\_{\ell}^{W})*{i}=\max*{1\leq j\leq n\_{\ell-1}}|(\Delta W\_{\ell})*{ij}|$ for $i=1,\dots,n*{\ell}$, and $\varepsilon\_{\ell}^{\phi}\in\mathbb{R}^{n\_{\ell}}$ is a nonnegative vector whose components bound the forward errors incurred in the evaluation of $\phi\_{\ell}$._

Note that Model 2.1, while quite generic, is also very realistic. Indeed, according to the IEEE 754 standard, in a floating-point arithmetic with unit roundoff $u$, the matrix–vector products satisfy a relative backward error bound with $\varepsilon_{\ell}^{W}$ bounded by $n_{\ell-1}u$ [18]. As for the activation functions, while the standard does not prescribe how accurately mathematical functions should be evaluated, in practice, most implementations satisfy a relative forward error bound of order a small multiple of $u$; see, for example, Appendix E of the CUDA programming guide (Footnote 1: `https://docs.nvidia.com/cuda/archive/10.1/pdf/CUDA_C_Programming_Guide.pdf`).

### 2.2 Preliminaries

We will need the following two inequalities on perturbed matrix–vector products.

###### Lemma 2.2 .

_Let $A\in\mathbb{R}^{m\times n}$, $x\in\mathbb{R}^{n}$, and $\Delta x\in\mathbb{R}^{n}$. We have_

$$
|A||x\circ\Delta x|\leq\|\Delta x\|_{\infty}|A||x|. \tag{2.2}
$$

###### Proof.

Since the inequality is componentwise, it suffices to prove it for an arbitrary index $i$, $1\leq i\leq m$. The $i$th component of $|A||x\circ\Delta x|$ satisfies

$$
(|A||x\circ\Delta x|)_{i}=\sum_{j=1}^{n}|a_{ij}x_{j}\Delta x_{j}|\leq\|\Delta x\|_{\infty}\sum_{j=1}^{n}|a_{ij}||x_{j}|=\|\Delta x\|_{\infty}(|A||x|)_{i}.\qed
$$

###### Lemma 2.3 .

_Let $A\in\mathbb{R}^{m\times n}$, $x\in\mathbb{R}^{n}$, and $\Delta A\in\mathbb{R}^{m\times n}$ such that $|\Delta A|\leq\varepsilon^{A}\in\mathbb{R}^{m}$ with $(\varepsilon^{A})*{i}=\max*{1\leq j\leq n}|\Delta a\_{ij}|$. We have_

$$
|A\circ\Delta A||x|\leq(|A||x|)\circ\varepsilon^{A}. \tag{2.3}
$$

###### Proof.

Once again, since the inequality is componentwise, it suffices to prove it for an arbitrary index $i$, $1\leq i\leq m$. The $i$th component of $|A\circ\Delta A||x|$ satisfies

$$
(|A\circ\Delta A||x|)_{i}=\sum_{j=1}^{n}|a_{ij}\Delta a_{ij}x_{j}|\leq\sum_{j=1}^{n}|a_{ij}||x_{j}|(\varepsilon^{A})_{i}=((|A||x|)\circ\varepsilon^{A})_{i}.\qed
$$

Lemma 2.2 states that multiplying a nonnegative matrix $|A|$ with a nonnegative vector $|x|$ perturbed componentwise by $|\Delta x|$ yields a result $|A||x|$ whose $i$th component is perturbed by the largest of the components of $|\Delta x|$. Lemma 2.3 shows that a similar result holds when multiplying a nonnegative matrix $|A|$ perturbed componentwise by $|\Delta A|$ with a nonnegative vector $|x|$: this yields a result $|A||x|$ whose $i$th component is perturbed by the largest of the components of the $i$th row of $|\Delta A|$, $(\varepsilon^{A})_{i}=\max_{1\leq j\leq n}|\Delta a_{ij}|$. In other words, perturbed matrix–vectors (with a componentwise perturbation on either the matrix or the vector) contaminate the result by spreading the perturbation across its components.

We next define two key quantities that will appear in the analysis: the condition numbers of a matrix–vector product and of a function.

##### Condition number of a matrix–vector product.

For $A\in\mathbb{R}^{m\times n}$ and $x\in\mathbb{R}^{n}$, we have

$$
|A||x|=\kappa_{A,x}\circ|Ax|, \tag{2.4}
$$

where $\kappa_{A,x}\in\mathbb{R}^{m}$ is the vector whose $i$th component

$$
(\kappa_{A,x})_{i}=\frac{(|A||x|)_{i}}{|Ax|_{i}} \tag{2.5}
$$

is the condition number of the dot product between the $i$th row of $A$ and $x$, which reflects the possibility of cancellation [18, sect. 1.7] in the computation of $Ax$ when $|A||x|>|Ax|$.

##### Condition number of a function.

During the evaluation of $\phi_{\ell}(v)$ for some vector $v\in\mathbb{R}^{n_{\ell}}$, we will also need to express a relative perturbation $\Delta v$ on the input $v$ as a relative perturbation $\Delta\phi_{\ell}(v)$ on the output $\phi_{\ell}(v)$. To do so, we introduce a function $\kappa_{\phi_{\ell}}:\mathbb{R}^{n_{\ell}}\mapsto\mathbb{R}_{+}^{n_{\ell}}$ that satisfies

$$
\phi_{\ell}\big(v\circ(\mathbf{1}+\Delta v)\big)=\phi_{\ell}(v)\circ\big(\mathbf{1}+\kappa_{\phi_{\ell}}(v)\circ\Delta v^{\prime}),\quad\Delta v^{\prime}=\pm\Delta v. \tag{2.6}
$$

Equality (2.6) is stating that a relative perturbation $\Delta v$ on the input $v$ leads to a relative perturbation on the output $\phi_{\ell}(v)$ of magnitude $\kappa_{\phi_{\ell}}(v)|\Delta v|$ (note that we introduce a perturbation $\Delta v^{\prime}$ to account for a possible change of sign).

To obtain a more explicit expression of $\kappa_{\phi}$, consider the case where $v\in\mathbb{R}$. Then (2.6) becomes $\phi_{\ell}(v(1+\Delta v))=\phi_{\ell}(v)(1+\kappa_{\phi_{\ell}}(v)\Delta v)$. Assuming first that $\phi_{\ell}(v)\Delta v\neq 0$, this yields the expression

$$
\kappa_{\phi_{\ell}}(v)=\frac{|\phi_{\ell}(v(1+\Delta v))-\phi_{\ell}(v)|}{|\phi_{\ell}(v)\Delta v|}. \tag{2.7}
$$

Taking the limit as $\Delta v$ goes to zero gives the condition number of $\phi_{\ell}$ at $v$, $|v\phi^{\prime}_{\ell}(v)/\phi_{\ell}(v)|$ which shows that $\kappa_{\phi_{\ell}}$ can be interpreted as the condition number of $\phi_{\ell}$ to first order [18, sect. 1.6]. The case where $\phi_{\ell}(v)\Delta v=0$ requires special care. If $\Delta v=0$, or if $\phi_{\ell}(v)=\phi_{\ell}(v(1+\Delta v))=0$, then (2.6) is satisfied for any $\kappa_{\phi_{\ell}}$, so we may in particular define $\kappa_{\phi_{\ell}}=0$. If $\phi_{\ell}(v)=0$ but $\phi_{\ell}(v(1+\Delta v))\neq 0$, then there does not exist any finite $\kappa_{\phi_{\ell}}$ such that (2.6) is satisfied, and so we define $\kappa_{\phi_{\ell}}=\infty$. To summarize, we have the explicit expression of $\kappa_{\phi_{\ell}}$

$$
\kappa_{\phi_{\ell}}(v)=\left\{\begin{array}[]{ll}\frac{|\phi_{\ell}(v(1+\Delta v))-\phi_{\ell}(v)|}{|\phi_{\ell}(v)\Delta v|}&\text{ if }\phi_{\ell}(v)\Delta v\neq 0\\
0&\text{ if }\phi_{\ell}(v)=\phi_{\ell}(v(1+\Delta v))\\
\infty&\text{ if }\phi_{\ell}(v)=0\text{ and }\phi_{\ell}(v(1+\Delta v))\neq 0.\end{array}\right. \tag{2.8}
$$

Note that the fact that $\kappa_{\phi_{\ell}}$ can take $\infty$ as a value is largely an artifact of considering relative perturbations. For example, for ReLU activation, $\kappa_{\phi_{\ell}}(v)=\infty$ occurs only when we simultaneously have $v<0$ and $v(1+\Delta v)>0$. These conditions are met when $\Delta v<-1$, which corresponds to a relative error $|\Delta v|$ greater than 1.

Going back to the general case where $\phi_{\ell}$ takes $v\in\mathbb{R}^{n_{\ell}}$ as input, since (2.6) is a componentwise definition, we obtain the expression of the $i$th component of $\kappa_{\phi_{\ell}}(v)$ by applying (2.8) to $\kappa_{\phi_{\ell}}(v_{i})$.

### 2.3 The analysis

We are now ready to analyze the computation of $h_{\ell}$. We proceed by induction: assuming that the computed $\widehat{h}_{\ell-1}$ satisfies

$$
\widehat{h}_{\ell-1}=h_{\ell-1}\circ(\mathbf{1}+\Delta h_{\ell-1}),\quad|\Delta h_{\ell-1}|\leq\varepsilon_{\ell-1}^{h}\in\mathbb{R}^{n_{\ell-1}} \tag{2.9}
$$

for some error term $\Delta h_{\ell-1}$ bounded componentwise by $\varepsilon_{\ell-1}^{h}$, we seek to determine $\Delta h_{\ell}$ and its corresponding bound $\varepsilon_{\ell}^{h}$. Defining $v_{\ell}=W_{\ell}h_{\ell-1}$ and injecting (2.9) into (2.1), we obtain

$$
\widehat{h}_{\ell} =\phi_{\ell}\Big(\big(W_{\ell}\circ(\mathbf{1}+\Delta W_{\ell})\big)\big(h_{\ell-1}\circ(\mathbf{1}+\Delta h_{\ell-1})\big)\Big)\circ(\mathbf{1}+\Delta\phi_{\ell})
$$

$$
=\phi_{\ell}\Big(v_{\ell}+\big(W_{\ell}\circ\Delta W_{\ell}\big)h_{\ell-1}+W_{\ell}\big(h_{\ell-1}\circ\Delta h_{\ell-1}\big)+\big(W_{\ell}\circ\Delta W_{\ell}\big)\big(h_{\ell-1}\circ\Delta h_{\ell-1}\big)\Big)\circ(\mathbf{1}+\Delta\phi_{\ell})
$$

$$
=\phi_{\ell}\big(v_{\ell}\circ(\mathbf{1}+\Delta v_{\ell})\big)\circ(\mathbf{1}+\Delta\phi_{\ell}), \tag{2.10}
$$

with

$$
|\Delta v_{\ell}|\leq\Big(|(W_{\ell}\circ\Delta W_{\ell})h_{\ell-1}|+|W_{\ell}(h_{\ell-1}\circ\Delta h_{\ell-1})|+|(W_{\ell}\circ\Delta W_{\ell})(h_{\ell-1}\circ\Delta h_{\ell-1})|\Big)\oslash|v_{\ell}|. \tag{2.11}
$$

Using Lemmas 2.2 and 2.3 together with (2.1) and (2.9), we have

$$
|\Delta v_{\ell}|\leq(|W_{\ell}||h_{\ell-1}|)\circ\varepsilon_{\ell}^{W}\oslash|v_{\ell}|+\|\varepsilon^{h}_{\ell-1}\|_{\infty}(|W_{\ell}||h_{\ell-1}|)\oslash|v_{\ell}|+\|\varepsilon^{h}_{\ell-1}\|_{\infty}(|W_{\ell}||h_{\ell-1}|)\circ\varepsilon_{\ell}^{W}\oslash|v_{\ell}|. \tag{2.12}
$$

By (2.4) we have

$$
(|W_{\ell}||h_{\ell-1}|)\oslash|v_{\ell}|=\kappa_{W_{\ell},h_{\ell-1}}=:\kappa_{v_{\ell}}, \tag{2.13}
$$

where, for the sake of readability, we abbreviate $\kappa_{W_{\ell},h_{\ell-1}}$ as $\kappa_{v_{\ell}}$. We thus obtain

$$
|\Delta v_{\ell}| \leq\kappa_{v_{\ell}}\circ\big(\varepsilon_{\ell}^{W}+\|\varepsilon_{\ell-1}^{h}\|_{\infty}\mathbf{1}+\|\varepsilon_{\ell-1}^{h}\|_{\infty}\varepsilon_{\ell}^{W}\big)
$$

$$
=\kappa_{v_{\ell}}\circ\big(\varepsilon_{\ell}^{W}+\|\varepsilon_{\ell-1}^{h}\|_{\infty}(\mathbf{1}+\varepsilon_{\ell}^{W})\big). \tag{2.14}
$$

Using (2.6) in (2.10), we have

$$
\widehat{h}_{\ell} =\phi_{\ell}(v_{\ell})\circ(\mathbf{1}+\kappa_{\phi_{\ell}}(v_{\ell})\circ\pm\Delta v_{\ell})\circ(\mathbf{1}+\Delta\phi_{\ell})
$$

$$
=h_{\ell}\circ(\mathbf{1}+\kappa_{\phi_{\ell}}(v_{\ell})\circ\pm\Delta v_{\ell})\circ(\mathbf{1}+\Delta\phi_{\ell})
$$

$$
=h_{\ell}\circ(\mathbf{1}+\kappa_{\phi_{\ell}}(v_{\ell})\circ\pm\Delta v_{\ell}+\Delta\phi_{\ell}+\kappa_{\phi_{\ell}}(v_{\ell})\circ\pm\Delta v_{\ell}\circ\Delta\phi_{\ell})
$$

$$
=h_{\ell}\circ(\mathbf{1}+\Delta h_{\ell})
$$

with

$$
|\Delta h_{\ell}| \leq\kappa_{\phi_{\ell}}(v_{\ell})\circ|\Delta v_{\ell}|+|\Delta\phi_{\ell}|+\kappa_{\phi_{\ell}}(v_{\ell})\circ|\Delta v_{\ell}|\circ|\Delta\phi_{\ell}|
$$

$$
=\kappa_{\phi_{\ell}}(v_{\ell})\circ|\Delta v_{\ell}|\circ(\mathbf{1}+|\Delta\phi_{\ell}|)+|\Delta\phi_{\ell}| \tag{2.15}
$$

Combining (2.1) and (2.14) into (2.15), we finally obtain

$$
|\Delta h_{\ell}|\leq\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}\circ\big(\varepsilon_{\ell}^{W}+\|\varepsilon_{\ell-1}^{h}\|_{\infty}(\mathbf{1}+\varepsilon_{\ell}^{W})\big)\circ(\mathbf{1}+\varepsilon_{\ell}^{\phi})+\varepsilon_{\ell}^{\phi}=:\varepsilon_{\ell}^{h}. \tag{2.16}
$$

We summarize our analysis in the following theorem.

###### Theorem 2.4 .

_Let $h\_{\ell}=\phi\_{\ell}(W\_{\ell}h\_{\ell-1})$ be computed inexactly such that the computed $\widehat{h}*{\ell}$ satisfies Model 2.1 and assume that $\widehat{h}*{\ell-1}$ is computed with a relative error bounded by $\varepsilon\_{\ell-1}^{h}$ as defined in (2.9). Then, we have_

$$
\widehat{h}_{\ell}=h_{\ell}\circ(\mathbf{1}+\Delta h_{\ell}),\quad|\Delta h_{\ell}|\leq\varepsilon_{\ell}^{h},
$$

_where $\varepsilon\_{\ell}^{h}$ satisfies the recurrence relation_

$$
\varepsilon_{\ell}^{h}=\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}\circ\big(\varepsilon_{\ell}^{W}+\|\varepsilon_{\ell-1}^{h}\|_{\infty}(\mathbf{1}+\varepsilon_{\ell}^{W})\big)\circ(\mathbf{1}+\varepsilon_{\ell}^{\phi})+\varepsilon_{\ell}^{\phi},
$$

_where $\kappa\_{\phi\_{\ell}}$ satisties (2.6) and $\kappa\_{v\_{\ell}}$ is defined in (2.13)._

### 2.4 Interpretation of the analysis and consequences

We now explain why this analysis reveals important features of the behavior of the forward propagation under error perturbations, and motivates the use of mixed precision. Theorem 2.4 shows that, to first order, we have the recurrence

$$
\varepsilon_{\ell}^{h}=\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}\circ(\varepsilon_{\ell}^{W}+\|\varepsilon_{\ell-1}^{h}\|_{\infty}\mathbf{1})+\varepsilon_{\ell}^{\phi}. \tag{2.17}
$$

This means that at layer $\ell$, the previously accumulated error $\varepsilon_{\ell-1}^{h}$ undergoes a series of transformations due to the propagation process. First, we add the local backward error $\varepsilon_{\ell}^{W}$ accounting for the inexact matrix–vector product. Then, the combined error is scaled componentwise by the condition numbers $\kappa_{\phi_{\ell}}(v_{\ell})$ and $\kappa_{v_{\ell}}$, which quantify the sensitivity of the layer’s operations to input perturbations. This scaling reflects how the local structure of the layer amplifies the existing errors. Finally, we add the error $\varepsilon_{\ell}^{\phi}$ accounting for the inexact evaluation of the activation function.

We can derive from recurrence (2.17) a simpler scalar recurrence on $\|\varepsilon_{\ell}^{h}\|_{\infty}$:

$$
\|\varepsilon_{\ell}^{h}\|_{\infty}\leq\|\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}\circ\varepsilon_{\ell}^{W}\|_{\infty}+\|\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}\|_{\infty}\|\varepsilon_{\ell-1}^{h}\|_{\infty}+\|\varepsilon_{\ell}^{\phi}\|_{\infty}. \tag{2.18}
$$

This yields the following corollary.

###### Corollary 2.5 .

_For all $\ell=1,\dots,L$, let_

$$
\widehat{h}_{\ell}=h_{\ell}\circ(\mathbf{1}+\Delta h_{\ell}),\quad|\Delta h_{\ell}|\leq\varepsilon_{\ell}^{h},
$$

_and assume $\varepsilon\_{\ell}^{h}$ satisfies the recurrence relation (2.18). Then the computed final output of the network, $\widehat{h}\_{L}$, satisfies_

$$
\widehat{h}_{L}=h_{L}\circ(\mathbf{1}+\Delta h_{L}),\quad|\Delta h_{L}|\leq\varepsilon_{L}^{h},
$$

_with_

$$
\|\varepsilon_{L}^{h}\|_{\infty}\leq\sum_{\ell=1}^{L}\bigg[\Big(\prod_{k=\ell+1}^{L}\|\kappa_{\phi_{k}}(v_{k})\circ\kappa_{v_{k}}\|_{\infty}\Big)\Big(\|\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}\circ\varepsilon_{\ell}^{W}\|_{\infty}+\|\varepsilon_{\ell}^{\phi}\|_{\infty}\Big)\bigg]. \tag{2.19}
$$

###### Proof.

The proof is by induction on $L$. For $L=1$, using (2.18) gives

$$
\|\varepsilon_{1}^{h}\|_{\infty}\leq\|\kappa_{\phi_{1}}(v_{1})\circ\kappa_{v_{1}}\circ\varepsilon_{1}^{W}\|_{\infty}+\|\kappa_{\phi_{1}}(v_{1})\circ\kappa_{v_{1}}\|_{\infty}\|\varepsilon_{0}^{h}\|_{\infty}+\|\varepsilon_{1}^{\phi}\|_{\infty}.
$$

Since $\widehat{h}_{0}=h_{0}$, $\varepsilon_{0}^{h}$ is zero and (2.19) holds for $L=1$. For the inductive step, assume that (2.19) is true for $L-1$. By (2.18) we have

$$
\|\varepsilon_{L}^{h}\|_{\infty}\leq\|\kappa_{\phi_{L}}(v_{L})\circ\kappa_{v_{L}}\circ\varepsilon_{L}^{W}\|_{\infty}+\|\kappa_{\phi_{L}}(v_{L})\circ\kappa_{v_{L}}\|_{\infty}\|\varepsilon_{L-1}^{h}\|_{\infty}+\|\varepsilon_{L}^{\phi}\|_{\infty}
$$

and by the inductive assumption we thus obtain

$$
\|\varepsilon_{L}^{h}\|_{\infty} \leq\|\kappa_{\phi_{L}}(v_{L})\circ\kappa_{v_{L}}\circ\varepsilon_{L}^{W}\|_{\infty}+\|\varepsilon_{L}^{\phi}\|_{\infty}
$$

$$
\qquad+\|\kappa_{\phi_{L}}(v_{L})\circ\kappa_{v_{L}}\|_{\infty}\sum_{\ell=1}^{L-1}\bigg[\Big(\prod_{k=\ell+1}^{L-1}\|\kappa_{\phi_{k}}(v_{k})\circ\kappa_{v_{k}}\|_{\infty}\Big)\Big(\|\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}\circ\varepsilon_{\ell}^{W}\|_{\infty}+\|\varepsilon_{\ell}^{\phi}\|_{\infty}\Big)\bigg]
$$

$$
=\|\kappa_{\phi_{L}}(v_{L})\circ\kappa_{v_{L}}\circ\varepsilon_{L}^{W}\|_{\infty}+\|\varepsilon_{L}^{\phi}\|_{\infty}
$$

$$
\qquad+\sum_{\ell=1}^{L-1}\bigg[\Big(\prod_{k=\ell+1}^{L}\|\kappa_{\phi_{k}}(v_{k})\circ\kappa_{v_{k}}\|_{\infty}\Big)\Big(\|\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}\circ\varepsilon_{\ell}^{W}\|_{\infty}+\|\varepsilon_{\ell}^{\phi}\|_{\infty}\Big)\bigg]
$$

$$
=\sum_{\ell=1}^{L}\bigg[\Big(\prod_{k=\ell+1}^{L}\|\kappa_{\phi_{k}}(v_{k})\circ\kappa_{v_{k}}\|_{\infty}\Big)\Big(\|\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}\circ\varepsilon_{\ell}^{W}\|_{\infty}+\|\varepsilon_{\ell}^{\phi}\|_{\infty}\Big)\bigg].\qed
$$

Minimizing the error bound $\|\varepsilon_{L}^{h}\|_{\infty}$ on the final output of the network thus amounts to minimizing each of the error terms in sum (2.19). Assuming that the input $x$ and the weights of the network $W_{\ell}$ are fixed, the only quantities under our control in this expression are $\varepsilon_{\ell}^{W}$ and $\varepsilon_{\ell}^{\phi}$, that is, the precision at which we evaluate the matrix–vector products and the activation functions. We are interested in using the lowest possible precisions while still achieving an error under a given accuracy target: $\|\varepsilon_{L}^{h}\|_{\infty}\leq\varepsilon$. To do so, it seems sensible to equilibrate as much as possible the errors on each of the terms in (2.19), that is,

$$
\Big(\prod_{k=\ell+1}^{L}\|\kappa_{\phi_{k}}(v_{k})\circ\kappa_{v_{k}}\|_{\infty}\Big)\Big(\|\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}\circ\varepsilon_{\ell}^{W}\|_{\infty}+\|\varepsilon_{\ell}^{\phi}\|_{\infty}\Big)\leq\varepsilon/L. \tag{2.20}
$$

Equation (2.20) shows that the errors incurred at layer $\ell$ are multiplied by the condition numbers of all the sucessive layers, $\prod_{k=\ell+1}^{L}\|\kappa_{\phi_{k}}(v_{k})\circ\kappa_{v_{k}}\|_{\infty}$. In principle, this quantity may vary across layers (in fact, it decreases monotonically as $\ell$ increases). However, because the errors are taken in infinity norm, only the maximum error components of subsequent layers play a role: the potential variations across components are smudged together. Since this term is moreover not easy to compute or estimate in practice, we decide to ignore it and rather consider the following criterion:

$$
\|\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}\circ\varepsilon_{\ell}^{W}\|_{\infty}+\|\varepsilon_{\ell}^{\phi}\|_{\infty}\leq\varepsilon/L. \tag{2.21}
$$

From this, we can immediately notice that the errors $\varepsilon_{\ell}^{\phi}$ from the activation functions appear in the infinity norm. This suggests that it may be meaningless to vary the precision of the activations between different components, because only the maximum error component from the previous layer is propagated; thus we may as well compute all the components in the same precision.

On the other hand, $\varepsilon_{\ell}^{W}$ is multiplied componentwise by the condition number

$$
\kappa_{\ell}:=\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}, \tag{2.22}
$$

so we should try to balance each component of ${\kappa_{\ell}\circ\varepsilon_{\ell}^{W}}$ to minimize their maximum. Therefore, we should choose the precision of the inner product with the $i$th row of $W_{\ell}$ to be inversely proportional to the $i$th component of $\kappa_{\ell}$. This represents a good opportunity to introduce mixed precision in the forward pass: we expect the components of $\kappa_{\ell}$ to have a large dynamic range. Indeed, for typical activation functions such as ReLU or $\tanh$, Figure 2.1 shows that $\kappa_{\phi_{\ell}}\leq 1$, and some of its components may be much smaller than 1, meaning that some inner products can be computed in very low precision, while still maintaining a high accuracy on the overall computation.

In the next section we develop a mixed precision algorithm based on this reasoning.

Figure 2.1: Condition number $\kappa_{\phi}(x)=\frac{|\phi^{\prime}(x)x|}{|\phi(x)|}$ for $\phi(x)=\text{ReLU}(x)$ (left) and $\phi(x)=\tanh(x)$ (right).

## 3 A mixed precision algorithm for NN inference

In this section, we show how to exploit the analysis presented in the previous section to introduce mixed precision in the feedforward pass of neural networks. We assume to have a trained network with given floating-point weights $W_{\ell}$, $\ell=1,\dots,L$ stored in precision $u_{\mathrm{low}}$, and we seek to exploit mixed precision in the computation of the output of the network for a given input $x$.

### 3.1 Main principle

As discussed in the previous section, the errors at layer $\ell$ are proportional to the product $\kappa_{\ell}\circ\varepsilon_{\ell}^{W}$ (see (2.21)) and our objective is to balance each component so as to minimize the maximum $\|\kappa_{\ell}\circ\varepsilon_{\ell}^{W}\|_{\infty}$. Ideally, if the condition numbers $\kappa_{\ell}$ were readily available, the precisions of each inner product would simply be chosen such that $(\varepsilon_{\ell}^{W})_{i}\leq\varepsilon/(\kappa_{\ell})_{i}$, for a given target accuracy $\varepsilon>0$; this choice would indeed yield $\|\kappa_{\ell}\circ\varepsilon_{\ell}^{W}\|_{\infty}\leq\varepsilon$. This shows that the precision used to compute each component of the $\ell$th layer should be chosen to be inversely proportional to the corresponding component of the condition number $\kappa_{\ell}$. Let us consider the use of two precisions, with unit roundoffs $u_{\mathrm{high}}<u_{\mathrm{low}}$. Then for large components of $\kappa_{\ell}$ we should be careful in using the high precision $u_{\mathrm{high}}$, whereas for small components, the errors incurred will be damped and so we can safely use the lower precision $u_{\mathrm{low}}$ without impacting the accuracy of the output. Concretely, we can introduce a tolerance $\tau>0$ which controls the precision switch criterion: if $(\kappa_{\ell})_{i}\leq\tau$ we use precision $u_{\mathrm{low}}$, otherwise we use precision $u_{\mathrm{high}}$. In particular, if the inner product between the $i$th row of $W_{\ell}$ and $h_{\ell-1}$ is implemented in floating-point arithmetic with a unit roundoff $u_{i}$ (equal to either $u_{\mathrm{low}}$ or $u_{\mathrm{high}}$), rounding error analysis [22] shows that $(\varepsilon^{W}_{\ell})_{i}=n_{\ell-1}u_{i}$. Thus, in order for $\|\kappa_{\ell}\circ\varepsilon_{\ell}^{W}\|_{\infty}\leq\varepsilon$ to hold, we should set the tolerance as $\tau=\varepsilon/(n_{\ell-1}u_{\mathrm{low}})$.

### 3.2 From a theoretical to a practical criterion: estimating $\kappa_{\ell}$

Figure 3.1: Comparison of the condition numbers $\kappa_{\ell}=\kappa_{\phi}\circ\kappa_{v_{\ell}}$ depending on whether they are computed in fp32 or in fp8, for a 3-layer network trained on the MNIST dataset with ReLU (left) and $\tanh$ (right) activations. The values are sorted with respect to the fp32 condition numbers.

Figure 3.2: Distribution of the components of the numerator $|W_{\ell}||h_{\ell-1}|$ (left) and of the denominator $|W_{\ell}h_{\ell-1}|$ (right) of $\kappa_{v_{\ell}}$ computed in fp8, for a three-layer network trained on the MNIST dataset with ReLU (top) and $\tanh$ (bottom) activations.

While the principle behind this strategy would be mathematically ideal, unfortunately, since we do not know the values of $\kappa_{\ell}$, it cannot be implemented as it is in practice. Indeed, it is worth recalling that $\kappa_{\ell}=\kappa_{\phi_{\ell}}(v_{\ell})\circ\kappa_{v_{\ell}}$ depends on $v_{\ell}=W_{\ell}h_{\ell-1}$; therefore, computing $\kappa_{\ell}$ and thus $v_{\ell}$ in high precision would defeat the purpose of using mixed precision, since $v_{\ell}$ is precisely the result of the matrix–vector product that we aim to accelerate. Moreover, for any layer $\ell$, $v_{\ell}$ depends in particular on $h_{0}=x$, the input of the network, so the precision choices depend on the input and cannot be reused across different inputs.

In order to obtain a practical algorithm, we introduce some approximations. The key observation is that we do not need a very accurate computation of $\kappa_{\ell}$: estimating its order of magnitude is sufficient to decide which precision to use. Therefore, this suggests the following idea: for each layer, compute first $v_{\ell}$ in precision $u_{\mathrm{low}}$, that is, perform the entire matrix–vector product in low precision. Then, use this approximate $v_{\ell}$ to compute an estimated $\kappa_{\ell}$ and check the criterion for each component $(\kappa_{\ell})_{i}$: if $(\kappa_{\ell})_{i}\leq\tau$, the component $(v_{\ell})_{i}$ computed in low precision can be kept, whereas if $(\kappa_{\ell})_{i}>\tau$, $(v_{\ell})_{i}$ should be recomputed in high precision $u_{\mathrm{high}}$. This approach will therefore work best in situations where most components can be computed in low precision, and high precision is only needed to recompute a few of the most sensitive components. Indeed, if the criterion leads to too many components needing to be recomputed, this mixed precision approach may end up being more expensive than simply computing everything in high precision from the start.

To assess whether computing $\kappa_{\ell}$ in low precision is a reasonable approximation in practice, we compare in Figure 3.1 the values of the condition numbers computed in fp32 (red) with the corresponding values computed in fp8 (blue). We use a three-layer perceptron network trained on the MNIST dataset for the ReLU (left plot) and $\tanh$ (right plot) activation functions. The figure shows that the values computed in fp8 follow the same trend as those computed in fp32, thus providing a reasonable estimate of its order of magnitude. In particular, for the ReLU function, the vast majority of the zero values (corresponding to negative components of $v_{\ell}$) in fp32 are correctly identified as zeros in fp8 also. There are a few outliers, in both directions: some fp32 zeros become nonzeros in fp8 (top left blue outliers), and may be needlessly recomputed; conversely, some fp32 nonzeros become zeros in fp8 (bottom right blue outliers), and will be kept in low precision even though they should be recomputed. These outliers represent a very small percentage of the components and we may expect them not to have a significant impact on the inference accuracy. Therefore, in the sequel, we use the low precision $u_{\mathrm{low}}$ to compute the condition numbers $\kappa_{\ell}$.

Having computed a low precision $v_{\ell}$, estimating $\kappa_{\phi}(v_{\ell})$ is straightforward: it suffices to compute $\kappa_{\phi}(v_{\ell})=|v_{\ell}\circ\phi_{\ell}^{\prime}(v_{\ell})\oslash\phi_{\ell}(v_{\ell})|$ in precision $u_{\mathrm{low}}$. Note that this formula involves computing $h_{\ell}=\phi_{\ell}(v_{\ell})$ in precision $u_{\mathrm{low}}$; the output $h_{\ell}$ of the $\ell$th layer in low precision is thus computed for free as part of this estimation; only the components of $h_{\ell}$ needing a higher precision will need to be recomputed. Unfortunately, estimating $\kappa_{v_{\ell}}=(|W_{\ell}||h_{\ell-1}|)\oslash|W_{\ell}h_{\ell-1}|$ is still too expensive, because of the expensive computation required by the numerator. Indeed, computing this numerator for all $\ell$ would cost the same as a full forward pass, since we need to compute the matrix–vector products $|W_{\ell}||h_{\ell-1}|$ for all layers. We can however avoid this computation, thanks to the key observation that the variations in magnitude of $\kappa_{v_{\ell}}$ are mostly due to variations of the denominator. In particular, large condition numbers are typically due to cancellation happening in the denominator, but not in the numerator. A common example is if the matrix is (approximately) Gaussian, in which case the numerator is tightly concentrated around $n_{\ell-1}/2$ with high probability, whereas the denominator can vary between zero and a multiple of $\sqrt{n_{\ell-1}}$, and can be arbitrarily close to zero with significant probability [19]. We illustrate this in Figure 3.2, which reports the distribution of the numerator and the denominator in $\kappa_{v_{\ell}}$ for a three-layer network trained on MNIST. For both the ReLU (top) and the $\tanh$ (bottom) functions, the denominator (right) has a much larger dynamic range than the numerator (left). As a consequence, it seems reasonable to approximate the numerator by a fixed constant $c$.

Figure 3.3 confirms that the approximation $\kappa_{v_{\ell}}\approx\kappa_{v_{\ell}}^{\prime}:=c\mathbf{1}\oslash|v_{\ell}|$ is reasonable. Note that there is no need to tune this constant $c$, because it can be directly integrated in the criterion based on $\tau$: checking whether $c\kappa_{\phi_{\ell}}(v_{\ell})\oslash|W_{\ell}h_{\ell-1}|\leq\tau$ is equivalent to checking whether $\kappa_{\phi_{\ell}}(v_{\ell})\oslash|W_{\ell}h_{\ell-1}|\leq\tau^{\prime}$ with $\tau^{\prime}=\tau/c$. Thus the tolerance $\tau$ is the only hyperparameter that needs tuning.

Figure 3.3: Comparison of the condition number $\kappa_{\ell}=\kappa_{\phi}(v_{\ell})\circ\kappa_{v_{\ell}}$ and its proposed approximation $\kappa_{\ell}^{\prime}=\kappa_{\phi}\circ\frac{c}{|W_{\ell}h_{\ell-1}|}$ (with $c=3$), both computed in fp8, for a three-layer network trained on the MNIST dataset with ReLU (left) and $\tanh$ (right) activations.

### 3.3 The algorithm

The successive approximations introduced above lead to a practical criterion for a mixed precision inference evaluation strategy. We summarize the proposed approach in Algorithm 3.1.

**Algorithm 3.1** Neural network inference with mixed precision accumulation

1: $W_{1},\dots,W_{L}$, the weight matrices; $h_{0}=x$, the input vector; $\tau$, a tolerance controlling the precision choice; $u_{\mathrm{low}},u_{\mathrm{high}}$, the precisions.

2: $h_{L}$, the output of the network.

3: **for** $\ell=1,\dots,L$ **do**

4:    Compute $v_{\ell}=W_{\ell}h_{\ell-1}$ in precision $u_{\mathrm{low}}$.

5:   Compute $h_{\ell}=\phi_{\ell}(v_{\ell})$ in precision $u_{\mathrm{low}}$.

6:   Compute $\kappa_{\phi_{\ell}}(v_{\ell})=|v_{\ell}\circ\phi_{\ell}^{\prime}(v_{\ell})|\oslash|\phi_{\ell}(v_{\ell})|$ in precision $u_{\mathrm{low}}$.

7:    Compute $\kappa_{\ell}=\kappa_{\phi_{\ell}}\oslash|v_{\ell}|$ in precision $u_{\mathrm{low}}$.

8: **for** every component $(\kappa_{\ell})_{i}$ **do**

9: **if** $(\kappa_{\ell})_{i}>\tau$ **then**

10:       Recompute $(v_{\ell})_{i}=(W_{\ell}h_{\ell-1})_{i}$ in precision $u_{\mathrm{high}}$.

11:       Recompute $(h_{\ell})_{i}=\phi_{\ell}((v_{\ell})_{i})$ in precision $u_{\mathrm{high}}$.

12:       Requantize $(h_{\ell})_{i}$ back to precision $u_{\mathrm{low}}$.

13: **end** **if**

14: **end** **for**

15: **end** **for**

As mentioned previously, in order for the algorithm to be efficient, the percentage of components that need to be recomputed in high precision must be small. We now quantify this statement more precisely by using the following cost model. We only consider the cost of the matrix–vector products $W_{\ell}h_{\ell-1}$. These require $O(n_{\ell}n_{\ell-1})$ floating-point operations, whereas the remaining steps of the algorithm (which essentially consist of the evaluation of the activation functions and the estimation of the condition numbers) only require $O(n_{\ell})$ operations/function evaluations. Therefore for large-scale networks we may reasonably assume that the cost of the matrix–vector products will dominate—note that this specifically assumes multilayer perceptron networks; see section 5 for a discussion on the extension to convolutional networks.

Let us thus focus on the matrix–vector products. Let $c_{\mathrm{low}}$ be the cost of performing all the matrix–vector products (across all layers) in uniform precision $u_{\mathrm{low}}$, and let $c_{\mathrm{high}}$ be the corresponding cost when using uniform precision $u_{\mathrm{high}}$ instead. Let $\rho\in[0,1]$ be the fraction of components—and thus of inner products—that need to be recomputed in precision $u_{\mathrm{high}}$. Then the cost of the mixed precision Algorithm 3.1 is

$$
c_{\mathrm{mixed}}=c_{\mathrm{low}}+\rho c_{\mathrm{high}}=\left(\frac{c_{\mathrm{low}}}{c_{\mathrm{high}}}+\rho\right)c_{\mathrm{high}}. \tag{3.1}
$$

It is thus important to note that while we naturally have $c_{\mathrm{low}}\leq c_{\mathrm{mixed}}$, we cannot guarantee in general that $c_{\mathrm{mixed}}\leq c_{\mathrm{high}}$: for this to hold, we must have the condition $c_{\mathrm{low}}/c_{\mathrm{high}}+\rho<1$. In other words, the mixed precision cost will be less than the high precision one if the costs ratio between the low and high precision is sufficiently small, and the fraction of components that need to be recomputed in high precision is also sufficiently small.

###### Remark 3.1 .

_Algorithm 3.1 can easily be extended to use more than two precisions. Indeed, given a list of precisions with unit roundoffs $u\_{1}>\ldots>u\_{p}$, we can first compute $h\_{\ell}$ in precision $u\_{1}$ and check the components of $\kappa\_{\ell}$ against a list of tolerances $\tau\_{1}<\ldots<\tau\_{p-1}<\tau\_{p}:=\infty$. Components $(\kappa\_{\ell})*{i}\in(\tau*{j},\tau\_{j+1}]$ are then recomputed in precision $u\_{j}$, for $j=1\colon p-1$. The cost model (3.1) then becomes_

$$
c_{\mathrm{mixed}}=c_{1}+\sum_{j=2}^{p}\rho_{j}c_{j},
$$

_where $c\_{j}$ is the cost of computing an MMA in precision $u\_{j}$ and $\rho\_{j}$ is the fraction of components that are recomputed in precision $u\_{j}$._

###### Remark 3.2 .

_Line 12 of Algorithm 3.1 assumes the weights are quantized in precision $u\_{\mathrm{low}}$. However, in principle, the quantization precision can be chosen independently of the two accumulation precisions; the quantized weights can even be in mixed precision. Note that Algorithm 3.1 does not require a copy of the weights in different precisions; only the quantized weights are needed._

## 4 Numerical experiments

In this section we experimentally assess the potential of the mixed precision strategy introduced in Algorithm 3.1.

##### Experimental setting and description of the figures.

We consider multilayer perceptron networks [27] with 3, 5, or 8 layers (including both the hidden and input/output layers), with either ReLU or $\tanh$ activation functions. The weight matrices for an $L$-layer network have dimensions $784\times 784$ for the first $L-2$ layers, $128\times 784$ for layer $L-1$, and $10\times 128$ for layer $L$.

Our experiments use floating-point arithmetic, with two different formats: the fp8-E4M3 format [26], an 8-bit format with 4 bits dedicated to the exponent and 3 bits to the mantissa, and the IEEE 754 fp16 format [21], a 16-bit format with 5 bits dedicated to the exponent and 10 bits to the mantissa. Hereinafter, we denote these two formats simply as fp8 and fp16, respectively. We leverage the `mptorch` [32] Python library to faithfully simulate reduced precision computations in fp8.

For all experiments, the neural networks considered are pre-trained on the MNIST and Fashion MNIST datasets using IEEE 754 fp32 (single precision) arithmetic and a quantization-aware training approach [28, sect. 4] where the weights are quantized to the target fp8 format.

We consider and compare three accumulation strategies in performing feed-forward computation on the chosen networks: two uniform precision variants, which use the same accumulation precision (either fp8 or fp16) across all components, and our mixed precision variant (Algorithm 3.1), which uses fp8 as the low precision $u_{\mathrm{low}}$ and fp16 as the high precision $u_{\mathrm{high}}$.

On most hardware, we can expect fp8 arithmetic to be twice as fast as fp16 arithmetic. Thus, in our cost model, we assume $c_{\mathrm{low}}/c_{\mathrm{high}}=0.5$. Then (3.1) yields

$$
c_{\mathrm{mixed}}=(0.5+\rho)c_{\mathrm{high}}, \tag{4.1}
$$

where $\rho\in[0,1]$ is the fraction of inner products that must be recomputed in fp16. Based on (4.1) we can expect that if $\rho<0.5$, the cost of the mixed precision fp8/fp16 method will be lower than that of the uniform fp16 one. For each network type and each precision configuration variant, we perform inference on 10,000 different test inputs and report the resulting test accuracy (that is, the percentage of inputs correctly classified).

The results are presented in Figure 4.1 for ReLU activation functions and in Figure 4.2 for $\tanh$. In each figure, the top, middle, and bottom plots correspond to networks with 3, 5, and 8 layers, respectively. The left and right plots correspond to the MNIST and Fashion MNIST datasets, respectively. Each individual plot shows the test accuracy on the $x$-axis and the fraction $\rho$ of inner products (re)computed in fp16 on the $y$-axis, for each of the three precision configurations: uniform fp8 (a single triangle marker, always found at $y=0$), uniform fp16 (a single star marker, always found at $y=1$), and the mixed precision Algorithm 3.1 with various values for the tolerance $\tau$ (blue line).

The figures show that different precision configurations achieve different cost–accuracy tradeoffs. Without surprise, the uniform fp16 variant is always more accurate than the fp8 one. As for the mixed precision variant, we see that decreasing the tolerance $\tau$ increases the accuracy but also increases the fraction of inner products that need to be recomputed in fp16. Based on the cost model (4.1), we also plot a dashed line at $\rho=0.5$, the maximum value for which the cost of the mixed precision algorithm remains less than the uniform fp16 one. Hence blue points below that dashed line are potentially of interest.

##### Discussion of the results when using ReLU activation functions.

The results of these experiments are reported in Figure 4.1. For the ReLU function for any choice of the tolerance $\tau$, only a tiny fraction of the inner products need to be recomputed in fp16. This is due to the fact that $\kappa_{\phi}(x)=0$ if $x<0$, meaning that any inner product whose result is negative will systematically be kept in low precision regardless of $\tau$. As it turns out, the percentage of negative inner products, and thus of zero condition numbers, is extremely large. Table 4.1 summarizes these percentages (averaged over all inputs) for the different types of networks; they are very large regardless of the dataset or of the number of layers, exceeding 75% in all cases. This explains why, in the left plots, the blue points corresponding to the mixed precision configuration never exceed a fraction of $\rho=0.25$ inner products recomputed in fp16. Thus, we are far below the $\rho=0.5$ limit and we can expect the mixed precision variant to be significantly faster than the uniform fp16 one.

(a)

(b)

(c)

Figure 4.1: Cost–accuracy tradeoff achieved by different precision configurations on the MNIST (left) and Fashion MNIST (right) datasets, for multilayer perceptron networks with 3 (top), 5 (middle), or 8 (bottom) layers, using ReLU activations. The $x$-axis plots the test accuracy of the inference on the $10,000$ samples of the dataset; the $y$-axis plots the fraction $\rho$ of inner products (re)computed in fp16. For the mixed precision configuration (Algorithm 3.1), each point corresponds to a different value of the tolerance $\tau$ as indicated.

Table 4.1: Average percentage of zero values in the condition number of ReLU activations for multilayer perceptron networks with 3, 5, or 8 layers trained on the MNIST and Fashion MNIST datasets, using fp8 arithmetic.

| Multilayer Perceptron Configuration | MNIST  | Fashion MNIST |
| ----------------------------------- | ------ | ------------- |
| $3$ layers                          | $84\%$ | $90\%$        |
| $5$ layers                          | $80\%$ | $85\%$        |
| $8$ layers                          | $77\%$ | $80\%$        |

Despite the large number of operations performed in fp8, the mixed precision variant always achieves a better accuracy than the uniform fp8 variant. More importantly, for a sufficiently small tolerance $\tau$, its accuracy matches that of the uniform fp16 variant. Thus, the mixed precision variant is _faster yet equally as accurate_ as the uniform fp16 variant. It is interesting to note that as we increase $\tau$, the fraction $\rho$ of inner products needing to be recomputed in fp16 does slightly decrease, from roughly 0.2 to 0.1. Since for ReLU $\kappa_{\phi_{\ell}}$ is either 0 or 1, this behavior is explained by the variations in the components of $\kappa_{v_{\ell}}$. Specifically, for very small values of $\tau$, components with $\kappa_{\phi_{\ell}}=1$ will always be recomputed in fp16. As we increase $\tau$, some of these components may be kept in fp8 if $\kappa_{v_{\ell}}$ is small enough, further reducing the fraction of fp16 computations. However, the figure shows that the test accuracy quickly degrades when doing so, for a cost reduction that is not that significant. Therefore, these experiments suggest that for ReLU activations, a good rule of thumb is to recompute in fp16 all positive inner products (for which $\kappa_{\phi_{\ell}}=1$).

All these observations hold consistently for all the tested networks, even as we increase the number of layers, both for the MNIST and Fashion MNIST datasets.

##### Discussion of the results when using tanh activation functions.

For the $\tanh$ function, the situation is quite different, as shown in Figure 4.2. The fraction $\rho$ of inner products needing to be recomputed in fp16 quickly increases as $\tau$ decreases, so that not all mixed precision configurations are interesting. Indeed, in view of (4.1), all choices of $\tau$ that demand to recompute more than $\rho=0.5$ of the inner products (blue points above the dashed line) should be discarded, since they are more expensive than the uniform fp16 variant, and yet achieve a lower test accuracy as shown in the figure. However, some choices of $\tau$ still provide an interesting compromise between accuracy and cost. The largest values of $\tau$ (for example, $\tau=5$) often still allow for a slight improvement of the accuracy with respect to uniform fp8, which comes almost for free since $\rho\approx 0.9$ in these cases. Alternatively, more intermediate values of $\tau$ (for example, $\tau=1$) can achieve much more significant accuracy improvements (without, however, reaching the same accuracy as fp16), for a cost that is in between that of the uniform fp8 and fp16 variants (for example, $\rho\approx 0.3$, which corresponds to a $20\%$ cost reduction with respect to uniform fp16 in view of (4.1)).

Overall, these experimental results support the conclusions of our analysis, confirming that it is indeed meaningful to compute different components of the layers in different precisions, and highlight the potential of the proposed Algorithm 3.1 to improve the cost–accuracy tradeoff, particularly in the case of ReLU activations.

(a)

(b)

(c)

Figure 4.2: Same as Figure 4.1 but with $\tanh$ activations.

## 5 Conclusion: discussion, limitations, and perspectives

We have considered the problem of using mixed precision accumulation in the matrix–multiply accumulate operations for neural network inference. In order to do so, we investigated the propagation of errors in the inference, based on a generic error model that applies in particular to floating-point arithmetic. Specifically, we have carried out a componentwise forward error analysis, whose main conclusion is reported in Theorem 2.4. This key result shows that the errors incurred in each inner product of each layer are proportional to the condition number of the inner product and to the condition number of the activation functions. Therefore our analysis suggests (see Corollary 2.5) to choose the precision of each inner product to be inversely proportional to this product of condition numbers.

We have leveraged this insight by developing an inference algorithm with mixed precision accumulation. We introduced some approximations in order to cheaply estimate the condition numbers, leading to the practical approach outlined in Algorithm 3.1 and illustrated in Figure 1.1. We have experimentally validated the soundness and potential of this approach on multilayer perceptrons networks with ReLU and $\tanh$ activations. Our experimental results show indeed that the proposed mixed precision approach can significantly improve the cost–accuracy tradeoff: in most cases, it is more accurate than the low precision baseline (fp8 in our tests) and less expensive than the high precision baseline (fp16 in our tests).

Despite these promising preliminary results, our approach does present some limitations that could be the object of future work.

- •

Like most traditional rounding error analyses, our analysis assumes the absence of overflow and underflow, that is, focuses on the effect of rounding errors only. However, this assumption may not be satisfied for some deep learning formats with very narrow range. Fortunately, the recent analysis of Mary and Mikaitis [25] for matrix multiplication provides some reassuring guarantees: provided that suitable scaling is used, overflow can be prevented and the effect of underflow can be made smaller than that of rounding errors.

- •

It is worth recalling that Algorithm 3.1 is the result of several simplifications described in Section 3.2. While we have experimentally observed these simplifications to be reasonable, this is only an empirical statement.

- •

Another limitation of Algorithm 3.1 is that its effectiveness depends on the choice of the parameter $\tau$: a too large value may lead to results of quality no better than the low precision baseline, while a too small value may lead to a higher cost than the high precision baseline. That being said, the choice of $\tau$ seems to be mostly dependent on the choice of the activation function, rather than on the dataset or on the neural network architecture. For example, with ReLU activations (Figure 4.1), $\tau=0.1$ provides satisfactory results across all experiments.

- •

An important question left for future work is the high performance implementation of Algorithm 3.1. The aim of our experiments has merely been to validate the principle of the algorithm and its theoretical potential under a certain cost model; our experiments use simulated lower precisions and so cannot assess to what extent this potential can be effectively translated in practice. That being said, we believe there is significant hope for the algorithm to be efficient, since its use of mixed precision is focused on the linear algebra part of the computation, for which efficient mixed precision implementations have been widely achieved [20].

Finally, this work could be extended in a number of ways, giving rise to several interesting perspectives:

- •

The analysis is general enough to cover various network architectures. We have focused our experiments on the multilayer perceptron one, but the approach could be adapted to convolutional networks. However, an analysis taking into account the specific structure of such networks should lead to sharper bounds.

- •

The extension to transformers [34] is also natural. A first error analysis has been carried out by Budzinskiy et al. [5], but further investigation is required, in particular, concerning mixed precision opportunities. Indeed, transformers involve the softmax function, which amplifies variations in magnitude in the data—the mixed precision approach developed here might thus be applicable.

- •

Algorithm 3.1 is dynamic in the sense that we first compute all inner products in low precision and then dynamically decide at runtime which ones to recompute in high precision based on their estimated condition number. While this approach is robust, the recompute overhead cost makes it practical only if a small fraction of inner products needs to be (re)computed in high precision. This overhead cost could be removed by instead statically deciding which inner products to compute a priori in high precision—regardless of the input. Naturally, this requires “learning” the precision configuration on a representative set of input vectors. This static strategy may achieve better performance–accuracy tradeoffs than the dynamic strategy proposed here and may be easier to implement efficiently. Moreover, using a static precision configuration would allow for exploiting mixed precision not just for the accumulation, but for the quantization too.

- •

Finally, another meaningful direction for future research would be the extension of our approach for online mixed-precision training.

## Acknowledgments

This work was partially supported by the InterFLOP (ANR-20-CE46-0009), MixHPC (ANR-23-CE46-0005-01), NumPEx ExaMA (ANR-22-EXNU-0002), MEPHISTO (ANR-24-CE23-7039-01), FPT-4 (ANR-24-CE46-7572), and HOLIGRAIL (ANR-23-PEIA-0010) projects of the French National Agency for Research (ANR).

## References

[1] _CUDA PTX ISA_. NVIDIA, May 2024. Release 8.5.
[2] T. Beuzeville, A. Buttari, S. Gratton, and T. Mary. Deterministic and probabilistic backward error analysis of neural networks in floating-point arithmetic. HAL EPrint hal-04663142; to appear in _IMA J. Numer. Anal._.
[3] P. Blanchard, N. J. Higham, F. Lopez, T. Mary, and S. Pranesh. Mixed precision block fused multiply-add: Error analysis and application to GPU tensor cores. _SIAM J. Sci. Comput._, 42(3):C124–C141, 2020.
[4] P. Blanchard, N. J. Higham, and T. Mary. A class of fast and accurate summation algorithms. _SIAM J. Sci. Comput._, 42(3):A1541–1557, 2020.
[5] S. Budzinskiy, W. Fang, L. Zeng, and P. Petersen. Numerical error analysis of large language models, 2025. arXiv:2503.10251.
[6] I. Colbert, F. Grob, G. Franco, J. Zhang, and R. Saab. Accumulator-aware post-training quantization. _arXiv preprint arXiv:2409.17092_, 2024.
[7] I. Colbert, A. Pappalardo, and J. Petri-Koenig. Quantized neural networks for low-precision accumulation with guaranteed overflow avoidance. _arXiv preprint arXiv:2301.13376_, 2023.
[8] M. P. Connolly, N. J. Higham, and T. Mary. Stochastic rounding and its probabilistic backward error analysis. _SIAM J. Sci. Comput._, 43(1):A566–A585, 2021.
[9] M. Croci, M. Fasi, N. J. Higham, T. Mary, and M. Mikaitis. Stochastic rounding: Implementation, error analysis and applications. _Roy. Soc. Open Sci._, 9(3):1–25, 2022.
[10] B. De Bruin, Z. Zivkovic, and H. Corporaal. Quantization of deep neural networks for accumulator-constrained processors. _Microprocessors and microsystems_, 72:102872, 2020.
[11] Z. Dong, Z. Yao, D. Arfeen, A. Gholami, M. W. Mahoney, and K. Keutzer. HAWQ-v2: Hessian aware trace-weighted quantization of neural networks. _Advances in neural information processing systems_, 33:18518–18529, 2020.
[12] Z. Dong, Z. Yao, A. Gholami, M. W. Mahoney, and K. Keutzer. HAWQ: Hessian aware quantization of neural networks with mixed-precision. In _Proceedings of the IEEE/CVF International Conference on Computer Vision_, 2019, pages 293–302.
[13] E.-M. El Arar, M. Fasi, S.-I. Filip, and M. Mikaitis. Probabilistic error analysis of limited-precision stochastic rounding. _SIAM Journal on Scientific Computing_, 47(5):B1227–B1249, 2025.
[14] E.-M. El Arar, D. Sohier, P. de Oliveira Castro, and E. Petit. The positive effects of stochastic rounding in numerical algorithms. In _2022 IEEE 29th Symposium on Computer Arithmetic (ARITH)_, 2022, pages 58–65.
[15] A. Gholami, S. Kim, Z. Dong, Z. Yao, M. W. Mahoney, and K. Keutzer. A survey of quantization methods for efficient neural network inference. In _Low-power computer vision_, Chapman and Hall/CRC, 2022, pages 291–326.
[16] C. Gong, Z. Jiang, D. Wang, Y. Lin, Q. Liu, and D. Z. Pan. Mixed precision neural architecture search for energy efficient deep learning. In _2019 IEEE/ACM International Conference on Computer-Aided Design (ICCAD)_, IEEE, 2019, pages 1–7.
[17] S. Gupta, A. Agrawal, K. Gopalakrishnan, and P. Narayanan. Deep learning with limited numerical precision. In _International conference on machine learning_, PMLR, 2015, pages 1737–1746.
[18] N. J. Higham. _Accuracy and Stability of Numerical Algorithms_. Second edition, Society for Industrial and Applied Mathematics, Philadelphia, PA, USA, 2002. xxx+680 pp. ISBN 0-89871-521-0.
[19] N. J. Higham and T. Mary. Sharper probabilistic backward error analysis for basic linear algebra kernels with random data. _SIAM J. Sci. Comput._, 42(5):A3427–A3446, 2020.
[20] N. J. Higham and T. Mary. Mixed precision algorithms in numerical linear algebra. _Acta Numerica_, 31:347–414, 2022.
[21] _IEEE Standard for Floating-Point Arithmetic, IEEE Std 754-2019 (revision of IEEE Std 754-2008)_. Institute of Electrical and Electronics Engineers, Piscataway, NJ, USA, July 2019. 82 pp. ISBN 978-0-7381-5752-8.
[22] C.-P. Jeannerod and S. M. Rump. Improved error bounds for inner products in floating-point arithmetic. _SIAM J. Matrix Anal. Appl._, 34(2):338–344, 2013.
[23] N. P. Jouppi and et all. In-datacenter performance analysis of a tensor processing unit. In _Proceedings of the 44th annual international symposium on computer architecture_, 2017, pages 1–12.
[24] D. Lin, S. Talathi, and S. Annapureddy. Fixed point quantization of deep convolutional networks. In _International conference on machine learning_, PMLR, 2016, pages 2849–2858.
[25] T. Mary and M. Mikaitis. Error analysis of matrix multiplication with narrow range floating-point arithmetic. _SIAM J. Sci. Comput._, 47(4):B785–B800, 2025.
[26] P. Micikevicius, S. Oberman, P. Dubey, M. Cornea, A. Rodriguez, I. Bratt, R. Grisenthwaite, N. Jouppi, C. Chou, A. Huffman, M. Schulte, R. Wittig, D. Jani, and S. Deng. OCP 8-bit floating point specification (OFP8), June 2023. Version 1.0. 16 pp.
[27] F. Murtagh. Multilayer perceptrons for classification and regression. _Neurocomputing_, 2(5):183–197, 1991.
[28] M. Nagel, M. Fournarakis, R. A. Amjad, Y. Bondarenko, M. Van Baalen, and T. Blankevoort. A white paper on neural network quantization. _arXiv preprint arXiv:2106.08295_, 2021.
[29] R. Ni, H. Chu, C. F. O., P. Chiang, C. Studer, and T. Goldstein. Wrapnet: Neural net inference with ultra-low-precision arithmetic. In _International Conference on Learning Representations ICLR 2021_, OpenReview, 2021.
[30] C. Sakr, N. Wang, C. Chen, J. Choi, A. Agrawal, N. Shanbhag, and K. Gopalakrishnan. Accumulation bit-width scaling for ultra-low precision training of deep networks. _arXiv preprint arXiv:1901.06588_, 2019.
[31] M. A. Talib, S. Majzoub, Q. Nasir, and D. Jamal. A systematic literature review on hardware implementation of artificial intelligence algorithms. _J Supercomput_, 77:1897–1938, 2021.
[32] M. Tatsumi, Y. Xie, C. White, S.-I. Filip, O. Sentieys, and G. Lemieux. MPTorch and MPArchimedes: Open Source Frameworks to Explore Custom Mixed- Precision Operations for DNN Training on Edge Devices. In _ROAD4NN 2021 - 2nd ROAD4NN Workshop: Research Open Automatic Design for Neural Networks_, San Francisco, United States, December 2021.
[33] S. Uhlich, L. Mauch, F. Cardinaux, K. Yoshiyama, J. A. Garcia, S. Tiedemann, T. Kemp, and A. Nakamura. Mixed precision DNNs: All you need is a good parametrization. _arXiv preprint arXiv:1905.11452_, 2019.
[34] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. u. Kaiser, and I. Polosukhin. Attention is all you need. In _Advances in Neural Information Processing Systems_, I. Guyon, U. V. Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett, editors, volume 30, Curran Associates, Inc., 2017.
[35] K. Wang, Z. Liu, Y. Lin, J. Lin, and S. Han. HAQ: Hardware-aware automated quantization with mixed precision. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_, 2019, pages 8612–8620.
[36] N. Wang, J. Choi, D. Brand, C. Chen, and K. Gopalakrishnan. Training deep neural networks with 8-bit floating point numbers. In _Proceedings of the 32nd International Conference on Neural Information Processing Systems_, NIPS’18, Red Hook, NY, USA, 2018, pages 7686–7695. Curran Associates Inc.
[37] H. Xie, Y. Song, L. Cai, and M. Li. Overflow aware quantization: Accelerating neural network inference by low-bit multiply-accumulate operations. In _Proceedings of the Twenty-Ninth International Conference on International Joint Conferences on Artificial Intelligence_, 2021, pages 868–875.
[38] H. Yang, L. Duan, Y. Chen, and H. Li. BSQ: Exploring bit-level sparsity for mixed-precision neural network quantization. 2021.
[39] Z. Yao, Z. Dong, Z. Zheng, A. Gholami, J. Yu, E. Tan, L. Wang, Q. Huang, Y. Wang, M. W. Mahoney, and K. Keutzer. HAWQ-v3: Dyadic neural network quantization. In _International Conference on Machine Learning_, PMLR, 2021, pages 11875–11886.
