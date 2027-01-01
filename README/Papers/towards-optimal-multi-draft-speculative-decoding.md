# Towards Optimal Multi-draft Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Zhengmian Hu, Tong Zheng, Vignesh Viswanathan, Ziyi Chen, Ryan A. Rossi, Yihan Wu, Dinesh Manocha, Heng Huang
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2025-02-26; revision 2026-11-02
> - **Identifier:** arXiv:2502.18779v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2502.18779v2)
> - **Ingest source:** `README/Papers/pdfs/towards-optimal-multi-draft-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2502.18779))
> - **Source SHA-256:** `395668cd5c33b72b2cf9b669d8c3b182c87e804918c3355c31ad49763a9b953c`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2502.18779v2) — checked the RRS and residual notation against the author TeX; use the manuscript for stacked accents and indices; HTML SHA-256 `90b957bcf53dda0cd751d9d640d1b883c2757a9d6f5c9038c524debf5243e946`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [SpecTr: Fast Speculative Decoding via Optimal Transport](./spectr-fast-speculative-decoding-via-optimal-transport.md) — Check the scope of multi-draft acceptance bounds against the assumed proposal law.
- [SpecHub: Provable Acceleration to Multi-Draft Speculative Decoding](./spechub-provable-acceleration-to-multi-draft-speculative-decoding.md) — Check the scope of multi-draft acceptance bounds against the assumed proposal law.
- **Papers:** [Dynamic Delayed Tree Expansion For Improved Multi-Path Speculative Decoding](./dynamic-delayed-tree-expansion-for-improved-multi-path-speculative-decoding.md) — cites this paper (arXiv:2502.18779)
- **Papers:** [Greedy Multi-Path Block Verification for Faster Decoding in Speculative Sampling](./greedy-multi-path-block-verification-for-faster-decoding-in-speculative-sampling.md) — cites this paper (arXiv:2502.18779)
- **Papers:** [ResiSpec: Enhancing Multi-Candidate Speculative Sampling via Residual Distribution Shaping](./resispec-enhancing-multi-candidate-speculative-sampling-via-residual-distribution.md) — cites this paper (arXiv:2502.18779)
- **Papers:** [SpecTr-GBV: Multi-Draft Block Verification Accelerating Speculative Decoding](./spectr-gbv-multi-draft-block-verification-accelerating-speculative-decoding.md) — cites this paper (arXiv:2502.18779)
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Sequoia: Scalable and Robust Speculative Decoding](./sequoia-scalable-and-robust-speculative-decoding.md) — cited in references (arXiv:2402.12374)
- **Papers:** [REST: Retrieval-Based Speculative Decoding](./rest-retrieval-based-speculative-decoding.md) — cited in references (arXiv:2311.08252)
- **Papers:** [Recursive Speculative Decoding: Accelerating LLM Inference via Sampling Without Replacement](./recursive-speculative-decoding-accelerating-llm-inference-via-sampling-without.md) — cited in references (arXiv:2402.14160)
- **Papers:** [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](./eagle-speculative-sampling-requires-rethinking-feature-uncertainty.md) — cited in references (arXiv:2401.15077)
- **Papers:** [Block Verification Accelerates Speculative Decoding](./block-verification-accelerates-speculative-decoding.md) — cited in references (arXiv:2403.10444)
- **Papers:** [Inference with Reference: Lossless Acceleration of Large Language Models](./inference-with-reference-lossless-acceleration-of-large-language-models.md) — cited in references (arXiv:2304.04487)
- **Papers:** [Traversal Verification for Speculative Tree Decoding](./traversal-verification-for-speculative-tree-decoding.md) — cites this paper (arXiv:2502.18779)

---

# TOWARDS OPTIMAL MULTI-DRAFT SPECULATIVE DECODING

**Zhengmian Hu**<sup>1,2,∗</sup>, **Tong Zheng**<sup>1,∗</sup>, **Vignesh Viswanathan**<sup>2,3</sup>, **Ziyi Chen**<sup>1</sup>, **Ryan A. Rossi**<sup>2</sup>, **Yihan Wu**<sup>1</sup>, **Dinesh Manocha**<sup>1,4</sup>, and **Heng Huang**<sup>1</sup>

<sup>1</sup> *Department of Computer Science, University of Maryland, College Park, MD, USA*

<sup>2</sup> *Adobe Research, San Jose, CA, USA*

<sup>3</sup> *Manning College of Information & Computer Sciences, University of Massachusetts Amherst, MA, USA*

<sup>4</sup> *Department of Electrical and Computer Engineering, University of Maryland, College Park, MD, USA*

*Co-first authors.

## ABSTRACT

Large Language Models (LLMs) have become an indispensable part of natural language processing tasks. However, autoregressive sampling has become an efficiency bottleneck. Multi-Draft Speculative Decoding (MDSD) is a recent approach where, when generating each token, a small draft model generates multiple drafts, and the target LLM verifies them in parallel, ensuring that the final output conforms to the target model distribution. The two main design choices in MDSD are the draft sampling method and the verification algorithm. For a fixed draft sampling method, the optimal acceptance rate is a solution to an optimal transport problem, but the complexity of this problem makes it difficult to solve for the optimal acceptance rate and measure the gap between existing verification algorithms and the theoretical upper bound. This paper discusses the dual of the optimal transport problem, providing a way to efficiently compute the optimal acceptance rate for sampling with replacement and conditional Poisson sampling (CPS). For the first time, we measure the theoretical upper bound of MDSD efficiency for vocabulary sizes in the thousands and quantify the gap between existing verification algorithms and this bound. We also compare different draft sampling methods based on their optimal acceptance rates. Our results show that the draft sampling method strongly influences the optimal acceptance rate, with CPS outperforming sampling with replacement. Additionally, existing verification algorithms do not reach the theoretical upper bound for with replacement sampling. Our findings suggest that carefully designed draft sampling methods can potentially improve the optimal acceptance rate and enable the development of verification algorithms that closely match the theoretical upper bound.

## 1 Introduction

Autoregressive language models have achieved state-of-the-art results in various language tasks [3, 35], including chatbots [23] and code generation [6]. These models generate outputs by predicting the next token sequentially. However, this autoregressive decoding process leads to significant computational resource requirements and high latency, posing challenges for user experience and limiting potential applications.

Speculative decoding [21, 5] has been proposed to address the high inference cost issue. The method uses a small, fast draft model to generate candidate results, which are then verified and corrected by a large, accurate target model to maintain the model output distribution. Compared to other acceleration methods, such as knowledge distillation, model quantization, and model pruning, speculative decoding has the advantage of significantly reducing inference latency without sacrificing quality of the generated content.

Multi-Draft Speculative Decoding (MDSD) [24, 4, 22, 28] is a recent advancement in speculative decoding. When generating each token, the small draft model generates multiple draft tokens instead of a single one, as in vanilla speculative decoding. The target LLM verifies these tokens in parallel, ensuring that the final output aligns with the target model’s distribution while achieving a higher overall acceptance rate than vanilla speculative decoding, as the multiple drafts provide better coverage of the target model’s possible outputs.

MDSD algorithms have two main design choices: (1) The draft sampling method. Common approaches include sampling with replacement, where each token is independently sampled from the draft model output distribution, and successive sampling without replacement, where the probability of selecting a token is updated after each draw to exclude previously selected tokens. (2) The verification algorithm design. Examples include Recursive Rejection Sampling (RRS) [38, 19], which sequentially verifies the draft tokens, and K-SEQ [33], which is designed to improve acceptance rate for sampling with replacement.

The acceptance rate, a measure of MDSD algorithm performance, also depends on these two design choices. Any verification algorithm that guarantees the final output aligns with the target model distribution can be viewed as a transport from the draft tokens’ distribution to the target model’s distribution. For a fixed draft sampling method, the optimal verification algorithm is a solution to an optimal transport problem [33], corresponding to an optimal acceptance rate.

However, the complexity of this optimal transport problem, with the number of variables and constraints growing exponentially with the number of draft tokens, makes it difficult to find efficient solutions. This difficulty has led to two open questions:

(1) For modern LLMs, where the vocabulary size is typically in the thousands, the optimal acceptance rate has never been computed, to the best of our knowledge. Simple linear program (LP) solvers can only compute the optimal transport for small toy models, making it challenging to measure the optimal acceptance rate in practical scenarios.

(2) Although it is widely known that existing verification algorithms are only approximate solutions to the optimal transport problem, the gap between their performance and the theoretical upper bound has never been quantified with respect to real text distribution. Without knowing the optimal acceptance rate, it is difficult to assess how suboptimal these algorithms are.

This paper addresses these two open questions. Our contributions include:

- We transform the problem of solving the optimal acceptance rate corresponding to the optimal transport into a subset selection problem by considering the dual of the problem and then applying total unimodularity. This provides a novel perspective for understanding the efficiency of MDSD.
- For certain special cases, we propose efficient methods to solve the subset selection problem by noticing convexity-like structures in the set function. This includes sampling with replacement and conditional Poisson sampling. For the first time, we provide a practical method to compute the theoretical acceptance rate upper bound of MDSD for a draft distribution.
- For the first time, we measure the theoretical upper bound of MDSD efficiency on real text, and the gap of existing verification algorithms. We compare different draft sampling methods through their optimal acceptance rates and observe that CPS outperforms sampling with replacement. We evaluate existing verification algorithms, including K-SEQ for with replacement and RRS for without replacement and with replacement sampling, and find that the with-replacement methods still have significant gaps from the theoretical upper bound.
- We propose a novel draft sampling method that greedily selects high-probability drafts, with only the last draft being random. In some cases, it achieves an even higher optimal acceptance rate than CPS. We also propose a corresponding verification algorithm that perfectly reaches the theoretical acceptance rate upper bound.

## 2 Preliminaries

### 2.1 Speculative Decoding for Accelerating LLM Inference

Let $\Sigma$ denote the vocabulary set. We have a target model $P_{\operatorname{target}}(\cdot|x_{1},x_{2},...,x_{m})$, which is a probabilistic model that predicts the probability of the next word. Our goal is to sample from this model as the output.

The process of single step Multi-Draft Speculative Decoding is as follows:

1. For a draft model $P_{draft}(·|x_{1},x_{2},...,x_{m})$, sample $n$ draft tokens x<sup>ˆ</sup><sup>(1)</sup>,…x<sup>ˆ</sup><sup>(n)</sup>.
2. Compute the probabilities of the target model in parallel: $P_{\operatorname{target}}(\cdot|x_{1},x_{2},...,x_{m})$, $P_{\operatorname{target}}(\cdot|x_{1},x_{2},...,x_{m},\widehat{x}^{(1)})$, ..., $P_{\operatorname{target}}(\cdot|x_{1},x_{2},...,x_{m},\widehat{x}^{(n)})$. Due to parallel computation, this step is not much slower than computing $P_{\operatorname{target}}(\cdot|x_{1},x_{2},...,x_{m})$ alone.
3. Run the verification algorithm $x_{m+1}\sim P_{\operatorname{verify}}(\cdot|\widehat{x}^{(1)},\dots\widehat{x}^{(n)})$.
4. If accepted, for some draft x<sup>ˆ</sup><sup>(i)</sup>, we have x${}_{m+1}$=x<sup>ˆ</sup><sup>(i)</sup>. In this case, we can perform another sampling step x${}_{m+2}$∼ P${}_{target}$(·|x${}_{1}$,x${}_{2}$,...,x${}_{m}$,x<sup>ˆ</sup><sup>(i)</sup>), generating two tokens in one step and achieving acceleration.

Speculative Decoding can generate multiple steps, with multiple drafts at each step and all drafts forming a tree. However, we only consider the single-step case in this paper. For following analysis, we use $p(\cdot)=P_{\operatorname{target}}(\cdot|x_{1},x_{2},...,x_{m})$ to denote the target distribution and $p_{\operatorname{draft}}$ for distribution of draft tokens.

### 2.2 Speculative Decoding with a Single Draft Token

Informally, the verification algorithm depends on two distributions $p$ and $p_{\operatorname{draft}}$, and one draft token $j\sim p_{\operatorname{draft}}$. The goal is to output $i\sim p$ such that the objective $\max P(i=j)$ is achieved, that is to maximize the probability of random variable $i$ to be the same as random variable $j$.

More formally, given $p\in\Delta_{\Sigma}$ and $p_{\operatorname{draft}}\in\Delta_{\Sigma}$ representing two probability distributions over the space $\Sigma$, we seek a joint distribution $\pi\in\Pi(p,p_{\operatorname{draft}})$ such that the marginal distributions are $p$ and $p_{\operatorname{draft}}$, respectively, and the objective $\max\sum_{i\in\Sigma}\pi(i,i)$ is maximized. This forms a optimal transport problem. The optimal transport is denoted as $\pi^{\ast}_{p,p_{\operatorname{draft}}}\in\Pi(p,p_{\operatorname{draft}})$, and the optimal objective function value is $\alpha^{\ast}(p,p_{\operatorname{draft}})=\sum_{i\in\Sigma}\pi^{\ast}_{p,p_{\operatorname{draft}}}(i,i)$.

The problem can be formulated as an LP by representing the joint distribution as a matrix:

$$
\max_{C\in\mathbb{R}^{\Sigma\times\Sigma}}\sum_{i\in\Sigma}C_{i,i}\quad\text{s.t.}\quad\sum_{j\in\Sigma}C_{i,j}=p(i),\quad\sum_{i\in\Sigma}C_{i,j}=p_{\text{draft}}(j),\quad C_{i,j}\geq 0\quad\forall i,j\in\Sigma.
\tag{1}
$$

The optimal transport has the following closed-form expression

$$
\pi^{\ast}_{p,p_{\operatorname{draft}}}(i,j)=C^{\ast}_{i,j}=\begin{cases}\min(p(i),p_{\operatorname{draft}}(i)) & i=j\\[4pt]\dfrac{(p(i)-p_{\operatorname{draft}}(i))_{+}(p_{\operatorname{draft}}(j)-p(j))_{+}}{\sum_{z\in\Sigma}(p_{\operatorname{draft}}(z)-p(z))_{+}} & i\neq j\end{cases}~.
\tag{2}
$$

and the optimal objective function value is

$$
\alpha^{\ast}(p,p_{\operatorname{draft}})=\sum_{i\in\Sigma}\min(p(i),p_{\operatorname{draft}}(i))~.
\tag{3}
$$

The conditional distribution of $i$ given $j$ when $(i,j)\sim\pi$ is denoted as $\pi(\cdot|j)\in G(\Sigma)$, where

$$
\pi(i|j)=\frac{\pi_{i,j}}{\sum_{i\in\Sigma}\pi_{i,j}}=\frac{\pi_{i,j}}{p_{\operatorname{draft}}(j)}~.
\tag{4}
$$

For the optimal transport, this leads to

$$
\pi^{\ast}_{p,p_{\operatorname{draft}}}(i|j)=\begin{cases}\min\left(\dfrac{p(i)}{p_{\operatorname{draft}}(j)},1\right) & i=j\\[6pt]\left(1-\dfrac{p(j)}{p_{\operatorname{draft}}(j)}\right)_{+}\dfrac{(p(i)-p_{\operatorname{draft}}(i))_{+}}{\sum_{z\in\Sigma}(p_{\operatorname{draft}}(z)-p(z))_{+}} & i\neq j\end{cases}~.
\tag{5}
$$

The basic single-step, single-draft speculative decoding can be improved in two directions. Multi-step methods generate a draft sequence. Some improvements [32, 17, 31] in this scenario are discussed in Section B.3. Our paper focuses on the multi-draft direction, where multiple draft tokens are generated at each step.

### 2.3 Multi-Draft Speculative Decoding

For $i∈Σ$, define the incidence set $A_i$ := {<sup>¯</sup>i ∈ Σ<sup>n</sup> | ∃j ∈ [n], <sup>¯</sup>$i_j$ = i}.

Informally, the verification algorithm depends on two distributions $p$ and $p_{\operatorname{draft}}$, where $p_{\operatorname{draft}}$ is now a joint distribution of $n$ tokens. Common constructions of $p_{\operatorname{draft}}$ include:

- Sampling with replacement: Given a draft model with output distribution $q(\cdot)$, independently sample $n$ times. For $\bar{i}=(\bar{i}_{1},\dots,\bar{i}_{n})\in\Sigma^{n}$, we have $p_{\operatorname{draft}}(\bar{i})=\prod_{j=1}^{n}q(\bar{i}_{j})$.
- Sampling without replacement:
  1. (1) Successive sampling (SS): Draw one token at a time, removing each selected token and renormalizing $q$ before the next draw [39]. Thus $p_{\operatorname{draft}}(\bar{i})=\prod_{j=1}^{n}q^{\neg\bar{i}_{1},\dots,\bar{i}_{j-1}}(\bar{i}_{j})$, where

     $$
     q^{\neg\bar{i}_{1},\dots,\bar{i}_{j-1}}(x)=\begin{cases}\dfrac{q(x)}{1-\sum_{z\in\{\bar{i}_{1},\dots,\bar{i}_{j-1}\}}q(z)} & x\notin\{\bar{i}_{1},\dots,\bar{i}_{j-1}\}\\[6pt] 0 & x\in\{\bar{i}_{1},\dots,\bar{i}_{j-1}\}\end{cases}~.
     \tag{6}
     $$
  2. (2) Conditional Poisson sampling (CPS), also called rejective sampling [12, 39]: Draw $n$ tokens independently from $q$ and restart the entire batch whenever a duplicate occurs. The ordered draft tuple $\bar{i}=(\bar{i}_{1},\dots,\bar{i}_{n})$ has distribution

     $$
     p_{\operatorname{draft}}(\bar{i})=\begin{cases}\displaystyle\frac{\prod_{j=1}^{n}q(\bar{i}_{j})}{n!\,W_{n,\Sigma}} & \bar{i}_{1},\dots,\bar{i}_{n}\text{ are distinct},\\[6pt] 0 & \text{otherwise}.\end{cases}
     \tag{7}
     $$

     The corresponding set $S=\{\bar{i}_{1},\dots,\bar{i}_{n}\}$ has the conditional Bernoulli distribution [7, Eq. (3)]:

     $$
     \Pr(S)=\frac{\prod_{i\in S}q(i)}{W_{n,\Sigma}},\qquad|S|=n,\qquad W_{k,H}:=\sum_{\substack{A\subseteq H\\|A|=k}}\prod_{i\in A}q(i),\quad W_{0,H}=1.
     \tag{8}
     $$

  Both SS and CPS sample without replacement and require $1\leq n\leq|\operatorname{supp}(q)|$. They generally define different draft laws. The name *without replacement* alone does not specify which one is used.
- Product of different draft distributions: $p_{draft}(\bar{i})=\prod_{j=1}^{n}q_{j}(\bar{i}_{j})$.

Given multiple draft tokens $\bar{i}=(\bar{i}_{1},\dots,\bar{i}_{n})\sim p_{\operatorname{draft}}$, the goal is to output $i\sim p$ such that the objective $\max P(\exists j\in[n],i=\bar{i}_{j})$ or equivalently $\max P(\bar{i}\in A_{i})$ is achieved, that is to maximize the probability of random variable $i$ to be the same as one of random variable in $(\bar{i}_{1},\dots,\bar{i}_{n})$.

More formally, given $p∈Δ_{Σ}$ and $p_{draft}∈Δ_{Σ^{n}}$ representing a probability distribution over the space $Σ$ and a probability distribution over the space Σ<sup>n</sup>, respectively, we seek a joint distribution $π∈Π(p,p_{draft})$ such that the marginal distributions are $p$ and $p_{draft}$, respectively, and the objective $\max∑_{i∈Σ}∑_{\bar{i}∈ A_{i}}π(i,\bar{i})$ is maximized. The optimal transport is denoted as $π^{∗}_{p,p_{draft}}∈Π(p,p_{draft})$, and the optimal objective function value is $α^{∗}(p,p_{draft})=∑_{i∈Σ}∑_{\bar{i}∈ A_{i}}π^{∗}_{p,p_{draft}}(i,\bar{i})$.

The problem can be formulated as an LP by representing the joint distribution as a tensor:

$$
\begin{aligned}
\max_{C\in\mathbb{R}^{\Sigma\times\Sigma^{n}}}\quad & \sum_{i\in\Sigma}\sum_{\bar{i}\in A_{i}}C_{i,\bar{i}}\\
\text{s.t.}\quad & \sum_{\bar{i}\in\Sigma^{n}}C_{i,\bar{i}}=p(i)\quad\forall i\in\Sigma,\\
& \sum_{i\in\Sigma}C_{i,\bar{i}}=p_{\text{draft}}(\bar{i})\quad\forall\bar{i}\in\Sigma^{n},\\
& C_{i,\bar{i}}\geq 0\quad\forall i\in\Sigma,\bar{i}\in\Sigma^{n}.
\end{aligned}
\tag{9}
$$

The difficulty lies in the exponential number of variables and constraints.

Several approximation have been proposed for the multi-draft speculative decoding problem, including Recursive Rejection Sampling (RRS) [38, 19] and K-SEQ [33]. RRS recursively verifies the draft tokens, while K-SEQ improves the acceptance rate for sampling with replacement. Due to space constraints, we move the details of these methods (Section A), other related work (Section B) and all proofs (Section C) to the appendix.

## 3 Optimal Acceptance Rate as Subset Selection Problem

We show that the optimal acceptance rate can be expressed as a subset selection problem:

$$
\alpha^{\ast}(p,p_{\operatorname{draft}})=1+\min_{H\subset\Sigma}\left(\sum_{i\in H}p(i)-\sum_{\bar{i}\in H^{n}}p_{\operatorname{draft}}(\bar{i})\right)~.
\tag{10}
$$

### 3.1 Dual Problem

We start from the linear programming formulation (9) and derive an equivalent formulation:

$$
\begin{aligned}
\max_{S\in\mathbb{R}^{\Sigma\times\Sigma^{n}}}\quad & \sum_{i\in\Sigma}\sum_{\bar{i}\in\Sigma^{n}}S_{i,\bar{i}}\\
\text{s.t.}\quad & \sum_{\bar{i}\in\Sigma^{n}}S_{i,\bar{i}}\leq p(i)\quad\forall i\in\Sigma,\\
& \sum_{i\in\Sigma}S_{i,\bar{i}}\leq p_{\text{draft}}(\bar{i})\quad\forall\bar{i}\in\Sigma^{n},\\
& S_{i,\bar{i}}\geq 0\quad\forall i\in\Sigma,\bar{i}\in\Sigma^{n},\\
& S_{i,\bar{i}}=0\quad\forall i\in\Sigma,\bar{i}\notin A_{i}.
\end{aligned}
\tag{11}
$$

**Lemma 1.** *The two formulations* (9) *and* (11) *are equivalent.*

This equivalent formulation transforms the transportation problem [15] into a $b$-matching problem, whose dual is a $w$-vertex cover problem [27] (with a detailed derivation in Section C.1):

$$
\begin{aligned}
\min_{y\in\mathbb{R}^{\Sigma},z\in\mathbb{R}^{\Sigma^{n}}}\quad & \sum_{i\in\Sigma}y_{i}p(i)+\sum_{\bar{i}\in\Sigma^{n}}z_{\bar{i}}p_{\text{draft}}(\bar{i})\\
\text{s.t.}\quad & y_{i}+z_{\bar{i}}\geq 1\quad\forall i\in\Sigma,\bar{i}\in A_{i},\\
& y_{i}\geq 0\quad\forall i\in\Sigma,\\
& z_{\bar{i}}\geq 0\quad\forall\bar{i}\in\Sigma^{n}.
\end{aligned}
\tag{12}
$$

### 3.2 Total Unimodularity

The coefficient matrix of the constraints in (12) is totally unimodular (TUM). The first set of constraints forms an incidence matrix of a bipartite graph, where one side of the nodes corresponds to $Σ$ and the other side corresponds to Σ<sup>n</sup>. There is an edge between $i$ and i<sup>¯</sup> if and only if i<sup>¯</sup>∈ A${}_{i}$. Therefore, it is a totally unimodular matrix [1]. The second and third sets of constraints have coefficient matrices that are identity matrices, with |Σ|+|Σ|<sup>n</sup> variables and |Σ|+|Σ|<sup>n</sup> constraints. The concatenation of a TUM matrix and an identity matrix is also TUM [11].

Since the right-hand side of the constraints are integers, the dual problem (12) always has an integer optimal solution [16].

### 3.3 Subset Selection Formulation

By restricting the variables in (12) to integers, we obtain:

$$
\begin{aligned}
\min_{y\in\mathbb{Z}^{\Sigma},z\in\mathbb{Z}^{\Sigma^{n}}}\quad & \sum_{i\in\Sigma}y_{i}p(i)+\sum_{\bar{i}\in\Sigma^{n}}z_{\bar{i}}p_{\text{draft}}(\bar{i})\\
\text{s.t.}\quad & y_{i}+z_{\bar{i}}\geq 1\quad\forall i\in\Sigma,\bar{i}\in A_{i},\\
& y_{i}\geq 0\quad\forall i\in\Sigma,\\
& z_{\bar{i}}\geq 0\quad\forall\bar{i}\in\Sigma^{n}.
\end{aligned}
\tag{13}
$$

In the optimal solution, $y_{i}$ and $z_{\bar{i}}$ will not exceed 1, so they can only take values 0 or 1. Therefore, the problem can be further simplified as:

$$
\begin{aligned}
\min_{y\in\{0,1\}^{\Sigma}}\min_{z\in\{0,1\}^{\Sigma^{n}}}\quad & \sum_{i\in\Sigma}y_{i}p(i)+\sum_{\bar{i}\in\Sigma^{n}}z_{\bar{i}}p_{\operatorname{draft}}(\bar{i})\\
\text{s.t.}\quad & y_{i}+z_{\bar{i}}\geq 1\quad\forall i\in\Sigma,\bar{i}\in A_{i}~.
\end{aligned}
\tag{14}
$$

Define $H=\{i\in\Sigma|y_{i}=1\}$. The problem becomes:

$$
\begin{aligned}
\min_{H\subset\Sigma}\min_{z\in\{0,1\}^{\Sigma^{n}}}\quad & \sum_{i\in H}p(i)+\sum_{\bar{i}\in\Sigma^{n}}z_{\bar{i}}p_{\operatorname{draft}}(\bar{i})\\
\text{s.t.}\quad & z_{\bar{i}}\geq 1\quad\forall i\in\Sigma\setminus H,\bar{i}\in A_{i}~.
\end{aligned}
\tag{15}
$$

The optimal solution for $z$ is

$$
z^{\ast}(H)_{\bar{i}}=\begin{cases}1 & \bar{i}\in\bigcup_{x\in\Sigma\setminus H}A_{x}\\[4pt] 0 & \bar{i}\notin\bigcup_{x\in\Sigma\setminus H}A_{x}\end{cases}~.
\tag{16}
$$

Substituting this solution, we obtain the subset selection formulation:

$$
\min_{H\subset\Sigma}\sum_{i\in H}p(i)+\sum_{\bar{i}\in\bigcup_{x\in\Sigma\setminus H}A_{x}}p_{\operatorname{draft}}(\bar{i})~.
\tag{17}
$$

Finally, note that

$$
\sum_{\bar{i}\in\bigcup_{x\in\Sigma\setminus H}A_{x}}p_{\operatorname{draft}}(\bar{i})+\sum_{\bar{i}\in H^{n}}p_{\operatorname{draft}}(\bar{i})=1~.
\tag{18}
$$

This completes the derivation of the subset selection formulation (10).

## 4 Computing Optimal Acceptance Rate in Special Cases

In this section, we discuss how to efficiently compute the optimal acceptance rate for certain special cases of the draft distribution $p_{\operatorname{draft}}$. For any set function $f$, we define the marginal value of an element $x$ with respect to a set $H$ as $f(x|H)=f(H\cup\{x\})-f(H)$. We also define the following shorthand notations: $P(H)=\sum_{i\in H}p(i)$, $Q(H)=\sum_{\bar{i}\in H^{n}}p_{\operatorname{draft}}(\bar{i})$, $f(H)=P(H)-Q(H)$.

The optimal acceptance rate can be expressed as $\alpha^{\ast}(p,p_{\operatorname{draft}})=1+\min_{H\subset\Sigma}f(H)$.

### 4.1 $q$-Convex Functions

**Definition 2** ($q$-Convex Function). *A set function $Q:2^{\Sigma}\to\mathbb{R}$ is called a $q$-convex function if there exists a function $q:\Sigma\to\mathbb{R}_{\geq 0}$ such that for all $H\subset\Sigma$ and $x,y\in\Sigma\setminus H$ with $x\neq y$, we have*

$$
\frac{Q(x|H)}{q(x)}\leq\frac{Q(y|H\cup\{x\})}{q(y)}~.
\tag{19}
$$

Intuitively, if we order the elements of $\Sigma$ arbitrarily and construct a sequence of sets $H_{i}$ by adding elements one by one, then the curve of $Q(H_{i})$ against the sum of $q$ values is always convex.

**Theorem 3.** *For sampling with replacement, the function $Q$ is a $q$-convex function.*

**Theorem 4** (Successive sampling). *For successive sampling as defined in* (6), *with $1\leq n\leq|\operatorname{supp}(q)|$, the function $Q$ is $q$-convex.*

**Theorem 5** (Conditional Poisson sampling). *For conditional Poisson sampling as defined in* (8), *with $1\leq n\leq|\operatorname{supp}(q)|$, the function $Q$ is $q$-convex.*

**Theorem 6.** *All $q$-convex functions are supermodular functions.*

For sampling with replacement, SS, and CPS, computing $\alpha^{\ast}(p,p_{\operatorname{draft}})$ is an unconstrained submodular minimization problem, solvable with polynomially many value-oracle queries [18]. The next section reduces the search to sorted prefixes. The total cost also depends on evaluating the corresponding $Q(H)$.

### 4.2 Efficient Computation

**Theorem 7.** *Suppose that $Q$ is a $q$-convex function, $Q$ is monotone increasing, and $p(x)>0$ for all $x\in\Sigma$. For all $H\subset\Sigma$ and $x,y\in\Sigma\setminus H$ with $x\neq y$, if $\frac{q(x)}{p(x)}\leq\frac{q(y)}{p(y)}$ and $f(x|H)\leq 0$, then $f(y|H\cup\{x\})\leq 0$.*

The above theorem requires $p(x)>0$. When $p(x)=0$, there exists an optimal set $H^{\ast}$ for (10) that contains $x$ because $Q$ is monotone increasing.

#### 4.2.1 Algorithm

Inspired by Theorem 7, we can compute the optimal acceptance rate efficiently as follows:

1. Find an ordering $\sigma$ of $\Sigma$ such that $\frac{q(\sigma_{1})}{p(\sigma_{1})}\geq\dots\geq\frac{q(\sigma_{|\Sigma|})}{p(\sigma_{|\Sigma|})}$.
2. Construct a sequence of sets $H_{i}=\{\sigma_{1},\dots,\sigma_{i}\}$.
3. Compute $\alpha^{\ast}(p,p_{\operatorname{draft}})=1+\min_{i}f(H_{i})$.

Intuitively, we sort the elements by the ratio of $q$ and $p$ in non-increasing order and then perform a linear search.

#### 4.2.2 Complexity of Computing $Q$ and $\alpha^{\ast}$

For sampling with replacement, $Q$ has a simple expression $Q(H)=(\sum_{x\in H}q(x))^{n}$. The time complexity for computing $\alpha^{\ast}(p,p_{\operatorname{draft}})$ is $O(|\Sigma|\log|\Sigma|)$ for the sorting step, plus $O(|\Sigma|)$ for the linear scan.

For conditional Poisson sampling, $Q(H)=W_{n,H}/W_{n,\Sigma}$, where $W_{n,H}=\operatorname{Coeff}_{t^{n}}\prod_{i\in H}(1+q(i)t)$. The recurrence $W_{k,H\cup\{x\}}=W_{k,H}+q(x)W_{k-1,H}$, initialized by $W_{0,H}=1$ and $W_{k,\varnothing}=0$ for $k>0$, evaluates all prefixes in $O(n|\Sigma|)$ arithmetic operations. Including sorting, the cost is $O(|\Sigma|\log|\Sigma|+n|\Sigma|)$.

For successive sampling, the same prefix reduction holds by Theorem 4, but $Q(H)$ must be evaluated under successive sampling.

## 5 A Greedy Approach For Selecting Draft Tokens

In this section, we propose a novel method for constructing the draft distribution $p_{\operatorname{draft}}$ and a corresponding verification algorithm that achieves the optimal acceptance rate for this distribution.

### 5.1 Draft Construction

Given a draft model output distribution $q\in\Delta_{\Sigma}$, we construct the draft tokens $\bar{i}=(\bar{i}_{1},\dots,\bar{i}_{n})$ as follows:

- The first $n-1$ tokens are deterministically set to be the top $n-1$ tokens according to the probability in $q$, i.e., $\bar{i}_{1},\dots,\bar{i}_{n-1}=\operatorname{Top}_{n-1}(q)$, such that $q(\bar{i}_{1})\geq\dots\geq q(\bar{i}_{n-1})$ and $\max_{i\in\Sigma\setminus\{\bar{i}_{1},\dots,\bar{i}_{n-1}\}}q(i)\leq q(\bar{i}_{n-1})$.
- Only the last token $\bar{i}_{n}$ is randomly sampled from $q$ without replacement (i.e., it is different from the previous $n-1$ tokens): $\bar{i}_{n}\sim q^{\neg\operatorname{Top}_{n-1}(q)}(\cdot)=\frac{q(\cdot)}{1-\sum_{j=1}^{n-1}q(\bar{i}_{j})}$.

The resulting draft distribution is

$$
p_{\operatorname{draft}}(\bar{i})=\begin{cases}q^{\neg\operatorname{Top}_{n-1}(q)}(\bar{i}_{n}) & \bar{i}_{1},\dots,\bar{i}_{n-1}=\operatorname{Top}_{n-1}(q)\\ 0 & \bar{i}_{1},\dots,\bar{i}_{n-1}\neq\operatorname{Top}_{n-1}(q)\end{cases}~.
\tag{20}
$$

### 5.2 Verification Algorithm

The corresponding optimal transport problem for this draft distribution is simple because only one draft token is random. We can design a verification algorithm that strictly achieves the optimal acceptance rate for this draft distribution (, with unfolded definition in Section D):

$$
\pi^{\operatorname{Greedy}}_{p,p_{\operatorname{draft}}}(i|\bar{i})=\pi^{\ast}_{p,q^{\neg\operatorname{Top}_{n-1}(q)}}(i|\bar{i}_{n})~.
\tag{21}
$$

**Theorem 8.** *The optimal acceptance rate for the greedy draft distribution is*

$$
\alpha^{\ast}(p,p_{\operatorname{draft}})=\alpha^{\operatorname{Greedy}}(p,p_{\operatorname{draft}})=\sum_{i\in\operatorname{Top}_{n-1}(q)}p(i)+\sum_{i\in\Sigma}\min(p(i),q^{\neg\operatorname{Top}_{n-1}(q)}(i))~.
\tag{22}
$$

Our subset selection formulation (10) provides a convenient way to prove the above theorem.

### 5.3 Connection to SpecHub

SpecHub [30] is a recently proposed MDSD method that is only applicable to the case of $n=2$. The draft construction in SpecHub is as follows:

- First, sample the first draft token $\bar{i}_{1}$.
- If $\bar{i}_{1}=\operatorname{Top}_{1}(q)$ is the token with the highest probability in $q$, then sample the second draft token $\bar{i}_{2}$ without replacement to ensure it is different from $\bar{i}_{1}$.
- If $\bar{i}_{1}\neq\operatorname{Top}_{1}(q)$ is not the token with the highest probability in $q$, then deterministically set the second draft token to be the token with the highest probability, i.e., $\bar{i}_{2}=\operatorname{Top}_{1}(q)$.

The resulting draft distribution is:

$$
p_{\operatorname{draft}}(\bar{i})=\begin{cases}q(\bar{i}_{1}) & \bar{i}_{2}=\operatorname{Top}_{1}(q)\\[4pt] \frac{q(\bar{i}_{1})}{1-q(\bar{i}_{1})}q(\bar{i}_{2}) & \bar{i}_{1}=\operatorname{Top}_{1}(q)\\[4pt] 0 & \text{otherwise}\end{cases}~.
\tag{23}
$$

We note that the greedy method for $n=2$ is essentially equivalent to SpecHub because both methods ensure that at least one draft token is the token with the highest probability in $q$. However, the specific draft distributions are different, leading to a simpler verification algorithm for the greedy method.

## 6 Experiments

The goal of our experiments is to measure the acceptance rates of various MDSD methods on real text distributions and compare them with the theoretical upper bounds. In the previous sections, we analyzed the theoretical acceptance rate $\alpha^{\ast}(p,p_{\operatorname{draft}})$ for three different draft distributions: sampling with replacement, conditional Poisson sampling, and greedy approach (Section 5). We also discussed some existing verification methods (Section A), such as RRS and K-SEQ, whose acceptance rates are expected to be lower than the theoretical upper bound for the same draft distribution. For K-SEQ, its average acceptance rate $\alpha^{\operatorname{K-SEQ}}$ can be derived theoretically (see Section A.2 for details). Our efficient computation methods (Section 4) make it possible, for the first time, to obtain the theoretical upper bound of MDSD for vocabulary sizes of thousands.

To obtain realistic distributions $p$ and $p_{\operatorname{draft}}$, we select real-world datasets for various tasks, including Alpaca [34] for instruction-following, WMT’14 De-En [2] for translation, and CNN-DailyMail [14] for summarization. For each task, we use an LLM to generate responses on 1024 data samples, with a maximum length of 128 tokens. We then measure the logits of the target model and the draft model on these generated responses to construct $p$ and $p_{\operatorname{draft}}$.

We evaluated different approaches based on four publicly available large language models, including 1) LLaMA [35], 2) Vicuna [10], the instruction fine-tuned version of LLaMA models, 3) OPT [40], and 4) Qwen2 [36]. Specifically, for the LLaMA family, we select LLaMA-7B as the target model and LLaMA-68M as the draft model, which is consistent with previous work [24]. For the OPT family, we select OPT-6.7B as the target model and OPT-125M as the draft model. Moreover, for the Vicuna family and the Qwen family, we select Vicuna-7B-v1.3 and Qwen2-7B-Instruct as target models, and we use paired draft models provided by EAGEL [22], with 0.24B parameters and 0.26B parameters, respectively.

Unless otherwise specified, we use a default generation temperature of $0.7$ and a draft token number of $3$. The total computational cost is less than 50 GPU hours on RTXA6000.

### 6.1 Main Experiment

In the main experiment, we compare the acceptance rates of different MDSD methods across various LLMs and tasks. The results are shown in Table 1. We observe that, for sampling with replacement, the existing verify methods, RRS and K-SEQ, still have gaps compared to the theoretical acceptance rate upper bound. Sampling without replacement achieves higher acceptance rates than sampling with replacement, using CPS for the theoretical upper bound and SS for RRS. We can attribute this to the fact that sampling with replacement may lead to duplicate draft tokens, which are less helpful for acceleration. The greedy method obtains the highest acceptance rate, but this is not always the case, as we will see in the ablation study below that the greedy method performs worse when the temperature is 1.

Table 1: Acceptance rates of different MDSD methods across various models and tasks. $\Delta\alpha$ means the difference between a verification method and the displayed theoretical upper bound, with statistically significant differences indicated by directional arrows. For RRS (SS), this is a comparison with the CPS optimum, not an optimality gap.

| Model Pairs | Draft Sampling | Method | Alpaca α | Alpaca Δα | CNN-DailyMail α | CNN-DailyMail Δα | WMT’14 α | WMT’14 Δα |
|---|---|---|---|---|---|---|---|---|
| OPT-125M / OPT-6.7B | With Replacement | RRS | 85.4 ± 0.1 | −1.5 ↓ | 77.3 ± 0.1 | −3.3 ↓ | 70.6 ± 0.1 | −1.5 ↓ |
| | | K-SEQ | 85.8 ± 0.1 | −1.1 ↓ | 78.4 ± 0.1 | −2.2 ↓ | 71.1 ± 0.1 | −0.9 ↓ |
| | | $\alpha^{\operatorname{K-SEQ}}$ | 85.9 ± 0.1 | −0.9 ↓ | 78.5 ± 0.1 | −2.2 ↓ | 71.0 ± 0.1 | −1.0 ↓ |
| | | $\alpha^{\ast}$ | **86.9** ± 0.1 | - | **80.7** ± 0.1 | - | **72.0** ± 0.1 | - |
| | Without Replacement | RRS (SS) | 88.9 ± 0.1 | −0.9 ↓ | 81.5 ± 0.1 | −2.8 ↓ | 75.1 ± 0.1 | −1.0 ↓ |
| | | $\alpha^{\ast}_{\mathrm{CPS}}$ | **89.9** ± 0.1 | - | **84.3** ± 0.1 | - | **76.0** ± 0.1 | - |
| | Greedy | Verify | **90.7** ± 0.1 | 0.0 | **84.2** ± 0.1 | −0.1 | **77.0** ± 0.1 | −0.0 |
| | | $\alpha^{\ast}$ | **90.7** ± 0.1 | - | **84.3** ± 0.1 | - | **77.1** ± 0.1 | - |
| LLaMA-68M / LLaMA-7B | With Replacement | RRS | 71.6 ± 0.1 | −1.5 ↓ | 65.3 ± 0.1 | −2.2 ↓ | 59.8 ± 0.1 | −1.0 ↓ |
| | | K-SEQ | 71.9 ± 0.1 | −1.1 ↓ | 66.0 ± 0.1 | −1.5 ↓ | 60.0 ± 0.1 | −0.8 ↓ |
| | | $\alpha^{\operatorname{K-SEQ}}$ | 72.0 ± 0.1 | −1.0 ↓ | 66.2 ± 0.1 | −1.3 ↓ | 60.2 ± 0.1 | −0.6 ↓ |
| | | $\alpha^{\ast}$ | **73.0** ± 0.1 | - | **67.5** ± 0.1 | - | **60.8** ± 0.1 | - |
| | Without Replacement | RRS (SS) | 75.7 ± 0.1 | −0.8 ↓ | 70.5 ± 0.1 | −1.3 ↓ | **63.3** ± 0.1 | −0.1 |
| | | $\alpha^{\ast}_{\mathrm{CPS}}$ | **76.5** ± 0.1 | - | **71.8** ± 0.1 | - | **63.4** ± 0.1 | - |
| | Greedy | Verify | **78.4** ± 0.1 | −0.1 | **73.2** ± 0.1 | 0.1 | **66.1** ± 0.1 | 0.0 |
| | | $\alpha^{\ast}$ | **78.4** ± 0.1 | - | **73.1** ± 0.1 | - | **66.1** ± 0.1 | - |
| Eagle-0.24B / Vicuna-7B | With Replacement | RRS | 63.4 ± 0.2 | −1.0 ↓ | 56.7 ± 0.1 | −1.1 ↓ | **32.9** ± 0.2 | −0.2 |
| | | K-SEQ | 63.9 ± 0.2 | −0.5 ↓ | 57.0 ± 0.1 | −0.8 ↓ | **33.0** ± 0.2 | −0.1 |
| | | $\alpha^{\operatorname{K-SEQ}}$ | 63.7 ± 0.1 | −0.7 ↓ | 57.1 ± 0.1 | −0.7 ↓ | **32.9** ± 0.2 | −0.1 |
| | | $\alpha^{\ast}$ | **64.4** ± 0.1 | - | **57.8** ± 0.1 | - | **33.1** ± 0.2 | - |
| | Without Replacement | RRS (SS) | 70.9 ± 0.2 | −0.6 ↓ | 63.4 ± 0.1 | −0.8 ↓ | **36.9** ± 0.2 | 0.4 |
| | | $\alpha^{\ast}_{\mathrm{CPS}}$ | **71.5** ± 0.1 | - | **64.2** ± 0.1 | - | **36.4** ± 0.2 | - |
| | Greedy | Verify | **72.6** ± 0.2 | −0.2 | **65.7** ± 0.1 | −0.1 | **39.5** ± 0.2 | 0.1 |
| | | $\alpha^{\ast}$ | **72.8** ± 0.1 | - | **65.8** ± 0.1 | - | **39.5** ± 0.2 | - |
| Eagle-0.26B / Qwen2-7B | With Replacement | RRS | 59.6 ± 0.2 | −1.0 ↓ | 46.7 ± 0.1 | −1.6 ↓ | 38.3 ± 0.1 | −0.4 ↓ |
| | | K-SEQ | 59.9 ± 0.2 | −0.8 ↓ | 47.2 ± 0.1 | −1.1 ↓ | **38.3** ± 0.1 | −0.4 |
| | | $\alpha^{\operatorname{K-SEQ}}$ | 59.9 ± 0.1 | −0.7 ↓ | 47.3 ± 0.1 | −1.0 ↓ | **38.3** ± 0.1 | −0.3 |
| | | $\alpha^{\ast}$ | **60.7** ± 0.1 | - | **48.3** ± 0.1 | - | **38.7** ± 0.1 | - |
| | Without Replacement | RRS (SS) | 68.3 ± 0.2 | −1.1 ↓ | 52.4 ± 0.1 | −1.7 ↓ | **43.9** ± 0.1 | −0.1 |
| | | $\alpha^{\ast}_{\mathrm{CPS}}$ | **69.4** ± 0.1 | - | **54.1** ± 0.1 | - | **44.0** ± 0.1 | - |
| | Greedy | Verify | **69.9** ± 0.2 | −0.0 | **54.0** ± 0.1 | 0.0 | **45.5** ± 0.1 | 0.1 |
| | | $\alpha^{\ast}$ | **70.0** ± 0.1 | - | **53.9** ± 0.1 | - | **45.4** ± 0.1 | - |

### 6.2 Ablation Study I: Impact of Temperature

We study the impact of different temperatures on the acceptance rates. The temperature affects the distributions of the target model and the draft model, even if the logits remain unchanged. It also affects the output text during the sampling process, resulting in different responses. Figure 1 shows the results. We use LLaMA-7B as the target model and LLaMA-68M as the draft model for our ablation studies. We can have the following observations:

- The impact of temperature is non-monotonic. Moreover, different methods respond differently to temperature changes.
- At low temperatures, all methods fall into two categories. The first includes methods that allow duplicate tokens. When $T=0$, these methods essentially have only one effective draft token, the one with the largest logits on the draft model. The second includes methods that prevent duplicate tokens. When $T=0$, these methods always select the top $n$ tokens on the draft model.
- For sampling with replacement, the gap between the optimal acceptance rate and acceptance rates for previously existing verification methods, RRS and K-SEQ, gradually increases as the temperature rises.
- As temperature increases, the gap between methods with replacement sampling and methods without replacement sampling decreases. We can attribute this to the fact that, at high temperatures, the probability distribution is less concentrated, making with replacement sampling strategies have less probability to generate duplicate tokens.

Figure 1: Comparison of acceptance rate $\alpha$ for different temperatures across datasets.

Table 2: Acceptance rates of different MDSD methods on MT-Bench based on Eagle framework.

| Method | # Drafts = 2, # Steps = 4 α | # Drafts = 2, # Steps = 4 Speed | # Drafts = 4, # Steps = 3 α | # Drafts = 4, # Steps = 3 Speed | EAGLE default sparse tree α | EAGLE default sparse tree Speed |
|---|---|---|---|---|---|---|
| **T = 0.1** | | | | | | |
| RRS w/ replacement | 75.3 ± 0.3 | - | 78.4 ± 0.3 | - | 74.7 ± 0.3 | - |
| RRS w/o replacement | 79.4 ± 0.3 | 1.04 (± 0.02) × | 80.4 ± 0.3 | 1.03 (± 0.01) × | 76.8 ± 0.3 | 1.04 (± 0.02) × |
| SpecHub | 84.0 ± 0.3 | 1.11 (± 0.02) × | - | - | - | - |
| Greedy | 84.7 ± 0.3 | 1.13 (± 0.02) × | 88.8 ± 0.2 | 1.17 (± 0.01) × | 79.1 ± 0.3 | 1.08 (± 0.02) × |
| **T = 0.6** | | | | | | |
| RRS w/ replacement | 78.8 ± 0.3 | - | 84.7 ± 0.3 | - | 76.2 ± 0.3 | - |
| RRS w/o replacement | 82.4 ± 0.3 | 1.07 (± 0.02) × | 88.6 ± 0.2 | 1.07 (± 0.01) × | 77.6 ± 0.3 | 1.05 (± 0.02) × |
| SpecHub | 82.3 ± 0.3 | 1.02 (± 0.02) × | - | - | - | - |
| Greedy | 82.8 ± 0.3 | 1.04 (± 0.02) × | 90.0 ± 0.2 | 1.09 (± 0.01) × | 78.3 ± 0.3 | 1.01 (± 0.02) × |
| **T = 1.0** | | | | | | |
| RRS w/ replacement | 76.7 ± 0.3 | - | 83.5 ± 0.3 | - | 72.1 ± 0.3 | - |
| RRS w/o replacement | 76.4 ± 0.3 | 1.00 (± 0.02) × | 85.3 ± 0.3 | 1.05 (± 0.01) × | 74.1 ± 0.3 | 1.03 (± 0.02) × |
| SpecHub | 79.5 ± 0.3 | 1.01 (± 0.02) × | - | - | - | - |
| Greedy | 79.2 ± 0.3 | 1.02 (± 0.02) × | 87.8 ± 0.2 | 1.08 (± 0.01) × | 72.9 ± 0.3 | 0.97 (± 0.02) × |

### 6.3 Ablation Study II: Impact of Number of Drafts

We investigate the impact of different numbers of drafts on the acceptance rates. The results are shown in Figure 2. We have the following observations:

- As the number of drafts increases, the coverage of the target model’s possible outputs improves, therefore leading to better acceptance rate. This trend holds for all methods.

Figure 2: Comparison of acceptance rate $\alpha$ for different number of drafts across datasets.

- The draft sampling strategy significantly impacts the benefits derived from an increase in the number of drafts. Sampling without replacement generally benefit more from an increase in drafts compared to sampling with replacement. This is because sampling with replacement can lead to redundant drafts, which do not fully leverage the advantages of increasing the number of drafts.
- For sampling with replacement, the gap between the optimal acceptance rate and acceptance rates for previously existing verification methods, RRS and K-SEQ, gradually increases as the number of drafts rises.

### 6.4 Evaluating the Greedy Sampling Method on Generation Tasks

In this section, we evaluate the effectiveness and generation efficiency of the proposed Greedy draft sampling method (Section 5) on real-world generation tasks and compare it with other MDSD methods.

We implement the Greedy method within the EAGLE Framework [22], which supports multi-step MDSD with a draft tree structure. We experiment with three types of tree structures: (1) drafts = 2, depths = 4; (2) drafts = 4, depths = 3; and (3) a sparse tree with up to 4 drafts and 5 steps, which is the default setting in EAGLE. We conduct experiments on the MT-Bench dataset [41] using Vicuna-7B-v1.3 [10] as the target model and its corresponding Eagle model with 0.24B parameters as the draft model.

Table 3 presents the results. As discussed in Section 5.3, the Greedy method and SpecHub have equal acceptance rates when the number of draft tokens is 2. Our experiments confirm this theoretical insight, showing no statistically significant difference between the two methods for any temperature.

The Greedy method demonstrates improved performance at low temperatures. For example, at T=0.1, it achieves a higher acceptance rate compared to RRS without replacement, leading to faster generation. However, as the temperature increases, the performance gain of the Greedy method diminishes. This observation is consistent with the ablation study in Figure 1.

## 7 Conclusion

In this paper, we studied the acceptance rate of Multi-Draft Speculative Decoding (MDSD).

On the theoretical side, we discovered an equivalence between the optimal acceptance rate and a subset selection problem. We also provided efficient methods to compute the optimal acceptance rate for sampling with replacement and CPS.

On the practical side, for the first time, we measured the optimal acceptance rate under real text distributions and quantified the gap between existing algorithms and the optimal acceptance rate for sampling with replacement. Furthermore, we proposed a practical greedy draft construction method that, in some cases, achieves an even higher acceptance rate than CPS.

We hope that our work will stimulate further research on improving the efficiency of large language model inference and make these powerful models more accessible and applicable in real-world scenarios.

## Acknowledgment

This work was partially supported by NSF IIS 2347592, 2348169, DBI 2405416, CCF 2348306, CNS 2347617.

We are grateful to Jitendra Prajapati for identifying the conflation of successive sampling (SS) and conditional Poisson sampling (CPS) in our original acceptance calculation and providing an exact counterexample illustrating this distinction.

## References

- [1] Norman Biggs. *Algebraic graph theory*. Number 67. Cambridge university press, 1993.
- [2] Ondˇrej Bojar, Christian Buck, Christian Federmann, Barry Haddow, Philipp Koehn, Johannes Leveling, Christof Monz, Pavel Pecina, Matt Post, Herve Saint-Amand, et al. Findings of the 2014 workshop on statistical machine translation. In *Proceedings of the ninth workshop on statistical machine translation*, pages 12–58, 2014.
- [3] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel Ziegler, Jeffrey Wu, Clemens Winter, Chris Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. Language models are few-shot learners. In H. Larochelle, M. Ranzato, R. Hadsell, M.F. Balcan, and H. Lin, editors, *Advances in Neural Information Processing Systems*, volume 33, pages 1877–1901. Curran Associates, Inc., 2020.
- [4] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. Medusa: Simple llm inference acceleration framework with multiple decoding heads. *arXiv preprint arXiv:2401.10774*, 2024.
- [5] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*, 2023.
- [6] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*, 2021.
- [7] Sean X. Chen and Jun S. Liu. Statistical applications of the Poisson-Binomial and conditional Bernoulli distributions. *Statistica Sinica*, 7(4):875–892, 1997. URL `https://www3.stat.sinica.edu.tw/statistica/oldpdf/A7n44.pdf`.
- [8] Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. Sequoia: Scalable, robust, and hardware-aware speculative decoding. *arXiv preprint arXiv:2402.12374*, 2024.
- [9] Ziyi Chen, Xiaocong Yang, Jiacheng Lin, Chenkai Sun, Jie Huang, and Kevin Chen-Chuan Chang. Cascade speculative drafting for even faster llm inference. *arXiv preprint arXiv:2312.11462*, 2023.
- [10] Wei-Lin Chiang, Zhuohan Li, Zi Lin, Ying Sheng, Zhanghao Wu, Hao Zhang, Lianmin Zheng, Siyuan Zhuang, Yonghao Zhuang, Joseph E. Gonzalez, Ion Stoica, and Eric P. Xing. Vicuna, March 2023.
- [11] Frederic G Commoner. A sufficient condition for a matrix to be totally unimodular. *Networks*, 3(4):351–365, 1973.
- [12] Jaroslav Hájek. Asymptotic theory of rejective sampling with varying probabilities from a finite population. *The Annals of Mathematical Statistics*, 35(4):1491–1523, 1964. doi: 10.1214/aoms/1177700375.
- [13] Zhenyu He, Zexuan Zhong, Tianle Cai, Jason D Lee, and Di He. Rest: Retrieval-based speculative decoding. *arXiv preprint arXiv:2311.08252*, 2023.
- [14] Karl Moritz Hermann, Tomás Kociský, Edward Grefenstette, Lasse Espeholt, Will Kay, Mustafa Suleyman, and Phil Blunsom. Teaching machines to read and comprehend. In *Twenty-eighth Conference on Neural Information Processing Systems*, pages 1693–1701, 2015.
- [15] Frank L Hitchcock. The distribution of a product from several sources to numerous localities. *Journal of mathematics and physics*, 20(1-4):224–230, 1941.
- [16] Alan J Hoffman and Joseph B Kruskal. Integral boundary points of convex polyhedra. *50 Years of Integer Programming 1958-2008: From the Early Years to the State-of-the-Art*, pages 49–76, 2010.
- [17] Zhengmian Hu and Heng Huang. Accelerated speculative sampling based on tree monte carlo. In *Forty-first International Conference on Machine Learning*, 2024.
- [18] Satoru Iwata. Submodular function minimization. *Mathematical Programming*, 112:45–64, 2008.
- [19] Wonseok Jeon, Mukul Gagrani, Raghavv Goel, Junyoung Park, Mingu Lee, and Christopher Lott. Recursive speculative decoding: Accelerating llm inference via sampling without replacement. *arXiv preprint arXiv:2402.14160*, 2024.
- [20] Ashish J Khisti, Arash Behravesh, Hassan Dbouk, Arash Behboodi, Roland Memisevic, and Christos Louizos. Importance weighted multi-draft speculative sampling. In *ICML 2024 Workshop on Theoretical Foundations of Foundation Models*, 2024.
- [21] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*, pages 19274–19286. PMLR, 2023.
- [22] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. Eagle: Speculative sampling requires rethinking feature uncertainty. *arXiv preprint arXiv:2401.15077*, 2024.
- [23] Bei Luo, Raymond YK Lau, Chunping Li, and Yain-Whar Si. A critical review of state-of-the-art chatbot designs and applications. *Wiley Interdisciplinary Reviews: Data Mining and Knowledge Discovery*, 12(1):e1434, 2022.
- [24] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, et al. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3*, pages 932–949, 2024.
- [25] Giovanni Monea, Armand Joulin, and Edouard Grave. Pass: Parallel speculative sampling. *arXiv preprint arXiv:2311.13581*, 2023.
- [26] Jie Ou, Yueming Chen, and Wenhong Tian. Lossless acceleration of large language model via adaptive n-gram parallel decoding. *arXiv preprint arXiv:2404.08698*, 2024.
- [27] Alexander Schrijver et al. *Combinatorial optimization: polyhedra and efficiency*, volume 24. Springer, 2003.
- [28] Benjamin Spector and Chris Re. Accelerating llm inference with staged speculative decoding. *arXiv preprint arXiv:2308.04623*, 2023.
- [29] Hanshi Sun, Zhuoming Chen, Xinyu Yang, Yuandong Tian, and Beidi Chen. Triforce: Lossless acceleration of long sequence generation with hierarchical speculative decoding. *arXiv preprint arXiv:2404.11912*, 2024.
- [30] Ryan Sun, Tianyi Zhou, Xun Chen, and Lichao Sun. SpecHub: Provable acceleration to multi-draft speculative decoding. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen, editors, *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pages 20620–20641, Miami, Florida, USA, November 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.emnlp-main.1148.
- [31] Ziteng Sun, Uri Mendlovic, Yaniv Leviathan, Asaf Aharoni, Ahmad Beirami, Jae Hun Ro, and Ananda Theertha Suresh. Block verification accelerates speculative decoding. In *Workshop on Efficient Systems for Foundation Models II@ ICML2024*, 2024.
- [32] Ziteng Sun, Jae Hun Ro, Ahmad Beirami, and Ananda Theertha Suresh. Optimal block-level draft verification for accelerating speculative decoding. *arXiv preprint arXiv:2403.10444*, 2024.
- [33] Ziteng Sun, Ananda Theertha Suresh, Jae Hun Ro, Ahmad Beirami, Himanshu Jain, and Felix Yu. Spectr: Fast speculative decoding via optimal transport. *Advances in Neural Information Processing Systems*, 36, 2024.
- [34] Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. Stanford alpaca: An instruction-following llama model, 2023.
- [35] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. Llama: Open and efficient foundation language models. *arXiv preprint arXiv:2302.13971*, 2023.
- [36] An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu, Fei Huang, et al. Qwen2 technical report. *arXiv preprint arXiv:2407.10671*, 2024.
- [37] Nan Yang, Tao Ge, Liang Wang, Binxing Jiao, Daxin Jiang, Linjun Yang, Rangan Majumder, and Furu Wei. Inference with reference: Lossless acceleration of large language models. *arXiv preprint arXiv:2304.04487*, 2023.
- [38] Sen Yang, Shujian Huang, Xinyu Dai, and Jiajun Chen. Multi-candidate speculative decoding. *arXiv preprint arXiv:2401.06706*, 2024.
- [39] Yaming Yu. On the inclusion probabilities in some unequal probability sampling plans without replacement. *Bernoulli*, 18(1):279–289, 2012. doi: 10.3150/10-BEJ337.
- [40] Susan Zhang, Stephen Roller, Naman Goyal, Mikel Artetxe, Moya Chen, Shuohui Chen, Christopher Dewan, Mona Diab, Xian Li, Xi Victoria Lin, et al. Opt: Open pre-trained transformer language models. *arXiv preprint arXiv:2205.01068*, 2022.
- [41] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric Xing, et al. Judging llm-as-a-judge with mt-bench and chatbot arena. *Advances in Neural Information Processing Systems*, 36:46595–46623, 2023.
- [42] Yongchao Zhou, Kaifeng Lyu, Ankit Singh Rawat, Aditya Krishna Menon, Afshin Rostamizadeh, Sanjiv Kumar, Jean-François Kagy, and Rishabh Agarwal. Distillspec: Improving speculative decoding via knowledge distillation. *arXiv preprint arXiv:2310.08461*, 2023.

## A Approximate Solutions

### A.1 Recursive Rejection Sampling (RRS)

Yang et al. [38] and Jeon et al. [19] use the Recursive Rejection Sampling method. Define the residual distribution Res<sup>p-q</sup>∈Δ${}_{Σ}$ for $p,q∈Δ_{Σ}$ as:

$$
\operatorname{Res}^{p-q}(i)=\frac{(p(i)-q(i))_{+}}{\sum_{z\in\Sigma}(p(z)-q(z))_{+}}
\tag{24}
$$

When $p=q$, Res<sup>p-q</sup> can be defined as an arbitrary distribution.

For $p_{\operatorname{draft}}$ from sampling with replacement, the RRS algorithm is recursively defined as:

$$
\pi^{\operatorname{RRS},\operatorname{w}}_{p,p_{\operatorname{draft}}}(i|\bar{i})=\widetilde{\pi}^{\operatorname{RRS},\operatorname{w}}_{p,q}(i|\bar{i})
\tag{25}
$$

where

$$
\widetilde{\pi}^{\operatorname{RRS},\operatorname{w}}_{p,q}(i|\bar{i})=\begin{cases}\min\left(\frac{p(\bar{i}_{1})}{q(\bar{i}_{1})},1\right) & i=\bar{i}_{1}\\[4pt]\left(1-\frac{p(\bar{i}_{1})}{q(\bar{i}_{1})}\right)_{+}\widetilde{\pi}^{\operatorname{RRS},\operatorname{w}}_{\operatorname{Res}^{p-q},q}(i|\bar{i}_{2:}) & i\neq\bar{i}_{1}\end{cases}
\tag{26}
$$

and

$$
\widetilde{\pi}^{\operatorname{RRS},\operatorname{w}}_{p,q}(i|())=p(i)
\tag{27}
$$

Here $\bar{i}_{2:}$ denotes the sequence $\bar{i}$ with the first element removed.

For $p_{\operatorname{draft}}$ from successive sampling in (6), the RRS algorithm is defined as: These proposal updates are specific to SS and do not give the conditional proposals for CPS.

$$
\pi^{\operatorname{RRS},\operatorname{w}}_{p,p_{\operatorname{draft}}}(i|\bar{i})=\widetilde{\pi}^{\operatorname{RRS},\operatorname{wo}}_{p,q}(i|\bar{i})
\tag{28}
$$

where

$$
\widetilde{\pi}^{\operatorname{RRS},\operatorname{wo}}_{p,q}(i|\bar{i})=\begin{cases}\min\left(\frac{p(\bar{i}_{1})}{q(\bar{i}_{1})},1\right) & i=\bar{i}_{1}\\[4pt]\left(1-\frac{p(\bar{i}_{1})}{q(\bar{i}_{1})}\right)_{+}\widetilde{\pi}^{\operatorname{RRS},\operatorname{wo}}_{\operatorname{Res}^{p-q},q^{\neg\bar{i}_{1}}}(i|\bar{i}_{2:}) & i\neq\bar{i}_{1}\end{cases}
\tag{29}
$$

and

$$
\widetilde{\pi}^{\operatorname{RRS},\operatorname{wo}}_{p,q}(i|())=p(i)
\tag{30}
$$

The acceptance rates are denoted as $\alpha^{\operatorname{RRS},\operatorname{w}}(p,p_{\operatorname{draft}})$ and $\alpha^{\operatorname{RRS},\operatorname{wo}}(p,p_{\operatorname{draft}})$, respectively.

### A.2 K-SEQ

Sun et al. [33] proposed the K-SEQ method to verify drafts sampled with replacement. Define

$$
\beta_{p,q}(\rho)=\sum_{i\in\Sigma}\min\left(\frac{p(i)}{\rho},q(i)\right)
\tag{31}
$$

and let $\rho$ be the solution to the equation

$$
1-(1-\beta_{p,q}(\rho))^{n}=\rho\beta_{p,q}(\rho)
\tag{32}
$$

The K-SEQ algorithm is defined as:

$$
\pi^{\operatorname{K-SEQ}}_{p,p_{\operatorname{draft}}}(i|\bar{i})=\widetilde{\pi}^{\operatorname{K-SEQ}}_{p,q,\rho}(i|\bar{i})
\tag{33}
$$

where

$$
\widetilde{\pi}^{\operatorname{K-SEQ}}_{p,q,\rho}(i|\bar{i})=\left(1-\frac{p(\bar{i}_{1})}{\rho q(\bar{i}_{1})}\right)_{+}\widetilde{\pi}^{\operatorname{K-SEQ}}_{p,q,\rho}(i|\bar{i}_{2:})+\begin{cases}\min\left(\frac{p(\bar{i}_{1})}{\rho q(\bar{i}_{1})},1\right) & i=\bar{i}_{1}\\[4pt] 0 & i\neq\bar{i}_{1}\end{cases}
\tag{34}
$$

and

$$
\widetilde{\pi}^{\operatorname{K-SEQ}}_{p,q,\rho}(i|())=\frac{p(i)-\min\left\{q(i),\frac{p(i)}{\rho}\right\}\frac{1-(1-\beta_{p,q}(\rho))^{n}}{\beta_{p,q}(\rho)}}{(1-\beta_{p,q}(\rho))^{n}}
\tag{35}
$$

The acceptance rate is denoted as α<sup>K-SEQ</sup>(p,p${}_{draft}$)=1-(1-β${}_{p,q}$(ρ))<sup>n</sup>, which is theoretically guaranteed to achieve a (1-e<sup>-1</sup>)-approximation of the optimal acceptance rate.

## B Related Works

### B.1 Draft Model Design

Numerous studies have explored the design of better draft models for speculative decoding. In principle, any autoregressive probabilistic model can serve as a draft model. The simplest approaches include using n-gram models [26] or document retrieval as draft models [37, 13]. Small transformer-based language models have also been employed [21, 5], often with distillation techniques to further increase the overlap between the draft and target models [42].

The design of a good draft model involves a trade-off between its similarity to the target model and its computational complexity. More complex draft models lead to higher acceptance rates due to their closer resemblance to the target model, but they also incur higher computational overhead. To achieve a better trade-off, some works have proposed reusing the target model’s computational results. For example, Monea et al. [25] use the original model with “look ahead" tokens, while Cai et al. [4] add new heads to the last hidden layer of the original model to predict tokens further ahead. Li et al. [22] reuse the last layer hidden state computation of the large model and introduce a new attention layer to predict the next token. Sun et al. [29] employ the target model with a partial key-value cache as the draft model.

### B.2 Multi-Draft Speculative Decoding

Many related works on Multi-Draft Speculative Decoding (MDSD) have been introduced in other sections. This paper focuses on the single-step Multi-Draft scenario. When MDSD generates multiple steps, with each step involving multiple drafts, it forms a tree structure. Sequoia [8] propose a dynamic programming algorithm to search for the optimal tree topology.

As the tree grows deeper, the acceptance probability of certain branches decreases. Cascade Speculative Drafting [9] addresses this issue by assigning the largest draft model to generate draft tokens at shallower levels, which are more likely to be accepted, and gradually using smaller models to generate drafts for less relevant branches.

Khisti et al. [20] studied the optimal acceptance rate for special case of sampling with replacement for $n=2$ drafts, and obtained the following result:

$$
\alpha^{\ast}(p,p_{\operatorname{draft}})=\min_{H\subset\Sigma}\left\{\sum_{i\in H}p(i)+\left(\sum_{i\in\Sigma\setminus H}q(s)\right)^{2}+2\left(\sum_{i\in H}q(s)\right)\left(\sum_{i\in\Sigma\setminus H}q(s)\right)\right\}~.
\tag{36}
$$

This is essentially the same as our result (10) under this special case. However, our theory is more general, without any assumption on the draft sampling methods or the number of draft tokens.

### B.3 Multi-Step Speculative Decoding

The basic single-step, single-draft speculative decoding, as introduced in Section 2.1, can be applied to multiple steps, with each step having only one draft and an independent verification process [21, 5]. However, such an approach of repeatedly applying single-step verification is not optimal for the multi-step scenario. Some works, such as Sun et al. [32], Hu and Huang [17], Sun et al. [31], have designed better verification algorithms specifically for the multi-step setting. These algorithms are tailored for the multi-step scenario while remaining compatible with the single-step case, reducing to the basic speculative sampling algorithm when applied to a draft sequence of length 1.

Figure 3: Different directions for improving speculative decoding.

Multi-step speculative decoding and multi-draft speculative decoding represent different directions for improvement. As shown in Figure 3, Sun et al. [33], Khisti et al. [20] and our work improve speculative decoding from the multi-draft perspective. When there is only a single draft, it reduces to the case in Leviathan et al. [21], Chen et al. [5]. On the other hand, Sun et al. [32], Hu and Huang [17], Sun et al. [31] enhance speculative decoding from the multi-step perspective. When there is only a single step, it reduces to the case in Leviathan et al. [21], Chen et al. [5].

Combining both improvements in the multi-draft and multi-step scenario would be ideal, and could be a direction for future research.

## C Proofs

*Proof of Theorem 1.* Let $f_{1}(C)$ and $f_{2}(S)$ denote the objective function values of (9) and (11), respectively. Let $v_{1}=f_{1}(C^{\ast})$ and $v_{2}=f_{2}(S^{\ast})$ be the optimal objective function values.

First, we show that the optimal solution of (9) is feasible for (11). Define $S_{i,\bar{i}}=C^{\ast}_{i,\bar{i}}$ for $\bar{i}\in A_{i}$ and $S_{i,\bar{i}}=0$ for $\bar{i}\notin A_{i}$. This solution maintains the objective function value, i.e., $f_{2}(S)=f_{1}(C^{\ast})$. Therefore, $v_{2}=f_{2}(S^{\ast})\geq f_{2}(S)=f_{1}(C^{\ast})=v_{1}$.

Next, we show that the optimal solution of (11) is feasible for (9). Define $p^{res}(i)=p(i)-∑_{\bar{i}∈Σ^{n}}S^{∗}_{i,\bar{i}}≥ 0$ for $i∈Σ$ and $p_{draft}^{res}(\bar{i})=p_{draft}(\bar{i})-∑_{i∈Σ}S^{∗}_{i,\bar{i}}≥ 0$ for i<sup>¯</sup>∈Σ<sup>n</sup>. We have $∑_{\bar{i}∈Σ^{n}}p_{draft}^{res}(\bar{i})=∑_{i∈Σ}p^{res}(i)$. Define $C_{i,\bar{i}}=S^{∗}_{i,\bar{i}}+\frac{p^{res}(i)p_{draft}^{res}(\bar{i})}{∑_{i∈Σ}p^{res}(i)}≥ S^{∗}_{i,\bar{i}}$. This solution has a larger objective function value, i.e., f${}_{1}$(C)≥ f${}_{1}$(S<sup>∗</sup>). Therefore, v${}_{1}$=f${}_{1}$(C<sup>∗</sup>)≥ f${}_{1}$(C)≥ f${}_{2}$(S<sup>∗</sup>)=v${}_{2}$.

Combining the two parts, we have $v_{1}=v_{2}$, which proves the equivalence of the two formulations.

*Proof of Theorem 3.* For i<sup>¯</sup>=(i<sup>¯</sup>${}_{1}$,…,i<sup>¯</sup>${}_{n}$)∈Σ<sup>n</sup>, we have $p_{draft}(\bar{i})=\prod_{j=1}^{n}q(\bar{i}_{j})$. The function $Q(H)=∑_{\bar{i}∈ H^{n}}p_{draft}(\bar{i})$ represents the probability that all $n$ samples drawn with replacement are in the set $H$. Therefore, writing $s=∑_{i∈ H}q(i)$, we have Q(H)=s<sup>n</sup>.

Consider the convex function $g(t)=t^{n}$ on $[0,\infty)$. To prove the $q$-convexity of $Q$, it suffices to show that for all $H\subset\Sigma$ and $x,y\in\Sigma\setminus H$ with $x\neq y$ and $q(x),q(y)>0$, we have:

$$
\frac{(s+q(x))^{n}-s^{n}}{q(x)}\leq\frac{(s+q(x)+q(y))^{n}-(s+q(x))^{n}}{q(y)}
\tag{37}
$$

This can be rewritten as:

$$
\frac{g(s+q(x))-g(s)}{q(x)}\leq\frac{g(s+q(x)+q(y))-g(s+q(x))}{q(y)}
\tag{38}
$$

Note that both sides are finite differences of the convex function $g$. Define $a=s$, $b=s+q(x)$, and $c=s+q(x)+q(y)$. It suffices to show that:

$$
\frac{g(b)-g(a)}{b-a}\leq\frac{g(c)-g(b)}{c-b}
\tag{39}
$$

This follows directly from the convexity of $g$. Zero-probability tokens can be omitted.

*Proof of Theorem 4.* Work on $\operatorname{supp}(q)$. Let $T_{i}\sim\operatorname{Exp}(q(i))$ independently, and let $S$ contain the first $n$ arrivals. Exponential races select each next token in proportion to its remaining weight. Memorylessness therefore gives exactly (6). For $n=1$, $Q(H)=\sum_{i\in H}q(i)$ and the claim is immediate. Assume $n\geq 2$ and fix distinct $x,y\notin H$. If $|H|<n-1$, then $Q(x|H)=0$, so the required inequality is trivial.

Otherwise, condition on the clocks $T_{H}$. Let $u$ and $v$ be their $(n-1)$st and $n$th arrival times, taking $v=∞$ if $|H|=n-1$. Write $a=q(x)$, $b=q(y)$, $c=∑_{i∉ H∪\{x,y\}}q(i)$, and $J=\int_{u}^{v}e^{-(a+b+c)t}\,dt$. For the marginal events $A=\{S⊆ H∪\{x\},\ x∈ S\}$ and $B=\{S⊆ H∪\{x,y\},\ y∈ S\}$,

$$
\frac{\Pr(A\mid T_H)}{a}=e^{-(b+c)u}\int_{0}^{u}e^{-at}\,dt+J,
$$

$$
\frac{\Pr(B\mid T_H)}{b}\geq e^{-cu}\int_{0}^{u}e^{-bt}\,dt+J.
$$

The first line splits according to $T_{x}<u$ or $u≤ T_{x}<v$. For the second, sufficient events are: $T_{y}<u$ with all clocks outside $H∪\{x,y\}$ exceeding $u$, or $u≤ T_{y}<v$ with $T_{x}$ and all those outside clocks exceeding $T_{y}$. These disjoint events give the two terms of the lower bound. For $0≤ t≤ u$, e<sup>-bt</sup>≥ e<sup>-bu</sup>e<sup>-at</sup>, so the second line is at least the first. Averaging over $T_{H}$ yields $Q(x|H)/q(x)≤ Q(y|H∪\{x\})/q(y)$.

*Proof of Theorem 5.* By (8), $Q(H)=W_{n,H}/W_{n,\Sigma}$, with $W_{n,\Sigma}>0$. To prove the $q$-convexity of $Q$, it suffices to show the defining inequality for distinct $x,y\notin H$ with positive weights. The recurrence $W_{n,H\cup\{x\}}=W_{n,H}+q(x)W_{n-1,H}$ gives

$$
\frac{Q(x|H)}{q(x)}=\frac{W_{n-1,H}}{W_{n,\Sigma}}\leq\frac{W_{n-1,H\cup\{x\}}}{W_{n,\Sigma}}=\frac{Q(y|H\cup\{x\})}{q(y)}.
$$

The inequality holds because all weights are nonnegative. The convention $W_{0,H}=1$ also covers $n=1$.

*Proof of Theorem 6.* It suffices to show that for all $H⊂Σ$ and $x,y∈Σ∖ H$ with $x≠ y$, we have:

$$
Q(x|H)\leq Q(x|H\cup\{y\})
\tag{40}
$$

By the $q$-convexity of $Q$, we have:

$$
\frac{Q(x|H)}{q(x)}\leq\frac{Q(y|H\cup\{x\})}{q(y)}
\tag{41}
$$

Therefore,

$$
\frac{Q(x|H)}{q(x)}\leq\frac{Q(x|H)+Q(y|H\cup\{x\})}{q(x)+q(y)}=\frac{Q(H\cup\{x,y\})-Q(H)}{q(x)+q(y)}\leq\frac{Q(y|H\cup\{x\})}{q(y)}
\tag{42}
$$

Similarly, by symmetry, we can reverse $x$ and $y$ to obtain:

$$
\frac{Q(y|H)}{q(y)}\leq\frac{Q(H\cup\{x,y\})-Q(H)}{q(x)+q(y)}\leq\frac{Q(x|H\cup\{y\})}{q(x)}
\tag{43}
$$

Therefore,

$$
\frac{Q(x|H)}{q(x)}\leq\frac{Q(H\cup\{x,y\})-Q(H)}{q(x)+q(y)}\leq\frac{Q(x|H\cup\{y\})}{q(x)}
\tag{44}
$$

This implies that:

$$
Q(x|H)\leq Q(x|H\cup\{y\})
\tag{45}
$$

*Proof of Theorem 7.* We have:

$$
f(x|H)=p(x)-Q(x|H)
\tag{46}
$$

$$
=p(x)\left(1-\frac{q(x)}{p(x)}\frac{Q(x|H)}{q(x)}\right)\leq 0
\tag{47}
$$

Therefore,

$$
\frac{f(x|H)}{p(x)}=1-\frac{q(x)}{p(x)}\frac{Q(x|H)}{q(x)}\leq 0
\tag{48}
$$

By assumption, $\frac{q(x)}{p(x)}\leq\frac{q(y)}{p(y)}$. By the $q$-convexity of $Q$, we have $\frac{Q(x|H)}{q(x)}\leq\frac{Q(y|H\cup\{x\})}{q(y)}$. Therefore,

$$
\frac{q(y)}{p(y)}\frac{Q(y|H\cup\{x\})}{q(y)}\geq\frac{q(x)}{p(x)}\frac{Q(x|H)}{q(x)}
\tag{49}
$$

It follows that:

$$
\frac{f(y|H\cup\{x\})}{p(y)}=1-\frac{q(y)}{p(y)}\frac{Q(y|H\cup\{x\})}{q(y)}
\tag{50}
$$

$$
\leq\frac{f(x|H)}{p(x)}\leq 0
\tag{51}
$$

*Proof of Theorem 8.* We first prove that the acceptance rate of the greedy method is:

$$
\begin{aligned}
\alpha^{\operatorname{Greedy}}(p,p_{\operatorname{draft}})
&=\sum_{i\in\Sigma}\sum_{\bar{i}\in A_{i}}\pi^{\operatorname{Greedy}}_{p,p_{\operatorname{draft}}}(i,\bar{i})\\
&=\sum_{i\in\Sigma}\sum_{\bar{i}\in A_{i}}\pi^{\operatorname{Greedy}}_{p,p_{\operatorname{draft}}}(i|\bar{i})p_{\operatorname{draft}}(\bar{i})\\
&=\sum_{i\in\operatorname{Top}_{n-1}(q)}\sum_{\bar{i}\in A_{i}}\pi^{\operatorname{Greedy}}_{p,p_{\operatorname{draft}}}(i|\bar{i})p_{\operatorname{draft}}(\bar{i})\\
&\quad+\sum_{i\in\Sigma\setminus\operatorname{Top}_{n-1}(q)}\sum_{\bar{i}\in A_{i}}\pi^{\operatorname{Greedy}}_{p,p_{\operatorname{draft}}}(i|\bar{i})p_{\operatorname{draft}}(\bar{i})\\
&=\sum_{i\in\operatorname{Top}_{n-1}(q)}\sum_{\bar{i}_{n}\in\Sigma}\pi^{\ast}_{p,q^{\neg\operatorname{Top}_{n-1}(q)}}(i|\bar{i}_{n})q^{\neg\operatorname{Top}_{n-1}(q)}(\bar{i}_{n})\\
&\quad+\sum_{i\in\Sigma\setminus\operatorname{Top}_{n-1}(q)}\pi^{\operatorname{Greedy}}_{p,p_{\operatorname{draft}}}(i|(\operatorname{Top}_{n-1}(q),i))q^{\neg\operatorname{Top}_{n-1}(q)}(i)\\
&=\sum_{i\in\operatorname{Top}_{n-1}(q)}p(i)\\
&\quad+\sum_{i\in\Sigma\setminus\operatorname{Top}_{n-1}(q)}\pi^{\ast}_{p,q^{\neg\operatorname{Top}_{n-1}(q)}}(i|i)q^{\neg\operatorname{Top}_{n-1}(q)}(i)\\
&=\sum_{i\in\operatorname{Top}_{n-1}(q)}p(i)+\sum_{i\in\Sigma\setminus\operatorname{Top}_{n-1}(q)}\min(p(i),q^{\neg\operatorname{Top}_{n-1}(q)}(i))
\end{aligned}
\tag{52–61}
$$

Note that $\sum_{i\in\operatorname{Top}_{n-1}(q)}\min(p(i),q^{\neg\operatorname{Top}_{n-1}(q)}(i))=\sum_{i\in\operatorname{Top}_{n-1}(q)}\min(p(i),0)=0$.

Next, we compute the optimal acceptance rate. Note that when $Top_{n-1}(q)\nsubseteq H$, we must have $Q(H)=0$. When $Top_{n-1}(q)⊆ H$, we have $Q(H)=∑_{i∈ H}q^{¬ Top_{n-1}(q)}(i)$. Therefore,

$$
\begin{aligned}
\alpha^{\ast}(p,p_{\operatorname{draft}})
&=1+\min_{H\subset\Sigma}P(H)-Q(H)\\
&=1+\min_{H\subset\Sigma,\text{s.t.}\operatorname{Top}_{n-1}(q)\subseteq H}\sum_{i\in H}p(i)-q^{\neg\operatorname{Top}_{n-1}(q)}(i)
\end{aligned}
\tag{62–64}
$$

The optimal set is H<sup>∗</sup> = {i ∈ Σ | q<sup>¬Top</sup><sup>${}_{n−1}$</sup><sup>(q)</sup>(i) ≥ p(i)} ∪ $\operatorname{Top}_{n-1}(q)$. In this case,

$$
\begin{aligned}
\alpha^{\ast}(p,p_{\operatorname{draft}})
&=1-\sum_{i\in\Sigma}(q^{\neg\operatorname{Top}_{n-1}(q)}(i)-p(i))_{+}+\sum_{i\in\operatorname{Top}_{n-1}(q)}p(i)\\
&=\sum_{i\in\Sigma}\min(p(i),q^{\neg\operatorname{Top}_{n-1}(q)}(i))_{+}+\sum_{i\in\operatorname{Top}_{n-1}(q)}p(i)
\end{aligned}
\tag{65–67}
$$

### C.1 Derivation of the Dual Problem

We start from the primal problem (11):

$$
\begin{aligned}
\max_{S\in\mathbb{R}^{\Sigma\times\Sigma^{n}}}\quad & \sum_{i\in\Sigma}\sum_{\bar{i}\in\Sigma^{n}}S_{i,\bar{i}}\\
\text{s.t.}\quad & \sum_{\bar{i}\in\Sigma^{n}}S_{i,\bar{i}}\leq p(i) && \forall i\in\Sigma\\
& \sum_{i\in\Sigma}S_{i,\bar{i}}\leq p_{\operatorname{draft}}(\bar{i}) && \forall\bar{i}\in\Sigma^{n}\\
& S_{i,\bar{i}}\geq 0 && \forall i\in\Sigma,\bar{i}\in\Sigma^{n}\\
& S_{i,\bar{i}}=0 && \forall i\in\Sigma,\bar{i}\notin A_{i}
\end{aligned}
\tag{68}
$$

We introduce dual variables $y_{i}$ for each constraint $\sum_{\bar{i}\in\Sigma^{n}}S_{i,\bar{i}}\leq p(i)$ and $z_{\bar{i}}$ for each constraint $\sum_{i\in\Sigma}S_{i,\bar{i}}\leq p_{\operatorname{draft}}(\bar{i})$. The Lagrangian function is:

$$
\begin{aligned}
L(S,y,z)&=\sum_{i\in\Sigma}\sum_{\bar{i}\in\Sigma^{n}}S_{i,\bar{i}}\\
&\quad+\sum_{i\in\Sigma}y_{i}\left(p(i)-\sum_{\bar{i}\in\Sigma^{n}}S_{i,\bar{i}}\right)\\
&\quad+\sum_{\bar{i}\in\Sigma^{n}}z_{\bar{i}}\left(p_{\operatorname{draft}}(\bar{i})-\sum_{i\in\Sigma}S_{i,\bar{i}}\right)
\end{aligned}
\tag{69–71}
$$

The dual function is:

$$
\begin{aligned}
g(y,z)=\max_{S\in\mathbb{R}^{\Sigma\times\Sigma^{n}}}\quad & L(S,y,z)\\
\text{s.t.}\quad & S_{i,\bar{i}}\geq 0\quad\forall i\in\Sigma,\bar{i}\in\Sigma^{n}\\
& S_{i,\bar{i}}=0\quad\forall i\in\Sigma,\bar{i}\notin A_{i}
\end{aligned}
\tag{72}
$$

Rearranging the Lagrangian function:

$$
\begin{aligned}
L(S,y,z)&=\sum_{i\in\Sigma}\sum_{\bar{i}\in\Sigma^{n}}(1-y_{i}-z_{\bar{i}})S_{i,\bar{i}}\\
&\quad+\sum_{i\in\Sigma}y_{i}p(i)+\sum_{\bar{i}\in\Sigma^{n}}z_{\bar{i}}p_{\operatorname{draft}}(\bar{i})
\end{aligned}
\tag{73–74}
$$

For the dual function to be bounded, we must have:

$$
1-y_{i}-z_{\bar{i}}\leq 0,\forall i\in\Sigma,\bar{i}\in A_{i}
\tag{75}
$$

Therefore, the dual problem is:

$$
\begin{aligned}
\min_{y\in\mathbb{R}^{\Sigma},z\in\mathbb{R}^{\Sigma^{n}}}\quad & \sum_{i\in\Sigma}y_{i}p(i)+\sum_{\bar{i}\in\Sigma^{n}}z_{\bar{i}}p_{\operatorname{draft}}(\bar{i})\\
\text{s.t.}\quad & y_{i}+z_{\bar{i}}\geq 1 && \forall i\in\Sigma,\bar{i}\in A_{i}\\
& y_{i}\geq 0 && \forall i\in\Sigma\\
& z_{\bar{i}}\geq 0 && \forall\bar{i}\in\Sigma^{n}
\end{aligned}
\tag{76}
$$

This completes the derivation of the dual problem.

## D Additional Illustration

Illustration of single-step draft tokens generation and verification:

Pseudo code for apply multi-draft speculative sampling for multiple steps, with arbitrary tree topology.

```
def multi_draft_speculative_decoding(prompt,
                                     tree_topology,
                                     draft_model,
                                     target_model):
    """
    Multi-Draft Speculative Decoding algorithm for accelerating
    language model inference.
    Example tree_topology:
        tree_topology = [
            [0], [1], [2], [3],  # First level: 4 branches
            [0,0], [0,1], [0,2], [1,0], [1,1],
            [2,0], [2,1], [3,0],  # Second level
            [0,0,0], [0,0,1], [0,0,2], [0,1,0],
            [0,1,1], [0,2,0], [0,2,1], [1,0,0],  # Third level
            [0,0,0,0], [0,0,0,1], [0,0,0,2],  # Fourth level
            [0,0,0,0,0], [0,0,0,0,1]  # Fifth level
        ]
        This is the default EAGLE tree structure where each number
        represents which draft token to use at each level.
    """
    # Initialize dictionaries to store drafts and distributions
    drafts = {}
    draft_distributions = {}
    target_distributions = {}

    # Generate drafts for each prefix in the tree topology
    for prefix in [[]] + tree_topology:
        children = get_children(tree_topology, prefix)
        if not children:
            continue  # Skip if no expandable children paths

        # Generate drafts and corresponding distributions
        # e.g. sampling with/without replacement or Section 5.1
        (
            drafts[tuple(prefix)],
            draft_distributions[tuple(prefix)]
        ) = generate_draft_tokens(draft_model, prefix)

        # Compute probability distributions from target model for all drafts
        target_distributions = compute_target_distributions(target_model, drafts)

        # Start verification and generation process
        prefix = []
        while True:
            if tuple(prefix) not in drafts:
                break  # End if no available drafts
            # e.g. RRS or K-Seq or Section 5.2
            output_token = verification(
                drafts[tuple(prefix)],
                draft_distributions[tuple(prefix)],
                target_distributions[tuple(prefix)]
            )
            prefix.append(output_token)

    # Return the generated sequence
    return prefix

def get_children(tree_topology, prefix):
    """
    Get all child paths in tree_topology that extend the given
    prefix by one token.
    Examples:
        tree_topology = [[0], [1], [0,0], [0,1], [1,0]]
        get_children([], tree_topology) -> [[0], [1]]
        get_children([0], tree_topology) -> [[0,0], [0,1]]
        get_children([1], tree_topology) -> [[1,0]]
        get_children([0,0], tree_topology) -> []
    """
    return [
        path for path in tree_topology
        if len(path) == len(prefix) + 1 and path[:len(prefix)] == prefix
    ]
```

Unfolded definition of verify algorithm for greedy draft construction.

$$
\begin{aligned}
\pi^{\operatorname{Greedy}}_{p,p_{\operatorname{draft}}}(i|\bar{i})
&=\pi^{\ast}_{p,q^{\neg\operatorname{Top}_{n-1}(q)}}(i|\bar{i}_{n})\\
&=\begin{cases}
\min\left(\dfrac{p(i)(1-\sum_{j\in\operatorname{Top}_{n-1}(q)}q(j))}{q(i)},1\right) & i=\bar{i}_{n}\\[8pt]
\left(1-\dfrac{p(\bar{i}_{n})(1-\sum_{j\in\operatorname{Top}_{n-1}(q)}q(j))}{q(\bar{i}_{n})}\right)_{+}\dfrac{p(i)(1-\sum_{j\in\operatorname{Top}_{n-1}(q)}q(j))}{\sum_{z\in\Sigma}\left(p(z)(1-\sum_{j\in\operatorname{Top}_{n-1}(q)}q(j))-\mathbb{I}(z\notin\operatorname{Top}_{n-1}(q))q(z)\right)_{+}} & i\in\operatorname{Top}_{n-1}(q)\\[8pt]
\left(1-\dfrac{p(\bar{i}_{n})(1-\sum_{j\in\operatorname{Top}_{n-1}(q)}q(j))}{q(\bar{i}_{n})}\right)_{+}\dfrac{\left(p(i)(1-\sum_{j\in\operatorname{Top}_{n-1}(q)}q(j))-q(i)\right)_{+}}{\sum_{z\in\Sigma}\left(p(z)(1-\sum_{j\in\operatorname{Top}_{n-1}(q)}q(j))-\mathbb{I}(z\notin\operatorname{Top}_{n-1}(q))q(z)\right)_{+}} & i\neq\bar{i}_{n},i\notin\operatorname{Top}_{n-1}(q)
\end{cases}
\end{aligned}
\tag{77}
$$

## E Summary of Notations

- $\Sigma$: The vocabulary set
- $\Delta_{\Sigma}$: The probability simplex over vocabulary $\Sigma$
- $[n]$: The set 1,...,n
- $P_{\operatorname{target}}(\cdot|x_{1},x_{2},...,x_{m})$: The target model, a probabilistic model that predicts the probability of the next word given the context
- $P_{\operatorname{draft}}(\cdot|x_{1},x_{2},...,x_{m})$: The draft model used to generate candidate tokens
- $P_{\operatorname{verify}}(\cdot|\widehat{x}^{(1)},\dots\widehat{x}^{(n)})$: The verification algorithm that selects the final output token from the draft tokens
- $p(\cdot)=P_{\operatorname{target}}(\cdot|x_{1},x_{2},...,x_{m})$: Shorthand for the target distribution
- $p_{\operatorname{draft}}$: The distribution of draft tokens
- $\pi\in\Pi(p,p_{\operatorname{draft}})$: A joint distribution with marginal distributions $p$ and $p_{\operatorname{draft}}$
- $\pi^{\ast}_{p,p_{\operatorname{draft}}}\in\Pi(p,p_{\operatorname{draft}})$: The optimal transport joint distribution
- α<sup>∗</sup>(p,p${}_{draft}$): The optimal acceptance rate
- $A_{i}:=\{\bar{i}\in\Sigma^{n}|\exists j\in[n],\overline{i}_{j}=i\}$: The incidence set for token $i$
- $q(\cdot)$: The shorthand notation of the output distribution of the draft model
- $q^{\neg\bar{i}_{1},\dots,\bar{i}_{j-1}}(x)$: The probability of token $x$ when sampling without replacement, excluding previously selected tokens
- $\operatorname{Res}^{p-q}\in\Delta_{\Sigma}$: The residual distribution
- $\pi^{\operatorname{RRS},\operatorname{w}}_{p,p_{\operatorname{draft}}}$, $\pi^{\operatorname{RRS},\operatorname{wo}}_{p,p_{\operatorname{draft}}}$: The RRS verification algorithms for with/without replacement sampling
- α<sup>RRS</sup><sup>,w</sup>(p,p${}_{draft}$), α<sup>RRS</sup><sup>,wo</sup>(p,p${}_{draft}$): Acceptance rates for RRS with/without replacement
- $\beta_{p,q}(\rho)$: A function used in the K-SEQ algorithm
- $\pi^{\operatorname{K-SEQ}}_{p,p_{\operatorname{draft}}}$: The K-SEQ verification algorithm
- $\alpha^{\operatorname{K-SEQ}}(p,p_{\operatorname{draft}})$: Acceptance rate for the K-SEQ algorithm
- $P(H)=\sum_{i\in H}p(i)$: Sum of target probabilities over set $H$
- $Q(H)=\sum_{\bar{i}\in H^{n}}p_{\operatorname{draft}}(\bar{i})$: Sum of draft probabilities over set $H^{n}$
- $f(H)=P(H)-Q(H)$: Difference between target and draft probabilities over set $H$
- $\pi^{\operatorname{Greedy}}_{p,p_{\operatorname{draft}}}$: The greedy verification algorithm
- $\alpha^{\operatorname{Greedy}}(p,p_{\operatorname{draft}})$: Acceptance rate for the greedy draft sampling method
- $C_{i,j}$: Matrix representation of joint distribution
- $(p(i)-p_{\operatorname{draft}}(i))_{+}$: The positive part of the difference
- $G_{H}(t)$: Generating function defined as $\prod_{i\in H}(1+q(i)t)$
- $W_{n,H}$: Coefficient of $t^{n}$ in $G_{H}(t)$
- $f(x|H)$: The marginal value of element x with respect to set $H$
- $\operatorname{Top}_{n-1}(q)$: The top n-1 tokens according to probability in $q$
- $S\in\mathbb{R}^{\Sigma\times\Sigma^{n}}$: Variables in the equivalent LP formulation
- $y\in\mathbb{R}^{\Sigma},z\in\mathbb{R}^{\Sigma^{n}}$: Dual variables
- $\pi(\cdot|j)$: The conditional distribution given $j$
- $\pi_{i,j}$: Individual elements of the joint distribution matrix
- <sup>¯</sup>$i_{2:}$: The sequence <sup>¯</sup>i with the first element removed
- $H_{i}$: Sets constructed by adding elements one by one
- $\sigma$: An ordering of $\Sigma$ used in the efficient computation algorithm
- $Coeff_{t^{n}}$: Coefficient of t<sup>n</sup> in a generating function

## F Additional Experiments

Table 3: Average generation length $\tau$ of different MDSD methods and their ratio $\Delta$ on MT-Bench based on Eagle framework.

| Method | # Drafts = 2, # Steps = 4 τ | # Drafts = 2, # Steps = 4 Δ | # Drafts = 4, # Steps = 3 τ | # Drafts = 4, # Steps = 3 Δ | EAGLE default sparse tree τ | EAGLE default sparse tree Δ |
|---|---|---|---|---|---|---|
| **T = 0.1** | | | | | | |
| RRS w/ replacement | 3.04 ± 0.02 | - | 2.83 ± 0.02 | - | 3.19 ± 0.03 | - |
| RRS w/o replacement | 3.27 ± 0.02 | 1.07 (± 0.02) × | 2.96 ± 0.02 | 1.05 (± 0.01) × | 3.42 ± 0.03 | 1.07 (± 0.02) × |
| SpecHub | 3.63 ± 0.02 | 1.19 (± 0.02) × | - | - | - | - |
| Greedy | 3.62 ± 0.02 | 1.19 (± 0.02) × | 3.39 ± 0.01 | 1.20 (± 0.02) × | 3.70 ± 0.03 | 1.16 (± 0.02) × |
| **T = 0.6** | | | | | | |
| RRS w/ replacement | 3.22 ± 0.02 | - | 3.11 ± 0.01 | - | 3.41 ± 0.02 | - |
| RRS w/o replacement | 3.52 ± 0.02 | 1.09 (± 0.02) × | 3.39 ± 0.01 | 1.09 (± 0.01) × | 3.71 ± 0.02 | 1.09 (± 0.02) × |
| SpecHub | 3.52 ± 0.02 | 1.09 (± 0.02) × | - | - | - | - |
| Greedy | 3.52 ± 0.02 | 1.09 (± 0.02) × | 3.45 ± 0.01 | 1.11 (± 0.01) × | 3.66 ± 0.02 | 1.07 (± 0.02) × |
| **T = 1.0** | | | | | | |
| RRS w/ replacement | 3.14 ± 0.02 | - | 3.09 ± 0.01 | - | 3.22 ± 0.02 | - |
| RRS w/o replacement | 3.22 ± 0.02 | 1.02 (± 0.02) × | 3.25 ± 0.01 | 1.05 (± 0.01) × | 3.43 ± 0.02 | 1.06 (± 0.02) × |
| SpecHub | 3.35 ± 0.02 | 1.07 (± 0.02) × | - | - | - | - |
| Greedy | 3.33 ± 0.02 | 1.06 (± 0.02) × | 3.34 ± 0.01 | 1.08 (± 0.01) × | 3.33 ± 0.02 | 1.03 (± 0.02) × |

**Remark 9.** *For # Drafts = 2, # Steps = 4, and $T=0.6$, three methods - RRS without replacement, SpecHub, and Greedy - show similar average generation lengths. After truncating to two decimal places, they appear to be the same. However, they are actually different numbers: 3.51781, 3.51944, 3.51975.*
