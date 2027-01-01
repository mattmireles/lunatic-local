# Global Resolution: Optimal Multi-Draft Speculative Sampling via Convex Minimization

> **Paper metadata**
>
> - **Authors:** Rahul Krishna Thomas, Arka Pal
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2025-11-19
> - **Identifier:** arXiv:2511.15898v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2511.15898v1)
> - **Ingest source:** `README/Papers/pdfs/global-resolution-optimal-multi-draft-speculative-sampling-via-convex-minimization.pdf` ([PDF](https://arxiv.org/pdf/2511.15898))
> - **Source SHA-256:** `d6144c28e5ccf1883c23e88ebc057c8526f0f1bb70d22e491f5c6c3dec0c340d`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2511.15898v1) — equations (52)–(146) and the intervening sentence following (76), checked against the PDF text layer; also twelve paragraphs with missing math glyphs in appendices A–R, matched against the PDF text; HTML SHA-256 `e9df2b4a7e0c77640a289c15e9aa3ac3702a98800bf5ee6466887f826795348f`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Multi-Draft Speculative Sampling: Canonical Decomposition and Theoretical Limits](./multi-draft-speculative-sampling-canonical-decomposition-and-theoretical-limits.md) — Check the scope of multi-draft acceptance bounds against the assumed proposal law.
- [SpecTr: Fast Speculative Decoding via Optimal Transport](./spectr-fast-speculative-decoding-via-optimal-transport.md) — Check the scope of multi-draft acceptance bounds against the assumed proposal law.
- **Papers:** [Dynamic Delayed Tree Expansion For Improved Multi-Path Speculative Decoding](./dynamic-delayed-tree-expansion-for-improved-multi-path-speculative-decoding.md) — cites this paper (arXiv:2511.15898)
- **Papers:** [UniVer: A Unified Perspective for Multi-step and Multi-draft Speculative Decoding](./univer-a-unified-perspective-for-multi-step-and-multi-draft-speculative-decoding.md) — cites this paper (arXiv:2511.15898)

---

# GLOBAL RESOLUTION: OPTIMAL MULTI-DRAFT SPECULATIVE SAMPLING VIA CONVEX MINIMIZATION 

**Rahul Krishna Thomas**<sup>1,2</sup> **Arka Pal**<sup>1</sup> 

{rahult, arka}@ritual.net 

1Ritual 

2Stanford University 

## ABSTRACT 

Speculative sampling reduces the latency of autoregressive decoding for target model LLMs without sacrificing inference quality, by using a cheap draft model to suggest a candidate token and a verification criterion to accept or resample this token. To improve acceptance and decoding efficiency, recent work has explored the multi-draft extension, where at each step _n_ draft tokens are generated, and the verification criterion is a distribution conditioned on these. When this criterion maximizes the probability of accepting some draft token, it is called the optimal transport (OT). However, finding the OT is difficult, as it is the solution of a linear program (OTLP) in over _V_<sup>_n_</sup> variables, with _V_ being the vocabulary size. Two recent theoretical works have reframed the OTLP in terms of importance sampling or subset selection. In this work, we prove that these formulations are equivalent to an exponentially large relaxed OTLP, so it remains infeasible to solve. Then, we reverse engineer subset selection to formulate the OTLP as a max-flow problem. With a novel application of polymatroid theory, we reduce the exponentially large OTLP to a convex optimization problem in at most _V_ variables. This allows us to devise an algorithm for optimal _n_ -draft speculative sampling when the _n_ tokens are chosen i.i.d. from a single draft model, which can be tuned to arbitrary accuracy. Finally, we measure acceptance rates and algorithm runtimes for various _n_ and top- _k_ draft sampling settings. Our findings give the first multi-draft algorithm with 90% acceptance and under 100 ms of overhead per generated token with negligible deviation from the target model distribution. 

## 1 INTRODUCTION 

Language models have demonstrated state-of-the-art performance over a wide variety of tasks, such as code generation, language processing, and complex reasoning (Zhu et al., 2024; Kasneci et al., 2023; Thirunavukarasu et al., 2023). Many transformer-based language model families, like GPT (Radford et al., 2018; 2019; Brown et al., 2020; OpenAI, 2023) and Llama (Touvron et al., 2023b;a), use autoregressive decoding, where tokens are generated sequentially. However, autoregressive decoding leads to significant computational bottlenecks. For LLMs with hundreds of billions of parameters, these bottlenecks are generally dominated by memory bandwidth, not raw FLOPs (Fu et al., 2024). 

Speculative sampling was proposed by Chen et al. (2023); Leviathan et al. (2023) to reduce the punitive costs of autoregressive decoding for an expensive target model. Motivated by speculative execution in compilers, this uses a light draft model to generate a draft sequence. Each token of the draft sequence is then accepted or resampled using a criterion, which ensures that the first resampled token and all prior accepted tokens follow the true target distribution. The greatest speedup is obtained by maximizing the acceptance probability, as accepted tokens are generated with essentially no inference overhead. 

Recent extensions of speculative sampling have fixed the draft sequence length to one **(single-step)** and focused on the theoretical properties of the **multi-draft** setting. In this setting, _n ≥_ 2 draft tokens are generated at the single draft sequence position, for example by sampling from one or more draft models. The _n_ corresponding target logits are efficiently computed in parallel, adding minimal overhead to a single target forward pass for reasonable batch sizes _n_ . Finally, a conditional distribution over the _n_ draft tokens (verification criterion) generates a verified token, which must respect the true target distribution. This conditional distribution is called the **optimal transport (OT)** when the verified token lies among the _n_ draft tokens with maximal probability, thereby giving the optimal acceptance probability and speedup. 

The first theoretical work in the multi-draft setting was by Sun et al. (2023), who proved that the OT is a solution to an **optimal transport linear program (OTLP)** . This LP has a number of variables exponential in the vocabulary size, so it is not even feasible to write down for large vocabularies. However, Khisti et al. (2025) recently compactified this into a two-step canonical decomposition: importance sampling and _single-draft_ speculative sampling. When _n_ = 2 draft tokens are sampled from one draft model, this leads to an explicit expression for the optimal acceptance probability. Concurrently, Hu et al. (2025) has reframed optimal acceptance as the solution to a subset selection problem, which matches this _n_ = 2 expression and generalizes it to _n ≥_ 3 draft tokens. 

While these works can compute optimal acceptance for _n ≥_ 2, they do not solve the OTLP. There is therefore, to the best of our knowledge, no exact _and_ efficient method to solve the OTLP and find the optimal verification criterion in multi-draft speculative sampling. The only known exact method is an LP solver, which has exponential time complexity for the OTLP. Existing _approximation_ algorithms such as K-SEQ (Sun et al., 2023), MSS (Miao et al., 2024), RSD (Jeon et al., 2024), and LP and vocabulary truncation (Khisti et al., 2025) cannot guarantee near-optimal speedups: K-SEQ has a (1 _−_ 1 _/e_ )-approximation guarantee, but the others have no formal guarantees. 

**Our main contribution is the first efficient algorithm to compute the OT to arbitrary accuracy when** _n ≥_ 2 **draft tokens are i.i.d. sampled from a draft model, in the single-step multi-draft setting.** Our algorithm is fast for much larger vocabularies and choices of _n_ than previous works, permitting higher acceptances rates. Altogether, our theoretical and experimental contributions are: 

- We show how the canonical decomposition (Khisti et al., 2025) of the OTLP is exactly equivalent to LP relaxation in the derivation of the subset selection formulation (Hu et al., 2025), unifying the current state-of-the-art in multi-draft theoretical literature. 

- We reverse the derivation in (Hu et al., 2025) to obtain a max-flow algorithm to compute the OT for arbitrary _p_ draft. While the max-flow network is enormous, one can compute feasible flows along source edges in near-linear time with a greedy polymatroid algorithm. With these flows set, the OT can be computed to arbitrary accuracy by solving a truncated convex minimization problem. This leads to our **global resolution** OT algorithm in the i.i.d. setting. 

- We compute optimal acceptance rates and algorithm runtimes for various choices of _n_ and top- _k_ sampling of the draft model in the i.i.d. setting. Our algorithm permits practical choices of _k_ and _n_ where acceptance rates are over 90% and average runtime is under 100 ms/token, whereas generic OTLP solvers can only achieve 84% in the same limit. Thus, we obtain a new state-of-the-art in _optimal_ multi-draft speculative sampling. 

## 2 RELATED WORK 

To improve the number of accepted tokens, most theoretical extensions of speculative sampling have been split into _multi-step_ and _multi-draft_ , which alter the verification or drafting mechanisms. 

In the multi-step setting, which was outlined in the first few speculative sampling works (Chen et al., 2023; Leviathan et al., 2023), the draft model autoregressively generates a _sequence_ of candidate tokens, and accepts the longest _prefix_ of tokens that pass verification. Some work has fixed verification as independent single-step verification, and focused on improving acceptance through smarter drafting, such as database retrieval (He et al., 2023), cascading (Chen et al., 2024), hierarchial drafting (Sun et al., 2024a), knowledge distillation (Zhou et al., 2023b; Liu et al., 2023), layer skipping (Zhang et al., 2023; Elhoushi et al., 2024), or multi-token sampler heads Gloeckle et al. (2024); Samragh et al. (2025). Other work has developed new verification protocols, such as tree Monte Carlo (Hu & Huang, 2024) and block verification (Sun et al., 2024b), with the latter shown to be naturally optimal. 

While most multi-step works are based on single-draft speculative sampling, tree-based attention frameworks (Sun et al., 2023; Spector & Re, 2023; Cai et al., 2024; Li et al., 2024) extend to the multi-draft setting by creating a draft _tree_ of token sequences. Our work instead focuses on the **single-step, multi-draft** setting, which is key to improving these frameworks. For example, SpecTr (Sun et al., 2023) can use _any_ single-step, multi-draft method, e.g. an approximate OTLP solver like K-SEQ. By improving the single-step OTLP solver, we see efficiency gains in multi-step SpecTr. 

## 3 BACKGROUND ON MULTI-DRAFT SPECULATIVE SAMPLING 

For a review of multi-draft speculative sampling, see Section A. Here, we review the theory of single-step multi-draft speculative sampling, which is primarily based on the OTLP (Sun et al., 2023) and its subset selection formulation (Hu et al., 2025). 

### 3.1 THE OPTIMAL TRANSPORT LP 

Many multi-draft procedures respect the target model distribution (e.g. K-SEQ), but we are interested in the one with greatest speedup. In the single-step setting, the parameters of this optimal sampling procedure are solutions to an **optimal transport linear program (OTLP)** (Sun et al., 2023). In terms of the number of draft models _n_ , the target model distribution _p_ over the vocabulary _V_ , and the _n_ -token draft distribution _p_ draft over _V_<sup>_n_</sup> , the OTLP has _V_<sup>_n_+1</sup> nonnegative variables _Ci,i_<sup>for</sup> _i ∈V, i ∈V_<sup>_n_</sup> and is written as:

$$
\max_{C\succeq 0}\ \sum_{i\in V}\sum_{\mathbf{i}\in A_i} C_{i,\mathbf{i}}
\quad\text{s.t.}\quad
\sum_{\mathbf{i}\in V^n} C_{i,\mathbf{i}} = p(i)\ \forall i\in V,\qquad
\sum_{i\in V} C_{i,\mathbf{i}} = p_{\mathrm{draft}}(\mathbf{i})\ \forall \mathbf{i}\in V^n.
\tag{1}
$$ 



Here, _Ai_ = _{i ∈V_<sup>_n_</sup> : _i ∈_ set( _i_ ) _}_ is the incidence set of each _i ∈V_ over all drafted _n_ -tuples. The optimal objective value is the **optimal acceptance rate** _α_<sup>_∗_</sup> , and the optimal parameters _C_<sup>_∗_</sup> give a joint distribution _π_ ( _i, i_ ) over _V × V_<sup>_n_</sup> with marginals _p, p_ draft. The **optimal transport (OT)** is the induced conditional distribution _π_ ( _i|i_ ), which gives the probability of verifying _i ∈V_ given _n_ draft-sampled tokens _i ∈V_<sup>_n_</sup> . Solving the OTLP in this form is infeasible due to its exponential size, even for _n_ = 2 and _V_ as small as 1000: see Section 7. 

### 3.2 SUBSET SELECTION FORMULATION 

Computing the optimal objective of the OTLP can be far simpler than solving it. Hu et al. (2025) show this by reducing the optimal acceptance computation to subset selection (Equation (4)) for any _p_ draft. This allows them to bypass the OTLP and quickly solve for _α_<sup>_∗_</sup> for some choices of _p_ <u>draft (see</u> Section 5.1). To do this, they form a **relaxed OTLP** in nonnegative variables _Si,i_<sup>for</sup><sup>_i ∈V,_</sup> _i ∈V_<sup>_n_</sup> :

$$
\begin{aligned}
\max_{S\succeq 0}\ \sum_{i\in V}\sum_{\mathbf{i}\in V^n} S_{i,\mathbf{i}}
\quad\text{s.t.}\quad
&\sum_{\mathbf{i}\in V^n} S_{i,\mathbf{i}} \le p(i) && \forall i\in V,\\
&\sum_{i\in V} S_{i,\mathbf{i}} \le p_{\mathrm{draft}}(\mathbf{i}) && \forall \mathbf{i}\in V^n,\\
&S_{i,\mathbf{i}} = 0 && \forall i\in V,\ \mathbf{i}\notin A_i.
\end{aligned}
\tag{2}
$$ 



One can get an OTLP solution **_C_**<sup>_∗_</sup> from a relaxed OTLP solution **_S_**<sup>_∗_</sup> with _residuals_ :

$$
C^*_{i,\mathbf{i}} = S^*_{i,\mathbf{i}} + \frac{p^{\mathrm{res}}(i)\,p^{\mathrm{res}}_{\mathrm{draft}}(\mathbf{i})}{\sum_{j\in V} p^{\mathrm{res}}(j)},\qquad
p^{\mathrm{res}}(i) = p(i) - \sum_{\mathbf{i}\in V^n} S^*_{i,\mathbf{i}},\qquad
p^{\mathrm{res}}_{\mathrm{draft}}(\mathbf{i}) = p_{\mathrm{draft}}(\mathbf{i}) - \sum_{i\in V} S^*_{i,\mathbf{i}}.
\tag{3}
$$ 



They then dualize the relaxed OTLP and simplify it to the following. We defer details to Section E. **Theorem 3.1** (Hu et al. (2025)) **.** _The optimal acceptance rate α_<sup>_∗_</sup> _can be computed as_

$$
\alpha^* = 1 + \min_{H\subseteq V}\psi(H),\qquad
\psi(H) = \sum_{i\in H} p(i) - \sum_{\mathbf{i}\in H^n} p_{\mathrm{draft}}(\mathbf{i}).
\tag{4}
$$ 



## 4 CANONICAL DECOMPOSITION BY RELAXED LP 

The main result of Khisti et al. (2025) is the **canonical decomposition** of the OT: it can be split into importance sampling and single-draft speculative sampling. First, after sampling the _n_ draft tokens _i ∼ p_ draft, one samples a token in set( _i_ ) using an importance-weighted distribution _β_ ( _i|i_ ). Then, one applies single-draft speculative sampling from Chen et al. (2023); Leviathan et al. (2023) on _i_ . Canonical decomposition thus computes the OT by solving a non-linear _β_ -optimization problem. 

In this section, we prove that solving the _β_ -optimization problem is mathematically equivalent to solving the relaxed OTLP from Equation (2). The optimal importance sampling parameters in the canonical decomposition can be formed by normalizing the optimal relaxed LP parameters **_S_**<sup>_∗_</sup> in non-degenerate cases, and choosing a uniform split in degenerate cases. The proof is in Section B. **Theorem 4.1.** _Define D ⊆V_<sup>_n_</sup> _to be the set of i ∈V_<sup>_n_</sup> _where all Si,_<sup>_∗_</sup> _i_<sup>= 0</sup><sup>_in Equation_(2)</sup><sup>_.Then_</sup>

$$
\beta(i\mid\mathbf{i}) =
\begin{cases}
\dfrac{S^*_{i,\mathbf{i}}}{\sum_{j\in V} S^*_{j,\mathbf{i}}}, & \mathbf{i}\notin D,\\[6pt]
\dfrac{\mathbf{1}[i\in\operatorname{set}(\mathbf{i})]}{|\operatorname{set}(\mathbf{i})|}, & \mathbf{i}\in D,
\end{cases}
\tag{5}
$$ 



_solve the importance sampling optimization problem in canonical decomposition._ 

Thus, canonical decomposition provides no computational advantage over the relaxed OTLP. 

## 5 OPTIMAL MULTI-DRAFT SPECULATIVE SAMPLING BY MAX-FLOW 

Much of the work by Hu et al. (2025) employs subset selection (Equation (4)) to efficiently compute the optimal acceptance _α_<sup>_∗_</sup> = 1 + _ψ_ ( _H_<sup>_∗_</sup> ) for some _p_ draft schemes. However, they do not have a method for computing the OT efficiently from _H_<sup>_∗_</sup> . They only solve for the OT when _p_ draft is _greedy_ (choose the top _n −_ 1 tokens in a draft model _q_ and sample the last without replacement), by directly solving the OTLP<sup>1</sup> . Excluding this _p_ draft, there is no known method which computes the OT for _n ≥_ 2 and is faster than directly solving the OTLP or relaxed OTLP with an LP solver; this includes canonical decomposition, since Theorem 4.1 shows it reduces to the relaxed OTLP. 

In this section, we formulate a more efficient method to solve the OT, using _H_<sup>_∗_</sup> . We first enumerate cases where efficient computation of _H_<sup>_∗_</sup> is possible, building on Hu et al. (2025). Then, we show how solving for **_S_**<sup>_∗_</sup> in the relaxed OTLP is a max-flow problem. Finally, we reverse the subset selection derivation using complementary slackness, to obtain a more compact _feasibility_ max-flow problem that depends on _H_<sup>_∗_</sup> . This allows simplification of Equation (3) to a sparser form. 

### 5.1 EFFICIENT RECOVERY OF _H_<sup>_∗_</sup> 

Computing _α_<sup>_∗_</sup> reduces to minimizing the set function _ψ_ : 2<sup>_V_</sup> _→_ R defined in Equation (4). While this is NP-hard for general _ψ_ , there are polynomial-time approaches (Iwata, 2008; Orlin, 2009) when _ψ_ is **submodular** . In their work, Hu et al. (2025) show submodularity holds if _p_ draft samples i.i.d. _n_ times from a single draft distribution _q_ . In Section C, we generalize their argument to _p_ draft that samples independently from _any n_ draft distributions. These polynomial-time algorithms are often impractical for large _V_ , but the use of top- _p/k_ sampling on the draft model(s) can restrict the domain _V_ and make this feasible. Also, when _n_ = 2, minimizing _ψ_ is _submodular_ quadratic psuedo-boolean optimization (QBPO), where far more efficient algorithms exist: see Section D for more details. 

When _p_ draft samples i.i.d. from _q_ , Hu et al. (2025) are able to improve on standard submodular algorithms to obtain an _O_ ( _V_ log _V_ ) approach. They show that it suffices to sort _i ∈V_ in decreasing order of _q_ ( _i_ ) _/p_ ( _i_ ), and select the _prefix_ of this list which minimizes _ψ_ . We will mainly be concerned with this setting, rather than general submodular _ψ_ setting, which we leave to future work. 

### 5.2 MAX-FLOW REDUCTION OF RELAXED OTLP 

We now describe the relaxed OTLP (Equation (2)) as a max-flow problem. Max-flow solvers are much faster than general LP solvers here, as we empirically demonstrate in Section 7. 

Define a bipartite network Ω with source _s_ , left vertices _V_ , right vertices _V_<sup>_n_</sup> , and sink _t_ . We draw edges _s → i_ with capacity _p_ ( _i_ ) for _i ∈V_ , edges _i → i_ with capacity _∞_ for _i ∈V, i ∈ Ai_ , and edges _i → t_ with capacity _p_ draft( _i_ ) for _i ∈V_<sup>_n_</sup> . Considering variables _Si,i_<sup>as flows along</sup><sup>_i →_</sup> _i_ , we see the capacity constraints exactly reduce to the inequalities in the relaxed OTLP, and the maximization objective is the same as maximizing the flow. The zero equality constraints are handled by the fact that we only draw edges _i → i_ if _i ∈ Ai_ . Thus, **_S_**<sup>_∗_</sup> can be computed by running max-flow on Ω. 

> 1Here, only _O_ ( _V_ ) possible draft _n_ -tuples can be sampled, rather than _V n_ , so the OTLP is feasible to solve. 

### 5.3 OPTIMIZING MAX-FLOW WITH COMPLEMENTARY SLACKNESS 

While the max-flow formulation is advantageous over a general LP solver, it can still be prohibitive for large _V_<sup>_n_</sup> . Is there any way to use information like _H_<sup>_∗_</sup> to reduce the size of the network Ω? We find the answer is affirmative through complementary slackness, a method to reverse the dualization step in Section 3.2. For background on the dualization and the proof of below, see Section E. 

**Theorem 5.1.** _Any nonnegative_ **_S_**<sup>_∗_</sup> _defined over V × V_<sup>_n_</sup> _satisfies the following system,_

$$
\begin{aligned}
\sum_{\mathbf{i}\notin (H^*)^n} S^*_{i,\mathbf{i}} &\le p(i) && \forall i\notin H^*,\\
\sum_{i\notin H^*} S^*_{i,\mathbf{i}} &= p_{\mathrm{draft}}(\mathbf{i}) && \forall \mathbf{i}\notin (H^*)^n,
\end{aligned}
\tag{6a}
$$

$$
\begin{aligned}
\sum_{\mathbf{i}\in (H^*)^n} S^*_{i,\mathbf{i}} &= p(i) && \forall i\in H^*,\\
\sum_{i\in H^*} S^*_{i,\mathbf{i}} &\le p_{\mathrm{draft}}(\mathbf{i}) && \forall \mathbf{i}\in (H^*)^n,
\end{aligned}
\tag{6b}
$$

$$
\begin{aligned}
S^*_{i,\mathbf{i}} &= 0 && \forall i\in H^*,\ \mathbf{i}\notin (H^*)^n,\\
S^*_{i,\mathbf{i}} &= 0 && \forall i\in V,\ \mathbf{i}\notin A_i,
\end{aligned}
\tag{6c}
$$ 





_if and only if it is an optimal solution to the relaxed OTLP._ 

Once we eliminate all zero variables in Equation (6c) from the top two lines, we call Equation (6a) the **outer system** and Equation (6b) the **inner system** . These are independent, as the former has terms with _i̸ ∈ H_<sup>_∗_</sup> _, i̸ ∈_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> _, i ∈ Ai_ and the latter has terms with _i ∈ H_<sup>_∗_</sup> _, i ∈_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> _, i ∈ Ai_ . In the same way as the relaxed OTLP, these represent max-flow problems over a bipartite network: see Section F for a proof of this equivalence. Thus, we can solve the outer and inner systems by creating corresponding flow networks, solving for the max-flow, and then recovering the variables along the _∞_ -capacity edges. To form the flow network for the outer system, we restrict Ω from Section 5.2 to left vertices _V \ H_<sup>_∗_</sup> and right vertices _V_<sup>_n_</sup> _\_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> . For the inner system, we restrict Ω to left vertices _H_<sup>_∗_</sup> and right vertices ( _H_<sup>_∗_</sup> )<sup>_n_</sup> . The complexity of these networks depends on _H_<sup>_∗_</sup> . 

Finally, to compute **_C_**<sup>_∗_</sup> from the full **_S_**<sup>_∗_</sup> given by the outer and inner system solutions, we use Equation (3). In fact, the equality conditions in Theorem 5.1 tell us some residuals are zero:

$$
p^{\mathrm{res}}(i) = 0\ \forall i\in H^*,\qquad p^{\mathrm{res}}_{\mathrm{draft}}(\mathbf{i}) = 0\ \forall \mathbf{i}\notin (H^*)^n.
\tag{7}
$$ 



Thus, when we sample the _n_ -tuple of draft tokens _ω ∈V_<sup>_n_</sup> , and aim to compute the slice of the OT _π_ ( _·|ω_ ) along this _n_ -tuple, we only need to solve for the variables _Ci,ω_<sup>_∗_for</sup><sup>_i ∈V_, which simplify to</sup>

$$
C^*_{i,\omega} =
\begin{cases}
S^*_{i,\omega}, & i\in\operatorname{set}(\omega),\\[4pt]
\dfrac{p^{\mathrm{res}}_{\mathrm{draft}}(\omega)}{\sum_{j\in V} p^{\mathrm{res}}(j)}\cdot p^{\mathrm{res}}(i), & i\notin H^*,\ \omega\in (H^*)^n,\\[4pt]
0, & \text{else},
\end{cases}
\tag{8}
$$ 



by application of Equation (3). In fact, by independence of the outer and inner systems, examining the variables above, **we only need to solve the outer system if** _ω̸ ∈_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> . When _H_<sup>_∗_</sup> is large, this is a significant speedup, as the outer system network is far smaller than the one in Section 5.2. 

## 6 NEAR-LINEAR SAMPLING VIA GLOBAL RESOLUTION 

Our max-flow reduction of complementary slackness shows that for arbitrary _p_ draft, we should not expect to be able to compute **_C_**<sup>_∗_</sup> in less time than the max-flow approach. Across all flow networks we constructed, the capacities were _p_ ( _i_ ) _, p_ draft( _i_ ) for _i ∈V, i ∈V_<sup>_n_</sup> , which are essentially free parameters. Thus, a faster algorithm would likely require a faster general max-flow solver. 

However, when _p_ draft is formed by i.i.d. sampling from a draft model _q_ , we can exploit additional structure to solve the complementary slackness system efficiently. First, we show how to compute feasible values of the outer residuals _p_<sup>res</sup> ( _i_ ) for _i ∈V \ H_<sup>_∗_</sup> , using polymatroid theory. This turns all conditions in Theorem 5.1 involving _p_ ( _i_ ) into equalities. Once these are equalities, there exists a solution to the outer and inner systems parametrized by variables _αi_ for _i ∈V \ H_<sup>_∗_</sup> and _i ∈ H_<sup>_∗_</sup> , such that each row of the solution is a softmax over a slice of variables. These variables can be computed by minimizing associated convex functions. We call this approach **global resolution** . While this is not efficient for large _V_ , by truncating the convex functions to a smaller subset of variables, we can solve an approximate optimization problem with negligible accuracy loss. 

Global resolution (Algorithm 1) follows three key steps. For discussion on non-i.i.d. extensions of these steps, such as to distinct independent drafts or sampling without replacement, see Section S. 

1. We solve for _H_<sup>_∗_</sup> _⊆V_ . As per Section 5.1, existing methods (Hu et al., 2025) allow recovery of _H_<sup>_∗_</sup> in _O_ ( _V_ log _V_ ) time, so we take access to _H_<sup>_∗_</sup> for granted throughout this section. 

2. With _H_<sup>_∗_</sup> , we solve for the outer residuals _p_<sup>res</sup> ( _i_ ) for _i ∈V \ H_<sup>_∗_</sup> in the outer system. This can be done in _O_ ( _V_ log _V_ ) time with polymatroid theory, as in Section 6.1. This allows us to replace the _p_ ( _i_ ) upper bounds in Equation (37a) with equalities to _pi_ = _p_ ( _i_ ) _− p_<sup>res</sup> ( _i_ ). 

3. We solve _truncated_ convex minimization problems in Theorem 6.4 (requires _pi_ from above) and Theorem 6.5 to find approximate global solutions to the outer and inner systems<sup>2</sup> . These problems are defined for general truncated variables sets _T_ in Section 6.2. In Section 6.3, we show how to carefully choose _T_ , and then compute the OT from the convex solutions, to get strong provable approximation guarantees. We also show in Section K how to keep the convex problems under _O_ ( _|T |_<sup>_n_</sup> _/n_ !) variables and generally speed up minimization. 

Prior to our work, progress had only been made on step 1. Knowledge of only _H_<sup>_∗_</sup> allows computation of the optimal acceptance _α_<sup>_∗_</sup> = _ψ_ ( _H_<sup>_∗_</sup> ), but not the optimal verification algorithm itself. 

Excluding step 3, our algorithm is _O_ ( _V_ log _V_ ). The runtime of step 3 is quite variable, and can depend significantly on the _p_ and _q_ distributions. In some cases, the minimum truncation size _|T |_ required to achieve a good provable approximation is too large to run on the order of milliseconds, so we terminate global resolution early. Nevertheless, in practice (Table 1), this is not prohibitive. 

### 6.1 OUTER RESIDUAL LP 

From Equation (7), there are two classes of nontrivial residuals: the outer residuals _p_<sup>res</sup> ( _i_ ) for _i ∈V \ H_<sup>_∗_</sup> , and the inner residuals _p_<sup>res</sup> draft<sup>(</sup> _i_ ) for _i ∈_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> . While solving for the inner residuals is difficult<sup>3</sup> , we can compute outer residuals with the **outer residual LP** (Theorem 6.1, see Section G). **Theorem 6.1** (Outer Residuals) **.** _We have_ 0 _≤ pi ≤ p_ ( _i_ ) _for i ∈V \ H_<sup>_∗_</sup> _are feasible in_

$$
\sum_{i\in S} p_i \le \sum_{i\in S} p(i) + \psi(V\setminus S) \quad \forall S\subseteq V\setminus H^*,
\tag{9}
$$ 



_with equality at S_ = _V \ H_<sup>_∗_</sup> _, if and only if p_<sup>_res_</sup> ( _i_ ) = _p_ ( _i_ ) _− pi are feasible in the outer system._ 

This LP has up to 2<sup>_V_</sup> constraints, so it is infeasible to even write down. Fortunately, most of these constraints are redundant when _ψ_ is submodular. By applying polymatroid theory (see Section H), we get a closed-form solution by taking consecutive differences of minimums of _ψ_ . 

**Theorem 6.2.** _Suppose ψ is submodular. Fix any ordering {v_ 1 _, . . . , vk} of V \ H_<sup>_∗_</sup> _. Then_

$$
p_{v_i} = p(v_i) + \min_{T\supseteq H_{i+1}}\psi(T) - \min_{T\supseteq H_i}\psi(T) \quad \forall i\in[k].
\tag{10}
$$ 



_is a solution to Theorem 6.1, where Hi_ = _H_<sup>_∗_</sup> _∪{vi, . . . , vk} for each i ∈_ [ _k_ ] _._ 

Computing the min _ψ_ terms is extremely prohibitive, since there are _O_ ( _V_ ) of them, so we could require up to _V_ submodular minimization calls. However, for the i.i.d. _p_ draft construction, each call can be made _O_ ( _V_ log _V_ ) with a procedure that evaluates _ψ_ across prefixes of a sorted list, by following the _q_ -convexity approach in Section 4.2 of Hu et al. (2025) verbatim. 

> 2As mentioned at the end of Section 5.3, we only need to solve the outer system if _ω̸ ∈_ ( _H ∗_ ) _n_ . 

> 3This is primarily due to the exponential number of inner residuals. Even if _p_ draft is i.i.d., it is not guaranteed that some _p_<sup>res</sup> draft<sup>admits a similar i.i.d.structure, without additional assumptions on</sup><sup>_p_and</sup><sup>_q_.</sup> 

**Lemma 6.3.** _Suppose pdraft is formed by sampling i.i.d. from q. Fix subsets A ⊆ B ⊆V. Then_

$$
\min_{A\subseteq S\subseteq B}\psi(S) = \min_{0\le i\le |B\setminus A|}\psi(L_i\cup A),
\tag{11}
$$ 



_where Li is the ith prefix of B \ A when its elements x are sorted by decreasing q_ ( _x_ ) _/p_ ( _x_ ) _._ 

We can further optimize this to a _total_ runtime of _O_ ( _V_ log _V_ ) across all calls, by exploiting the fact that the ordering of _V \ H_<sup>_∗_</sup> in Theorem 6.2 is arbitrary. By selecting _v_ 1 _, . . . , vk_ in _increasing_ order of _q_ ( _·_ ) _/p_ ( _·_ ), we know from Lemma 6.3 that each min _T ⊇Hi ψ_ ( _T_ ) lies among _ψ_ ( _Hi_ ) _, . . . , ψ_ ( _H_ 1). Thus, using cumulative minimums, we can get all min _ψ_ terms in _O_ ( _V_ log _V_ ). 

### 6.2 TRUNCATED OUTER AND INNER CONVEX SOLVERS 

Once we have computed feasible values for the outer system residuals _p_<sup>res</sup> ( _i_ ) = _p_ ( _i_ ) _− pi_ for _i ∈V \ H_<sup>_∗_</sup> (Theorem 6.2), we can turn all _p_ ( _i_ ) upper bounds in the outer system (Equation (6a)) into _pi_ equality bounds. Our key observation is that as the outer system is feasible, it has some **global low-dimensional solution** parametrized over _V \ H_<sup>_∗_</sup> . The rows of this solution are formed by taking the softmax of slices of the parameters, and the parameter values can be computed to arbitrary accuracy by minimizing a truncated convex function as in Theorem 6.4 (proof in Section I), 

**Theorem 6.4** (Outer Convex Solver) **.** _Fix ϵ >_ 0 _and T ⊆V \ H_<sup>_∗_</sup> _. Define_ Φ _T_ : R<sup>_V\H∗_</sup> _→_ R _by:_

$$
\Phi_T((\alpha_i)_{i\in V\setminus H^*}) = \sum_{\mathbf{i}\in (H^*\cup T)^n\setminus (H^*)^n} p_{\mathrm{draft}}(\mathbf{i})\log\left(\sum_{i\in\operatorname{set}(\mathbf{i})\setminus H^*} e^{\alpha_i}\right) - \sum_{i\in T} p_i\alpha_i.
\tag{12}
$$ 



_This is constant over αi for i̸ ∈ T . Then there is some_ ( _αi_<sup>_∗_)</sup><sup>_i∈V\H∗such that_</sup>

$$
\|\nabla\Phi_T((\alpha_i^*)_{i\in V\setminus H^*})\|_1 \le \epsilon + \epsilon_T,\qquad
\epsilon_T = 1 - \left(\sum_{i\in H^*\cup T} q(i)\right)^n.
\tag{13}
$$ 



_Furthermore, for any_ ( _αi_ ) _i∈V\H ∗ , the following variables solve the outer system,_

$$
S_{i,\mathbf{i}} = \frac{e^{\alpha_i}}{\sum_{j\in\operatorname{set}(\mathbf{i})\setminus H^*} e^{\alpha_j}}\cdot p_{\mathrm{draft}}(\mathbf{i}) \quad \forall i\in\operatorname{set}(\mathbf{i})\setminus H^*,\ \mathbf{i}\in V^n\setminus (H^*)^n.
\tag{14}
$$ 



_with at most ∥∇_ Φ _T_ (( _αi_ ) _i∈V\H ∗_ ) _∥_ 1 + 3 _ϵT total L1 deviation from the p_ ( _i_ ) _equality constraints._ 

The inner system can be approached similarly, but the function now includes a slack term<sup>4</sup> , as we have not solved for the inner residuals _p_<sup>res</sup> draft<sup>(</sup> _i_ ). The proof can be found in Section J. 

**Theorem 6.5** (Inner Convex Solver) **.** _Fix ϵ >_ 0 _and T ⊆ H_<sup>_∗_</sup> _. Define_ Θ _T_ : R<sup>_H∗_</sup> _→_ R _by:_

$$
\Theta_T((\alpha_i)_{i\in H^*}) = \sum_{\mathbf{i}\in T^n} p_{\mathrm{draft}}(\mathbf{i})\log\left(1+\sum_{i\in\operatorname{set}(\mathbf{i})} e^{\alpha_i}\right) - \sum_{i\in T} p(i)\alpha_i.
\tag{15}
$$ 



_This is constant over αi for i ∈ H_<sup>_∗_</sup> _\ T . Then there is some_ ( _αi_<sup>_∗_)</sup><sup>_i∈H∗such that_</sup>

$$
\|\nabla\Theta_T((\alpha_i)_{i\in H^*})\|_1 \le \epsilon + \gamma_T,\qquad
\gamma_T = \left(\sum_{i\in H^*} q(i)\right)^n - \left(\sum_{i\in T} q(i)\right)^n.
\tag{16}
$$ 



_Furthermore, for any_ ( _αi_ ) _i∈H ∗ , the following variables solve the inner system,_

$$
S_{i,\mathbf{i}} = \frac{e^{\alpha_i}}{1+\sum_{j\in\operatorname{set}(\mathbf{i})} e^{\alpha_j}}\cdot p_{\mathrm{draft}}(\mathbf{i}) \quad \forall i\in\operatorname{set}(\mathbf{i}),\ \mathbf{i}\in (H^*)^n.
\tag{17}
$$ 



_with at most ∥∇_ Θ _T_ (( _αi_ ) _i∈H ∗_ ) _∥_ 1 + 3 _γT total L1 deviation from the p_ ( _i_ ) _equality constraints._ 

> 4We cannot do this for the outer system. This solver has one variable for each equality constraint. However, the outer system has exponentially many ( _|V_<sup>_n_</sup> _\_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> _|_ ) equalities before outer residual computation. Thus, the polymatroid approach is necessary to make even a truncated convex solver practical for the outer system. 

**Algorithm 1:** Global Resolution 

**Input:** _V, p, q, n_ , error threshold _τ_ , draft count _n_ , drafted _n_ -tuple _ω_ = ( _ω_ 1 _, . . . , ωn_ ) _∼ q_ ( _·_ ) **Output:** Optimal transport slice _π_ ( _·|ω_ ) 

- **1** Compute _H_<sup>_∗_</sup> from _p, q, V, n_ as in Section 5.1 

- **2** Compute _pi_ for all _i ∈V \ H_<sup>_∗_</sup> from _p, q, V, n_ as in Theorem 6.2 and Lemma 6.3 

- **3 if** _ω_ 1 _, . . . , ωn ∈ H_<sup>_∗_</sup> **then** 

- **4** Choose minimal _T ⊆ H_<sup>_∗_</sup> such that _γT ≤ τ_ 

- **5** Find inner system variables _Si,i_<sup>using Theorem 6.5, stop at</sup><sup>_∥∇_Θ</sup><sup>_T ∥_1</sup><sup>_≤_5</sup><sup>_τ_</sup> 

- **6 return** normalized _C·,ω_ from _Si,i_<sup>and</sup><sup>_pi_in Lemma 6.6</sup> 

- **7** Choose minimal _T ⊆ H_<sup>_∗_</sup> such that _ϵT ≤ τ_ 

- **8** Find outer system variables _Si,i_<sup>using Theorem 6.4, stop at</sup><sup>_∥∇_Φ</sup><sup>_T ∥_1</sup><sup>_≤_5</sup><sup>_τ_</sup> 

- **9 return** normalized _C·,ω_ from _Si,i_<sup>in Lemma 6.6</sup> 

In essence, solving for a global softmax solution in complementary slackness reduces to minimizing (finding a point with near-zero gradient) a convex function defined over variables in the truncated set _T_ : this is Φ _T_ for the outer system and Θ _T_ for the inner system. When minimizing Φ _T_ and Θ _T_ , the total deviation from the _p_ ( _i_ ) equality constraints is guaranteed to fall under 5 _ϵT_ and 5 _γT_ , respectively, by setting _ϵ_ = _ϵT , γT_ in the solvers and using the gradient existence statements from the theorems. 

When we increase the size of _T_ , the error bounds _ϵT_ and _γT_ (the **tunable errors** ) approach zero. Thus, we can approximate the true complementary slackness solution to arbitrary accuracy. To prevent excessive runtime, we may **terminate early** if the size _|T |_ of the convex minimization problem exceeds a preset threshold, or a maximum iteration count in the minimization algorithm is reached. Due to space constraints, we clarify these details and our minimization approach in Section K. 

### 6.3 TRUNCATION SELECTION AND APPROXIMATION GUARANTEES 

Once we have used the outer and inner convex solvers to compute the approximation **_S_** to the real complementary slackness solution **_S_**<sup>_∗_</sup> (all variables not in these systems are zero), we plug in the former into Equation (3) to obtain an approximation **_C_** to the real optimal transport solution **_C_**<sup>_∗_</sup> :

$$
C_{i,\mathbf{i}} =
\begin{cases}
S_{i,\mathbf{i}}, & i\in\operatorname{set}(\mathbf{i}),\\[4pt]
\dfrac{p(i)-p_i}{\sum_{j\in V\setminus H^*}(p(j)-p_j)}\cdot\left(p_{\mathrm{draft}}(\mathbf{i})-\sum_{j\in\operatorname{set}(\mathbf{i})} S_{j,\mathbf{i}}\right), & i\notin H^*,\ \mathbf{i}\in (H^*)^n,\\[4pt]
0, & \text{else},
\end{cases}
\tag{18}
$$ 



The following lemma (proof in Section L) ensures that the tunable errors in Theorem 6.4 and Theorem 6.5 translate directly to bounds on deviations in the OTLP solution and acceptance rates. **Lemma 6.6** (Approximation Guarantee) **.** _Solve for pi over i ∈V \ H_<sup>_∗_</sup> _as in Theorem 6.2. Using these values, let Si,i_<sup>_be defined as in Theorem 6.4 with L11 deviation α and Theorem 6.5 with L1_</sup> _deviation β. Then Ci,i_<sup>_as defined in Equation_(18)</sup><sup>_satisfies the OTLP, with up to α_+ 2</sup><sup>_βtotal L1_</sup> _deviation in the p_ ( _i_ ) _equality constraints and α_ + _β total deviation in the optimal acceptance rate._ 

Using the guaranteed 5 _ϵT_ and 5 _γT_ deviations for the outer and inner solvers, we can therefore choose suitable _T_ to ensure the tunable errors _ϵT , γT_ do not exceed a specified error threshold _τ_ , as Lemma 6.6 ensures that sampling from the OT induced by this approximate **_C_** will deviate by at most 15 _τ_ from the true target distribution in L1 distance, and deviate from the optimal acceptance rate by at most 10 _τ_ . We present the full global resolution algorithm with the error threshold in Algorithm 1. 

## 7 EXPERIMENTS 

In this section we empirically test the efficacy of our new algorithms for i.i.d. multi-draft, single-step setting. First, we show that optimal acceptance rates can substantially increase with a higher number of drafts _n_ , and larger _k_ in top- _k_ sampling of the draft model. We then compare our algorithms’ solve times against a standard LP solver for various _k, n_ . Our algorithms are practical for a much wider range of _k, n_ , achieving state-of-the-art optimal acceptance rates in multi-draft speculative sampling. Details on our setup for both acceptance and solve time experiments are given in Section M. 

### 7.1 OPTIMAL ACCEPTANCE FOR INCREASING _k_ AND _n_ 

For our target and draft models, we use the pairs Gemma-2 27B/2B and Llama-3 70B/8B (Touvron et al., 2023a; Team, 2024). We test _n ≤_ 10 and _k ∈{_ 10 _,_ 100 _, . . . ,_ 10<sup>_⌊_log</sup><sup>_V ⌋_</sup> _, V }_ . Note that top- _k_ sampling truncates the vocabulary _V_ to size _k_ in the **relaxed OTLP** , so that compute-heavy baseline approaches like LP and max-flow solvers remain feasible. For more detail, see Section N. 

Our results are shown in Figure 1. We observe significant improvements in acceptance as _k_ increases from 10 to 1000: for example, a marginal increase from 0.8 to 0.95 means nearly 10% more tokens are generated at no extra cost. However, there are diminishing returns for _k ≥_ 10000. Thus, top- _k_ sampling is a viable method to reduce OTLP complexity without sacrificing acceptance. There is also a steady improvement from increasing _n_ for larger _k_ , demonstrating the utility of higher draft counts. 





Figure 1: Optimal acceptance rates from _n_ i.i.d drafts with top- _k_ sampling with _n_ with target/draft pairs of Gemma-2 27B/2B and Llama-3 70/8B. Increasing _k_ improves acceptance rate significantly up to _k_ = 1000, and increasing _n_ also results in steady increase in optimal acceptance. 

Further, in Section O, we compare these acceptance rates to those for the greedy construction by Hu et al. (2025), described at the start of Section 5. For both Gemma-2 and Llama-3, we find that i.i.d. acceptance rates are higher than greedy for _k ≥_ 100, with improvements near 2% for larger _k_ and _n_ . 

|(_k, n_)|**General LP**|**Max-Flow**|**Opt. Max-Flow**|**G.R. (**_τ_ = 10<sup>_−_3</sup>**)**|**G.R. (**_τ_ = 10<sup>_−_4</sup>**)**|
|---|---|---|---|---|---|
|(10, 2)|4.07|**2.45**|2.51|5.27 (98%)|7.62 (93%)|
|(10, 3)|30.14|**3.80**|3.88|17.35 (98%)|23.95 (87%)|
|(10, 4)|4000+|74.21|74.37|**40.30 (97%)**|54.84 (86%)|
|(10, 5)|400000+|10000+|10000+|**70.75 (96%)**|94.79 (85%)|
|(100, 2)|4000+|72.28|63.03|**23.92 (38%)**|25.47 (23%)|
|(100, 3)|400000+|200000+|200000+|**30.52 (23%)**|38.44 (14%)|
|(1000, 2)|OOM|400000+|400000+|**34.94 (31%)**|47.46 (15%)|



Table 1: Average Llama-3 solve times (ms/token) over _k, n_ , for the five i.i.d. OTLP solvers. General LP and max-flow are baselines, and optimized max-flow and global resolution ( _τ_ = 10<sup>_−_3</sup> _,_ 10<sup>_−_4</sup> ) are ours. Lower numbers are better. Red numbers are lower bounds from small scale tests due to excessive runtime. Global resolution can be 10,000+ times faster than others. Global resolution deviates from the target distribution by at most 15 _τ_ in L1 distance, and from optimal acceptance by at most 10 _τ_ . We include success rates for global resolution as it can terminate early sometimes. 

### 7.2 OTLP SOLVE TIME EXPERIMENTS 

Here, we compute empirical average solve times (per token) for the _relaxed OTLP_ across 40 random prompts from each dataset, for five methods: **(1)** a general LP solver, **(2)** a max-flow solver (Section 5.2), **(3)** an optimized max-flow solver (Section 5.3, but using normal max-flow when solving both inner and outer systems for stability), **(4)** global resolution (Section 6) with _τ_ = 0.001, and **(5)** global resolution with _τ_ = 0.0001. Lemma 6.6 ensures **(4)** and **(5)** deviate from the target distribution by at most 0.015 and 0.0015 in L1 distance, and are within 0.01 and 0.001 of optimal acceptance. 

Our compared average solve times for Llama-3 are shown in Table 1. For global resolution, we also include solve success rates, since it can terminate early. We only include ( _k, n_ ) pairs where at least one of the first three solvers finishes in under ten minutes per token. We see that the global resolution solver is sometimes nearly ten thousand times faster than the other three methods, with runtimes always under 100 ms/token. In Section P, Gemma-2 results show a similar trend. 

Finally, in Table 2, we enforce average time limits of 10 and 100 ms/token, and compute the acceptance for each solver’s best ( _k, n_ ) setting that adheres to the limit. Since global resolution can fail, we default to the best of solvers **(1)** , **(2)** , **(3)** in this case, and only keep settings whose aggregate average runtime falls under the time limit. For Llama-3, global resolution with _τ_ = 0.001 and _τ_ = 0.0001 achieve 1.03% and 0.47% higher acceptances than the other solvers for 100 ms/token, and 1.71% and 1.16% higher acceptances for 10 ms/token. While the improvements for Gemma-2 are smaller, they are significant. Thus, global resolution is the state-of-the-art OTLP solver. 

| **Limit** | **Llama-3** |  |  |  | **Gemma-2** |  |  |  |
|---|---|---|---|---|---|---|---|---|
| (ms/tok) | **Gen. LP** | **M.F.** | **G.R.** | **G.R.** | **Gen. LP** | **M.F** | **G.R.** | **G.R.** |
|  |  |  | _τ_ = 10<sup>_−_3</sup> | _τ_ = 10<sup>_−_4</sup> |  |  | _τ_ = 10<sup>_−_3</sup> | _τ_ = 10<sup>_−_4</sup> |
|10|82.53%|83.94%|**85.65%**|85.10%|79.03%|80.69%|**81.90%**|81.35%|
|100|83.94%|89.01%|**90.04%**|89.46%|80.69%|85.83%|**86.60%**|86.07%|



Table 2: Best acceptance rates for baseline solvers (general LP) and ours (max-flow, optimized max-flow, global resolution with _τ_ = 10<sup>_−_3</sup> _,_ 10<sup>_−_4</sup> ) on Llama-3 and Gemma-2 under average solve time limits of 10 and 100 ms/token. Optimized max-flow numbers are the same as max-flow. 

### 7.3 TEMPERATURE EXPERIMENTS 

All results above are for the temperature 1 sampling of the target model. In Section Q, we extend our acceptance rate analysis to temperature 0.2 _,_ 0.4 _,_ 0.6 _,_ 0.8 target sampling on Gemma-27B/2B. We find that for temperatures below 0.8, increasing _k_ from 10 rarely improves the optimal acceptance rate. This has the implication that approaches other than global resolution (general LP, max-flow, optimized max-flow) can be efficient and achieve high acceptance in low temperature settings. 

In Section Q, we also plot the solve time and success rate of global resolution with _τ_ = 10<sup>_−_4</sup> as temperature varies. We find that global resolution has significantly lower failure rates and solve times at low temperatures, because truncation can both be efficient and give a robust approximation for more concentrated distributions. In other words, our results use the worst setting for global resolution. 

### 7.4 MULTI-STEP EXPERIMENTS 

We extend our method to the multi-step framework SpecTr (Sun et al., 2023) to evaluate the real-world latency of global resolution. Our results are shown in Section R, alongside theoretical explanations of how global resolution errors scale with draft block length in the multi-step setting. We see that global resolution is highly effective when integrated into multi-step frameworks, improving walltime decoding by nearly 2 _×_ compared to the baseline, even when using a naive OTLP heuristic in failure cases. By using better OTLP solvers, such as K-SEQ (Sun et al., 2023), in such failure cases, we expect further decoding improvements to materialize. 

## 8 CONCLUSION 

Building on previous theoretical work in multi-draft speculative sampling, we derived a complementary slackness system to solve for the optimal transport (OT) parameters. We showed how this could speed up max-flow OT solvers through an approach called global resolution. We empirically demonstrated our algorithm achieved high acceptance rates with little overhead. Future work could examine the efficacy of this algorithm in the multi-step setting, or extend it to non-i.i.d. draft settings. 

## REPRODUCIBILITY STATEMENT 

The majority of work is theoretical, and can be verified through the in-depth proofs we have provided in Appendices B to J. While the details behind our convex minimization approach are not included in the main body due to space constraints, we provide all necessary information to reproduce the gradient descent approach for our convex solvers in Section K. This includes our simplification of the functions to minimize, how to efficiently compute gradient values, what open-source minimizer to use, what thresholds are set, and how many iterations to run. We also describe our precise machine setup, dataset composition, and LP and max-flow solvers for baseline approaches in Section M, and we describe our experimental approach in Section 7. 

## REFERENCES 

- Yuri Boykov and Vladimir Kolmogorov. An experimental comparison of min-cut/max-flow algorithms for energy minimization in vision. _IEEE Transactions on Pattern Analysis and Machine Intelligence_ , 26(9):1124–1137, 2004. doi: 10.1109/TPAMI.2004.60. 

- Arne Brøndsted and Ralph Tyrrell Rockafellar. On the subdifferentiability of convex functions. _Proceedings of the American Mathematical Society_ , 16(4):605–611, 1965. 

- Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. In _Advances in Neural Information Processing Systems_ , volume 33, pp. 1877–1901, 2020. 

- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. Medusa: Simple llm inference acceleration framework with multiple decoding heads. _arXiv preprint arXiv:2401.10774_ , 2024. 

- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_ , 2023. 

- Mark Chen, Jerry Tworek, Heewoo Jun, et al. Evaluating large language models trained on code. _arXiv preprint arXiv:2107.03374_ , 2021. 

- Ziyi Chen, Xiaocong Yang, Jiacheng Lin, Chenkai Sun, Kevin Chang, and Jie Huang. Cascade speculative drafting for even faster llm inference. _Advances in Neural Information Processing Systems_ , 37:86226–86242, 2024. 

- Karl Cobbe, Vineet Kosaraju, Mohammad Ostendorf, et al. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_ , 2021. 

- Mostafa Elhoushi, Akshat Shrivastava, Diana Liskovich, Basil Hosmer, Bram Wasti, Liangzhen Lai, Anas Mahmoud, Bilge Acun, Saurabh Agarwal, Ahmed Roman, et al. Layerskip: Enabling early exit inference and self-speculative decoding. _arXiv preprint arXiv:2404.16710_ , 2024. 

- Yichao Fu, Peter Bailis, Ion Stoica, and Hao Zhang. Break the sequential dependency of llm inference using lookahead decoding. _arXiv preprint arXiv:2402.02057_ , 2024. 

- David Gale. A theorem on flows in networks. In _Classic Papers in Combinatorics_ , pp. 259–268. Springer, 1957. 

- Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, and Gabriel Synnaeve. Better & faster large language models via multi-token prediction. _arXiv preprint arXiv:2404.19737_ , 2024. 

- Zhenyu He, Zexuan Zhong, Tianle Cai, Jason D Lee, and Di He. Rest: Retrieval-based speculative decoding. _arXiv preprint arXiv:2311.08252_ , 2023. 

- Alan J Hoffman and Joseph B Kruskal. Integral boundary points of convex polyhedra. In _50 Years of Integer Programming 1958-2008: From the Early Years to the State-of-the-Art_ , pp. 49–76. Springer, 2009. 

- Zhengmian Hu and Heng Huang. Accelerated speculative sampling based on tree monte carlo. In _Forty-first International Conference on Machine Learning_ , 2024. 

- Zhengmian Hu, Tong Zheng, Vignesh Viswanathan, Ziyi Chen, Ryan A Rossi, Yihan Wu, Dinesh Manocha, and Heng Huang. Towards optimal multi-draft speculative decoding. _arXiv preprint arXiv:2502.18779_ , 2025. 

- Qi Huangfu and Julian AJ Hall. Parallelizing the dual revised simplex method. _Mathematical Programming Computation_ , 10(1):119–142, 2018. 

- Satoru Iwata. Submodular function minimization. _Mathematical Programming_ , 112:45–64, 2008. 

- Wonseok Jeon, Mukul Gagrani, Raghavv Goel, Junyoung Park, Mingu Lee, and Christopher Lott. Recursive speculative decoding: Accelerating llm inference via sampling without replacement. _arXiv preprint arXiv:2402.14160_ , 2024. 

- Enkelejda Kasneci, Kathrin Seßler, Stefan Küchemann, Maria Bannert, Daryna Dementieva, Frank Fischer, Urs Gasser, Georg Groh, Stephan Günnemann, Eyke Hüllermeier, Stephan Krusche, Gitta Kutyniok, Tilman Michaeli, Claudia Nerdel, Juergen Pfeffer, Oleksandra Poquet, Michael Sailer, Albrecht Schmidt, Tina Seidel, and Gjergji Kasneci. Chatgpt for good? on opportunities and challenges of large language models for education. _Learning and Individual Differences_ , 103: 102274, 01 2023. doi: 10.1016/j.lindif.2023.102274. 

- Ashish J Khisti, MohammadReza Ebrahimi, Hassan Dbouk, Arash Behboodi, Roland Memisevic, and Christos Louizos. Multi-draft speculative sampling: Canonical decomposition and theoretical limits. In _The Thirteenth International Conference on Learning Representations_ , 2025. 

- Vladimir Kolmogorov and Ramin Zabih. What energy functions can be minimized via graph cuts? _IEEE Transactions on Pattern Analysis and Machine Intelligence_ , 26(2):147–159, 2004. doi: 10.1109/TPAMI.2004.1262177. 

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _International Conference on Machine Learning_ , pp. 19274–19286. PMLR, 2023. 

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. Eagle: Speculative sampling requires rethinking feature uncertainty. _arXiv preprint arXiv:2401.15077_ , 2024. 

- Xiaoxuan Liu, Lanxiang Hu, Peter Bailis, Alvin Cheung, Zhijie Deng, Ion Stoica, and Hao Zhang. Online speculative decoding. _arXiv preprint arXiv:2310.07177_ , 2023. 

- Alex Mallen, Akari Asai, Victor Zhong, et al. When not to trust language models: Investigating effectiveness of parametric and non-parametric memories. _arXiv preprint arXiv:2212.10511_ , 2022. 

- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, et al. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3_ , pp. 932–949, 2024. 

- OpenAI. Gpt-4 technical report. _arXiv preprint arXiv:2303.08774_ , 2023. 

- James B Orlin. A faster strongly polynomial time algorithm for submodular function minimization. _Mathematical Programming_ , 118(2):237–251, 2009. 

- Tiago P. Peixoto. The graph-tool python library. _figshare_ , 2014. doi: 10.6084/m9.figshare.1164194. URL http://figshare.com/articles/graph_tool/1164194. 

- Alec Radford, Karthik Narasimhan, Tim Salimans, and Ilya Sutskever. Improving language understanding by generative pre-training. https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf, 2018. 

- Alec Radford, Jeff Wu, Rewon Child, David Luan, Dario Amodei, and Ilya Sutskever. Language models are unsupervised multitask learners. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf, 2019. 

- Mohammad Samragh, Arnav Kundu, David Harrison, Kumari Nishu, Devang Naik, Minsik Cho, and Mehrdad Farajtabar. Your llm knows the future: Uncovering its multi-token prediction potential. _arXiv preprint arXiv:2507.11851_ , 2025. 

- Alexander Schrijver et al. _Combinatorial optimization: polyhedra and efficiency_ , volume 24. Springer, 2003. 

- Liwei Shen, Ruoxi Tao, Jinchang Ye, et al. Wildjailbreak: A dataset of adversarial chatbot jailbreak prompts. _arXiv preprint arXiv:2406.18510_ , 2024. 

- Benjamin Spector and Chris Re. Accelerating llm inference with staged speculative decoding. _arXiv preprint arXiv:2308.04623_ , 2023. 

- Hanshi Sun, Zhuoming Chen, Xinyu Yang, Yuandong Tian, and Beidi Chen. Triforce: Lossless acceleration of long sequence generation with hierarchical speculative decoding. _arXiv preprint arXiv:2404.11912_ , 2024a. 

- Ziteng Sun, Ananda Theertha Suresh, Jae Hun Ro, Ahmad Beirami, Himanshu Jain, and Felix Yu. Spectr: Fast speculative decoding via optimal transport. _Advances in Neural Information Processing Systems_ , 36:30222–30242, 2023. 

- Ziteng Sun, Uri Mendlovic, Yaniv Leviathan, Asaf Aharoni, Jae Hun Ro, Ahmad Beirami, and Ananda Theertha Suresh. Block verification accelerates speculative decoding. _arXiv preprint arXiv:2403.10444_ , 2024b. 

- Gemma Team. Gemma 2: Improving open language models at a practical size. _arXiv preprint arXiv:2408.00118_ , 2024. 

- Arun James Thirunavukarasu, Darren Shu Jeng Ting, Kabilan Elangovan, Laura Gutierrez, Ting Fang Tan, and Daniel Shu Wei Ting. Large language models in medicine. _Nature Medicine_ , 29: 1930–1940, 2023. doi: 10.1038/s41591-023-02459-w. URL https://www.nature.com/articles/s41591-023-02459-w. Review Article, Published: 17 July 2023. 

- Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Naman Goyal, Eric Hambro, Haoran Azhar, Alice Rodriguez, et al. Llama 2: Open foundation and fine-tuned chat models. _arXiv preprint arXiv:2310.11387_ , 2023a. 

- Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Haoran Azhar, et al. Llama: Open and efficient foundation language models. _arXiv preprint arXiv:2302.13971_ , 2023b. 

- Pauli Virtanen, Ralf Gommers, Travis E Oliphant, Matt Haberland, Tyler Reddy, David Cournapeau, Evgeni Burovski, Pearu Peterson, Warren Weckesser, Jonathan Bright, et al. Scipy 1.0: fundamental algorithms for scientific computing in python. _Nature Methods_ , 17(3):261–272, 2020. 

- Jun Zhang, Jue Wang, Huan Li, Lidan Shou, Ke Chen, Gang Chen, and Sharad Mehrotra. Draft & verify: Lossless large language model acceleration via self-speculative decoding. _arXiv preprint arXiv:2309.08168_ , 2023. 

- Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, et al. Instruction-following evaluation for large language models. _arXiv preprint arXiv:2311.07911_ , 2023a. 

- Yongchao Zhou, Kaifeng Lyu, Ankit Singh Rawat, Aditya Krishna Menon, Afshin Rostamizadeh, Sanjiv Kumar, Jean-François Kagy, and Rishabh Agarwal. Distillspec: Improving speculative decoding via knowledge distillation. _arXiv preprint arXiv:2310.08461_ , 2023b. 

- Wenhao Zhu, Hongyi Liu, Qingxiu Dong, Jingjing Xu, Shujian Huang, Lingpeng Kong, Jiajun Chen, and Lei Li. Multilingual machine translation with large language models: Empirical results and analysis, 2024. URL https://arxiv.org/abs/2304.04675. 

## A REVIEW OF SINGLE-STEP SPECULATIVE SAMPLING 

Single-draft speculative sampling aims to accelerate the autoregressive decoding of an expensive target model _Mp_ with a cheaper draft model _Mq_ , which share a common vocabulary _V_ of size _V_ . In autoregressive decoding, the token context _c_ induces target and draft distributions _p_ ( _x|c_ ) _, q_ ( _y|c_ ). Note that top- _p/k_ and temperature sampling simply change how _p, q_ are computed from the logits _Mp_ ( _c_ ) _, Mq_ ( _c_ ), so these can be plugged into any speculative sampling method. 

Now, a joint coupling _π_ ( _x, y_ ) of _p, q_ is any joint distribution over _V × V_ with marginal distributions _p, q_ . Each coupling induces a transport _π_ ( _x|y_ ) from _q_ to _p_ , which is a conditional distribution where sampling _y_ 0 _∼ q_ ( _y_ ) and _x_ 0 _∼ π_ ( _x|y_ 0) is equivalent to sampling _x_ 0 _∼ p_ ( _x_ ). In speculative sampling, one samples a candidate token from the draft distribution _q_ and passes it through the transport induced by some valid coupling _π_ , to ensure the output matches the target distribution _p_ . 

The full _single-step_ procedure is as follows. The key assumption which allows speculative sampling to improve latency is that computing _p_ ( _x|c_ ) _, p_ ( _x|c, y_ 0) in parallel is not much slower than computing _p_ ( _x|c_ ) alone, since LLM inference is often memory-bound rather than compute-bound. 

1. Given a context _c_ , sample _y_ 0 _∼ q_ ( _y|c_ ) from the draft model. 

2. Compute target probabilities _p_ ( _x|c_ ) _, p_ ( _x|c, y_ 0) in parallel. 

3. Sample _x_ 0 _∼ π_ ( _x|y_ 0) for some valid transport _π_ , and append it to the context _c_ . 

4. If _x_ 0 = _y_ 0, sample a token from _p_ ( _y|c, x_ 0) and append it to the context _c_ . 

Thus, whenever $x_{0}=y_{0}$ above, we generate two tokens (steps 3 and 4) at the cost of essentially one target forward pass, obtaining nearly a $2\times$ speedup. This means to maximize the speedup and achieve optimal single-draft speculative sampling, one must maximize $\mathbb{P}(x_{0}=y_{0})=\sum_{x\in\mathcal{V}}\pi(x,x)$, achieved for the optimal transport $\pi^{*}$. This is called the acceptance rate, the probability that the $q$-sampled token is not altered by the transport. In the original speculative sampling work, Chen et al. (2023); Leviathan et al. (2023) computed a closed-form expression for $\pi^{*}$ based on $p(x|c),q(x|c)$.

Sun et al. (2023) extended this procedure to single-step _multi-draft_ , by replacing _q_ ( _x|c_ ) with a general _n_ -token distribution _p_ draft( **_y_** _|c_ ) over **_y_** _∈V_<sup>_n_</sup> , which can be formed by i.i.d. sampling one draft model, independently sampling different draft models, or a variety of other methods. Now, a joint coupling _π_ ( _x,_ **_y_** ) of _p, p_ draft is a joint distribution over _V × V_<sup>_n_</sup> with marginals _p, p_ draft, which induces a transport _π_ ( _x|_ **_y_** ) from _p_ draft to _p_ . Here, the key assumption we make is slightly stronger: that computing _p_ ( _x|c_ ) _, p_ ( _x|c, y_ 0) _, . . . , p_ ( _x|c, yn−_ 1) is parallel is not much slower than computing _p_ ( _x|c_ ) alone. This is generally true as long as _n_ is not too large. The procedure is: 

1. Given a context _c_ , sample ( _y_ 0 _, . . . , yn−_ 1) _∼ p_ draft( **_y_** _|c_ ) from the draft scheme. 

2. Compute target probabilities _p_ ( _x|c_ ) _, p_ ( _x|c, y_ 0) _, . . . , p_ ( _x|c, yn−_ 1) in parallel. 

3. Sample _x_ 0 _∼ π_ ( _x|y_ 0 _, . . . , yn−_ 1) for some valid transport _π_ , and append it to the context _c_ . 

4. If _x_ 0 _∈{y_ 0 _, . . . , yn−_ 1 _}_ , sample a token from _p_ ( _y|c, x_ 0) and append it to the context _c_ . 

Similar to the single-draft case, we now get a nearly 2 _×_ speedup whenever _x_ 0 _∈{y_ 0 _, . . . , yn−_ 1 _}_ . Thus, we want to maximize the probability that _x_ 0 lies among the _n_ sampled draft tokens, which is the multi-draft _acceptance rate_ . Combined with the conditions necessary for _π_ to be a valid joint coupling, this leads to the OTLP formulation. 

## B EQUIVALENCE OF CANONICAL DECOMPOSITION AND RELAXED LP 

We first state canonical decomposition. Note that the _β_ -optimization problem below is exponentially large and is not an LP, so it is infeasible to solve without truncating _V_ , as Khisti et al. (2025) do. **Theorem B.1.** _(Khisti et al., 2025) Define variables β_ ( _i|i_ ) _for i ∈V_<sup>_n_</sup> _, i ∈V, set to zero for i̸ ∈ set_ ( _i_ ) _. Then the β which solves the following gives the optimal importance sampling parameters:_

$$
\max_{\beta\succeq 0}\ \sum_{i\in V}\min\left(p(i),\ \sum_{\mathbf{i}\in V^n}\beta(i\mid\mathbf{i})\,p_{\mathrm{draft}}(\mathbf{i})\right)
\quad\text{s.t.}\quad
\sum_{i\in V}\beta(i\mid\mathbf{i}) = 1\ \forall \mathbf{i}\in V^n.
\tag{19}
$$ 



_In fact, the objective value achieved by this optimal β is the optimal acceptance rate α_<sup>_∗_</sup> _._ 

Now, we prove Theorem 4.1, by showing that our defined _Si,_<sup>_∗_</sup> _i_<sup>satisfy the constraints above.</sup> 

_Proof._ We first show these satisfy the constraints of Theorem B.1. Indeed, these are all nonnegative. Also, by the relaxed LP constraints, we have _Si,_<sup>_∗_</sup> _i_<sup>=0forall</sup> _i̸ ∈ Ai_ . Thus, by definition of the incidence set _Ai_ , and considering the first and second cases in the _β_ definition, we have _β_ ( _i|i_ ) = 0 if _i̸ ∈_ set( _i_ ). Furthermore, for all _i ∈V_<sup>_n_</sup> , we see that

$$
\sum_{i\in V}\beta(i\mid\mathbf{i}) = \sum_{i\in V}\frac{S^*_{i,\mathbf{i}}}{\sum_{j\in V}S^*_{j,\mathbf{i}}} = 1
\tag{20}
$$ 



in the case that _i̸ ∈ D_ . We also see that

$$
\sum_{i\in V}\beta(i\mid\mathbf{i}) = \sum_{i\in\operatorname{set}(\mathbf{i})}|\operatorname{set}(\mathbf{i})|^{-1} + \sum_{i\notin\operatorname{set}(\mathbf{i})} 0 = 1
\tag{21}
$$ 



if _i ∈ D_ . Thus, all constraints are satisfied. 

Now, we show that the objective value with these _β_ in Theorem B.1 is at least the optimal objective value with **_S_**<sup>_∗_</sup> in the relaxed LP. This will complete the proof, as the optimal objective values in Theorem B.1 and the relaxed LP are both _α_<sup>_∗_</sup> . To show this, we use the other relaxed LP constraints. By the the second inequality constraint,

$$
\sum_{\mathbf{i}\in V^n}\beta(i\mid\mathbf{i})\,p_{\mathrm{draft}}(\mathbf{i}) \ge \sum_{\mathbf{i}\notin D}\beta(i\mid\mathbf{i})\,p_{\mathrm{draft}}(\mathbf{i}) = \sum_{\mathbf{i}\notin D}\frac{S^*_{i,\mathbf{i}}\,p_{\mathrm{draft}}(\mathbf{i})}{\sum_{j\in V}S^*_{j,\mathbf{i}}} \ge \sum_{\mathbf{i}\notin D}S^*_{i,\mathbf{i}}
\tag{22}
$$ 



for all _i ∈V_ . Furthermore, for all _i ∈V_<sup>_n_</sup> , the first inequality constraint in the relaxed LP shows that

$$
\min\left(p(i),\ \sum_{\mathbf{i}\notin D}S^*_{i,\mathbf{i}}\right) = \sum_{\mathbf{i}\notin D}S^*_{i,\mathbf{i}}.
\tag{23}
$$ 



Therefore, the objective in Theorem B.1 is _at least_

$$
\sum_{i\in V}\sum_{\mathbf{i}\notin D}S^*_{i,\mathbf{i}} = \sum_{\mathbf{i}\notin D}\sum_{i\in V}S^*_{i,\mathbf{i}} = \sum_{\mathbf{i}\in V^n}\sum_{i\in V}S^*_{i,\mathbf{i}} = \alpha^*.
\tag{24}
$$ 



This completes the proof that our defined _β_ are optimal. 

## C COMPUTING _H_<sup>_∗_</sup> FOR INDEPENDENT DRAFTS IS SUBMODULAR MINIMIZATION 

Here, we show that the subset selection problem _α_<sup>_∗_</sup> = 1 + min _H⊆V ψ_ ( _H_ ) is an instance of submodular minimization when _p_ draft is formed by independently sampling from _q_ 1 _, . . . , qn_ to get _n_ tokens. This generalizes the work of Hu et al. (2025), who proved this in the case _q_ 1 = _. . ._ = _qn_ . 

**Theorem C.1.** _When pdraft independently samples from q_ 1 _, . . . , qn, the set function ψ in submodular._ 

_Proof._ First, we can define _ψ_ ( _H_ ) = _P_ ( _H_ ) _− Q_ ( _H_ ), where

$$
P(H) = \sum_{i\in H} p(i),\qquad Q(H) = \sum_{\mathbf{i}\in H^n} p_{\mathrm{draft}}(\mathbf{i}).
\tag{25}
$$ 



Then, because _p_ draft( _i_ 1 _, . . . , in_ ) = _q_ 1( _i_ 1) _· · · qn_ ( _in_ ), we have

$$
Q(H) = \sum_{i_1,\ldots,i_n\in H}\prod_{j=1}^n q_j(i_j) = \prod_{j=1}^n\left(\sum_{i\in H} q_j(i)\right).
\tag{26}
$$ 



Note that _P_ ( _H_ 1 _∩ H_ 2) + _P_ ( _H_ 1 _∪ H_ 2) = _P_ ( _H_ 1) + _P_ ( _H_ 2) for any _H_ 1 _, H_ 2 _⊆V_ , so _P_ is a modular function. Thus, to show _ψ_ = _P − Q_ is _submodular_ , it suffices to show that _Q_ is _supermodular_ . 

To this end, take any $H_{1},H_{2}\subseteq\mathcal{V}$. We want to show $Q(H_{1}\cap H_{2})+Q(H_{1}\cup H_{2})\geq Q(H_{1})+Q(H_{2})$. For each $j=1,\ldots,n$, denote $a_{j}=\sum_{i\in H_{1}}q_{j}(i)$, $b_{j}=\sum_{i\in H_{2}}q_{j}(i)$, and $c_{j}=\sum_{i\in H_{1}\cap H_{2}}q_{j}(i)$. Then, we see $a_{j}+b_{j}-c_{j}=\sum_{i\in H_{1}\cup H_{2}}q_{j}(i)$, and $a_{j},b_{j}\geq c_{j}\geq 0$ by nonnegativity of $q_{j}$. The condition we want to show is equivalent to

$$
\prod_{j=1}^n(a_j+b_j-c_j) + \prod_{j=1}^n c_j \ge \prod_{j=1}^n a_j + \prod_{j=1}^n b_j.
\tag{27}
$$ 



Now, define the sums _B_ and _C_ as

$$
B = \sum_{A\subseteq[n],\,A\neq\emptyset}\left[\prod_{i\in A}(a_i-c_i)\prod_{i\in[n]\setminus A} b_i\right],
\tag{28}
$$

$$
C = \sum_{A\subseteq[n],\,A\neq\emptyset}\left[\prod_{i\in A}(a_i-c_i)\prod_{i\in[n]\setminus A} c_i\right].
\tag{29}
$$ 



We can see _B ≥ C_ by comparing corresponding terms in the sum, since each _bj ≥ cj ≥_ 0 and each _aj − cj ≥_ 0. Furthermore, we have the following identities by straightforward expansion of products of terms of the form _aj − cj_ + _⋆_ :

$$
\prod_{j=1}^n(a_j-c_j+b_j) = \prod_{j=1}^n b_j + B,
\tag{30}
$$

$$
\prod_{j=1}^n(a_j-c_j+c_j) = \prod_{j=1}^n c_j + C.
\tag{31}
$$ 





Subtracting these and using _B ≥ C_ gives

$$
\prod_{j=1}^n(a_j+b_j-c_j) - \prod_{j=1}^n a_j \ge \prod_{j=1}^n b_j - \prod_{j=1}^n c_j,
\tag{32}
$$ 



as desired, which completes the proof. 

## D COMPUTING _H_<sup>_∗_</sup> FOR _n_ = 2 INDEPENDENT DRAFTS IS SUBMODULAR QPBO 

Here, we describe the reduction of _H_<sup>_∗_</sup> computation to submodular quadratic psuedo-boolean optimization (QPBO) when _p_ draft samples independently from _n_ = 2 draft models _q_ 1 _, q_ 2. By writing _ψ_ ( _H_ ) in the same form as in Section C, but now for the case _n_ = 2, we see

$$
\psi(H) = \sum_{i\in H}p(i) - \left(\sum_{i\in H}q_1(i)\right)\left(\sum_{i\in H}q_2(i)\right).
\tag{33}
$$ 



Denote the indicator vector **_x_** with _xi_ = **1** [ _i ∈ H_ ] for each _i ∈V_ . Then this becomes

$$
\rho(\mathbf{x}) = \sum_{i\in V}p(i)x_i + \sum_{i\in V}\sum_{j\in V}q_1(i)q_2(j)x_i x_j.
\tag{34}
$$ 



Minimizing _ψ_ ( _H_ ) over all _H ⊆V_ is thus equivalent to minimizing _ρ_ ( **_x_** ) over all binary vectors **_x_** _∈{_ 0 _,_ 1 _}_<sup>_V_</sup> . This is precisely the form of QPBO, and we already know _ψ_ is submodular from Section C, so it is indeed an instance of submodular QPBO. 

Our submodular QPBO instance is dense, with _n_ = _V_ variables and _m_ = _O_ ( _V_<sup>2</sup> ) pairwise terms. By previous work, this reduces to a single _s − t_ min-cut computation (Kolmogorov & Zabih, 2004). Using a max-flow algorithm, the theoretical runtime is _O_ ( _m_<sup>_√_</sup> _<u>n</u>_ <u>)</u> = _O_ ( _V_<sup>2</sup><sup>_._5</sup> ). In fact, practical implementations like the push-relabel algorithm can achieve near-quadratic runtime (Boykov & Kolmogorov, 2004). This is far better than the general submodular minimization algorithm (Orlin, 2009), which takes _O_ ( _V_<sup>5</sup> _E_ + _V_<sup>6</sup> ) = _O_ ( _V_<sup>6</sup> ) time, where _E_ = _O_ ( _V_ ) is the time complexity of evaluating _ψ_ . 

## E COMPLEMENTARY SLACKNESS DERIVATION 

We first review the details of dualization and simplification to subset selection, starting from the relaxed OTLP (Equation (2)). These details are necessary to formulate complementary slackness. 

_Proof._ Dualizing the relaxed OTLP gives the **dual LP** . The zero equality constraints correspond to eliminating entries of **_x_** , and can be ignored. So, to transform to the dual, one introduces a variable for each inequality constraint, say _yi_ for constraints over _i ∈V_ , and _zi_ for constraints over _i ∈V_<sup>_n_</sup> :

$$
\min_{y,z\succeq 0}\left[\sum_{i\in V}y_i p(i) + \sum_{\mathbf{i}\in V^n}z_{\mathbf{i}}\,p_{\mathrm{draft}}(\mathbf{i})\right]
\quad\text{s.t.}\quad
y_i + z_{\mathbf{i}} \ge 1\ \forall i\in V,\ \mathbf{i}\in A_i.
\tag{35}
$$ 



Finally, to reduce the dual LP, Hu et al. (2025) observe that the inequality constraints form a TUM matrix. Any LP with integral inequality bounds and such constraints has an _integral_ optimal solution (Hoffman & Kruskal, 2009). Also, any _yi ≥_ 2 or _zi_<sup>_≥_2 can be reduced to 1 while upholding each</sup> constraint _yi_ + _zi_<sup>_≥_1 and not increasing the objective value:this means that some optimal solution</sup> is _binary_ . Then, denoting _H_ = _{i ∈V_ : _yi_ = 1 _}_ , one can compute optimal **_y_** _,_ **_z_** _given fixed H_ as:

$$
y_i =
\begin{cases}
1, & i\in H,\\
0, & i\notin H,
\end{cases}
\qquad
z_{\mathbf{i}} =
\begin{cases}
1, & \mathbf{i}\notin H^n,\\
0, & \mathbf{i}\in H^n.
\end{cases}
\tag{36}
$$ 



Putting this back into the dual LP and simplifying gives the **subset selection** formulation. 

Now, we provide a proof of Theorem 5.1, which makes use of the idea of _complementary slackness_ . Primal and dual LPs have the same optimal objective value, and complementary slackness allows one to get from any optimal solution of the dual to some optimal solution of the primal. This asserts that the following two conditions are equivalent for any pair of _feasible_ solutions ( **_α_**<sup>_∗_</sup> _,_ **_β_**<sup>_∗_</sup> ) to the primal and dual LPs: **(A)** **_α_**<sup>_∗_</sup> is optimal in the primal LP and **_β_**<sup>_∗_</sup> is optimal in the dual LP, and **(B)** each variable in **_α_**<sup>_∗_</sup> _,_ **_β_**<sup>_∗_</sup> is zero, or its corresponding inequality constraint in the other LP is an equality. 

In our case, considering the primal and dual LPs as the relaxed OTLP and its dual, we already have the optimal solution **_β_**<sup>_∗_</sup> to the dual from Equation (36) and the _H_<sup>_∗_</sup> computation. Thus, computing an optimal primal solution **_α_**<sup>_∗_</sup> is equivalent to jointly solving the complementary slackness constraints in **(B)** alongside the feasibility constraints for **_α_**<sup>**_∗_**</sup> in the primal LP. 

_Proof._ For the relaxed OTLP and its dual LP, complementary slackness constraints become:

$$
y_i^* = 0 \quad\text{or}\quad \sum_{\mathbf{i}\in V^n}S^*_{i,\mathbf{i}} = p(i)\quad \forall i\in V,
\tag{37a}
$$

$$
z_{\mathbf{i}}^* = 0 \quad\text{or}\quad \sum_{i\in V}S^*_{i,\mathbf{i}} = p_{\mathrm{draft}}(\mathbf{i})\quad \forall \mathbf{i}\in V^n,
\tag{37b}
$$

$$
S^*_{i,\mathbf{i}} = 0 \quad\text{or}\quad y_i^* + z_{\mathbf{i}}^* = 1\quad \forall i\in V,\ \mathbf{i}\in V^n.
\tag{37c}
$$ 







Given the optimal solution **_y_**<sup>_∗_</sup> _,_ **_z_**<sup>_∗_</sup> to the dual LP, we only need to solve this system, alongside the original constraints in the primal (relaxed) LP, to obtain the optimal solution **_S_**<sup>_∗_</sup> to the primal LP. This can be done by using the binary vector expressions for **_y_**<sup>_∗_</sup> _,_ **_z_**<sup>_∗_</sup> in terms of _H_<sup>_∗_</sup> in Equation (36). First, for Equation (37a), observe that _yi_<sup>_∗_</sup> _̸_<sup>= 0 if and only if</sup><sup>_i ∈H∗_.Thus, it is equivalent to</sup>

$$
\sum_{\mathbf{i}\in V^n}S^*_{i,\mathbf{i}} = p(i)\quad \forall i\in H^*.
\tag{38}
$$ 



Next, for Equation (37b), recall that _zi_<sup>_∗_</sup> _̸_<sup>= 0 if and only if</sup> _i̸ ∈_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> . So, this condition becomes

$$
\sum_{i\in V}S^*_{i,\mathbf{i}} = p_{\mathrm{draft}}(\mathbf{i})\quad \forall \mathbf{i}\notin (H^*)^n.
\tag{39}
$$ 



Finally, by observing the four joint cases for _yi_<sup>_∗,_</sup><sup>_~~z~~_</sup> _i_<sup>_∗_, we have</sup>

$$
y_i^* + z_{\mathbf{i}}^* =
\begin{cases}
2, & i\in H^*,\ \mathbf{i}\notin (H^*)^n,\\
1, & i\in H^*,\ \mathbf{i}\in (H^*)^n,\\
1, & i\notin H^*,\ \mathbf{i}\notin (H^*)^n,\\
0, & i\notin H^*,\ \mathbf{i}\in (H^*)^n,
\end{cases}
\tag{40}
$$ 



so that Equation (37c) is equivalent to

$$
S_{i,\mathbf{i}} = 0\quad \forall i\in H^*,\ \mathbf{i}\notin (H^*)^n,\qquad
S_{i,\mathbf{i}} = 0\quad \forall i\notin H^*,\ \mathbf{i}\in (H^*)^n.
\tag{41}
$$ 





The second of these can be eliminated, as it is redundant with the zero equality constraint in the relaxed OTLP: if _i̸ ∈ H_<sup>_∗_</sup> and _i ∈_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> , then _i_ cannot lie in the incidence set _Ai_ , so _Si,i_<sup>= 0 already.</sup> 

Finally, combining our three new conditions with the feasibility constraints in the relaxed OTLP, any solution to the following system is an optimal solution **_S_**<sup>_∗_</sup> in the relaxed OTLP, and vice versa:

$$
\begin{aligned}
\sum_{\mathbf{i}\in V^n}S^*_{i,\mathbf{i}} &\le p(i) && \forall i\in V,\\
\sum_{i\in V}S^*_{i,\mathbf{i}} &\le p_{\mathrm{draft}}(\mathbf{i}) && \forall \mathbf{i}\in V^n,\\
\sum_{\mathbf{i}\in V^n}S^*_{i,\mathbf{i}} &= p(i) && \forall i\in H^*,\\
\sum_{i\in V}S^*_{i,\mathbf{i}} &= p_{\mathrm{draft}}(\mathbf{i}) && \forall \mathbf{i}\notin (H^*)^n,\\
S^*_{i,\mathbf{i}} &= 0 && \forall i\in V,\ \mathbf{i}\notin A_i,\\
S^*_{i,\mathbf{i}} &= 0 && \forall i\in H^*,\ \mathbf{i}\notin (H^*)^n.
\end{aligned}
\tag{42}
$$ 



Finally, note that some inequality constraints are redundant. We no longer require the _p_ ( _i_ ) inequalities for _i ∈ H_<sup>_∗_</sup> , and we no longer require the _p_ draft( _i_ ) inequalities for _i̸ ∈_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> . This directly reduces the above system, which is equivalent to the relaxed OTLP, to the desired system. 

## F MAX-FLOW TRANSFORMATION DERIVATION 

Although it is a standard network reduction technique to reduce row and column sum constraints to max-flow over a bipartite network, we provide a proof of Lemma F.1 here for completeness. **Lemma F.1** (Bipartite-Flow Equivalence) **.** _Let G_ = ( _A ∪ B, E ⊆ A × B_ ) _be a bipartite graph, with N_ ( _·_ ) _denoting neighborhoods. Let_ **_x_** _∈_ R<sup>_A_</sup> _,_ **_y_** _∈_ R<sup>_B_</sup> _,_ **_z_** _∈_ R<sup>_E_</sup> _be nonnegative. Define a network_ Ω _on nodes {s, t} ∪ A ∪ B, with capacity xa edges s → a for a ∈ A, capacity yb edges b → t for b ∈ B, and ∞-capacity edges a → b for_ ( _a, b_ ) _∈ E. Then these two conditions are equivalent:

$$
\text{(1)}\ \sum_{b\in N(a)} z_{(a,b)} = x_a\ \forall a\in A \quad\text{and}\quad \sum_{a\in N(b)} z_{(a,b)} \le y_b\ \forall b\in B,
$$

$$
\text{(2)}\ f(s\to a) = x_a,\ f(a\to b) = z_{(a,b)},\ f(b\to t) = \sum_{a\in N(b)} z_{(a,b)}\ \text{is a maximal flow in }\Omega.
$$ 



_Proof._ Suppose condition **(1)** holds. Then the flow assignment _f_ in the second condition satisfies

$$
f(s\to a) = x_a = \sum_{b\in N(a)} z_{(a,b)} = \sum_{b\in N(a)} f(a\to b),
\tag{43}
$$

$$
f(b\to t) = \sum_{a\in N(b)} z_{(a,b)} = \sum_{a\in N(b)} f(a\to b).
\tag{44}
$$ 





This means flow conservation holds. Also, $f(s\to a)\leq x_{a}$ for each $a\in A$, and $f(b\to t)\leq y_{b}$ for each $b\in B$ from the inequality constraints, so the capacity constraints hold. Thus, the assignment $f$ is feasible. In fact, its value is $\sum_{a\in A}f(s\to a)=\sum_{a\in A}x_{a}$, and no flow assignment in $\Omega$ can exceed this value since the total flow along edges $s\to a$ cannot exceed the sum of the capacities $x_{a}$. This shows the $f$ is indeed the maximal flow, so condition (2) is satisfied, as desired.

Conversely, suppose condition **(2)** holds. Then flow conservation at each _a ∈ A_ shows

$$
x_a = f(s\to a) = \sum_{b\in N(a)} f(a\to b) = \sum_{b\in N(a)} z_{(a,b)}.
\tag{45}
$$ 



## G PROOFS OF RESIDUAL LPS 

In this appendix, we prove the reduction the outer residual LP. We will use the following lemma. Note that each _xa_ and _yb_ must be nonnegative, as per the requirements of Lemma F.1. 

**Lemma G.1.** _From Lemma F.1, consider condition_ **_(1)_** _as a system in nonnegative variables ze with xa-equality constraints and yb-inequality constraints. This is feasible if and only if

$$
\sum_{a\in S} x_a \le \sum_{b\in N(S)} y_b\quad \forall S\subseteq A.
\tag{46}
$$ 



When $y_{b}$ constraints are equalities, feasibility is equivalent to the above and $\sum_{a\in A}x_{a}=\sum_{y\in B}y_{b}$.

_Proof._ The first part follows from the equivalence of conditions (1) and (2) in Lemma F.1, and Gale’s feasibility theorem for bipartite supply-demand networks applied to condition (2) (Gale, 1957). The second part holds as $\sum_{a\in A}x_{a}=\sum_{b\in B}y_{b}$ combines with condition (1),

$$
\sum_{a\in A} x_a = \sum_{a\in A}\sum_{b\in N(a)} z_{(a,b)} = \sum_{(a,b)\in E} z_{(a,b)} = \sum_{b\in B}\sum_{a\in N(b)} z_{(a,b)} \le \sum_{b\in B} y_b,
\tag{47}
$$ 



to force the equalities $\sum_{a\in N(b)}z_{(a,b)}=y_{b}$ for $b\in B$, as required.

Now, we prove the reduced LP for outer system residuals _p_<sup>res</sup> ( _i_ ) in Theorem 6.1. 

_Proof._ To solve for the residuals in the outer system, we need to find 0 _≤ pi ≤ p_ ( _i_ ) where

$$
\begin{aligned}
\sum_{\mathbf{i}\in V^n\setminus (H^*)^n}S^*_{i,\mathbf{i}} &= p_i && \forall i\in V\setminus H^*,\\
\sum_{i\in V\setminus H^*}S^*_{i,\mathbf{i}} &= p_{\mathrm{draft}}(\mathbf{i}) && \forall \mathbf{i}\in V^n\setminus (H^*)^n,
\end{aligned}
\tag{48}
$$ 



is feasible for nonnegative **_S_**<sup>_∗_</sup> . When this system is feasible, its solution **_S_**<sup>_∗_</sup> will also be a solution to the outer system, so we can simply recover the residuals as _p_<sup>res</sup> ( _i_ ) = _p_ ( _i_ ) _− pi_ . Since all _pi_ are nonnegative, we can use Lemma G.1, to show that the above system is feasible if and only if:

$$
\sum_{i\in V\setminus H^*}p_i = \sum_{\mathbf{i}\in V^n\setminus (H^*)^n}p_{\mathrm{draft}}(\mathbf{i}),\qquad
\sum_{i\in S}p_i \le \sum_{\mathbf{i}\in N(S)}p_{\mathrm{draft}}(\mathbf{i})\quad \forall S\subseteq V\setminus H^*,
\tag{49}
$$ 



where _N_ ( _S_ ) _⊆V_<sup>_n_</sup> _\_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> denotes the neighborhood of _S ⊆V \ H_<sup>_∗_</sup> in the bipartite graph with left vertices _V \ H_<sup>_∗_</sup> , right vertices _V_<sup>_n_</sup> _\_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> , and edges ( _i, i_ ) with _i ∈_ set( _i_ ). Note _N_ ( _S_ ) contains precisely the _n_ -tuples in _V_<sup>_n_</sup> with at least one element in _S_ . Therefore, we can write

$$
\sum_{\mathbf{i}\in N(S)}p_{\mathrm{draft}}(\mathbf{i}) - \sum_{i\in S}p(i) = 1 - \sum_{i\in S}p(i) - \sum_{\mathbf{i}\in(V\setminus S)^n}p_{\mathrm{draft}}(\mathbf{i}) = \psi(V\setminus S).
\tag{50}
$$ 



Substituting this back and simplifying with _ψ_ , our condition becomes:

$$
\sum_{i\in V\setminus H^*}p_i = \sum_{i\in V\setminus H^*}p(i) + \psi(H^*),\qquad
\sum_{i\in S}p_i \le \sum_{i\in S}p(i) + \psi(V\setminus S)\quad \forall S\subseteq V\setminus H^*.
\tag{51}
$$ 



Including the original constraints 0 _≤ pi ≤ p_ ( _i_ ) completes the proof. 

## H GREEDY POLYMATROID ALGORITHM FOR OUTER RESIDUAL LP 

Here, we prove Theorem 6.2 by using polymatroids. Polymatroids are subsets of Euclidean spaces associated with submodular functions: they defined as the feasibility set of subset sum inequality constraints with bounds being evaluations of the submodular function. Thus, they are directly related to the outer residual LP. In our proof, we refer only to standard polymatroid theory from Chapter 44 in Schrijver et al. (2003). 

_Proof._ Because $\psi(S)$ is submodular in $S$, and $\sum_{i\in S}p(i)$ is modular (additive) in $S$, then

$$
\phi(S)=\sum_{i\in S}p(i)+\psi(\mathcal{V}\setminus S)=1-\sum_{\overline{i}\in(\mathcal{V}\setminus S)^{n}}p_{\text{draft}}(\overline{i})\tag{52}
$$

is submodular in _S_ . Therefore, solving Theorem 6.1 amounts to finding **_x_** _∈ EPϕ ∩ Bp_ with **_x_** _⪰_ **0** and **1** _·_ **_x_** = _ϕ_ ( _V \ H_<sup>_∗_</sup> ), where _Bp_ is the feasibility set of all constraints _pi ≤ p_ ( _i_ ), and _EPϕ_ is the _extended polymatroid_ associated with the submodular function _ϕ_ :

$$
EP_{\phi}=\left\{\bm{x}:\sum_{i\in S}x_{i}\leq\phi(S)\quad\forall S\subseteq\mathcal{V}\setminus H^{*}\right\}.\tag{53}
$$

By Equations 44.8 and 44.9 in Schrijver et al. (2003), the box-polymatroid intersection _EPϕ ∩ Bp_ is also an extended polymatroid _EPϕ|p_ , associated with the following submodular function _ϕ|p_ :

$$
(\phi|p)(S)=\min\limits_{T\subseteq S}\left\{\sum_{i\in S\setminus T}p(i)+\phi(T)\right\}=\sum_{i\in S}p(i)+\min\limits_{\mathcal{V}\setminus S\subseteq T}\psi(T).\tag{54}
$$

Since our system is feasible, and has the inequality constraint **1** _·_ **_x_** _≤ ϕ_ ( _V \ H_<sup>_∗_</sup> ) and equality constraint **1** _·_ **_x_** = _ϕ_ ( _V \ H_<sup>_∗_</sup> ), we can replace the equality constraint with an objective max **1** _·_ **_x_** . This turns Theorem 6.1 into the following extended polymatroid optimization problem:

$$
\max\bm{1}\cdot\bm{x}\quad\text{s.t}\quad\bm{x}\in EP_{\phi|p},\quad\bm{x}\succeq 0.\tag{55}
$$

We first ignore the nonnegativity constraint. To solve this simplified version, we can use the two-step greedy algorithm from Theorem 44.3 in Schrijver et al. (2003). First, we reorder _V \ H_<sup>_∗_</sup> in increasing order of the weights **1** . This can be arbitrary, so we specify it as the given ordering _{v_ 1 _, . . . , vk}_ . Then, we compute consecutive differences _xvi_ = ( _ϕ|p_ )( _Si_ ) _−_ ( _ϕ|p_ )( _Si−_ 1), where _Si_ = _{v_ 1 _, . . . , vi}_ is the _i_ th prefix of _V \ H_<sup>_∗_</sup> . We can compute this explicitly as

$$
x_{v_{i}} =\sum_{i\in S_{i}}p(i)+\min_{\mathcal{V}\setminus S_{i}\subseteq T}\psi(T)-\sum_{i\in S_{i-1}}p(i)-\min_{\mathcal{V}\setminus S_{i-1}\subseteq T}\psi(T)\tag{56}
$$

$$
=p(v_{i})+\min_{H^{*}\cup\{v_{i+1},\ldots,v_{k}\}\subseteq T}\psi(T)-\min_{H^{*}\cup\{v_{i},\ldots,v_{k}\}\subseteq T}\psi(T)\tag{57}
$$

$$
=p(v_{i})+\min_{H_{i+1}\subseteq T}\psi(T)-\min_{H_{i}\subseteq T}\psi(T).\tag{58}
$$

This matches the desired expression, so to complete the proof, it suffices to show **_x_** _⪰_ 0, i.e. each _xvi ≥_ 0. Indeed, suppose _T_<sup>_∗_</sup> _⊇ Hi_ +1 minimizes the first of the two min _ψ_ terms above. Since _Hi_ = _Hi_ +1 _∪{vi}_ , we will have _T_<sup>_∗_</sup> _∪{vi} ⊇ Hi_ , and thus

$$
\min_{H_{i}\subseteq T}\psi(T) \leq\psi(T^{*}\cup\{v_{i}\})\tag{59}
$$

$$
=\sum_{x\in(T^{*}\cup\{v_{i}\})}p(x)-\sum_{\overline{i}\in(T^{*}\cup\{v_{i}\})^{n}}p_{\text{draft}}(\overline{i})\tag{60}
$$

$$
\leq p(v_{i})+\sum_{x\in T^{*}}p(x)-\sum_{\overline{i}\in(T^{*})^{n}}p_{\text{draft}}(\overline{i})\tag{61}
$$

$$
=p(v_{i})+\psi(T^{*})=p(v_{i})+\min_{H_{i+1}\subseteq T}\psi(T).\tag{62}
$$

Rearranging this exactly gives _xvi ≥_ 0, as required. 

## I GLOBAL OUTER SOLUTION 

Here, we prove Theorem 6.4. We will use the following lemma, which relates the minimization of feasibility of a transport system to the nonnegativity of an associated convex function. 

**Lemma I.1** (Convex Transport Solver 1) **.** _Let G_ = ( _A ∪ B, E ⊆ A × B_ ) _be a bipartite graph without isolated points (each neighborhood is nonempty). Suppose the following system is feasible in nonnegative variables Sa,b for_ ( _a, b_ ) _∈ E:_

$$
\sum_{b\in N(a)}S_{a,b}=x_{a}\quad\forall a\in A,\quad\sum_{a\in N(b)}S_{a,b}=y_{b}\quad\forall b\in B.\tag{63}
$$

_Then the following function_ Φ : R<sup>_|A|_</sup> _→_ R _is convex and nonnegative:_

$$
\Phi((\alpha_{a})_{a\in A})=\sum_{b\in B}y_{b}\log\left(\sum_{a\in N(b)}e^{\alpha_{a}}\right)-\sum_{a\in A}x_{a}\alpha_{a}.\tag{64}
$$

_Furthermore, for any ϵ >_ 0 _, there exists_ ( _αa_ ) _a∈A with ∥∇_ Φ(( _αa_ ) _a∈A_ ) _∥_ 1 _≤ ϵ._ 

_Proof._ We will use the Hall-type conditions from Lemma G.1. By feasibility of the system,

$$
\sum_{b\in N(S)}y_{b}\geq\sum_{a\in S}x_{a}\quad\forall S\subseteq A,\quad\sum_{b\in B}y_{b}=\sum_{a\in A}x_{a}.\tag{65}
$$

Now, it is clear that Φ is convex in _α_ since it is a linear combination of terms convex in _α_ (LogSumExp and linear). To show it is nonnegative at a particular point _α_ , relabel _A_ = _{_ 1 _,_ 2 _, . . . , m}_ such that _α_ 1 _≥ . . . ≥ αm_ . For each _b ∈ B_ , we have the lower bound

$$
\log\left(\sum_{a\in N(b)}e^{\alpha_{a}}\right)\geq\max_{a\in N(b)}\alpha_{a}.\tag{66}
$$

Now, let _Nk_ = _N_ ( _{_ 1 _, . . . , k}_ ) _\ N_ ( _{_ 1 _, . . . , k −_ 1 _}_ ) for each _k ∈ A_ . We have max _a∈N_ ( _b_ ) _αa_ = _αk_ for each _b ∈ Nk_ , because _k ∈ N_ ( _b_ ) and 1 _, . . . , k −_ 1 _̸ ∈ N_ ( _b_ ). Furthermore, the sets _N_ 1 _, . . . , Nm_ are disjoint, with union _N_ ( _{_ 1 _, . . . , m}_ ) = _B_ . Using this, we can lower bound

$$
\Phi((\alpha_{a})_{a\in A}) \geq\sum_{b\in B}y_{b}\max_{a\in N(b)}\alpha_{a}-\sum_{a\in A}x_{a}\alpha_{a}\tag{67}
$$

$$
=\sum_{k=1}^{m}\sum_{b\in N_{k}}y_{b}\alpha_{k}-\sum_{a=1}^{m}x_{a}\alpha_{a}\tag{68}
$$

$$
=\sum_{a=1}^{m}\left(\sum_{b\in N_{a}}y_{b}-x_{a}\right)\alpha_{a}.\tag{69}
$$

Denote the coefficient of _αa_ by _ca_ . For any 1 _≤ k ≤ m_ , we see by applying the Hall conditions that

$$
\sum_{a=1}^{k}c_{a} =\sum_{b\in N_{1}\cup\ldots\cup N_{k}}y_{b}-\sum_{a=1}^{k}x_{a}\tag{70}
$$

$$
=\sum_{b\in N(\{1,\ldots,k\})}y_{b}-\sum_{a\in\{1,\ldots,k\}}x_{a}\geq 0,\tag{71}
$$

with equality at _k_ = _m_ . Thus, as each _αj ≥ αj_ +1, we have the desired nonnegativity:

$$
\Phi((\alpha_{a})_{a\in A}) \geq\sum_{a=1}^{m}c_{a}\alpha_{a}=\sum_{a=1}^{m}c_{a}(\alpha_{a}-\alpha_{m})\tag{72}
$$

$$
=\sum_{a=1}^{m}\sum_{j=a+1}^{m}c_{a}(\alpha_{j-1}-\alpha_{j})\tag{73}
$$

$$
=\sum_{j=1}^{m-1}\sum_{a=1}^{j}c_{a}(\alpha_{j}-\alpha_{j+1})\tag{74}
$$

$$
=\sum_{j=1}^{m-1}\left(\sum_{a=1}^{j}c_{a}\right)(\alpha_{j}-\alpha_{j+1})\geq 0.\tag{75}
$$

Because Φ is convex and bounded below, by the Brøndsted–Rockafellar approximation theorem (Brøndsted & Rockafellar, 1965), there are points on Φ with arbitrarily small subgradients. As Φ is continuously differentiable, then for each _ϵ >_ 0, some ( _αa_ ) _a∈A_ satisfies _∥∇_ Φ( _α_ ) _∥_ 1 _≤ ϵ_ . 

For the outer system, we can apply Lemma I.1 with bipartite components _A_ = _V \ H_<sup>_∗_</sup> and _B_ = _V_<sup>_n_</sup> _\_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> , edges ( _a, b_ ) _∈ E_ if and only if _a ∈_ set( _b_ ), and bounds _xa_ = _pa_ for all _a ∈ A_ and _yb_ = _p_ draft( _b_ ) for all _b ∈ B_ . (Here, _pa_ are the outer residual LP variables we solved for in Theorem 6.1, given by _pa_ = _p_ ( _a_ ) _− p_<sup>res</sup> ( _a_ ).) The key idea is that the gradient norm bound from the lemma bounds the total deviation from _p_ ( _i_ ) equality constraints in the outer system, which allows us to prove Theorem 6.4. 

_Proof._ We first show that _∥∇_ Φ _T ∥_ 1 _≤ ϵ_ + _ϵT_ is feasible. Define Φ : R<sup>_V\H∗_</sup> _→_ R as in Lemma I.1:

$$
\Phi((\alpha_{i})_{i\in\mathcal{V}\setminus H^{*}})=\sum_{\overline{i}\in\mathcal{V}^{n}\setminus(H^{*})^{n}}p_{\text{draft}}(\overline{i})\log\left(\sum_{i\in\text{set}(\overline{i})\setminus H^{*}}e^{\alpha_{i}}\right)-\sum_{i\in\mathcal{V}\setminus H^{*}}p_{i}\alpha_{i}.\tag{76}
$$

By the lemma, there is some $(\alpha^{*}_{i})_{i\in\mathcal{V}\setminus H^{*}}$ with $\|\nabla\Phi((\alpha^{*}_{i})_{i\in\mathcal{V}\setminus H^{*}})\|_{1}\leq\epsilon$. Thus,

$$
\sum_{i\in T}\left|\frac{\partial\Phi(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|\leq\sum_{i\in\mathcal{V}\setminus H^{*}}\left|\frac{\partial\Phi(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|\leq\epsilon.\tag{77}
$$

We can also compute the absolute difference in the _i_ th partial derivatives of Φ _,_ Φ _T_ for any _i ∈ T_ as

$$
\left|\frac{\partial\Phi_{T}(\alpha_{i}^{*})}{\partial\alpha_{i}}-\frac{\partial\Phi(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|=\sum_{\begin{subarray}{c}\overline{i}\in V^{n}\setminus(H^{*}\cup T)^{n}\end{subarray}}\frac{e^{\alpha^{*}_{i}}\cdot\mathbf{1}[i\in\text{set}(\overline{i})\setminus H^{*}]}{\sum_{j\in\text{set}(\overline{i})\setminus H^{*}}e^{\alpha^{*}_{j}}}\cdot p_{\text{draft}}(\overline{i}).\tag{78}
$$

Thus, summing the above over all _i ∈ T_ gives

$$
\sum_{i\in T}\left|\frac{\partial\Phi_{T}(\alpha^{*}_{i})}{\partial\alpha_{i}}-\frac{\partial\Phi(\alpha^{*}_{i})}{\partial\alpha_{i}}\right| =\sum_{\begin{subarray}{c}\overline{i}\in\mathcal{V}^{n}\setminus(H^{*}\cup T)^{n}\end{subarray}}\sum_{i\in T}\frac{e^{\alpha^{*}_{i}}\cdot\mathbf{1}[i\in\text{set}(\overline{i})\setminus H^{*}]}{\sum_{j\in\text{set}(\overline{i})\setminus H^{*}}e^{\alpha^{*}_{j}}}\cdot p_{\text{draft}}(\overline{i})\tag{79}
$$

$$
\leq\sum_{\begin{subarray}{c}\overline{i}\in\mathcal{V}^{n}\setminus(H^{*}\cup T)^{n}\end{subarray}}p_{\text{draft}}(\overline{i})=1-\left(\sum_{i\in H^{*}\cup T}q(i)\right)^{n}=\epsilon_{T}.\tag{80}
$$

Because Φ _T_ is constant over _αi_ for _i̸ ∈ T_ , and thus has zero partial derivative at these variables, the Triangle Inequality implies that _∥∇_ Φ _T ∥_ 1 falls below _ϵ_ + _ϵT_ at ( _αi_<sup>_∗_)</sup><sup>_i∈V\H∗_:</sup>

$$
\|\nabla\Phi_{T}((\alpha^{*}_{i})_{i\in\mathcal{V}\setminus H^{*}})\|_{1} \leq\sum_{i\in T}\left|\frac{\partial\Phi(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|+\sum_{i\in T}\left|\frac{\partial\Phi_{T}(\alpha_{i}^{*})}{\partial\alpha_{i}}-\frac{\partial\Phi(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|\leq\epsilon+\epsilon_{T}.\tag{81}
$$

Now, we prove the second part of the theorem for arbitrary ( _αi_ ) _i∈V\H ∗_ . First, we bound the sum of the partial derivatives of Φ over _i ∈V \_ ( _H_<sup>_∗_</sup> _∪ T_ ):

$$
\sum_{i\in\mathcal{V}\setminus(H^{*}\cup T)}\left|\frac{\partial\Phi}{\partial\alpha_{i}}\right| =\sum_{i\in\mathcal{V}\setminus(H^{*}\cup T)}\left|\sum_{\begin{subarray}{c}\overline{i}\in\mathcal{V}^{n}\setminus(H^{*})^{n}\\
i\in\text{set}(\overline{i})\setminus H^{*}\end{subarray}}\frac{e^{\alpha_{i}}}{\sum_{j\in\text{set}(\overline{i})\setminus H^{*}}e^{\alpha_{j}}}\cdot p_{\text{draft}}(\overline{i})-p_{i}\right|\tag{82}
$$

$$
\leq\sum_{i\in\mathcal{V}\setminus(H^{*}\cup T)}\left(\sum_{\begin{subarray}{c}\overline{i}\in\mathcal{V}^{n}\setminus(H^{*}\cup T)^{n}\\
i\in\text{set}(\overline{i})\setminus H^{*}\end{subarray}}\frac{e^{\alpha_{i}}}{\sum_{j\in\text{set}(\overline{i})\setminus H^{*}}e^{\alpha_{j}}}\cdot p_{\text{draft}}(\overline{i})+p_{i}\right)\tag{83}
$$

$$
\leq\sum_{\overline{i}\in\mathcal{V}^{n}\setminus(H^{*}\cup T)^{n}}p_{\text{draft}}(\overline{i})+\sum_{i\in V\setminus(H^{*}\cup T)}p_{i}\tag{84}
$$

$$
\leq 2\sum_{\overline{i}\in\mathcal{V}^{n}\setminus(H^{*}\cup T)^{n}}p_{\text{draft}}(\overline{i})=2\epsilon_{T},\tag{85}
$$

where the last inequality holds by Equation (49). Therefore, we have by the Triangle Inequality and Equation (80) (holds for any point) that

$$
\|\nabla\Phi((\alpha_{i})_{i\in\mathcal{V}\setminus H^{*}})\|_{1} =\sum_{i\in T}\left|\frac{\partial\Phi}{\partial\alpha_{i}}\right|+\sum_{i\in(\mathcal{V}\setminus H^{*})\setminus T}\left|\frac{\partial\Phi}{\partial\alpha_{i}}\right|\tag{86}
$$

$$
\leq\|\nabla\Phi_{T}((\alpha_{i})_{i\in\mathcal{V}\setminus H^{*}})\|_{1}+\sum_{i\in T}\left|\frac{\partial\Phi_{T}(\alpha^{*}_{i})}{\partial\alpha_{i}}-\frac{\partial\Phi(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|+2\epsilon_{T}\tag{87}
$$

$$
\leq\|\nabla\Phi_{T}((\alpha_{i})_{i\in\mathcal{V}\setminus H^{*}})\|_{1}+3\epsilon_{T}.\tag{88}
$$

Finally, using the explicit representation for partial derivatives of Φ, and substituting in _Si,i_<sup>from</sup> Equation (14), we get

$$
\sum_{i\in\mathcal{V}\setminus H^{*}}\left|\sum_{\begin{subarray}{c}\overline{i}\in\mathcal{V}^{n}\setminus(H^{*})^{n}\\
i\in\text{set}(\overline{i})\setminus H^{*}\end{subarray}}\frac{e^{\alpha_{i}}}{\sum_{j\in\text{set}(\overline{i})\setminus H^{*}}e^{\alpha_{j}}}\cdot p_{\text{draft}}(\overline{i})-p_{i}\right| =\sum_{i\in\mathcal{V}\setminus H^{*}}\left|\sum_{\begin{subarray}{c}\overline{i}\in\mathcal{V}^{n}\setminus(H^{*})^{n}\\
i\in\text{set}(\overline{i})\setminus H^{*}\end{subarray}}S_{i,\overline{i}}-p_{i}\right|\tag{89}
$$

$$
\leq\|\nabla\Phi_{T}((\alpha_{i})_{i\in\mathcal{V}\setminus H^{*}})\|_{1}+3\epsilon_{T},\tag{90}
$$

hence _Si,i_<sup>satisfy the</sup><sup>_pi_equality constraints of the outer system with up to</sup><sup>_∥∇_Φ</sup><sup>_T_((</sup><sup>_αi_)</sup><sup>_i∈V\H∗_)</sup><sup>_∥_1 +</sup> 3 _ϵT_ total leeway. They also satisfy the _p_ draft( _i_ ) equality constraints exactly, as

$$
\sum_{\begin{subarray}{c}i\in\text{set}(\overline{i})\setminus H^{*}\end{subarray}}S_{i,\overline{i}}=\sum_{\begin{subarray}{c}i\in\text{set}(\overline{i})\setminus H^{*}\end{subarray}}\frac{e^{\alpha_{i}}}{\sum_{j\in\text{set}(\overline{i})\setminus H^{*}}e^{\alpha_{j}}}\cdot p_{\text{draft}}(\overline{i})=p_{\text{draft}}(\overline{i}).\tag{91}
$$

This completes the proof. 

## J GLOBAL INNER SOLUTION 

Now, we prove Theorem 6.5. We will use the lemma below, which is quite similar to Lemma I.1 in Section I, except that it contains an extra slack term in the LogSumExp to deal with a bipartite transport system with equalities on one side and inequalities on the other side. 

**Lemma J.1** (Convex Transport Solver 2) **.** _Let G_ = ( _A ∪ B, E ⊆ A × B_ ) _be a bipartite graph without isolated points (each neighborhood is nonempty). Suppose the following system is feasible in nonnegative variables Sa,b for_ ( _a, b_ ) _∈ E:_

$$
\sum_{b\in N(a)}S_{a,b}=x_{a}\quad\forall a\in A,\quad\sum_{a\in N(b)}S_{a,b}\leq y_{b}\quad\forall b\in B.\tag{92}
$$

_Then the following function_ Θ : R<sup>_|A|_</sup> _→_ R _is convex and nonnegative:_

$$
\Theta((\alpha_{a})_{a\in A})=\sum_{b\in B}y_{b}\log\left(1+\sum_{a\in N(b)}e^{\alpha_{a}}\right)-\sum_{a\in A}x_{a}\alpha_{a}.\tag{93}
$$

_Furthermore, for any ϵ >_ 0 _, there exists_ ( _αa_ ) _a∈A with ∥∇_ Θ(( _αa_ ) _a∈A_ ) _∥_ 1 _≤ ϵ._ 

_Proof._ We add a vertex $a_{0}$ to $A\subseteq G$, with edges from $a_{0}$ to all $b\in B$, to form the graph $G^{\prime}=(A\cup\{a_{0}\}\cup B,E^{\prime})$. Now, let $S_{a,b}$ for $(a,b)\in E$ satisfy the given system. We define $S^{\prime}_{a,b}$ for $(a,b)\in E^{\prime}$, such that $S^{\prime}_{a,b}=S_{a,b}$ for $a\neq a_{0}$ and $S^{\prime}_{a_{0},b}=y_{b}-\sum_{a\in N(b)}S_{a,b}\geq 0$. Also, define $x^{\prime}_{a}$ for all $a\in A\cup\{a_{0}\}$ such that $x^{\prime}_{a}=x_{a}$ if $a\neq a_{0}$ and $x^{\prime}_{a_{0}}=\sum_{b\in B}y_{b}-\sum_{a\in A}x_{a}\geq 0$, and define $y^{\prime}_{b}$ for all $b\in B$ such that $y^{\prime}_{b}=y_{b}$. Then we see the following, where $N^{\prime}(\cdot)$ now denotes $G^{\prime}$-neighborhoods:

$$
\sum_{b\in N^{\prime}(a_{0})}S^{\prime}_{a_{0},b}=\sum_{b\in B}\left(y_{b}-\sum_{a\in N(b)}S_{a,b}\right)=\sum_{b\in B}y_{b}-\sum_{a\in A}\sum_{b\in N(a)}S_{a,b}=x^{\prime}_{a_{0}}\tag{94}
$$

and for each _b ∈ B_ , we have

$$
\sum_{a\in N^{\prime}(b)}S^{\prime}_{a,b}=\sum_{a\in N(b),a\neq a_{0}}S_{a,b}+S_{a_{0},b}=y_{b}=y_{b}^{\prime}.\tag{95}
$$

This shows the following system is feasible:

$$
\sum_{b\in N^{\prime}(a)}S^{\prime}_{a,b}=x^{\prime}_{a}\quad\forall a\in A\cup\{a_{0}\},\quad\sum_{a\in N^{\prime}(b)}S^{\prime}_{a,b}=y^{\prime}_{b}\quad\forall b\in B.\tag{96}
$$

Hence, we can apply Lemma I.1 to show that

$$
\Phi((\alpha_{a})_{a\in A\cup\{a_{0}\}})=\sum_{b\in B}y^{\prime}_{b}\log\left(\sum_{a\in N^{\prime}(b)}e^{\alpha_{a}}\right)-\sum_{a\in A\cup\{a_{0}\}}x^{\prime}_{a}\alpha_{a}\tag{97}
$$

is convex and nonnegative. Restricting this to the slice _αa_ 0 = 0 gives Θ(( _αa_ ) _a∈A_ ) as defined in the theorem, as each _N_<sup>_′_</sup> ( _b_ ) contains _a_ 0, corresponding to the +1 term in log, and the _x_<sup>_′_</sup> _a_ 0<sup>_αa_</sup> 0<sup>contribution</sup> cancels. Thus, Θ is also convex and nonnegative. The existence of arbitrarily small gradient norms then follows from the same argument as in the proof of Lemma I.1. 

For the inner system, we can apply Lemma J.1 with bipartite components _A_ = _H_<sup>_∗_</sup> and _B_ = ( _H_<sup>_∗_</sup> )<sup>_n_</sup> , edges ( _a, b_ ) _∈ E_ if and only if _a ∈_ set( _b_ ), and bounds _xa_ = _p_ ( _a_ ) for all _a ∈ A_ and _yb_ = _p_ draft( _b_ ) for all _b ∈ B_ . Once more, the gradient norm bound from the lemma bounds the total deviation from _p_ ( _i_ ) equality constraints in the inner system, proving Theorem 6.5. 

_Proof._ We first show that _∥∇_ Θ _T ∥_ 1 _≤ ϵ_ + _γT_ is feasible. Define Θ : R<sup>_H∗_</sup> _→_ R as in Lemma J.1:

$$
\Theta((\alpha_{i})_{i\in H^{*}})=\sum_{\overline{i}\in(H^{*})^{n}}p_{\text{draft}}(\overline{i})\log\left(1+\sum_{i\in\text{set}(\overline{i})}e^{\alpha_{i}}\right)-\sum_{i\in H^{*}}p(i)\alpha_{i}.\tag{98}
$$

By the lemma, there is some ( _αi_<sup>_∗_)</sup><sup>_i∈H∗_with</sup><sup>_∥∇_Θ((</sup><sup>_α_</sup> _i_<sup>_∗_)</sup><sup>_i∈H∗_)</sup><sup>_∥_1</sup><sup>_≤ϵ_.Thus,</sup>

$$
\sum_{i\in T}\left|\frac{\partial\Theta(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|\leq\sum_{i\in H^{*}}\left|\frac{\partial\Theta(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|\leq\epsilon.\tag{99}
$$

We can also compute the absolute difference in the _i_ th partial derivatives of Θ _,_ Θ _T_ for any _i ∈ T_ as

$$
\left|\frac{\partial\Theta_{T}(\alpha_{i}^{*})}{\partial\alpha_{i}}-\frac{\partial\Theta(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|=\sum_{\begin{subarray}{c}\overline{i}\in(H^{*})^{n}\setminus T^{n}\end{subarray}}\frac{e^{\alpha^{*}_{i}}\cdot\mathbf{1}[i\in\text{set}(\overline{i})]}{1+\sum_{j\in\text{set}(\overline{i})}e^{\alpha^{*}_{j}}}\cdot p_{\text{draft}}(\overline{i}).\tag{100}
$$

Thus, summing the above over all _i ∈ T_ gives

$$
\sum_{i\in T}\left|\frac{\partial\Theta_{T}(\alpha^{*}_{i})}{\partial\alpha_{i}}-\frac{\partial\Theta(\alpha^{*}_{i})}{\partial\alpha_{i}}\right| =\sum_{\begin{subarray}{c}\overline{i}\in(H^{*})^{n}\setminus T^{n}\end{subarray}}\sum_{i\in T}\frac{e^{\alpha^{*}_{i}}\cdot\mathbf{1}[i\in\text{set}(\overline{i})]}{1+\sum_{j\in\text{set}(\overline{i})}e^{\alpha^{*}_{j}}}\cdot p_{\text{draft}}(\overline{i}).\tag{101}
$$

$$
\leq\sum_{\begin{subarray}{c}\overline{i}\in(H^{*})^{n}\setminus T^{n}\end{subarray}}p_{\text{draft}}(\overline{i})=\left(\sum_{i\in H^{*}}q(i)\right)^{n}-\left(\sum_{i\in T}q(i)\right)^{n}=\gamma_{T}.\tag{102}
$$

Because Θ _T_ is constant over _αi_ for _i̸ ∈ T_ , and thus has zero partial derivative at these variables, the Triangle Inequality implies that _∥∇_ Θ _T ∥_ 1 falls below _ϵ_ + _γT_ at ( _αi_<sup>_∗_)</sup><sup>_i∈H∗_:</sup>

$$
\|\nabla\Theta_{T}((\alpha^{*}_{i})_{i\in H^{*}})\|_{1} \leq\sum_{i\in T}\left|\frac{\partial\Theta(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|+\sum_{i\in T}\left|\frac{\partial\Theta_{T}(\alpha_{i}^{*})}{\partial\alpha_{i}}-\frac{\partial\Theta(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|\leq\epsilon+\gamma_{T}.\tag{103}
$$

Now, we prove the second part of the theorem for arbitrary ( _αi_ ) _i∈H ∗_ . First, we bound the sum of the partial derivatives of Θ over _i ∈ H_<sup>_∗_</sup> _\ T_ :

$$
\sum_{i\in H^{*}\setminus T}\left|\frac{\partial\Theta}{\partial\alpha_{i}}\right| =\sum_{i\in H^{*}\setminus T}\left|\sum_{\begin{subarray}{c}\overline{i}\in(H^{*})^{n}\\
i\in\text{set}(\overline{i})\end{subarray}}\frac{e^{\alpha_{i}}}{1+\sum_{j\in\text{set}(\overline{i})}e^{\alpha_{j}}}\cdot p_{\text{draft}}(\overline{i})-p(i)\right|\tag{104}
$$

$$
\leq\sum_{i\in H^{*}\setminus T}\left(\sum_{\begin{subarray}{c}\overline{i}\in(H^{*})^{n}\\
i\in\text{set}(\overline{i})\end{subarray}}\frac{e^{\alpha_{i}}}{1+\sum_{j\in\text{set}(\overline{i})}e^{\alpha_{j}}}\cdot p_{\text{draft}}(\overline{i})+p(i)\right)\tag{105}
$$

$$
\leq\sum_{\overline{i}\in(H^{*})^{n}\setminus T^{n}}p_{\text{draft}}(\overline{i})+\sum_{i\in H^{*}\setminus T}p(i)\tag{106}
$$

$$
\leq 2\sum_{\overline{i}\in(H^{*})^{n}\setminus T^{n}}p_{\text{draft}}(\overline{i})=2\gamma_{T},\tag{107}
$$

where the last inequality using the fact that _ψ_ is minimized at _H_<sup>_∗_</sup> :

$$
0 \leq\psi(T)-\psi(H^{*})\tag{108}
$$

$$
=\sum_{i\in T}p(i)-\sum_{\overline{i}\in T^{n}}p_{\text{draft}}(\overline{i})-\sum_{i\in H^{*}}p(i)+\sum_{\overline{i}\in(H^{*})^{n}}p_{\text{draft}}(\overline{i})\tag{109}
$$

$$
=\sum_{\overline{i}\in(H^{*})^{n}\setminus T^{n}}p_{\text{draft}}(\overline{i})-\sum_{i\in H^{*}\setminus T}p(i)=\gamma_{T}-\sum_{i\in H^{*}\setminus T}p(i).\tag{110}
$$

Therefore, we have by the Triangle Inequality and Equation (102) (holds for any point) that

$$
\|\nabla\Theta((\alpha_{i})_{i\in H^{*}})\|_{1} =\sum_{i\in T}\left|\frac{\partial\Theta}{\partial\alpha_{i}}\right|+\sum_{i\in H^{*}\setminus T}\left|\frac{\partial\Theta}{\partial\alpha_{i}}\right|\tag{111}
$$

$$
\leq\|\nabla\Theta_{T}((\alpha_{i})_{i\in H^{*}})\|_{1}+\sum_{i\in T}\left|\frac{\partial\Theta_{T}(\alpha^{*}_{i})}{\partial\alpha_{i}}-\frac{\partial\Theta(\alpha^{*}_{i})}{\partial\alpha_{i}}\right|+2\gamma_{T}\tag{112}
$$

$$
\leq\|\nabla\Theta_{T}((\alpha_{i})_{i\in H^{*}})\|_{1}+3\gamma_{T}.\tag{113}
$$

Finally, using the explicit representation for partial derivatives of Θ, and substituting in _Si,i_<sup>from</sup> Equation (17), we get

$$
\sum_{i\in H^{*}}\left|\sum_{\begin{subarray}{c}\overline{i}\in(H^{*})^{n}\\
i\in\text{set}(\overline{i})\end{subarray}}\frac{e^{\alpha_{i}}}{1+\sum_{j\in\text{set}(\overline{i})}e^{\alpha_{j}}}\cdot p_{\text{draft}}(\overline{i})-p(i)\right| =\sum_{i\in H^{*}}\left|\sum_{\begin{subarray}{c}\overline{i}\in(H^{*})^{n}\\
i\in\text{set}(\overline{i})\end{subarray}}S_{i,\overline{i}}-p(i)\right|\tag{114}
$$

$$
\leq\|\nabla\Theta_{T}((\alpha_{i})_{i\in H^{*}})\|_{1}+3\gamma_{T},\tag{115}
$$

hence _Si,i_<sup>satisfy the</sup><sup>_pi_equality constraints of the inner system with up to</sup><sup>_∥∇_Θ</sup><sup>_T_((</sup><sup>_αi_)</sup><sup>_i∈H∗_)</sup><sup>_∥_1+3</sup><sup>_γT_</sup> total leeway. They also satisfy the _p_ draft( _i_ ) inequality constraints, as

$$
\sum_{\begin{subarray}{c}i\in\text{set}(\overline{i})\end{subarray}}S_{i,\overline{i}}=\sum_{\begin{subarray}{c}i\in\text{set}(\overline{i})\end{subarray}}\frac{e^{\alpha_{i}}}{1+\sum_{j\in\text{set}(\overline{i})}e^{\alpha_{j}}}\cdot p_{\text{draft}}(\overline{i})\leq p_{\text{draft}}(\overline{i}).\tag{116}
$$

This completes the proof. 

## K TRUNCATED SOLVER DETAILS 

In this section, we discuss the specific implementation details for convex minimization in our inner and outer solvers, including under what conditions our solver fails. 

The first step is to group coefficients of the same LogSumExp terms, to obtain a more compact representation of Φ _T_ and Θ _T_ . For Φ _T_ in the outer system, the coefficient of a term containing precisely _αi_ 1 _, . . . , αik_ (none of _i_ 1 _, . . . , ik_ lie in _H_<sup>_∗_</sup> ) is explicitly

$$
\sum_{\begin{subarray}{c}\overline{i}\in(H^{*}\cup T)^{n}\setminus(H^{*})^{n}\\
\text{set}(\overline{i})\setminus H^{*}=\{i_{1},\ldots,i_{k}\}\end{subarray}}p_{\text{draft}}(\overline{i}) =\sum_{A\subseteq\{i_{1},\ldots,i_{k}\}}(-1)^{k-|A|}\sum_{i\in(H^{*}\cup A)^{n}}p_{\text{draft}}(\overline{i})\tag{117}
$$

$$
=\sum_{A\subseteq\{i_{1},\ldots,i_{k}\}}(-1)^{k-|A|}\left(\sum_{i\in H^{*}\cup A}q(i)\right)^{n}.\tag{118}
$$

The second expression is a consequence of the principle of inclusion and exclusion (PIE). The last expression can be computed efficiently using dynamic programming. Similarly, for Θ _T_ in the inner system, the coefficient of a term containing precisely _αi_ 1 _, . . . , αik_ is

$$
\sum_{\begin{subarray}{c}\overline{i}\in T^{n}\\
\text{set}(\overline{i})=\{i_{1},\ldots,i_{k}\}\end{subarray}}p_{\text{draft}}(\overline{i}) =\sum_{A\subseteq\{i_{1},\ldots,i_{k}\}}(-1)^{k-|A|}\sum_{i\in A^{n}}p_{\text{draft}}(\overline{i})\tag{119}
$$

$$
=\sum_{A\subseteq\{i_{1},\ldots,i_{k}\}}(-1)^{k-|A|}\left(\sum_{i\in A}q(i)\right)^{n}.\tag{120}
$$

Again, this formula can be derived with PIE, and can be computed efficiently with dynamic programming. Once we have grouped coefficients, both Φ _T ,_ Θ _T_ have at most

$$
\sum_{i=1}^{n}\binom{|T|}{i}\sim\frac{|T|^{n}}{n!}\tag{121}
$$

terms. With this compact representation, one can quickly compute the gradients of Φ _T_ and Θ _T_ . We manually implement a function that returns the value of each of these functions and the corresponding gradient at an input point. Then, we use the the standard L-BFGS-B minimizer from SciPy (Virtanen et al., 2020) to run gradient descent, to converge to a point with near-zero gradient norm. This is an ideal algorithm for gradient descent because it converges quite fast for convex functions in few variables, and we require execution on the order of milliseconds. The SciPy API also returns the final gradient norm value, and allows early termination when the gradient norm falls below a threshold. To ensure our approach remains on the order of milliseconds, we limit L-BFGS-B to 25 iterations. 

Finally, we discuss the issue of early termination, i.e. solve failure. There are two situations to consider: **(a)** _T_ is too large, **(b)** the gradient norm does not fall below the desired threshold. For **(a)** , we have set the following hard limits on _|T |_ through experimentation: 50 for _n_ = 2, 20 for _n_ = 3, 10 for _n_ = 4, and 10 for _n_ = 5. Note that these numbers are quite conservative: future work could aim to improve runtime and reduce early terminations by using a non-fixed threshold, or an alternative gradient descent method that works better for larger _T_ . For **(b)** , because the SciPy API terminates when the threshold is reached, this can only occur if the maximum iterations are reached, and the gradient norm is too large. In practice, we find this is rarely the case: _|T |_ being too large is usually the reason for failure. 

## L APPROXIMATION GUARANTEES 

Here, we prove Lemma 6.6, which translates the inner and outer solver deviations into concrete bounds on deviations in the approximate OTLP solution. 

_Proof._ Define the row-wise sums $p^{\prime}_{i}=\sum_{i\in\text{set}(\overline{i})}S_{i,\overline{i}}$. Also, denote the residuals $r(\overline{i})=p_{\text{draft}}(\overline{i})-\sum_{i\in\text{set}(\overline{i})}S_{i,\overline{i}}$. From Theorem 6.5 and Theorem 6.4, we know that $\sum_{i\in H^{*}}|p^{\prime}_{i}-p(i)|\leq\beta$ and $\sum_{i\in\mathcal{V}\setminus H^{*}}|p^{\prime}_{i}-p_{i}|\leq\alpha$. We first show that the $p_{\text{draft}}(\overline{i})$ equalities in the OTLP hold. For $\overline{i}\in(H^{*})^{n}$, we have

$$
\sum_{i\in\mathcal{V}}C_{i,\overline{i}} =\sum_{i\in\text{set}(\overline{i})}S_{i,\overline{i}}+\sum_{i\in\mathcal{V}\setminus H^{*}}\frac{p(i)-p_{i}}{\sum_{j\in\mathcal{V}\setminus H^{*}}(p(j)-p_{j})}\cdot r(\overline{i})\tag{122}
$$

$$
=\sum_{i\in\text{set}(\overline{i})}S_{i,\overline{i}}+r(\overline{i})=p_{\text{draft}}(\overline{i}).\tag{123}
$$

Also, for _i̸ ∈_ ( _H_<sup>_∗_</sup> )<sup>_n_</sup> , using the equality guarantee of the outer solver,

$$
\sum_{i\in\mathcal{V}}C_{i,\overline{i}} =\sum_{i\in\text{set}(\overline{i})}S_{i,\overline{i}}=p_{\text{draft}}(\overline{i}).\tag{124}
$$

Now, we bound the deviation from the _p_ ( _i_ ) equality constraints in the OTLP. We have for all _i ∈ H_<sup>_∗_</sup> that

$$
\sum_{\overline{i}\in\mathcal{V}^{n}}C_{i,\overline{i}} =\sum_{\overline{i}\in(H^{*})^{n},i\in\text{set}(\overline{i})}S_{i,\overline{i}}=p^{\prime}_{i},\tag{125}
$$

and we have for all _i̸ ∈ H_<sup>_∗_</sup> that

$$
\sum_{\overline{i}\in\mathcal{V}^{n}}C_{i,\overline{i}} =\sum_{\overline{i}\in\mathcal{V}^{n}\setminus(H^{*})^{n},i\in\text{set}(\overline{i})\setminus H^{*}}S_{i,\overline{i}}+\sum_{\overline{i}\in(H^{*})^{n}}\frac{p(i)-p_{i}}{\sum_{j\in\mathcal{V}\setminus H^{*}}(p(j)-p_{j})}\cdot r(\overline{i})\tag{126}
$$

$$
=p^{\prime}_{i}+\frac{p(i)-p_{i}}{\sum_{j\in\mathcal{V}\setminus H^{*}}(p(j)-p_{j})}\cdot\sum_{\overline{i}\in(H^{*})^{n}}\left(p_{\text{draft}}(\overline{i})-\sum_{j\in\text{set}(\overline{i})}S_{j,\overline{i}}\right)\tag{127}
$$

$$
=p^{\prime}_{i}+\frac{p(i)-p_{i}}{\sum_{j\in\mathcal{V}\setminus H^{*}}(p(j)-p_{j})}\cdot\left(\sum_{\overline{i}\in(H^{*})^{n}}p_{\text{draft}}(\overline{i})-\sum_{j\in H^{*}}p^{\prime}_{j}\right)\tag{128}
$$

$$
=p^{\prime}_{i}+\frac{p(i)-p_{i}}{-\psi(H^{*})}\cdot\left(\sum_{j\in H^{*}}(p(j)-p^{\prime}_{j})-\psi(H^{*})\right)\tag{129}
$$

$$
=p(i)+(p_{i}^{\prime}-p_{i})+\frac{p(i)-p_{i}}{-\psi(H^{*})}\cdot\sum_{j\in H^{*}}(p(j)-p^{\prime}_{j}).\tag{130}
$$

In the fourth equality, we used the equality condition of Theorem 6.1, and the definition of _ψ_ . Since _ψ_ ( _H_<sup>_∗_</sup> ) _<_ 0 and _pi ≤ p_ ( _i_ ), this allows us to bound the difference to _p_ ( _i_ ) for _i̸ ∈ H_<sup>_∗_</sup> as

$$
\left|\sum_{\overline{i}\in\mathcal{V}^{n}}C_{i,\overline{i}}-p(i)\right| \leq|p^{\prime}_{i}-p_{i}|+\frac{p(i)-p_{i}}{-\psi(H^{*})}\cdot\sum_{j\in H^{*}}|p_{j}^{\prime}-p(j)|\leq|p^{\prime}_{i}-p_{i}|+\frac{p(i)-p_{i}}{-\psi(H^{*})}\cdot\beta.\tag{131}
$$

Hence, summing over all _i_ gives

$$
\sum_{i\in\mathcal{V}}\left|\sum_{\overline{i}\in\mathcal{V}^{n}}C_{i,\overline{i}}-p(i)\right| \leq\sum_{i\in H^{*}}|p_{i}^{\prime}-p(i)|+\sum_{i\in\mathcal{V}\setminus H^{*}}|p^{\prime}_{i}-p_{i}|+\sum_{i\in\mathcal{V}\setminus H^{*}}\frac{p(i)-p_{i}}{-\psi(H^{*})}\cdot\beta\tag{132}
$$

$$
\leq\beta+\alpha+\beta=\alpha+2\beta.\tag{133}
$$

In fact, each _Ci,i_<sup>is nonnegative as all</sup><sup>_S_</sup> _i,i_<sup>are nonnegative,and each</sup><sup>_r_(</sup> _i_ ) _≥_ 0 (by the inequality constraint of the inner system, which is exactly satisfied even for the truncated solver) and _p_ ( _i_ ) _≥ pi_ . Therefore, _Ci,i_<sup>represents a solution to the OTLP with total deviation at most</sup><sup>_α_+ 2</sup><sup>_β_from the</sup><sup>_p_(</sup><sup>_i_)</sup> equality constraints. Finally, the acceptance, i.e. the objective value in the OTLP, is

$$
\sum_{\overline{i}\in\mathcal{V}^{n}}\sum_{i\in\text{set}(\overline{i})}C_{i,\overline{i}}=\sum_{\overline{i}\in\mathcal{V}^{n}}\sum_{i\in\text{set}(\overline{i})}S_{i,\overline{i}}=\sum_{i\in\mathcal{V}}p^{\prime}_{i}.\tag{134}
$$

By the Triangle Inequality, the fact that

$$
\sum_{i\in H^{*}}p(i)+\sum_{i\in\mathcal{V}\setminus H^{*}}p_{i}=1+\sum_{i\in\mathcal{V}\setminus H^{*}}(p_{i}-p(i))=1+\psi(H^{*})=\alpha^{*}\tag{135}
$$

is the optimal objective in the OTLP, and the fact that $\sum_{i\in H^{*}}|p^{\prime}_{i}-p(i)|\leq\beta$ and $\sum_{i\in\mathcal{V}\setminus H^{*}}|p^{\prime}_{i}-p_{i}|\leq\alpha$, this new objective value deviates by at most $\alpha+\beta$ from the optimal acceptance, as desired.

## M EXPERIMENTAL SETUP 

We run all experiments on Paperspace machines. For Llama-3 70/8B, we use a setup with 4xA6000 and an Intel Xeon Gold 5315Y CPU (32 cores, 3.20 GHz). For Gemma-2 27/2B, we use a setup with an A100-80GB and an Intel Xeon Gold 6342 CPU (12 cores, 2.80 GHz). We use temperature 1 sampling from the target and draft models in all settings. 

Our data consists of 500 random eval prompts from GSM8K, HumanEval (only 164 total), IfEval, PopQA, and WildJailbreak, five diverse benchmarks spanning math reasoning, coding, instruction following, knowledge retrieval, and safety (Chen et al., 2021; Zhou et al., 2023a; Cobbe et al., 2021; Shen et al., 2024; Mallen et al., 2022). We take prompts only from the eval split to avoid test set contamination. For acceptance experiments, we compute token-averaged acceptances per dataset, and perform a simple average across datasets. For solve time experiments, as times are fairly prompt-agnostic, we select 40 random prompts from each dataset. 

For our solve time experiments, we use the HiGHS LP solver (Huangfu & Hall, 2018) in SciPy’s optimization module (Virtanen et al., 2020). We also use graph-tools (Peixoto, 2014), a heavily optimized Python network analysis package with a C++ backend and OpenMP support, to solve max-flow. To solve the convex minimization problem, we use the L-BFGS-B solver from SciPy (Virtanen et al., 2020). All solvers are only run on the CPU with numpy arrays, to minimize the impact of GPU setup differences on solve times. 

## N TOP- _k_ SAMPLING FOR THE RELAXED OTLP 

Here, we formally describe how top- _k_ sampling of the draft model _q_ impacts the relaxed OTLP when _p_ draft is formed by i.i.d. sampling _q_ . Suppose that the top _k_ tokens of _q_ form _V_ 0 _⊆V_ . This means _p_ draft( _i_ ) = 0 whenever _i̸ ∈V_ 0<sup>_n_.Now, recall the relaxed OTLP is</sup>

$$
\max_{\bm{S}\succeq 0}\sum_{i\in\mathcal{V}}\sum_{\overline{i}\in\mathcal{V}^{n}}S_{i,\overline{i}}\quad\text{s.t.} \sum_{\overline{i}\in\mathcal{V}^{n}}S_{i,\overline{i}}\leq p(i)\quad\forall i\in\mathcal{V},\quad\sum_{i\in\mathcal{V}}S_{i,\overline{i}}\leq p_{\text{draft}}(\overline{i})\quad\forall\overline{i}\in\mathcal{V}^{n}, S_{i,\overline{i}}=0\quad\forall i\in\mathcal{V},\overline{i}\not\in A_{i}.\tag{136}
$$

For any _i ∈ V, i̸ ∈V_ 0<sup>_n_, the</sup><sup>_p_draft(</sup> _i_ ) = 0 upper bound constraint and nonnegativity of variables forces _Si,i_<sup>=0.Furthermore,forany</sup><sup>_i̸∈V_0</sup><sup>_,_</sup> _i ∈V_ 0<sup>_n_,because</sup> _i̸ ∈ Ai_ (it cannot contain _i_ as it has all elements in _V_ 0), the zero equality constraint above gives _Si,i_<sup>=0.This means the only nonzero</sup> variables are those where _i ∈V_ 0 _, i ∈V_ 0<sup>_n_.Plugging these into the above, simplifying the objective,</sup> and eliminating trivial constraints and variables we know to be zero, we get the following LP:

$$
\max_{\bm{S}\succeq 0}\sum_{i\in\mathcal{V}_{0}}\sum_{\overline{i}\in\mathcal{V}_{0}^{n}}S_{i,\overline{i}}\quad\text{s.t.} \sum_{\overline{i}\in\mathcal{V}_{0}^{n}}S_{i,\overline{i}}\leq p(i)\quad\forall i\in\mathcal{V}_{0},\quad\sum_{i\in\mathcal{V}}S_{i,\overline{i}}\leq p_{\text{draft}}(\overline{i})\quad\forall\overline{i}\in\mathcal{V}_{0}^{n}, S_{i,\overline{i}}=0\quad\forall i\in\mathcal{V}_{0},\overline{i}\in\mathcal{V}_{0}^{n},i\in\text{set}(\overline{i}).\tag{137}
$$

**This is exactly the same as the original relaxed OTLP if** _V_ **was replaced by** _V_ 0 **, and** _p_ **and** _p_ **draft were replaced by their slices along** _V_ 0 **and** _V_ 0<sup>_n_</sup><sup>**.**Thus, top-</sup><sup>_k_sampling essentially reduces the</sup> problem to a smaller version of the relaxed OTLP, with _k_<sup>_n_+1</sup> parameters rather than _V_<sup>_n_+1</sup> . 

## O GREEDY VS. I.I.D. ACCEPTANCE RATES 

In Figure 2 and Figure 3, we compare acceptance rates for the i.i.d. and greedy _p_ draft construction across Gemma-2 and Llama-3. We find i.i.d. performs worse than greedy for _k_ = 10, but does better for all _k ≥_ 100. In particular, it is nearly 2% better for most _n ≥_ 4 in the latter case. Interestingly, the i.i.d. advantage seems to decrease as _n_ increases for higher _k_ in Llama-3, but not in Gemma-2. Exploring these trends is an interesting avenue for future work. 

Figure 2: Comparison of i.i.d. versus greedy acceptance rates for Gemma-2 27B/2B across various choices of _n_ and top- _k_ sampling of the draft. 



Figure 3: Comparison of i.i.d. versus greedy acceptance rates for Llama-3 70B/8B across various choices of _n_ and top- _k_ sampling of the draft. 

## P GEMMA-2 SOLVE TIME COMPARISON 

Here, in Table 3, we compare the four methods’ solver times for Gemma-2. Again, global resolution can hundreds of thousands times faster than the other methods. We also observe global resolution solve times for Gemma-2 are generally larger than those for Llama-3 (Table 1), but it is not clear how much of this is due to environment setup differences (CPU-only). 

|(_k, n_)|**General LP**|**Max-Flow**|**Opt. Max-Flow**|**G.R. (**_τ_ = 10<sup>_−_3</sup>**)**|**G.R. (**_τ_ = 10<sup>_−_4</sup>**)**|
|---|---|---|---|---|---|
|(10, 2)|7.85|**3.18**|3.26|7.46 (98.87%)|10.63 (92.75%)|
|(10, 3)|59.43|**5.05**|5.10|24.64 (98.54%)|33.95 (88.06%)|
|(10, 4)|4000+|95.73|94.21|**57.21** (98.31%)|77.42 (86.21%)|
|(10, 5)|400000+|10000+|10000+|**98.10** (97.77%)|130.68 (85.36%)|
|(100, 2)|4000+|95.13|82.94|49.58 (36.64%)|**43.49** (18.58%)|
|(100, 3)|400000+|200000+|200000+|107.65 (19.53%)|**32.81** (8.18%)|
|(1000, 2)|OOM|400000+|400000+|**60.05** (27.5%)|141.25 (8.04%)|



Table 3: Average Gemma-2 solve times (ms/token) over _k, n_ , for the five i.i.d. OTLP solvers. General LP and max-flow are baselines, and optimized max-flow and global resolution ( _τ_ = 10<sup>_−_3</sup> _,_ 10<sup>_−_4</sup> ) are ours. Lower numbers are better. Red numbers are lower bounds from small scale tests due to excessive runtime. Global resolution can be 10,000+ times faster than others. Global resolution deviates from the target distribution by at most 15 _τ_ in L1 distance, and from optimal acceptance by at most 10 _τ_ . We include success rates for global resolution as it can terminate early sometimes. 

## Q TEMPERATURE ABLATIONS 

In this section, we extend our results to different settings of target model sampling. We use Gemma27B/2B with the same aggregate dataset as our acceptance rate experiments, and test temperature 0.2 _,_ 0.4 _,_ 0.6 _,_ 0.8 sampling from the target model. We do not change the temperature of the draft distribution, so it remains 1.0. Again, we test the effects of top- _k_ draft sampling. 









Figure 4: Optimal acceptance rates from _n_ i.i.d drafts with top- _k_ sampling with _n_ with the target/draft pair Gemma-2 27B/2B, for various target temperature settings (0.2 _,_ 0.4 _,_ 0.6 _,_ 0.8). Until temperature 0.8, increasing _k_ past 10 results in little acceptance gains for reasonable values of _n_ . 

We begin by plotting the acceptance rates in Figure 4. We observe that for temperatures 0.2 _,_ 0.4, the _k_ = 10 setting achieves essentially the highest acceptance rate for all values of _n_ : increasing _k_ does not lead to any noticeable acceptance gains. For temperature 0.6, _k_ = 10 performs better until around _n_ = 4, but afterwards _k ≥_ 100 performs better (although the difference is not significant). For temperature 0.8, _k_ = 10 is significantly worse than other settings as _n_ increases, although _k_ = 100 has comparable acceptances to _k ≥_ 1000. These results demonstrate that decreasing the temperature allows top- _k_ sampling to achieve extremely high acceptance rates for small values of _k_ , thereby making approaches which staunchly rely on it (e.g. LP and max-flow solvers) feasible and effective. 









Figure 5: Solve times and failure rates of global resolution with _τ_ = 10<sup>_−_4</sup> (Gemma-2 27B/2B) for choices of _k ∈{_ 10 _,_ 100 _,_ 1000 _,_ 10000 _}_ and _n ∈{_ 2 _,_ 3 _,_ 4 _,_ 5 _}_ , plotted over increasing temperature. 

We also examine the efficacy of global resolution with _τ_ = 10<sup>_−_4</sup> as temperature varies in Figure 5. For _k >_ 10 (not the top left graphs), failure rates increase significantly with temperature: global resolution is most applicable at low temperature settings. Also, for all _k_ and _n_ , global resolution solve times increase until a certain temperature, and then decrease thereafter. Given the high success rate and low solve times at lower temperatures, global resolution shows great promise in this regime. 

## R MULTI-STEP EXPERIMENTS 

Here, we implement global resolution in the framework SpecTr (Sun et al., 2023) to measure end-to-end latency in multi-step speculative decoding systems. SpecTr first drafts _K_ i.i.d. paths of length _L_ autoregressively from the draft model to form a draft tree, and then incrementally uses any OTLP solver (with _n_ being set to the number of child nodes) to advance from the root of the tree to child nodes, until it lands off the tree. We use global resolution for our OTLP solver with _k_ = 100 for top- _k_ draft sampling, and when it fails, we resort to standard sampling from _p_ . We run our experiments on Gemma-27B/2B with temperature 1.0 target sampling on the same dataset as our solve time experiments. Our results for _K_ = 2 _,_ 3 _,_ 4 and _L_ = 8 are shown in Table 4. 

|_K_|Block efficiency|Walltime speedup|
|---|---|---|
||(tokens/_Mp_ call)|(relative to vanilla)|
|2|2.23|1.84|
|3|2.54|1.89|
|4|2.65|1.98|



Table 4: Block efficiency (number of decoded tokens per call to target model) in and walltime speedup (over vanilla autoregressive decoding) for SpecTr with global resolution under different values of _K_ (number of i.i.d. paths). Experiments are run on Gemma-27B/2B with _L_ = 8. 

Our walltime speedups in the best setting ( _K_ = 4) are nearly 2 _×_ better than vanilla decoding. We also emphasize that these numbers are highly conservative estimates. Unlike previous OTLP solvers used in the SpecTr framework, global resolution is situational: it is provably nearly optimal, but cannot always be used. This means the walltime and efficiency numbers above can be improved significantly by using other OTLP solvers like K-SEQ (Sun et al., 2023) or vocabulary truncation (Khisti et al., 2025) when global resolution fails, rather than our simple _p_ -sampling heuristic (which is a valid OTLP solver, but has poor acceptances). Furthermore, by modifying the choice of _k_ in top- _k_ draft sampling, one might be able to use global resolution to get high acceptances in failure scenarios for other _k_ . We leave such selection of OTLP solvers and their parameters to future work. 

We also theoretically examine the properties of error compounding in multi-step setups. We observe that the multi-step error scales approximately linearly with the draft block length _L_ . 

**Theorem R.1** (Multi-Step Error). Let $p_{L}(\cdot)$ denote the distribution of the next $L$ tokens, under autoregressive decoding from the target model. Let $\widehat{p_{L}}(\cdot)$ denote the same joint distribution, but now under decoding by global resolution with error tolerance $\tau$. Then $\|p_{L}-\widehat{p_{L}}\|_{1}\leq 15L\tau$.

_Proof._ For each _j_ = 0 _, . . . , L_ , define _p_<sup>(</sup> _L_<sup>_j_)to be the distribution of the next</sup><sup>_L_tokens, under autore-</sup> gressive sampling from the target model for the first _j_ tokens and then decoding by global resolution with tolerance _τ_ thereafter. We use the shorthand notation _a_ 1: _L_ to denote a sequence of _L_ tokens ( _a_ 1 _, . . . , aL_ ) in _V_<sup>_L_</sup> , with _a_ 1: _i_ denote the slice of the first _i_ tokens and _a_ 1:0 = _∅_ . By applying the Triangle Inequality, it suffices to show for each _j_ = 0 _, . . . , L −_ 1 that

$$
\left\|p^{(j+1)}_{L}-p_{L}^{(j)}\right\|_{1}=\sum_{a_{1:L}\in\mathcal{V}^{L}}\left|p^{(j+1)}_{L}(a_{1:L})-p_{L}^{(j)}(a_{1:L})\right|\leq 15\tau,\tag{138}
$$

as then adding up these _L_ inequalities gives the desired upper bound of 15 _τL_ . 

To prove this, observe for any _a_ 1: _L_ that

$$
\left|p^{(j+1)}_{L}(a_{1:L})-p^{(j)}_{L}(a_{1:L})\right|\tag{139}
$$

$$
=\left|\prod_{i=0}^{j}p(a_{i+1}|a_{1:i})\prod_{i=j+1}^{L-1}\widehat{p}(a_{i+1}|a_{1:i})-\prod_{i=0}^{j-1}p(a_{i+1}|a_{1:i})\prod_{i=j}^{L-1}\widehat{p}(a_{i+1}|a_{1:i})\right|\tag{140}
$$

$$
=\left(\prod_{i=0}^{j-1}p(a_{i+1}|a_{1:i})\prod_{i=j+1}^{L-1}\widehat{p}(a_{i+1}|a_{1:i})\right)\cdot\left|\widehat{p}(a_{j+1}|a_{1:j})-p(a_{j+1}|a_{1:j})\right|,\tag{141}
$$

where $p(\cdot|\cdot)$ and $\widehat{p}(\cdot|\cdot)$ are the conditional next-token distributions that induce the joint distributions $p_{L},\widehat{p_{L}}$. By the global resolution approximation guarantee on L1 target distribution error at the end of Section 6.3, we see that each $\|p(\cdot|a_{1:i})-\widehat{p}(\cdot|a_{1:i})\|_{1}\leq 15\tau$. Therefore, summing the above bound over all $a_{1:L}\in\mathcal{V}^{L}$ gives the desired bound. Below, our sole inequality uses the L1 approximation bound, and the third line cancels out the summation of $\widehat{p}$ products over $a_{j+2:L}$ to one.

$$
\sum_{a_{1:L}\in\mathcal{V}^{L}}\left|p^{(j+1)}_{L}(a_{1:L})-p^{(j)}_{L}(a_{1:L})\right|\tag{142}
$$

$$
=\sum_{a_{1:L}\in\mathcal{V}^{L}}\left(\prod_{i=0}^{j-1}p(a_{i+1}|a_{1:i})\prod_{i=j+1}^{L-1}\widehat{p}(a_{i+1}|a_{1:i})\right)\cdot\left|\widehat{p}(a_{j+1}|a_{1:j})-p(a_{j+1}|a_{1:j})\right|\tag{143}
$$

$$
=\sum_{a_{1:j+1}\in\mathcal{V}^{j+1}}\left(\prod_{i=0}^{j-1}p(a_{i+1}|a_{1:i})\right)\cdot\left|\widehat{p}(a_{j+1}|a_{1:j})-p(a_{j+1}|a_{1:j})\right|\tag{144}
$$

$$
=\sum_{a_{1:j}\in\mathcal{V}^{j+1}}\left(\prod_{i=0}^{j-1}p(a_{i+1}|a_{1:i})\cdot\left(\sum_{a_{j+1}\in\mathcal{V}}\left|\widehat{p}(a_{j+1}|a_{1:j})-p(a_{j+1}|a_{1:j})\right|\right)\right)\tag{145}
$$

$$
\leq\sum_{a_{1:j}\in\mathcal{V}^{j+1}}15\tau\prod_{i=0}^{j-1}p(a_{i+1}|a_{1:i})=15\tau\sum_{a_{1:j}\in\mathcal{V}^{j+1}}\prod_{i=0}^{j-1}p(a_{i+1}|a_{1:i})=15\tau.\tag{146}
$$

This completes the proof of the multi-step compounding error. 

## S GENERALIZING TO NON-IID DRAFTS 

Here, we describe the potential of extending global resolution to non-i.i.d. drafting frameworks. We consider three regimes: sampling from a single distribution without replacement, sampling _n_ = 2 independent non-identical draft models, and sampling _n ≥_ 2 independent non-identical draft models. In Table 5, we examine the three-step breakdown of global resolution from the beginning of Section 6. For each of the three regimes, we classify its extension to each of the three steps under **Yes** (extension is immediate), **Possible** (extension is likely possible but requires additional work), and **No** (fundamental roadblock prevents the approach from going through). 

|**Drafting**|**Step 1**|**Step 2**|**Step 3**|
|---|---|---|---|
|Sampling without replacement|Yes|Yes|Possible|
|_n_ = 2 independent and distinct|Yes|Possible|Possible|
|_n ≥ 3 independent and distinct|No|No|Possible|



Table 5: Extending global resolution to three non-i.i.d. drafting regimes. Yes means the extension is immediate; Possible means it requires some work; No means there is a major obstacle. 

We first cover step 1: the computation of _H_<sup>_∗_</sup> . In sampling without replacement, this is straightforward by following the _O_ ( _V_ log _V_ + _nV_ ) algorithm in Theorem 4 and Section 4.2.2 of Hu et al. (2025). For _n_ = 2 distinct independent drafts, this is now possible following our reduction to QBPO in Section D. However, for _n ≥_ 3 distinct independent drafts, this QBPO reduction no longer holds. While our work in Section C shows this is still an instance of submodular minimization, the most efficient algorithms (Iwata, 2008) would require at least _O_ ( _V_<sup>5</sup> log _V_ ) work, which is infeasible for most vocabularies. Approximating _H_<sup>_∗_</sup> is possible, but this is a totally separate direction of work, and ensuring that these _H_<sup>_∗_</sup> approximations give a strong bound on the final error may be difficult. 

Now, we cover step 2: the calculation of outer residuals _pi_ . The key idea here is that the construction of the outer residual LP (Section G) and the greedy polymatroid algorithm to get _pi_ (Section O) only rely on the fact that _ψ_ is submodular, and then we can compute min _ψ_ terms and take consecutive differences to get _pi_ . For sampling without replacement, as in the above paragraph, the algorithm from Hu et al. (2025) facilitates the same approach and even allows the _O_ ( _V_ log _V_ ) optimization (cumulative minimums) at the end of Section 6.1 to hold. For _n_ = 2 distinct independent drafts, the only roadblock is that computing consecutive differences of min _ψ_ terms may be costly without an approach like cumulative minimums, so some additional work is required on this front. For _n ≥_ 3 distinct independent drafts, the runtime concerns in the above paragraph again prevent us from even computing a single min _ψ_ term, so this again appears an intractable roadblock. 

Finally, we cover step 3: the convex minimization approach. On their own, nothing from Theorem 6.4 and Theorem 6.5 inherently relies on the structure of the drafts, once _pi_ and _H_<sup>_∗_</sup> are solved for in steps 1 and 2. The only dependence on drafting comes in computing provable error bounds and selecting the truncation set _T_ . For all three drafting regimes, given that there is a simple form for the sum of _p_ draft over Cartesian products of sets (which are used in tunable error bounds), it seems highly likely that this approach could work with some modifications. 

To summarize, sampling without replacement seems almost immediately tractable for global resolution, and so does _n_ = 2 independent distinct drafts with some additional work on outer residual computations. However, _n ≥_ 3 independent distinct drafts seems intractable due to the higher-degree submodular minimization bottleneck, and would likely require a different approach. 

We also note that while global resolution requires all three of these steps to go through, our other baseline solvers do not. General LP and max-flow solves require none of these steps, and optimized max-flow only requires step 1 (and none of these assume any information about the structure of _p_ draft). Thus, in all these drafting regimes, these methods can be used after top- _k_ draft sampling reduces the OTLP size.
