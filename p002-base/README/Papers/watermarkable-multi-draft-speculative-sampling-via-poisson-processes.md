# Watermarkable Multi-Draft Speculative Sampling via Poisson Processes

> **Paper metadata**
>
> - **Authors:** Yanxiao Liu, Sicheng Wan, Zhan Gao, Deniz Gündüz
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-09-18
> - **Identifier:** arXiv:2609.21858v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2609.21858v1)
> - **Ingest source:** `README/Papers/pdfs/watermarkable-multi-draft-speculative-sampling-via-poisson-processes.pdf` ([PDF](https://arxiv.org/pdf/2609.21858v1))
> - **Source SHA-256:** `79adb8ad8cd4c8e02f447ee2a115e05f28901f377efed23618b38c1e4c0c8244`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2609.21858v1) — eight paragraphs containing unrecoverable PDF symbols in the Poisson process definitions, proofs and detection statistic; HTML SHA-256 `5f43cb3f9d73c472a1357eca4aa7334d57f69e177a74cd1662effd9c8e4fc1a5`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors](./samepath-full-stack-deterministic-llm-inference-across-gpu-generations-and-vendors.md) — Contrast shared random draws with equality in distribution.
- [Coupling without Communication and Drafter-Invariant Speculative Decoding](./coupling-without-communication-and-drafter-invariant-speculative-decoding.md) — Contrast shared random draws with equality in distribution.

---

# Watermarkable Multi-Draft Speculative Sampling via Poisson Processes

Yanxiao Liu¹,⋆, Sicheng Wan²,⋆, Zhan Gao¹, and Deniz Gündüz¹

1Imperial College London, 2University of Washington, ⋆ equal contribution

## Abstract

Large language models (LLMs) have achieved state-of-the-art performance across a wide range of tasks, motivating two important aspects of deployment: inference efficiency and output provenance, which can be tackled by speculative sampling and watermarking, respectively. However, recent works have shown that combining these two goals is highly nontrivial and can be potentially impossible. In this work, we develop a novel multi-draft speculative sampling algorithm based on Poisson processes that improves the frontier of this fundamental trade-off. The proposed algorithm has strong sampling efficiency on its own and, more interestingly, is naturally _watermarkable_ : we can embed an unbiased watermark without degrading speculative acceptance. Moreover, our algorithm is based on an _exact_ list-couplingwithout-communication scheme, which yields a _drafter invariance_ property that benefits both sampling and watermarking. It is the first multi-draft, drafter-invariant speculative sampling scheme that maintains both watermark strength and sampling efficiency, and we experimentally verify its strong performance in both aspects. 

## 1 Introduction

Large language models (LLMs) have become a central component of modern generative AI, achieving strong performance in dialogue, reasoning, code generation, and open-ended content creation. Their probabilistic nature based on autoregressive sampling enables them to generate diverse responses (Brown et al., 2020; Grattafiori et al., 2024; Singh et al., 2025). However, as LLM-generated text becomes increasingly fluent and difficult to distinguish from human-written content, concerns about accountability, provenance, misuse, and intellectual property have attracted increasing attention (Wu et al., 2025). For instance, ChatGPT-generated scientific abstracts are hard for human reviewers to distinguish from human-generated ones, yet they may contain fabricated data (Shumailov et al., 2024). Hence, watermarking has become an important, and potentially necessary, tool for tracing the provenance of LLM-generated text by embedding statistical signals into the sampling process while preserving output quality (Kirchenbauer et al., 2023; Aaronson and Kirchner, 2023; Kuditipudi et al., 2023). For instance, reflecting its growing importance, Anthropic recently announced that future Claude models will generate text with embedded watermarks (Anthropic, 2026). 

Apart from provenance, the efficiency of autoregressive generation is another bottleneck in the system pipeline. _Speculative sampling_ (also known as decoding), has emerged as a promising approach to accelerate content generation without changing the output distribution of the target model (Chen et al., 2023; Leviathan et al., 2023). However, speculative sampling is not independent of watermarking. On the contrary, recent works (Hu and Huang, 2024; He et al., 2026) show that combining the two is highly nontrivial: in (Hu and Huang, 2024), a “no-go” theorem was proved, showing that one cannot embed a watermark without degrading the performance of speculative sampling, thereby establishing a fundamental trade-off between watermark strength and speculative sampling efficiency. He et al. (2026) recently improves this trade-off by considering alternative watermark metrics. 

In this work, we ask the following question: can we design a watermarkable speculative sampling scheme that further improves the trade-off (Hu and Huang, 2024; He et al., 2026) by increasing speculative sampling efficiency without compromising watermark detectability? 

We answer this question in the **affirmative** : we design a novel multi-draft speculative sampling algorithm that achieves strong acceleration performance, can naturally embed unbiased watermark, and, more importantly, has watermark strength that does not degrade as the sampling efficiency increases.<sup>1</sup> Our multi-draft construction relies on Poisson processes (Maddison, 2016; Li and Anantharam, 2021) and yields a _list-coupling without communication_ scheme, which endows our algorithm with a _drafter-invariance_ property (Daliri et al., 2025; Rowan et al., 2025) that becomes more desirable and essential in the context of watermarking. Our contributions are two-fold: 

- **Multi-draft speculative sampling** : We design a novel multi-draft speculative sampling algorithm that generates and verifies multiple draft continuations. Our scheme uses desirable properties of Poisson processes, which naturally yield a drafter invariance property (Daliri et al., 2025). Compared with (Rowan et al., 2025), which has been shown to outperform other existing methods, we theoretically prove that our acceptance rates are higher and empirically demonstrate better acceleration performance across multiple models and datasets. 

- **Efficiency-preserving watermarking** : Besides desirable sampling efficiency, our algorithm is naturally _watermarkable_ with the use of Poisson processes, which can embed a recoverable statistical signal while maintaining the distribution _unbiased_ . By building the watermark directly into the sampling procedure through keyed randomness, we maintain watermark strength while preserving sampling efficiency, thereby improving the trade-off frontier identified in (Hu and Huang, 2024) and achieving better overall performance. 

## 2 Related Works

**LLM Decoding and Speculative Sampling.** Standard autoregressive decoding methods, including top- _k_ sampling (Radford et al., 2019; Fan et al., 2018), nucleus sampling (Holtzman et al., 2020), and the permute-and-flip decoder (Zhao et al., 2025a), generate tokens sequentially; and therefore, suffer from the inherent latency of one target-model call per token (Stern et al., 2018). Speculative sampling (Chen et al., 2023; Leviathan et al., 2023) addresses this bottleneck by using a smaller draft model to propose several future tokens, while the larger target model verifies the proposed continuations in parallel. The efficiency gain depends on how well the draft distribution matches the target distribution. Recent works further improve this paradigm through optimal-transport-based token selection (Sun et al., 2023), tree-based inference and verification (Miao et al., 2024), and multi-draft architectures (Khisti et al., 2025; Rowan et al., 2025). It can also be used to accelerate diffusion models (De Bortoli et al., 2025; Bullo et al., 2026). 

**Watermarking.** LLM watermarking aims to embed detectable statistical signals into generated text while preserving fluency and utility. Early logit-bias methods pseudorandomly select green-list tokens and detect the resulting bias by hypothesis testing (Kirchenbauer et al., 2023), while later works improve robustness, accessibility, and probability balance (Wu et al., 2023; Giboulot and Furon, 2024; Park et al., 2026). A parallel line studies unbiased watermarking, where the sampler maintains the distribution while correlating the output with secret randomness (Kuditipudi et al., 2023; Hu et al., 2023; Christ et al., 2024). They connect watermarking to information theory (Moulin and O’Sullivan, 2003) and statistics, including detection power, false-positive control, optimal tests, and couplings (Li et al., 2025; He et al., 2025; Tsur et al., 2025). Related works include robust or multi-bit attribution (Zhao et al., 2023; Boroujeny et al., 2024; Qu et al., 2025), and efficient identification of watermarked segments (Zhao et al., 2025b). In recent works (Hu and Huang, 2024; He et al., 2026) an inevitable trade-off between speculative sampling and watermarking has been discussed. 

**Poisson Functional Representation (PFR).** PFR is a sampling scheme introduced in (Li and El Gamal, 2018), with related Poisson process constructions also discussed by Maddison et al. (2014); Maddison (2016). It selects a sample from a target distribution through a Poisson process and a proposal distribution, and has been applied to information theory settings (Li and Anantharam, 2021; Khisti et al., 2024; Liu and Li, 2024; 2025; Liu et al., 2026) and machine learning (He et al., 2024; Liu et al., 2024; Zhou et al., 2026; Flamich et al., 2026). It can be extended to list-coupling (Li and Anantharam, 2021) by the mapping theorem (Last and Penrose, 2017) of Poisson process, and achieves the best known bound on coupling without communication (Daliri et al., 2025). 

**Notations** . _xi_ : _j_ denotes the sequence _xi, xi_ +1 _, . . . , xj_ , and we let _x_ : _j_ := _x_ 1: _j_ . _P ≪ Q_ denotes that probability measure _P_ is absolutely continuous with respect to _Q_ . The logarithm is on base 2. 

> 1Our multi-draft scheme does not contradict the inevitable trade-off (Hu and Huang, 2024): it still applies for a fixed number of drafts. We improve the trade-off along an additional dimension, namely, the number of drafts. 

# 3 Speculative Sampling

We first briefly review the technical background of speculative sampling (Chen et al., 2023; Leviathan et al., 2023; Sun et al., 2023; Rowan et al., 2025). Given volcabulary _V_ and a context _x_ : _t_ := ( _x_ 1 _, x_ 2 _, . . . , xt_ ), an autoregressive language model _Mb_ generates the next token by sampling from the conditional distribution _Mb_ ( _·|x_ : _t_ ) under temperature sampling (Ackley et al., 1985; Ficler and Goldberg, 2017). _Speculative sampling_ accelerates this process by introducing a smaller and cheaper _draft model Ms_ , which proposes several candidate tokens before the target model verifies them. Given a prefix _x_ : _t_ , one iteration of the speculative sampling consists of the following three stages: 

1. **Draft Stage.** The draft model _Ms_ sequentially samples _L_ candidate tokens _x_ ˜ _t_ +1 _, . . . ,_ ˜ _xt_ + _L_ . For each position _i_ = 1 _, . . . , L_ , we record the draft distribution _Ms_ ( _·|x_ : _t,_ ˜ _xt_ +1: _t_ + _i−_ 1). 

2. **Computation Stage.** Conditioned on the drafted context, the target model _Mb_ evaluates the corresponding conditional distributions, potentially in parallel: 

_Mb_ ( _·|x_ : _t_ ) _, Mb_ ( _·|x_ : _t,_ ˜ _xt_ +1) _, . . . , Mb_ ( _·|x_ : _t,_ ˜ _xt_ +1: _t_ + _L_ ) _,_ 

3. **Selection Stage.** By the distributions _Ms_ and _Mb_ , we accept the longest prefix of the drafted tokens until the first rejection, and a _correction token_ is sampled from a specific residual distribution. If all _L_ drafts are accepted, one more token from the target is sampled. 

The acceptance-correction procedure ensures that the generated tokens follow _exactly_ the same distribution as direct autoregressive sampling, i.e., improving decoding efficiency does not change the target law. The exactness is achieved via a recursive token-level maximal coupling (Algorithm 1), where we use _P, Q_ to denote the target and draft distributions, respectively, and achieve 



$$\Pr(X = Y) = \sum_{x\in\mathcal V}\min(P(x), Q(x)) = 1 - \lVert P - Q\rVert_{\mathrm{TV}}$$

i.e., the closer _P_ and _Q_ are, the higher the probability that the draft token will be accepted. Together with the extra sampled token, there could be at most _L_ + 1 tokens generated in each iteration, and therefore, the speedup is up to ( _L_ + 1) times if the decoding time of the draft model is negligible. 

Kobus and Gündüz (2025) proposed a new sampling scheme (Algorithm 2) based on exponential random variables, which, together with the token probabilities, determine the scores assigned to the tokens. The token with the smallest score wins the race and follows the desired distribution. 

**Algorithm 1:** Token-level sampling (Sun et al., 2023; Chen et al., 2023; Leviathan et al., 2023)

```
Input: Target and draft distribution P, Q; X ∼ Q.
Compute the residual P_res: for any x ∈ V,
  P_res(x) = (P(x) − min{P(x), Q(x)}) / (1 − ∑_y min{P(y), Q(y)}).
Sample U ∼ Unif(0, 1)
if U ≤ min(1, P(X)/Q(X)) :
  return Y = X        // Accept
return Y ∼ P_res      // Correction
```

**Algorithm 2:** Token-level sampling by exponential race (Kobus and Gündüz, 2025)

```
Input: Target and draft distribution P, Q.
for i ∈ V do
  E_i ∼ Exp(1)
  X ← arg min_{i∈V} E_i/Q(i)
  Y ← arg min_{i∈V} E_i/P(i)
if X = Y :
  return Y = X        // Accept
return Y              // Correction
```



## 4 Watermarkable Speculative Sampling

We first present a single-draft version for illustration. Our use of Poisson processes naturally embeds the watermark into the sampling process via pseudorandomness. The formal multi-draft scheme, which further accelerates autoregressive generation without compromising watermark strength, will be presented in Section 5. Before proceeding, we first introduce two key components of our scheme. 

### 4.1 Unbiased Watermark

A good watermark should be detectable from the generated text while preserving output quality. _Unbiased_ schemes use pseudorandomness to couple tokens with secret keys, so that the watermark can be detected through statistical tests without significantly altering the marginal distribution. 

Suppose _P_<sup>˜</sup> is a base distribution over _V_ , an unbiased watermark is a decoding rule such that, for each seed _ζ_ , it induces a watermarked distribution _P_<sup>˜</sup> _ζ_ , which preserves _P_<sup>˜</sup> after averaging over the seed, 



$$\mathbb{E}_\zeta[\tilde P_\zeta(v)] = \tilde P(v), \quad \forall v\in\mathcal V.$$

The Gumbel watermark (Aaronson and Kirchner, 2023), which uses the Gumbel-max trick (Gumbel, 1954) and lets the seed _ζ_ determine the Gumbel noise, is unbiased, and we leverage a similar idea for our scheme. Let _ut_ ( _·|x, yt−_ 1) : _V →_ R be a real-valued function (a.k.a. _logits_ ) that encodes the model’s preferences on words and T be the temperature, the softmax sampling is equivalent to 



$$y_t = \arg\max_{y\in\mathcal V}\left(\frac{u_t(y)}{T} + G_t(y)\right), \quad G_t(y)\sim\mathrm{Gumbel}(0,1)\ \text{i.i.d for each }t,y,$$

where the Gumbel noise can be generated by Gumbel(0 _,_ 1) _∼−_ log(log(1 _/_ Unif([0 _,_ 1]))). A random _rt ∼_ (Unif([0 _,_ 1]))<sup>_|V|_</sup> can be represented by _Gt_ ( _y_ ) = _−_ log( _−log_ ( _rt_ ( _y_ ))). We can replace Unif([0 _,_ 1]) by a pseudo-random function _rt_ ( _y_ ) = _Fyt−m_ : _t−_ 1 _,_ k( _y_ ) with prefix length _m_ , and employ 



$$y_t = \arg\max_{y\in\mathcal V}\left(\frac{u_t(y)}{T} - \log(-\log(r_t(y)))\right). \tag{1}$$

Conditioned on a secret key k, _rt_ ( _y_ ) is a deterministic function, but over the distribution of k, _rt_ ( _y_ ) is computationally indistinguishable from samples drawn from a truly i.i.d. uniform distribution. The detector has the key k and computes the watermark score $\sum_{t=m+1}^{n}-\log(1-r_t(y_t))$. If _y_ 1: _n_ is unwatermarked, the expected score is _n − m_ ; otherwise, it is larger and the watermark is detected. Our algorithm relies on Poisson processes and also incorporates the use of pseudo-random functions. 

### 4.2 Poisson Functional Representation (PFR)

We leverage a scheme called PFR (Li and El Gamal, 2018); related works are discussed in Section 2. 

iid **Definition 4.1** (PFR) **.** Let ( _Ti_ ) _i ∼_ PP(1) be a Poisson process of rate 1, independent of _Zi ∼ ν_ for _i_ = 1 _,_ 2 _, . . ._ . ( _Zi, Ti_ ) _i_ is a Poisson process of intensity measure _Q × λ_ [0 _,∞_ ), where _λ_ [0 _,∞_ ) is the Lebesgue measure over [0 _, ∞_ ). Fix distribution _P_ over _Z_ such that _P ≪ Q_ . PFR selects the point 



$$Z = Z_K \quad\text{where}\quad K := \arg\min_i T_i\cdot\left(\frac{dP}{dQ}(Z_i)\right)^{-1}. \tag{2}$$

**Remark 4.2.** _By drawing a sequence_ ( _Zi_ ) _i from the_ reference _distribution Q and a sequence of_ times ( _Ti_ ) _i, the PFR selects a sample following the_ target _distribution P . The sample Zi with the smallest Ti only follows Q; to obtain a sample from P exactly, we inflate the time by factor_ $(dP/dQ(Z_i))^{-1}$ _._ 

### 4.3 Watermarkable Speculative Sampling via Poisson Processes

**Core idea.** We unify watermarking and speculative sampling through a keyed Poisson coupling. Every emitted token is target-distributed, while the draft model only controls how many such samples are emitted. The watermarking is performed at the _coupling level_ , rather than through a post-hoc reweighting of marginals. This allows our scheme to stay efficient when embedding watermark.<sup>2</sup> 

Algorithm 3 is a sketch of our single-draft speculative sampling with watermark, see a detailed implementation in Algorithm 9. Fixing a Poisson process Πk by key k; with context _c_ , we denote the labeled Poisson process and the sample selected by PFR by _G_ (k _, c_ ) and PFR( _P_<sup>¯</sup> ( _·|c_ ) _,_ Π), respectively. 

Note that for discrete LLM target distributions, as we prove in Appendix A.1, PFR reduces to the exponential race (Kobus and Gündüz, 2025). However, Poisson processes become useful, and even necessary, when we extend to the multi-draft version, where we generate multiple samples that all follow the target distribution, by the mapping theorem (Last and Penrose, 2017) for Poisson processes. 

He et al. (2026) used a different watermark metric to improve the trade-off frontier. In comparison, our scheme is robust across different watermark measurements, as we consider various scores (Aaronson and Kirchner, 2023; Hu and Huang, 2024; Li et al., 2025; Lattimore, 2026) in Appendix E, which makes our scheme directly comparable to existing watermarking schemes. We use Aaronson’s score (Aaronson and Kirchner, 2023) in the main section, which is introduced as follows. 

> 2The Maintain Watermark Strength scheme (Hu and Huang, 2024) shares the same spirit; see Figure 1. Nevertheless, our scheme can be extended to the multi-draft version in Section 5, achieving further acceleration. 

**Algorithm 3:** Watermarkable Speculative Sampling via Poisson Processes (Simplified)

```
Given: lookahead K, output length N, initial prompt w1:n, Poisson generator G, secret key k
while n < N do
  h ← w1:n; L ← min{K, N − n}; accepted ← true;
  for s = 1 to L do
    cs ← h ∥ ˜w1:s−1; Πs ← G(k, cs)    // keyed Poisson for watermark
    ˜ws ← PFR(Q(·|cs), Πs)
  for s = 1 to L do    // evaluation in parallel
    ys ← PFR(P(·|cs), Πs); as ← 1{ys = ˜ws}; wn+1 ← ys; n ← n + 1;
    if as = 0 :
      accepted ← false and break    // later draft contexts are invalid
  if accepted and n < N :    // all draft tokens accepted
    Π⋆ ← G(k, w1:n)    // keyed Poisson source
    wn+1 ← PFR(P(·|w1:n), Π⋆); n ← n + 1    // bonus
```



If the output of key k is _w_ 1: _N_ and _n_ 0 is the initial prompt length, the detector evaluates the scored positions _T_ := _{n_ 0 + 1 _,. . ., N }_ . For _t ∈T_ , let _ct_ := _w_ : _t−_ 1 be the prefix before position _t_ , and the detector regenerates Π _t_ := _G_ (k _, ct_ ). For each _v ∈V_ , let _rt_ ( _v_ ) := exp( _−µ_ ( _v_ ) _τt_ ( _v_ )) be the induced uniform value where _τt_ ( _v_ ) _∼_ Exp( _µ_ ( _v_ )) is the first arrival time of _v_ in Π _t_ , and the detector computes 



$$S_A := \sum_{t\in T}-\log(1-r_t(w_t)). \tag{3}$$

whose expectation is $\mathbb{E}[S_A] \ge |T| + (\pi^2/6 - 1)\sum_{t\in T}\mathbb{E}[H(P(\cdot|w_{:t-1}))]$. If the sequence is not generated with k, the observed _wt_ is independent of Π _t_ , _rt_ ( _wt_ ) _∼_ Unif[0 _,_ 1] and $\mathbb{E}[S_A] = |T|$. 

**At-a-Glance Experimental Validation.** We use Figure 1 to illustrate how our algorithm improves the trade-off by increasing sampling efficiency without degrading watermark strength. 



Figure 1: The trade-off between watermark and efficiency on existing methods (Hu and Huang, 2024): Vanilla Speculative Sampling (VSpS), Maintain Watermark Strength (MWS), and Maintain Sampling Efficiency (MSE), and our algorithms (PFR, and multi-draft MPFR that is presented in Section 5). For both PFR (lower-left) and MPFR (upper), we embed watermark (measured by Average Negative Log P-value Per Token (ANLPPT)) without degrading the Average Accepted Tokens Per Step (AATPS). This figure uses Qwen2.5-7B-Instruct and Qwen2.5-0.5B-Instruct as the target and draft, respectively, on dataset CNN_DAILYMAIL. Experiments on more models and datasets are shown in Appendix D. 

### 4.4 Drafter Invariance

Conventional speculative sampling suffers from a major disadvantage (Daliri et al., 2025): when the small drafter model _Md_ changes, e.g., because of a model update, the tokens generated by the large model may also change due to the coupling (Algorithm 1). In autoregressive language models, this can be even more problematic, since users usually do not want the model output to change under a fixed random seed: _stable_ models allow the output to be reliably reproduced for use, testing, and debugging. 

Based on the coupling without communication (Bavarian et al., 2016; Li and El Gamal, 2018), _drafter invariant_ sampling has recently been studied (Daliri et al., 2025). It refers to the case where, conditioned on the shared randomness _R_ and the context _x_ : _t_ , and potentially other things, the output-prefix law does not depend on the draft model. Let _Y_ 1: _τ_ , $\tilde Y_{1:\tau}$ denote the output sequences from different drafter models in block _τ_ , we define the following notion.

**Definition 4.3.** The algorithm _A_ is said to be _stopping-time drafter invariant_ if, for every stopping time value _τ_ 0 in the support of _τ_ , every 1 _≤ j ≤ τ_ 0, and every output prefix _y_ 1: _j_ , we have

$$\mathbb{P}\left(Y_{1:j}=y_{1:j}\mid R, x_{:t}, \tau=\tau_0\right) = \mathbb{P}\left(\tilde Y_{1:j}=y_{1:j}\mid R, x_{:t}, \tilde\tau=\tau_0\right).$$

**Proposition 4.4.** _Our Algorithm 3 is stopping-time drafter invariant._ 

The proof can be found in Appendix C.1.1. The stopping-time drafter invariance is not satisfied by most existing schemes, e.g., SpecTr (Sun et al., 2023), SpecInfer (Miao et al., 2024), and also (Rowan et al., 2025, Algorithm 2). 

Intuitively, a stronger notion of drafter invariance helps watermarking but degrades sampling efficiency. The original definition, referred to as the “strong drafter invariance” (Daliri et al., 2025), was shown to have degraded sampling efficiency (Rowan et al., 2025), in where the authors hence proposed a “conditional drafter invariance” that also conditions on the realized draft sequence. We propose the stopping-time drafter invariance that is weaker than the former to admit a better sampling efficiency, but stronger than the latter and more suitable for watermarking. The conditioning on _τ_ is intentional: it separates the role of the drafter in determining the _length_ of the current speculative block from its role in determining the _content_ of the emitted tokens. Thus, the drafter is allowed to affect the stopping time, and hence the sampling efficiency, but once this stopping time is fixed, the law of every emitted prefix is governed by the target-side randomness and does not depend on the full realized draft sequence. 

In watermarking, such invariance is important. A watermark is usually tied to pseudorandomness and is detected from the final output sequence, while speculative sampling introduces an additional ambiguity: an emitted token may come from the draft, the target correction, or the bonus, which affects the watermark statistic, and is one reason behind the no-go trade-off in (Hu and Huang, 2024) and the use of acceptance-side information in (He et al., 2026). However, a watermark detector typically observes only the final tokens and the secret key, not the realized draft sequence or acceptance-side information. Stopping-time drafter invariance is hence better aligned with watermarking: changing the drafter may affect the stopping time and the efficiency, but conditional on the block length, it does not introduce draft-specific dependence into the target-keyed token prefix. This makes the watermark directly tied to the target-side keyed randomness and leads to a more reproducible provenance signal. 

Moreover, (He et al., 2026) proposed a new watermark metric that improves the trade-off between watermark strength and sampling efficiency (Hu and Huang, 2024); see, e.g., (He et al., 2026, Figure 1). However, their analysis relies on the maximal coupling probability **P** ( _X_ = _Y_ ) = 1 _−∥P − Q∥_ TV for coupling _X ∼ P, Y ∼ Q_ (Thorisson, 2000; Den Hollander, 2012). In contrast, the best matching probability under no-communication coupling is fundamentally different: 

$$\mathbb{P}(X=Y) \le \frac{1-\lVert P-Q\rVert_{\mathrm{TV}}}{1+\lVert P-Q\rVert_{\mathrm{TV}}}. \tag{4}$$

Thus, enforcing drafter invariance may appear to fundamentally reduce sampling efficiency. We argue, however, that this loss is not inevitable: by using Poisson processes, we derive a multi-draft, drafter-invariant extension that greatly improves the token acceptance rate, as elaborated as follows. 

## 5 Watermarkable Multi-Draft Speculative Sampling

We now extend our Algorithm 3 to multi-draft speculative sampling, by a multi-sample generalization of PFR built on the mapping theorem for Poisson processes (Li and Anantharam, 2021). 

We use _Mt_ and $M_d^{(b)}$ to denote the _target_ and _draft_ language models with 1 _≤ b ≤ B_ . They induce conditional distributions _Mt_ ( _·|x_ : _t_ ) and $M_d^{(b)}(\cdot|x_{:t})$, which give the probability of the next token given the current context _x_ : _t_ , usually denoted by _c_ . In multi-draft speculative sampling (Miao et al., 2024; Sun et al., 2023; Khisti et al., 2025; Rowan et al., 2025), at each context _c_ , we generate a list of _B_ proposal drafts, often i.i.d. in practice (Rowan et al., 2025; Sun et al., 2023) from $M_d^{(1)}, \ldots, M_d^{(B)}$ . These proposal drafts induce a depth- _L_ speculative tree rooted at the current prefix, which is then verified in parallel with _Mt_ . At each step, if at least one of the _B_ candidate tokens is accepted, the first accepted token will be appended to the final output; otherwise, the verification procedure stops. The output is _Y_ 1: _τ_ , where _τ_ is the number of accepted tokens plus one. 

The PFR (Definition 4.1) selects a sample $\tilde Z_P$ from ( _Zi_ ) _i_ that has the smallest _score Ti ·_ $\left(\frac{dP}{dQ}(Z_i)\right)^{-1}$, where ( _Ti_ ) _i ∼_ PP(1), and it follows the target distribution _P_ . To get _B_ samples, multi-sample PFR (MPFR) selects samples with the smallest, second smallest, and so on up to the _B_ -th smallest scores:

$$\tilde Z_P(1), \tilde Z_P(2), \ldots, \tilde Z_P(B) \stackrel{\mathrm{iid}}{\sim} P. \tag{5}$$

where the exactness follows (Li and Anantharam, 2021); see Appendix A.3 for the formal definition and implementation. 

For multi-draft speculative sampling, we use _B_ i.i.d. drafts from a model _Md_ , and at each sampling step we consider _P_ := _Mt_ ( _·|x_ : _t_ ) as the target distribution and _Q_ := _Md_ ( _·|x_ : _t_ ) as the proposal distribution. Note that we consider _identical_ proposals (Sun et al., 2023) in this section, but our framework can also be generalized to non-identically distributed proposals (Rowan et al., 2025), which is deferred to Appendix B.4. 

Our scheme is sketched in Algorithm 4; see Algorithm 10 for details. The core idea is as follows. To implement a multi-draft algorithm, Algorithm 4 uses _context-indexed_ mapped Poisson processes. Starting from the root prefix _h_ = _w_ 1: _n_ , we build a depth- _ℓ_ speculative tree, where each occupied context _c_ is assigned a keyed source Π( _c_ ) and generates _ν_ ( _c_ ) drafts from _Q_ ( _·|c_ ) via MPFR. We then compute the target-side sample MPFR( _P,_ Π( _c_ ) _,_ 1) for every _c_ and emit tokens by following the unique realized target path, continuing as long as the current target winner belongs to the draft set. 

Importantly, the Poisson process is indexed by contexts rather than by drafter identities, and thus MPFR works in a way that makes the emitted tokens tightly tied to the prefix and the secret key, which helps watermark detection. In comparison, (Rowan et al., 2025) uses draft-indexed algorithms, keeps a set of currently viable draft indices, and chooses the next emitted token using only the active drafts. This is a natural implementation, but the active set makes the next emitted token depend on the realized draft sequences, causes the output to retain hidden dependence on draft-side trajectories, and hence only satisfies their conditional drafter invariance, but not stopping-time drafter invariance (Definition 4.3). 

**Theorem 5.1.** _The acceptance probability of at least one token at the current step satisfies_

$$\mathbb{P}(\mathrm{accept}) \ge 1 - \sum_{i\in\mathcal V} P(i)\left(\frac{P(i)}{P(i)+Q(i)}\right)^B. \tag{6}$$



The proof is in Appendix B, where we also give a generalized version that accounts for the number of active drafts, and demonstrate our advantages over the existing schemes (Rowan et al., 2025). 

## 6 Experiments

We evaluate whether our algorithms improve the empirical frontier between sampling efficiency and watermark detectability, while preserving generation quality. The headline configuration uses Qwen2.5-7B-Instruct as the target and Qwen2.5-0.5B-Instruct as the drafter on CNN/DAILYMAIL. Other model-dataset cells, full per- _L_ and per- _B_ tables, and ablation details are deferred to Appendix D. 

**Baselines.** We compare against four families of methods, all run in a common harness with the same prompts, decoding parameters, and watermark key. **(i) Watermark-only reference.** BASICUWM is autoregressive Gumbel-style unbiased watermarking without speculation (Aaronson and Kirchner, 2023); it sets the watermark-strength ceiling. **(ii) Speculation-only reference.** VSPS denotes vanilla speculative sampling without watermark (Leviathan et al., 2023), and the multi-draft list-coupling scheme INVARIANT of Rowan et al. (2025); these set the efficiency ceiling. **(iii) Trade-off frontier.** MWS /MSE of Hu and Huang (2024) are the two endpoints of the no-go trade-off, and MSE-PSEUDO is the pseudorandom- _r_ variant of He et al. (2026) that improves the trade-off via an alternative watermark metric. **(iv) Ours.** PFR (single-draft) and MPFR (multi-draft); PFR-NOWM is PFR with the keyed source replaced by an unkeyed Poisson source, isolating the cost of watermarking from the cost of Poisson coupling.

**Algorithm 4:** Watermarkable Multi-Draft Speculative Sampling (Simplified)

```
Given: lookahead L, number of homogeneous drafts B, output length N, target model P, draft
       model Q, initial prompt w1:n, keyed source generator G, and secret key k
while n < N do
  h ← w1:n; ℓ ← min{L, N − n}    // root context of current block
  initialize root context h with multiplicity B
  for s = 1 to ℓ do    // build context tree up to depth ℓ
    for each currently occupied context c do
      Π(c) ← G(k, c)    // keyed Poisson source for watermark
      generate ν(c) drafts by Q(·|c) using MPFR(Q(·|c), Π(c), ·)    // Eq.(5)
    merge equal draft tokens into child contexts and update their multiplicities
    compute target-side sample y(c) = MPFR(P(·|c), Π(c), 1) for every c    // in parallel
  c⋆ ← h; accepted ← true
  for s = 1 to ℓ do
    emit the target token y(c⋆) and append it to the output
    if y(c⋆) /∈ D(c⋆) :    // D(c⋆) contains distinct draft tokens at c
      accepted ← false and break    // first rejection ends the block
    if n = N :
      break
    c⋆ ← c⋆ ∥ y(c⋆)    // move to the next realized context
  if accepted and n < N :
    emit one bonus token by MPFR(P(·|c⋆), G(k, c⋆), 1)
```
|---|
|generate_ν_(_c_)drafts by_Q_(_·|c_)using MPFR(_Q_(_·|c_)_,_Π(_c_)_, ·_)<br>// Eq.(5)<br>merge equal draft tokens into child contexts and update their multiplicities<br>compute target-side sample_y_(_c_) = MPFR(_P_(_·|c_)_,_Π(_c_)_,_1)for every_c_<br>// in<br>parallel<br>_c_<sup>_⋆_</sup>_←h_;_accepted ←_**true**|
|_c_<sup>_⋆_</sup>_←c_<sup>_⋆_</sup>_∥y_(_c_<sup>_⋆_</sup>)<br>// move to the next realized context|



Table 1: Multi-draft results on Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct on CNN/DAILYMAIL and ELI5, _L_ = 4. We report the average accepted tokens per step (AATPS) and token rate (TR). The better result between MPFR and GLS for each setting with the same _B_ is in bold. Each cell is computed over the 1000 prompts and 3 different seeds. See more detailed data in Appendix D.4. 

| Decoder | _B_ | Qwen-CNN/DM AATPS | Qwen-CNN/DM TR | Qwen-ELI5 AATPS | Qwen-ELI5 TR | Llama-CNN/DM AATPS | Llama-CNN/DM TR | Llama-ELI5 AATPS | Llama-ELI5 TR |
|---|---|---|---|---|---|---|---|---|---|
| MPFR | 2 | 2.797 | **25.11** | **2.563** | **23.57** | **3.459** | **37.44** | **3.103** | **34.29** |
| MPFR | 4 | **3.123** | **27.50** | **2.918** | **26.46** | **3.784** | **40.20** | **3.455** | **37.79** |
| MPFR | 6 | **3.294** | **28.50** | **3.109** | **27.81** | **3.935** | **41.71** | **3.635** | **39.59** |
| MPFR | 8 | **3.409** | **29.13** | **3.235** | **28.73** | **4.034** | **42.04** | **3.749** | **39.76** |
| GLS | 2 | **2.803** | 24.78 | 2.523 | 22.73 | 3.431 | 36.79 | 3.080 | 33.72 |
| GLS | 4 | 3.109 | 27.12 | 2.850 | 25.60 | 3.741 | 39.31 | 3.408 | 37.11 |
| GLS | 6 | 3.272 | 27.84 | 3.039 | 27.01 | 3.894 | 40.51 | 3.588 | 39.12 |
| GLS | 8 | 3.384 | 28.62 | 3.156 | 28.09 | 3.987 | 39.87 | 3.700 | 39.37 |





**Metrics.** Following (Hu and Huang, 2024; He et al., 2026) we separate three concerns. **Efficiency:** AATPS; see other measures in appendix. **Detectability:** ANLPPT, the average negative log _p_ -value per token under three score variants U / Li / PL (Aaronson and Kirchner, 2023; Li et al., 2025; Lattimore, 2026) (see Appendix E); and TPR@1%FPR, calibrated on non-watermarked generations. **Quality:** per-token log-perplexity (LPPL) under the target model, used as an unbiasedness audit; we also report ROUGE-L when references are available. 

Figure 2: **Detection and robustness to drafter substitution. (a)** TPR@1%FPR versus detection token budget _T_ eval at the default drafter. PFR and MPFR match the strong-watermark references BASIC-UWM and MWS, and outperform MSE/MSE-PSEUDO. **(b)** TPR@1%FPR under drafter substitution: the target, watermark key, and prompts are fixed and only the drafter is swapped. PFR drifts by _<_ 1 point, whereas MSE drifts by 12–22 points and MSE-PSEUDO by 6–11 points. 

**Single-draft efficiency-watermark frontier.** Figure 1 plotted every method in the (AATPS, ANLPPT-U) plane sweeping _L ∈{_ 1 _,_ 2 _,_ 3 _,_ 4 _}_ . The prior speculative watermarking baselines (MWS, MSE, MSE-PSEUDO) exhibit the expected trade-off. PFR dominates both Pareto endpoints at every _L_ . Crucially, PFR and PFR-NOWM have nearly identical AATPS, confirming that the watermark is embedded at the coupling level. Other model/dataset results are tested in Appendix D.3. 

**Multi-draft scaling.** We compare MPFR with the INVARIANT decoder by Rowan et al. (2025) at lookahead _L_ =4 and draft counts _B ∈{_ 2 _,_ 4 _,_ 6 _,_ 8 _}_ on the headline cell. Across all values of _B_ , MPFR achieves AATPS comparable to INVARIANT, with only small cell-dependent deviations, while delivering substantially larger ANLPPT-U. The watermark signal is itself stable across _B_ (∆ANLPPT _≤_ 0.001), and the per-token detection signal does not dilute as additional drafts are added. Full per-cell numbers across the four (TARGET _,_ DATASET) cells, all three ANLPPT variants, and the LPPL audit column are in Appendix D.4 (Tables 10-13). 

**Detection at a fixed false-positive rate.** ANLPPT measures average evidence per token; TPR@1%FPR measures operational detectability under a calibrated false-positive budget. Figure 2(a) shows TPR@1%FPR versus token budget _T_ eval at the default drafter. PFR and MPFR track the strong-watermark references BASIC-UWM and MWS, while MSE and MSE-PSEUDO are uniformly weaker. MSE-PSEUDO improves over MSE but still falls below our methods, confirming that target-side keyed coupling preserves detector-visible evidence without degrading efficiency. 

**Drafter-substitution ablation.** We test whether the watermark signal is stable to the drafter changes. We vary only the drafter along scale and temperature: _D_ 0 (Qwen2.5-0.5B-Instruct, _T_ =1.0, default), _D_ 1 (Qwen2.5-1.5B-Instruct, _T_ =1.0), _D_ 2 (Qwen2.5-0.5B-Instruct, _T_ =0.5), _D_ 3 (Qwen2.5-0.5BInstruct, _T_ =1.5). Figure 2(b) shows that our method (PFR) has at most 1 percentage point of TPR drift across _D_ 0– _D_ 3 at _T_ eval _∈{_ 64 _,_ 128 _}_ , whereas MSE drifts by 12–22 points and MSE-PSEUDO by 6–11 points. The generation quality (LPPL and ROUGE-L) is verified in Appendix D.5. 

## Concluding Remarks and Limitations

We designed a novel drafter-invariant, multi-draft speculative sampling algorithm that is watermarkable, improves the trade-off between watermarking and sampling efficiency (Hu and Huang, 2024), and achieves a strong acceleration. We use experiments to verify its strong performance in both aspects. However, a fundamental characterization of the trade-off among target-draft communication, watermark strength, and speculative sampling efficiency remains unclear. Moreover, the current implementation involves substantial coupling and watermark bookkeeping, which slightly slows down the algorithm and may be avoided in the future to further accelerate our algorithms. 

## References

- Scott Aaronson and H Kirchner. Watermarking of large language models. In _Large Language Models and Transformers Workshop at Simons Institute for the Theory of Computing_ , 2023. 

- David H Ackley, Geoffrey E Hinton, and Terrence J Sejnowski. A learning algorithm for boltzmann machines. _Cognitive science_ , 9(1):147–169, 1985. 

- Anthropic. How claude’s text watermark works. https://www.anthropic.com/news/ claude-text-watermark, August 2026. 

- Mohammad Bavarian, Badih Ghazi, Elad Haramaty, Pritish Kamath, Ronald L Rivest, and Madhu Sudan. Optimality of correlated sampling strategies. _arXiv preprint arXiv:1612.01041_ , 2016. 

- Massieh Kordi Boroujeny, Ya Jiang, Kai Zeng, and Brian Mark. Multi-bit distortion-free watermarking for large language models. _arXiv preprint arXiv:2402.16578_ , 2024. 

- Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. _Advances in Neural Information Processing Systems_ , 33:1877–1901, 2020. 

- Marcello Bullo, Yanxiao Liu, Öykü Sıla Güner, Arpan Mukherjee, and Deniz Gündüz. Accelerating diffusion sampling via speculative draft trees. _arXiv preprint_ , 2026. URL https://arxiv. org/abs/2609.17691. 

- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_ , 2023. 

- Miranda Christ, Sam Gunn, and Or Zamir. Undetectable watermarks for language models. In _The Thirty Seventh Annual Conference on Learning Theory_ , pages 1125–1139. PMLR, 2024. 

- Majid Daliri, Christopher Musco, and Ananda Theertha Suresh. Coupling without communication and drafter-invariant speculative decoding. In _2025 IEEE International Symposium on Information Theory (ISIT)_ , pages 1–6. IEEE, 2025. 

- Valentin De Bortoli, Alexandre Galashov, Arthur Gretton, and Arnaud Doucet. Accelerated diffusion models via speculative sampling. _arXiv preprint arXiv:2501.05370_ , 2025. 

- Frank Den Hollander. Probability theory: The coupling method. _Lecture notes available online (http://websites. math. leidenuniv. nl/probability/lecturenotes/CouplingLectures. pdf)_ , 3, 2012. 

- Angela Fan, Mike Lewis, and Yann Dauphin. Hierarchical neural story generation. In _Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics_ , pages 889–898, 2018. 

- Angela Fan, Yacine Jernite, Ethan Perez, David Grangier, Jason Weston, and Michael Auli. Eli5: Long form question answering. In _Proceedings of the 57th annual meeting of the association for computational linguistics_ , pages 3558–3567, 2019. 

- Jessica Ficler and Yoav Goldberg. Controlling linguistic style aspects in neural language generation. In _Proceedings of the Workshop on Stylistic Variation_ , pages 94–104, 2017. 

- Gergely Flamich, Oykü Sıla Güner, Yanxiao Liu, and Deniz Gündüz. Scalable differentially private data compression via diffusion and stochastic codes. _arXiv preprint arXiv:2607.03392_ , 2026. 

- Eva Giboulot and Teddy Furon. Watermax: breaking the llm watermark detectability-robustnessquality trade-off. _Advances in Neural Information Processing Systems_ , 37:18848–18881, 2024. 

- Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, et al. The Llama 3 herd of models. _arXiv preprint arXiv:2407.21783_ , 2024. 

- Emil Julius Gumbel. _Statistical theory of extreme values and some practical applications: a series of lectures_ , volume 33. US Government Printing Office, 1954. 


- Jiajun He, Gergely Flamich, and José Miguel Hernández-Lobato. Accelerating relative entropy coding with space partitioning. _Advances in Neural Information Processing Systems_ , 37:75791–75828, 2024. 

- Weiqing He, Xiang Li, Tianqi Shang, Li Shen, Weijie Su, and Qi Long. On the empirical power of goodness-of-fit tests in watermark detection. _arXiv preprint arXiv:2510.03944_ , 2025. 

- Weiqing He, Xiang Li, Li Shen, Weijie Su, and Qi Long. Improving the trade-off between watermark strength and speculative sampling efficiency for language models. In _International Conference on Learning Representations (ICLR)_ , 2026. 

- Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes, and Yejin Choi. The curious case of neural text degeneration. In _International Conference on Learning Representations (ICLR)_ , 2020. 

- Zhengmian Hu and Heng Huang. Inevitable trade-off between watermark strength and speculative sampling efficiency for language models. _Advances in Neural Information Processing Systems_ , 37: 55370–55402, 2024. 

- Zhengmian Hu, Lichang Chen, Xidong Wu, Yihan Wu, Hongyang Zhang, and Heng Huang. Unbiased watermark for large language models. _arXiv preprint arXiv:2310.10669_ , 2023. 

- Ashish Khisti, Arash Behboodi, Gabriele Cesa, and Pratik Kumar. Unequal message protection: Oneshot analysis via poisson matching lemma. In _2024 IEEE International Symposium on Information Theory (ISIT)_ . IEEE, 2024. 

- Ashish Khisti, M Reza Ebrahimi, Hassan Dbouk, Arash Behboodi, Roland Memisevic, and Christos Louizos. Multi-draft speculative sampling: Canonical decomposition and theoretical limits. In _International Conference on Learning Representations (ICLR)_ , 2025. 

- John Kirchenbauer, Jonas Geiping, Yuxin Wen, Jonathan Katz, Ian Miers, and Tom Goldstein. A watermark for large language models. In _International conference on machine learning_ , pages 17061–17084. PMLR, 2023. 

- Szymon Kobus and Deniz Gündüz. Speculative sampling via exponential races. In _Findings of the Association for Computational Linguistics: ACL 2025_ , pages 18189–18204, 2025. 

- Rohith Kuditipudi, John Thickstun, Tatsunori Hashimoto, and Percy Liang. Robust distortion-free watermarks for language models. _arXiv preprint arXiv:2307.15593_ , 2023. 

- Günter Last and Mathew Penrose. _Lectures on the Poisson process_ , volume 7. Cambridge University Press, 2017. 

- Tor Lattimore. Refined detection for gumbel watermarking. _arXiv preprint arXiv:2603.30017_ , 2026. 

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _International Conference on Machine Learning (ICML)_ , pages 19274–19286. PMLR, 2023. 

- Cheuk Ting Li and Venkat Anantharam. A unified framework for one-shot achievability via the Poisson matching lemma. _IEEE Transactions on Information Theory_ , 67(5):2624–2651, 2021. 

- Cheuk Ting Li and Abbas El Gamal. Strong functional representation lemma and applications to coding theorems. _IEEE Transactions on Information Theory_ , 64(11):6967–6978, 2018. 

- Cheuk Ting Li et al. Channel simulation: Theory and applications to lossy compression and differential privacy. _Foundations and Trends® in Communications and Information Theory_ , 21(6): 847–1106, 2024. 

- Xiang Li, Feng Ruan, Huiyuan Wang, Qi Long, and Weijie J Su. A statistical framework of watermarks for large language models: Pivot, detection efficiency and optimal rules. _The Annals of Statistics_ , 53(1):322–351, 2025. 

- Yanxiao Liu and Cheuk Ting Li. One-shot information hiding. In _2024 IEEE Information Theory Workshop (ITW)_ , pages 169–174. IEEE, 2024. 


- Yanxiao Liu and Cheuk Ting Li. One-shot coding over general noisy networks. _IEEE Transactions on Information Theory_ , 71(11):8346–8357, 2025. 

- Yanxiao Liu, Wei-Ning Chen, Ayfer Özgür, and Cheuk Ting Li. Universal exact compression of differentially private mechanisms. _Advances in Neural Information Processing Systems_ , 37: 91492–91531, 2024. 

- Yanxiao Liu, Sepehr Heidari Advary, and Cheuk Ting Li. Nonasymptotic oblivious relaying and variable-length noisy lossy source coding. _IEEE Transactions on Information Theory_ , 72(6): 4555–4564, 2026. 

- Chris J Maddison. A Poisson process model for Monte Carlo. _Perturbation, Optimization, and Statistics_ , pages 193–232, 2016. 

- Chris J Maddison, Daniel Tarlow, and Tom Minka. A* sampling. _Advances in Neural Information Processing Systems_ , 27, 2014. 

- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, et al. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3_ , pages 932–949, 2024. 

- Pierre Moulin and Joseph A O’Sullivan. Information-theoretic analysis of information hiding. _IEEE Transactions on information theory_ , 49(3):563–593, 2003. 

- Shinwoo Park, Hyejin Park, Hyeseon Ahn, and Yo-Sub Han. Watermod: Modular token-rank partitioning for probability-balanced llm watermarking. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , volume 40, pages 32683–32691, 2026. 

- Wenjie Qu, Wengrui Zheng, Tianyang Tao, Dong Yin, Yanze Jiang, Zhihua Tian, Wei Zou, Jinyuan Jia, and Jiaheng Zhang. Provably robust multi-bit watermarking for _{_ AI-generated _}_ text. In _34th USENIX Security Symposium (USENIX Security 25)_ , pages 201–220, 2025. 

- Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever, et al. Language models are unsupervised multitask learners. _OpenAI blog_ , 1(8):9, 2019. 

- Joseph Rowan, Buu Phan, and Ashish Khisti. List-level distribution coupling with applications to speculative decoding and lossy compression. _Advances in Neural Information Processing Systems_ , 38, 2025. 

- Ilia Shumailov, Zakhar Shumaylov, Yiren Zhao, Nicolas Papernot, Ross Anderson, and Yarin Gal. Ai models collapse when trained on recursively generated data. _Nature_ , 631(8022):755–759, 2024. 

- Aaditya Singh, Adam Fry, Adam Perelman, Adam Tart, Adi Ganesh, Ahmed El-Kishky, Aidan McLaughlin, Aiden Low, AJ Ostrow, Akhila Ananthram, et al. Openai gpt-5 system card. _arXiv preprint arXiv:2601.03267_ , 2025. 

- Mitchell Stern, Noam Shazeer, and Jakob Uszkoreit. Blockwise parallel decoding for deep autoregressive models. _Advances in Neural Information Processing Systems_ , 31, 2018. 

- Ziteng Sun, Ananda Theertha Suresh, Jae Hun Ro, Ahmad Beirami, Himanshu Jain, and Felix Yu. Spectr: Fast speculative decoding via optimal transport. _Advances in Neural Information Processing Systems_ , 36:30222–30242, 2023. 

- Lucas Theis and Noureldin Y Ahmed. Algorithms for the communication of samples. In _International Conference on Machine Learning (ICML)_ , pages 21308–21328. PMLR, 2022. 

- Hermann Thorisson. Coupling, stationarity, and regeneration. _Probability and its Applications_ , 2000. 

- Dor Tsur, Carol Xuan Long, Claudio Mayrink Verdun, Hsiang Hsu, Haim Permuter, and Flavio P Calmon. Optimized couplings for watermarking large language models. _arXiv preprint arXiv:2505.08878_ , 2025. 


- Junchao Wu, Shu Yang, Runzhe Zhan, Yulin Yuan, Lidia Sam Chao, and Derek Fai Wong. A survey on llm-generated text detection: Necessity, methods, and future directions. _Computational Linguistics_ , 51(1):275–338, 2025. 

- Yihan Wu, Zhengmian Hu, Junfeng Guo, Hongyang Zhang, and Heng Huang. A resilient and accessible distribution-preserving watermark for large language models. _arXiv preprint arXiv:2310.07710_ , 2023. 

- Xuandong Zhao, Prabhanjan Ananth, Lei Li, and Yu-Xiang Wang. Provable robust watermarking for ai-generated text. _arXiv preprint arXiv:2306.17439_ , 2023. 

- Xuandong Zhao, Lei Li, and Yu-Xiang Wang. Permute-and-flip: An optimally stable and watermarkable decoder for LLMs. In _International Conference on Learning Representations, (ICLR)_ , 2025a. 

- Xuandong Zhao, Chenwen Liao, Yu-Xiang Wang, and Lei Li. Efficiently identifying watermarked segments in mixed-source texts. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 6304–6316, 2025b. 

- Chuqin Zhou, Xiaoyue Ling, Yunuo Chen, Jincheng Dai, Guo Lu, and Wenjun Zhang. Dualrepresentation image compression at ultra-low bitrates via explicit semantics and implicit textures. _arXiv preprint arXiv:2602.05213_ , 2026. 

## A More on PFR and Related Works

### A.1 PFR for Discrete Distributions

It is known that the general PFR (Li and El Gamal, 2018; Li and Anantharam, 2021) reduces to the use of exponential random variables (Li and El Gamal, 2018; Liu and Li, 2025) in the case of simulating discrete distributions, which is similar to the Gumbel-max trick (Gumbel, 1954) used for speculative sampling (Kobus and Gündüz, 2025). 

In (Li et al., 2024), it is discussed how to extend the discrete case to the general case. However, the other direction, namely reducing the general case to the discrete case, has not been discussed in the literature, to the best of the authors’ knowledge. To make the paper self-contained, we provide formal statements and proofs for this direction. 

The first define the exponential functional representation (EFR) as follows (also see (Li and El Gamal, 2018; Liu and Li, 2025)). Let _Z_ be a finite or countably infinite set, and let _P_ be a distribution on _Z_ . Let ( _Ez_ ) _z∈Z_ be independent Exp(1) random variables. With the convention that _Ez/P_ ( _z_ ) = + _∞_ whenever _P_ ( _z_ ) = 0, define 



$$Z_{\mathrm{EFR}} := \arg\min_{z\in\mathcal Z}\frac{E_z}{P(z)}. \tag{7}$$

As proved in Appendix A.2, EFR is equivalent to the Gumbel-max trick. In the following, we prove that PFR reduces to EFR in the discrete case, i.e., when the target and proposal distributions are discrete. 

**Theorem A.1.** Let $\mathcal{Z}$ be a finite or countably infinite set. Let $Q$ and $P$ be distributions on $\mathcal{Z}$ such that $P\ll Q$. Write $q_{z}:=Q(z),p_{z}:=P(z),z\in\mathcal{Z}$. The PFR considers a Poisson process $(Z_{i},T_{i})_{i\geq 1}$ on $\mathcal{Z}\times[0,\infty)$ with intensity measure $Q\times\lambda_{[0,\infty)}$, and $\tilde{T}_{i}=T_{i}\left(\frac{\mathrm{d}P}{\mathrm{d}Q}(Z_{i})\right)^{-1}$. For each $z$ with $q_{z}>0$, define the first arrival time of symbol $z$ by



$$S_z := \inf\{T_i : Z_i = z\}, \tag{8}$$

_and define_ 



$$E_z := q_z S_z. \tag{9}$$

_For z with qz_ = 0 _, define Ez to be an arbitrary independent_ Exp(1) _random variable, independent of everything else. Then the random variables_ ( _Ez_ ) _z∈Z are independent_ Exp(1) _random variables, and the PFR output satisfies_ 



$$Z_{\mathrm{PFR}} = \arg\min_i \tilde T_i = \arg\min_{z\in\mathcal Z}\frac{E_z}{p_z} = Z_{\mathrm{EFR}} \quad \mathrm{a.s.}, \tag{10}$$

_where we use the convention that Ez/pz_ = + _∞ if pz_ = 0 _._ 

_Proof._ For _z ∈Z_ and _t ≥_ 0, define 



$$N_z(t) := \#\{i : T_i \le t, Z_i = z\}.$$

Since ( _Zi, Ti_ ) _i≥_ 1 is a Poisson process with intensity measure _Q × λ_ [0 _,∞_ ), for each _z_ with _qz >_ 0, the process ( _Nz_ ( _t_ )) _t≥_ 0 is a Poisson process with rate _qz_ . Moreover, for distinct symbols _z_ 1 _, . . . , zm_ , the processes 



$$(N_{z_1}(t))_{t\ge 0}, \ldots, (N_{z_m}(t))_{t\ge 0}$$

are independent, because they count disjoint subsets of the underlying Poisson process. 

Therefore, for _z_ with _qz >_ 0, the first arrival time 



$$S_z = \inf\{t : N_z(t) \ge 1\}$$

satisfies 



$$\mathbb{P}(S_z > s) = \mathbb{P}(N_z(s) = 0) = e^{-q_z s}, \quad s\ge 0.$$

Thus _Sz ∼_ Exp( _qz_ ). Hence 



$$E_z = q_z S_z \sim \mathrm{Exp}(1).$$

The independence of the Poisson counting processes for different symbols implies that the random variables 

$$(E_z)_{z:q_z>0}$$

are independent. For symbols with _qz_ = 0, we have _pz_ = 0 because _P ≪ Q_ , and these symbols can never be selected by PFR. Defining independent Exp(1) variables _Ez_ for those symbols therefore does not change the output. Hence the full family ( _Ez_ ) _z∈Z_ is independent and identically distributed as Exp(1). 

It remains to show that the PFR selection rule reduces to the EFR selection rule. Since _P ≪ Q_ , for every _z_ with _pz >_ 0, we also have _qz >_ 0, and 



$$\frac{dP}{dQ}(z) = \frac{p_z}{q_z}.$$

Therefore, for every index _i_ with _Zi_ = _z_ and _pz >_ 0, 



$$\tilde T_i = T_i\left(\frac{p_z}{q_z}\right)^{-1} = T_i\frac{q_z}{p_z}.$$

Taking the minimum over all Poisson points with mark _z_ , we get 



$$\inf_{i:Z_i=z}\tilde T_i = \left(\inf_{i:Z_i=z} T_i\right)\frac{q_z}{p_z} = S_z\frac{q_z}{p_z} = \frac{E_z}{p_z}.$$

If _pz_ = 0, then d _P/_ d _Q_ ( _z_ ) = 0 whenever _qz >_ 0, and hence 



$$\tilde T_i = T_i\left(\frac{dP}{dQ}(z)\right)^{-1} = +\infty$$

for every Poisson point with mark _z_ . This agrees with the EFR convention 



$$\frac{E_z}{p_z} = +\infty.$$

If _qz_ = 0, then also _pz_ = 0, and no Poisson point has mark _z_ almost surely, so such a symbol is irrelevant in both constructions. 

Thus, 



$$\inf_i \tilde T_i = \inf_{z\in\mathcal Z}\inf_{i:Z_i=z}\tilde T_i = \inf_{z\in\mathcal Z}\frac{E_z}{p_z}.$$

Moreover, the minimizer is unique almost surely. Indeed, for every _z_ with _pz >_ 0, 



$$\frac{E_z}{p_z} \sim \mathrm{Exp}(p_z),$$

and these variables are independent. Since exponential random variables are continuous, ties have probability zero. Therefore, almost surely, 



$$Z_{\mathrm{PFR}} = Z_K = \arg\min_{z\in\mathcal Z}\frac{E_z}{p_z} = Z_{\mathrm{EFR}}.$$

### A.2 Relation Between PFR and Gumbel-Max Trick

As discussed in (Zhao et al., 2025a), the Gumbel Watermark (Aaronson and Kirchner, 2023) is based on 



$$y_t = \arg\min_{y\in\mathcal V}\left(\frac{u_t(y)}{T} + G_t(y)\right)$$

where _G_ ( _y_ ) _∼_ Gumbel(0 _,_ 1) i.i.d. for each _t_ and _y_ . Here, we show that it is equivalent to the PFR in the discrete case. Recall Gumbel(0 _,_ 1) _∼−_ log(log(1 _/_ Unif([0 _,_ 1]))). We calculate 



$$\begin{aligned}
y_t &= \arg\max_{y\in\mathcal V}\left(\frac{u_t(y)}{T} + G_t(y)\right)
= \arg\max_{y\in\mathcal V}\left(\frac{u_t(y)}{T} - \log Z_t(y)\right) && \left(Z_t(y)\stackrel{iid}{\sim}\mathrm{Exp}(1),\ G_t(y)\stackrel{d}{=}-\log Z_t(y)\right)\\
&= \arg\max_{y\in\mathcal V}\left(-\log\left(Z_t(y)e^{-u_t(y)/T}\right)\right)
= \arg\min_{y\in\mathcal V} Z_t(y)e^{-u_t(y)/T}\\
&= \arg\min_{y\in\mathcal V}\frac{Z_t(y)}{\exp(u_t(y)/T)}
= \arg\min_{y\in\mathcal V}\frac{Z_t(y)}{w_t(y)} && \left(w_t(y):=\exp(u_t(y)/T)\right)\\
&= \arg\min_{y\in\mathcal V}\frac{Z_t(y)}{P_t(y)},
\end{aligned}$$

where the last equality is because $P_t(y) := \frac{w_t(y)}{\sum_{y'\in\mathcal V}w_t(y')}$ and scaling by a positive constant doesn’t change the argmin. 

### A.3 Mapped Poisson Process

#### A.3.1 Definitions

**Definition A.2** (Mapped Poisson Process (Li and Anantharam, 2021)). Let $(T_{i})_{i}$ be a Poisson process of rate $1$, independent of $Z_{i}\stackrel{{\scriptstyle\mathrm{iid}}}{{\sim}}Q$ for $i=1,2,\ldots$. Let $i_{P,1},i_{P,2},\ldots\in\mathbb{N}$ be a sequence of distinct integers such that $\bigcup_{j=1}^{\infty}\big\{i_{P,j}\big\}=\big\{i:\frac{\mathrm{d}P}{\mathrm{d}Q}(Z_{i})>0\big\}$ and $\big\{T_{i_{P,j}}\big(\frac{\mathrm{d}P}{\mathrm{d}Q}(Z_{i_{P,j}})\big)^{-1}\big\}_{j\in\mathbb{N}}$ is sorted in ascending order with arbitrary tie-breaking.<sup>3</sup> For $j\in\mathbb{N}$ and suppose $P$ is the target distribution, we denote



$$\{\tilde Z_P(j), \tilde T^{(j)}\}_{j\in\mathbb N} := \left\{Z_{i_{P,j}}, T_{i_{P,j}}\left(\frac{dP}{dQ}(Z_{i_{P,j}})\right)^{-1}\right\}_{j\in\mathbb N}. \tag{11}$$

Give a positive integer _B_ , the mapped Poisson Process selects the first _B_ samples in $\{\tilde Z_P(j), \tilde T^{(j)}\}_{j\in\mathbb N}$. 

**Proposition A.3.** By the mapping theorem (Last and Penrose, 2017), $\big\{\tilde{Z}_{P}(j),\tilde{T}(j)\big\}_{j\in\mathbb{N}}$ is a Poisson process with intensity measure $P\times\lambda_{\mathbb{R}_{\geq 0}}$ where $\mathbb{R}_{\geq 0}$ to denote nonnegative real numbers, and therefore we have



$$\tilde Z_P(1), \tilde Z_P(2), \ldots \stackrel{\mathrm{iid}}{\sim} P. \tag{12}$$

#### A.3.2 Direct Implementations

We can implement the MPFR just like (Theis and Ahmed, 2022) for PFR, as follows: 

3Note a tie occurs with probability 0. 


**Algorithm 5:** Finite implementation of the _B_ -sample mapped PFR

```
Given: target distribution P, proposal distribution Q, likelihood ratio r = dP/dQ, number of
       samples B, and a constant w > 0 such that 1/r(u) ≥ w Q-a.s. on {r(u) > 0}
Return: B samples from P
H ← ∅    // H stores the current B smallest-score candidates
t ← 0; i ← 1
while |H| < B or max_(s,j,z)∈H s > tw do
  Sample Ei ∼ Exp(1) and set t ← t + Ei    // Poisson process
  Sample Zi ∼ Q
  if r(Zi) > 0 :
    Si ← t/r(Zi)
  else
    Si ← +∞
  if |H| < B :
    Insert (Si, i, Zi) into H
  else if Si < max_(s,j,z)∈H s :
    Remove an element (s⋆, j⋆, z⋆) ∈ H satisfying s⋆ = max_(s,j,z)∈H s
    Insert (Si, i, Zi) into H
  i ← i + 1
Sort the elements of H as
  (Si1, i1, Zi1), . . . , (SiB, iB, ZiB)
so that
  Si1 ≤ Si2 ≤ · · · ≤ SiB.
return (Zi1, . . . , ZiB)
```

#### A.3.3 Proof of Correctness

We then prove that the implementation of Algorithm 5 is correct. 

**Theorem A.4.** _Let P ≪ Q be probability measures on a Polish space U, and let r_ := _dP/dQ. Let iid Z_ 1 _, Z_ 2 _, . . . ∼ Q and let_ 0 _< T_ 1 _< T_ 2 _< · · · be the arrival times of a unit-rate Poisson process, independent of_ ( _Zi_ ) _i≥_ 1 _. Define_ 



$$S_i := \begin{cases} T_i/r(Z_i), & r(Z_i) > 0,\\ +\infty, & r(Z_i) = 0.\end{cases}$$

_Assume that there exists w >_ 0 _such that_ 



$$1/r(u) \ge w \quad Q\text{-a.s. on } \{r(u)>0\}.$$

_Fix B ∈_ N _. Consider the algorithm that scans the candidates in the order i_ = 1 _,_ 2 _, . . ., keeps the B smallest observed scores, and stops at the first time n such that the current B-th smallest observed score is at most Tnw. Then the algorithm terminates almost surely after finitely many iterations. Moreover, at termination, the retained candidates are exactly the B smallest-score candidates among the infinite sequence. Consequently, the returned marks are distributed as_ 



$$(\tilde U_P(1), \ldots, \tilde U_P(B)),$$

_the first B points of the mapped Poisson process with respect to P , and hence are i.i.d. according to P ._ 

_Proof._ Let 



$$\Pi_Q := \{(Z_i, T_i) : i\ge 1\}.$$

Since 0 _< T_ 1 _< T_ 2 _< · · ·_ are the arrival times of a unit-rate Poisson process and _Z_ 1 _, Z_ 2 _, . . . ∼ Q_ are independent marks, Π _Q_ is a Poisson point process on _U ×_ R _≥_ 0 with intensity measure _Q × λ_ , where _λ_ denotes the Lebesgue measure on R _≥_ 0. 

Consider the measurable mapping 



$$\Phi : \mathcal U\times\mathbb R_{\ge0}\to\mathcal U\times\mathbb R_{\ge0}, \quad \Phi(u,t)=\left(u,\frac{t}{r(u)}\right)$$

on the set _{u_ : _r_ ( _u_ ) _>_ 0 _}_ . Points with _r_ ( _u_ ) = 0 are assigned score + _∞_ and hence never appear among the finite mapped arrival times. For any nonnegative measurable function _g_ on _U ×_ R _≥_ 0, we have 



$$\begin{aligned}
\int_{\mathcal U}\int_0^\infty g\left(u,\frac{t}{r(u)}\right)dt\,Q(du)
&= \int_{\{r>0\}}\int_0^\infty g\left(u,\frac{t}{r(u)}\right)dt\,Q(du)\\
&= \int_{\{r>0\}}\int_0^\infty g(u,s)r(u)\,ds\,Q(du)
= \int_{\mathcal U}\int_0^\infty g(u,s)\,ds\,P(du).
\end{aligned}$$

Therefore, by the mapping theorem for Poisson point processes, the mapped point process 



$$\Pi_P := \{(Z_i, S_i) : i\ge 1, r(Z_i)>0\}, \quad S_i := \frac{T_i}{r(Z_i)},$$

is a Poisson point process on _U ×_ R _≥_ 0 with intensity measure _P × λ_ . 

Let 



$$S_{i_1} < S_{i_2} < \cdots$$

be the increasing ordering of the finite scores in Π _P_ . Since the time-marginal intensity of Π _P_ is _λ_ , the ordered times _Si_ 1 _, Si_ 2 _, . . ._ are the arrival times of a unit-rate Poisson process. Moreover, conditional on these arrival times, the associated marks are independent with common distribution _P_ . Hence 







$$(Z_{i_1}, Z_{i_2}, \ldots) \stackrel{d}{=} (U_1, U_2, \ldots),$$

where $U_1, U_2, \ldots \stackrel{\mathrm{iid}}{\sim} P$. In particular,

$$(Z_{i_1}, \ldots, Z_{i_B})$$

are exactly the first _B_ points of the mapped Poisson process with respect to _P_ , and they are i.i.d. according to _P_ . 

It remains to show that the finite algorithm stops safely and terminates almost surely. After observing candidates 1 _, . . . , n_ , let 



$$S_{n,(B)}$$

denote the _B_ -th smallest value among _S_ 1 _, . . . , Sn_ , whenever at least _B_ finite scores have been observed. By construction, the algorithm keeps the _B_ smallest observed scores, so the largest score retained by the algorithm is exactly _Sn,_ ( _B_ ). 

Suppose the algorithm stops at time _n_ . Then 



$$S_{n,(B)} \le T_n w.$$

For every future candidate _m > n_ , we have _Tm > Tn_ . If _r_ ( _Zm_ ) = 0, then _Sm_ = + _∞_ , so such a candidate cannot improve the current list. If _r_ ( _Zm_ ) _>_ 0, then by the assumption 1 _/r_ ( _u_ ) _≥_ _w Q_ -a.s., 



$$S_m = \frac{T_m}{r(Z_m)} = T_m\frac{1}{r(Z_m)} \ge T_m w > T_n w \ge S_{n,(B)}.$$

Thus every future score is strictly larger than the current _B_ -th smallest observed score. Therefore no future candidate can enter the set of the global _B_ smallest scores. Hence, when the algorithm stops, the retained candidates are exactly the global _B_ smallest-score candidates among the infinite sequence. 

Finally, we prove almost sure finite termination. Since Π _P_ is a Poisson point process with intensity _P × λ_ , its first _B_ mapped arrival times are finite almost surely. Let 



$$S_{i_B}$$

denote the _B_ -th smallest mapped score, and let 



$$N_0 := \max\{i_1, \ldots, i_B\}.$$

Then _N_ 0 _< ∞_ almost surely. After the algorithm has processed candidates 1 _, . . . , N_ 0, it has already observed the true global first _B_ mapped candidates, so the largest retained score is _SiB_ . Since 

$$T_n \to \infty \quad\text{almost surely,}$$

and since _w >_ 0, there exists an almost surely finite random index _N ≥ N_ 0 such that 



$$T_N w \ge S_{i_B}.$$

At time _N_ , the algorithm therefore satisfies the stopping condition 



$$S_{N,(B)} = S_{i_B} \le T_N w.$$

Thus the algorithm terminates almost surely after finitely many iterations. 

Combining the safe stopping argument with the mapped Poisson process argument, the algorithm returns exactly 



$$(Z_{i_1}, \ldots, Z_{i_B}),$$

which are the first _B_ points of the mapped Poisson process with respect to _P_ . Consequently, the returned samples are i.i.d. according to _P_ . 

### A.4 A Better Finite-Support MPFR Implementation

The proposal-scanning implementation in Appendix A.3.2 can be slow in finite-vocabulary LLM decoding. Its stopping rule depends on a lower bound on the likelihood ratio, which can be very small when a rare token has small proposal probability but non-negligible target probability. In our experiments, the logits are processed by temperature and top- _k_ truncation, so the resulting distribution has finite support of size at most _K_ . In this setting, we can simulate the relevant Poisson clocks directly and avoid proposal scanning altogether. 

Let _P_ be a distribution on a finite vocabulary _U_ , and define 



$$\mathcal A_P := \{u\in\mathcal U : P(u)>0\}.$$

For each _u ∈AP_ , let 



$$G_{u,j} := \sum_{m=1}^j E_{u,m}, \quad j\ge 1,$$

where the _Eu,m_ ’s are independent Exp(1) random variables. We associate to ( _u, j_ ) the mapped-Poisson score 



$$S_{u,j} := \frac{G_{u,j}}{P(u)}.$$

The first _B_ MPFR samples are the labels of the _B_ smallest scores among 



$$\{S_{u,j} : u\in\mathcal A_P, j\ge 1\}.$$

Since no token can contribute more than _B_ arrivals among the first _B_ total arrivals, it is enough to generate _j_ = 1 _, . . . , B_ for every _u ∈AP_ . 

**Theorem A.5** (Exactness of direct finite-support MPFR) **.** _Let P be a distribution on a finite set U. The output_ ( _U_ (1) _, . . . , U_ ( _B_ )) _of Algorithm 6 consists of B independent samples from P . That is, for every_ ( _u_ 1 _, . . . , uB_ ) _∈U_<sup>_B_</sup> _,_ 



$$\mathbb P\{U^{(1)}=u_1, \ldots, U^{(B)}=u_B\} = \prod_{b=1}^B P(u_b).$$

_Proof._ For each _u ∈AP_ , the sequence ( _Gu,j_ ) _j≥_ 1 is the arrival process of a unit-rate Poisson process. Therefore, 



$$\left\{\frac{G_{u,j}}{P(u)}\right\}_{j\ge1}$$

is a Poisson process on R+ with rate _P_ ( _u_ ), since 

$$\#\left\{j : \frac{G_{u,j}}{P(u)} \le t\right\} = \#\{j : G_{u,j} \le P(u)t\}$$

is Poisson with mean _P_ ( _u_ ) _t_ . The processes corresponding to different tokens are independent. Their superposition is therefore a marked Poisson process on R+ _× U_ with intensity measure 



**Algorithm 6:** Direct finite-support implementation of _B_ -sample MPFR

```
Given: finite distribution P on U, number of samples B, and keyed source Π
Return: B samples from P
AP ← {u ∈ U : P(u) > 0}
H ← ∅    // candidate triples (S, u, j)
for each u ∈ AP do
  G ← 0
  for j = 1 to B do
    Generate Eu,j ∼ Exp(1) from Π
    G ← G + Eu,j
    S ← G/P(u)
    Insert (S, u, j) into H
Let
  (S(1), U(1), J(1)), . . . , (S(B), U(B), J(B))
be the B elements of H with smallest scores, ordered by increasing score
return (U(1), . . . , U(B))
```

Equivalently, the total arrival rate is $\sum_{u\in\mathcal{A}_{P}}P(u)=1$, and the marks of the ordered arrivals are independent with common distribution $P$.

Algorithm 6 constructs the first _B_ candidate arrivals of each token clock. This is sufficient because among the first _B_ arrivals of the superposed process, no individual token clock can contribute more than _B_ arrivals. Hence the _B_ smallest elements in _H_ are exactly the first _B_ arrivals of the superposed marked Poisson process, and their labels are _B_ independent samples from _P_ . 

We now describe the batched speculative decoding implementation. For a context _c_ , let _Pk_ ( _·|c_ ) and _Qk_ ( _·|c_ ) denote the processed target and draft distributions after applying the same logits processing, such as temperature and top- _k_ truncation. The draft side builds a tree of candidate continuations using Algorithm 6 with _Qk_ . The target side then evaluates all contexts needed for verification in a batched manner and uses the same MPFR clocks with _Pk_ to follow the realized target path. This batching changes only the order and grouping of model evaluations, not the sampling law. 

**Theorem A.6** (Exactness of batched-target direct-top- _k_ MPFR decoding) **.** _Assume that for every context c, the keyed source_ Πk( _c_ ) _provides independent exponential clocks across tokens and local arrival indices, and that the sources {_ Πk( _c_ ) _}c are independent across distinct contexts. Then Algorithm 7 generates exactly from the autoregressive model with transition kernel Pk_ ( _·|c_ ) _. That is, for every finite sequence u_ 1 _, . . . , um,_ 



$$\mathbb P\{W_{n+1}=u_1, \ldots, W_{n+m}=u_m\} = \prod_{t=1}^m P_k(u_t\mid w_{1:n}, u_1, \ldots, u_{t-1}).$$

_Proof._ Fix a context _c_ . By Theorem A.5, 



$$Y(c) = \mathrm{MPFR}(P_k(\cdot|c), \Pi_k(c), 1)$$

has distribution _Pk_ ( _·|c_ ). The draft samples generated from _Qk_ ( _·|c_ ) may use the same keyed clocks, and hence are coupled with _Y_ ( _c_ ), but this does not change the marginal distribution of _Y_ ( _c_ ). 

Let 



$$C_t := (w_{1:n}, W_{n+1}, \ldots, W_{n+t-1})$$

be the random context before generating _Wn_ + _t_ . The event _{Ct_ = _c}_ is determined by the keyed sources associated with strict prefix contexts of _c_ . By the assumed independence across contexts, Πk( _c_ ) is independent of this event. Therefore, conditional on _Ct_ = _c_ , 



and hence

$$W_{n+t} = Y(c) \sim P_k(\cdot|c),$$

and hence

$$\mathbb P\{W_{n+t}=u\mid C_t=c\} = P_k(u\mid c).$$

**Algorithm 7:** Batched-target direct-top-k MPFR speculative sampling

```
Given: lookahead L, number of drafts B, output length N, target model P, draft model Q,
       prompt w1:n, key k
while n < N do
  h ← w1:n, ℓ ← min{L, N − n}
  C0 ← {h} and ν(h) ← B    // context multiplicities
  // Draft tree construction
  for s = 1 to ℓ do
    Cs ← ∅
    for each c ∈ Cs−1 do
      Generate
        (X1(c), . . . , Xν(c)(c)) ← MPFR(Qk(·|c), Πk(c), ν(c)).
      Let D(c) be the set of distinct tokens among these samples
      for each u ∈ D(c) do
        m(c, u) ← |{i : Xi(c) = u}|
        Add c∥u to Cs
        ν(c∥u) ← ν(c∥u) + m(c, u)
  // Batched target evaluation
  Compute the processed target distributions Pk(·|c) for all contexts
    c ∈ ⋃_{s=0}^ℓ Cs
  using batched target-model forward passes
  for each such context c do
    Generate
      Y(c) ← MPFR(Pk(·|c), Πk(c), 1).
  // Follow the realized target path
  c⋆ ← h, accepted ← true
  for s = 1 to ℓ do
    Emit Y(c⋆) and append it to the output
    if Y(c⋆) /∈ D(c⋆) :
      accepted ← false
      break    // first rejection ends the block
    if n = N :
      break
    c⋆ ← c⋆∥Y(c⋆)
  if accepted and n < N :
    Emit the precomputed bonus token Y(c⋆)
```

$$\begin{aligned}
\mathbb P\{W_{n+1}=u_1, \ldots, W_{n+m}=u_m\}
&= \prod_{t=1}^m \mathbb P\{W_{n+t}=u_t\mid W_{n+1}=u_1, \ldots, W_{n+t-1}=u_{t-1}\}\\
&= \prod_{t=1}^m P_k(u_t\mid w_{1:n}, u_1, \ldots, u_{t-1}).
\end{aligned}$$



Thus the generated sequence has exactly the desired autoregressive law. Finally, batched target evaluation only changes the computational order of deterministic model evaluations. It does not change the context-indexed MPFR clocks or the resulting samples _Y_ ( _c_ ), so it does not change the output distribution. 

This implementation removes the proposal-scanning overhead by simulating the token-wise Poisson clocks directly. For support size at most _K_ , producing _B_ MPFR samples requires _KB_ exponential variables followed by a top- _B_ selection. The batched target implementation further reduces the number of target-model calls: instead of verifying the realized path sequentially with roughly one target forward pass per generated token, it evaluates the contexts in a speculative block together and extracts all logits needed for verification. If a block emits BE tokens on average, the target-forward cost per emitted token is reduced from approximately 1 to approximately 1 _/_ BE, while preserving the exact target marginal distribution. 

## B Theoretic Guarantees

### B.1 Proof of Theorem 5.1

_Proof._ The proof is based on the Poisson matching lemma (Li and Anantharam, 2021). Let _pi_ := _P_ ( _i_ ) and _qi_ := _Q_ ( _i_ ) for _i ∈V_ . Let _Y_ := _Z_<sup>˜</sup> _P_ (1) and _X_<sup>(</sup><sup>_b_)</sup> := _Z_<sup>˜</sup> _Q_ ( _b_ ) for _b_ = 1 _, . . . , B_ be generated from the same mapped Poisson process, and define the token-level acceptance event 



$$A_t := \left\{Y \in \{X^{(1)}, \ldots, X^{(B)}\}\right\},$$

which is the acceptance event. Apply the (Li and Anantharam, 2021, Lemma 3) with _j_ = 1 and _k_ = _B_ . Conditioned on _Y_ = _Z_<sup>˜</sup> _P_ (1) = _i_ , the event _A_<sup>_c_</sup> _t_<sup>is exactly the event that the first mapped</sup> _P_ -sample does not appear among the first _B_ mapped _Q_ -samples. Hence 



Taking complements gives 

$$\mathbb P(A_t\mid Y=i) \ge 1-\left(\frac{p_i}{p_i+q_i}\right)^B.$$

Finally, average over _Y ∼ P_ : 

$$\mathbb P(A_t) = \sum_{i\in\mathcal V} p_i\mathbb P(A_t\mid Y=i) \ge \sum_{i\in\mathcal V} p_i\left[1-\left(\frac{p_i}{p_i+q_i}\right)^B\right].$$

For _B_ = 1, this simplifies to 

$$1-\sum_{i\in\mathcal V}\frac{p_i^2}{p_i+q_i} = \sum_{i\in\mathcal V}\frac{p_i q_i}{p_i+q_i}.$$

### B.2 Comparison with (Rowan et al., 2025) on Acceptance Probability

We compare our token-level acceptance probability with the token-level acceptance probability from (Rowan et al., 2025) in two levels, and we prove that in each level our algorithm’s acceptance probability is strictly better. 

#### B.2.1

We first prove a stronger version of Theorem 5.1, but not as clean as it. 

**Theorem B.1.** _Let P be the target distribution and Q be the draft distribution on a finite vocabulary V. Assume first that P_ ( _i_ ) _, Q_ ( _i_ ) _>_ 0 _for all i ∈V. For each i ∈V, define_ 



_If the target token is generated as U_<sup>˜</sup> _P_ (1) _and the B draft tokens are generated as U_<sup>˜</sup> _Q_ (1) _, . . . , U_<sup>˜</sup> _Q_ ( _B_ ) _from the same underlying Poisson process, then the acceptance probability of at least one token satisfies_ 



$$\alpha_i := P(i)\sum_{j\in\mathcal V}\left(\frac{Q(j)}{Q(i)}-\frac{P(j)}{P(i)}\right)_+.$$

$$\mathbb P(\mathrm{accept}) \ge 1-\sum_{i\in\mathcal V}P(i)\left(\frac{\alpha_i}{1+\alpha_i}\right)^B. \tag{13}$$

_Proof._ Let the target token be 



$$Y := \tilde U_P(1),$$

and let the _B_ draft tokens be 



$$X_b := \tilde U_Q(b), \quad b=1,\ldots,B.$$

The acceptance event is 



$$\mathrm{accept} = \{Y \in \{X_1, \ldots, X_B\}\}.$$

Conditioning on _Y_ = _i_ , the failure event is 



$$\{Y \notin \{X_1, \ldots, X_B\}\}.$$

By the exact _j_ = 1 tail formula in the generalized Poisson matching lemma,

$$\mathbb P(Y \notin \{X_1, \ldots, X_B\} \mid Y=i) \le \left(\frac{\alpha_i}{1+\alpha_i}\right)^B,$$

where

$$\alpha_i = P(i)\sum_{j\in\mathcal V}\left(\frac{Q(j)}{Q(i)}-\frac{P(j)}{P(i)}\right)_+.$$

Therefore,

$$\mathbb P(\mathrm{accept}\mid Y=i) \ge 1-\left(\frac{\alpha_i}{1+\alpha_i}\right)^B.$$

Averaging over _Y ∼ P_ gives

$$\mathbb P(\mathrm{accept}) = \sum_{i\in\mathcal V}P(i)\mathbb P(\mathrm{accept}\mid Y=i) \ge \sum_{i\in\mathcal V}P(i)\left[1-\left(\frac{\alpha_i}{1+\alpha_i}\right)^B\right] = 1-\sum_{i\in\mathcal V}P(i)\left(\frac{\alpha_i}{1+\alpha_i}\right)^B.$$

This proves (13).

Moreover,

$$1-\sum_{i\in\mathcal V}P(i)\left(\frac{\alpha_i}{1+\alpha_i}\right)^B \ge 1-\sum_{i\in\mathcal V}P(i)\left(\frac{P(i)}{P(i)+Q(i)}\right)^B. \tag{14}$$

Thus (13) strictly improves the weaker bound

$$\mathbb P(\mathrm{accept}) \ge 1-\sum_{i\in\mathcal V}P(i)\left(\frac{P(i)}{P(i)+Q(i)}\right)^B,$$

whenever the inequality in (14) is strict. 

We then show above Theorem B.1 is tighter than (Rowan et al., 2025, Proposition 2). 

**Theorem B.2.** _Let P be the target distribution and Q be the draft distribution on a finite vocabulary V. Write_ 



$$p_i := P(i), \quad q_i := Q(i), \quad i\in\mathcal V,$$

_and assume first that pi, qi >_ 0 _for all i ∈V. For each i ∈V, define_ 

$$\alpha_i := p_i\sum_{j\in\mathcal V}\left(\frac{q_j}{q_i}-\frac{p_j}{p_i}\right)_+.$$

_Let_ 



$$L_{\mathrm{PML}} := 1-\sum_{i\in\mathcal V}p_i\left(\frac{\alpha_i}{1+\alpha_i}\right)^B$$

_be the acceptance lower bound obtained from the exact j_ = 1 _tail formula of the generalized Poisson matching lemma. Let_ 



$$L_{\mathrm{LML}} := \sum_{i\in\mathcal V}\frac{B}{\sum_{j\in\mathcal V}\left[\max\left\{\frac{p_j}{p_i}, \frac{q_j}{q_i}\right\} + (B-1)\frac{p_j}{p_i}\right]}$$

_be the lower bound in Eq. (3) of the list matching lemma, written in the same target–draft notation. Then_ 



$$L_{\mathrm{PML}} \ge L_{\mathrm{LML}}.$$

_Moreover, if B >_ 1 _and P̸_ = _Q, then_ 



$$L_{\mathrm{PML}} > L_{\mathrm{LML}}.$$

_Proof._ The proof is based on the Poisson matching lemma (Li and Anantharam, 2021). Let _Y_ := _Z_ ˜ _P_ (1) and _X_<sup>(</sup><sup>_b_)</sup> := _Z_ ˜ _Q_ ( _b_ ) for _b_ = 1 _, . . . , B_ be generated from the same mapped Poisson process. By the mapping theorem, _Z_<sup>˜</sup> _Q_ (1) _, Z_<sup>˜</sup> _Q_ (2) _, . . ._ are i.i.d. according to _Q_ , and _Z_<sup>˜</sup> _P_ (1) _∼ P_ . Define the token-level acceptance event 



$$A_t := \left\{Y \in \{X^{(1)}, \ldots, X^{(B)}\}\right\}.$$

Apply the exact _j_ = 1 tail formula of the generalized Poisson matching lemma with the first distribution equal to _P_ and the second distribution equal to _Q_ . Conditioned on _Y_ = _Z_<sup>˜</sup> _P_ (1) = _i_ , the event _A_<sup>_c_</sup> _t_<sup>is the event that the first mapped</sup><sup>_P_-sample does not appear among the first</sup><sup>_B_mapped</sup> _Q_ -samples. Hence 

$$\mathbb P(A_t^c\mid Y=i) \le \left(\frac{\alpha_i}{1+\alpha_i}\right)^B,$$

where

$$\alpha_i = p_i\sum_{j\in\mathcal V}\left(\frac{q_j}{q_i}-\frac{p_j}{p_i}\right)_+.$$

Taking complements gives

$$\mathbb P(A_t\mid Y=i) \ge 1-\left(\frac{\alpha_i}{1+\alpha_i}\right)^B.$$

Finally, averaging over _Y ∼ P_ gives

$$\mathbb P(A_t) = \sum_{i\in\mathcal V}p_i\mathbb P(A_t\mid Y=i) \ge \sum_{i\in\mathcal V}p_i\left[1-\left(\frac{\alpha_i}{1+\alpha_i}\right)^B\right] = 1-\sum_{i\in\mathcal V}p_i\left(\frac{\alpha_i}{1+\alpha_i}\right)^B = L_{\mathrm{PML}}.$$



24 

We now rewrite the LML bound in terms of the same quantities _αi_ . For each fixed _i ∈V_ ,

$$\begin{aligned}
p_i\sum_{j\in\mathcal V}\max\left\{\frac{p_j}{p_i}, \frac{q_j}{q_i}\right\}
&= \sum_{j\in\mathcal V}\max\left\{p_j, \frac{p_i}{q_i}q_j\right\}\\
&= \sum_{j\in\mathcal V}\left[p_j + \frac{p_i}{q_i}q_j - p_j\right]_+\\
&= 1 + p_i\sum_{j\in\mathcal V}\left(\frac{q_j}{q_i}-\frac{p_j}{p_i}\right)_+ = 1+\alpha_i.
\end{aligned}$$

Therefore,

$$\sum_{j\in\mathcal V}\left[\max\left\{\frac{p_j}{p_i}, \frac{q_j}{q_i}\right\} + (B-1)\frac{p_j}{p_i}\right] = \frac{1+\alpha_i}{p_i} + (B-1)\frac{1}{p_i} = \frac{B+\alpha_i}{p_i}.$$

Thus Eq. (3) of the list matching lemma can be written as

$$L_{\mathrm{LML}} = \sum_{i\in\mathcal V}p_i\frac{B}{B+\alpha_i}.$$

It remains to compare the two expressions term by term. For every _α ≥_ 0, we claim that

$$1-\left(\frac{\alpha}{1+\alpha}\right)^B \ge \frac{B}{B+\alpha}.$$

If _α_ = 0, both sides are equal to 1. If _α >_ 0, the inequality is equivalent to

$$\left(\frac{\alpha}{1+\alpha}\right)^B \le \frac{\alpha}{B+\alpha},$$

or equivalently

$$\left(1+\frac{1}{\alpha}\right)^B \ge 1+\frac{B}{\alpha}.$$

This follows immediately from the binomial theorem:

$$\left(1+\frac{1}{\alpha}\right)^B = 1+\frac{B}{\alpha}+\sum_{m=2}^B\binom{B}{m}\alpha^{-m} \ge 1+\frac{B}{\alpha}.$$

Hence, for each _i ∈V_ ,

$$p_i\left[1-\left(\frac{\alpha_i}{1+\alpha_i}\right)^B\right] \ge p_i\frac{B}{B+\alpha_i}.$$

Summing over _i ∈V_ yields

$$L_{\mathrm{PML}} \ge L_{\mathrm{LML}}.$$

Finally, suppose _B >_ 1 and _P̸_ = _Q_ . We show that the inequality is strict. If _αi_ = 0 for every _i ∈V_ , then for every _i, j ∈V_ ,

$$\frac{q_j}{q_i} \le \frac{p_j}{p_i}.$$

Equivalently,

$$\frac{q_j}{p_j} \le \frac{q_i}{p_i}.$$

Since this holds for every pair ( _i, j_ ), all ratios _qi/pi_ must be equal to a common constant. Because both _P_ and _Q_ are probability distributions, this constant must be 1, and hence _P_ = _Q_ , a contradiction. Therefore, when _P̸_ = _Q_ , there exists at least one _i_ such that _αi >_ 0. 

For _B >_ 1 and _α >_ 0, the binomial expansion above is strict:

$$\left(1+\frac{1}{\alpha}\right)^B > 1+\frac{B}{\alpha}.$$

Hence

$$1-\left(\frac{\alpha}{1+\alpha}\right)^B > \frac{B}{B+\alpha}.$$

Applying this to an index _i_ with _αi >_ 0 gives a strict term in the sum. Therefore

$$L_{\mathrm{PML}} > L_{\mathrm{LML}}.$$

This completes the proof. 

#### B.2.2

We then show the clean version, Theorem 5.1, is already tighter than (Rowan et al., 2025, Eq. (4)).

**Theorem B.3.** _Let P be the target distribution and Q be the draft distribution on a finite vocabulary V. Write_ 



$$p_i := P(i), \quad q_i := Q(i), \quad i\in\mathcal V.$$

_Assume first that pi, qi >_ 0 _for all i ∈V. Define_ 

$$L_{\mathrm{PML,weak}} := 1-\sum_{i\in\mathcal V}p_i\left(\frac{p_i}{p_i+q_i}\right)^B$$

_and_



$$L_{\mathrm{LML,rel}} := \sum_{i\in\mathcal V}p_i\left(1+\frac{p_i}{Bq_i}\right)^{-1} = \sum_{i\in\mathcal V}\frac{p_i Bq_i}{p_i+Bq_i}.$$

_Then_ 

_L_ PML _,_ weak _≥ L_ LML _,_ rel _._ 

_Moreover, if B >_ 1 _, then the inequality is strict._ 

$$L_{\mathrm{PML,weak}} \ge L_{\mathrm{LML,rel}}.$$

_Proof._ The proof is based on the Poisson matching lemma (Li and Anantharam, 2021). Let _Y_ := _Z_ ˜ _P_ (1) and let 



$$X^{(b)} := \tilde Z_Q^{(b)}, \quad b=1,\ldots,B,$$

be generated from the same mapped Poisson process. Define the token-level acceptance event 



$$A_t := \left\{Y \in \{X^{(1)}, \ldots, X^{(B)}\}\right\}.$$

Applying the relaxed Poisson matching bound with _j_ = 1 and _k_ = _B_ , conditioned on _Y_ = _Z_<sup>˜</sup> _P_ (1) = _i_ , gives 



$$\mathbb P(A_t^c\mid Y=i) \le \left(1-\left(1+\frac{p_i}{q_i}\right)^{-1}\right)^B = \left(\frac{p_i}{p_i+q_i}\right)^B.$$

Taking complements yields 

Averaging over _Y ∼ P_ gives 



$$\mathbb P(A_t) = \sum_{i\in\mathcal V}p_i\mathbb P(A_t\mid Y=i) \ge \sum_{i\in\mathcal V}p_i\left[1-\left(\frac{p_i}{p_i+q_i}\right)^B\right] = 1-\sum_{i\in\mathcal V}p_i\left(\frac{p_i}{p_i+q_i}\right)^B = L_{\mathrm{PML,weak}}.$$

We now compare this lower bound with the relaxed version of the list matching lemma. In the notation of the list matching lemma paper, the proposal distribution is denoted by _p_ and the target distribution by _q_ . Since here we use _P_ for the target and _Q_ for the draft, their relaxed conditional bound, Eq. (4), becomes 



$$\mathbb P(A_t\mid Y=i) \ge \left(1+\frac{p_i}{Bq_i}\right)^{-1} = \frac{Bq_i}{p_i+Bq_i}.$$

Thus the corresponding unconditional relaxed LML bound is 



$$L_{\mathrm{LML,rel}} = \sum_{i\in\mathcal V}p_i\frac{Bq_i}{p_i+Bq_i}.$$

It remains to compare the two conditional terms. Let 

$$r_i := \frac{p_i}{q_i}.$$

Then

$$1-\left(\frac{p_i}{p_i+q_i}\right)^B = 1-\left(\frac{r_i}{1+r_i}\right)^B,$$

whereas

$$\frac{Bq_i}{p_i+Bq_i} = \frac{B}{B+r_i}.$$

Hence it suffices to prove that, for every _r >_ 0,

$$1-\left(\frac{r}{1+r}\right)^B \ge \frac{B}{B+r}.$$

Equivalently,

$$\left(\frac{r}{1+r}\right)^B \le \frac{r}{B+r}.$$

Since _r >_ 0, this is equivalent to

$$\left(1+\frac{1}{r}\right)^B \ge 1+\frac{B}{r}.$$

This follows from the binomial theorem:

$$\left(1+\frac{1}{r}\right)^B = 1+\frac{B}{r}+\sum_{m=2}^B\binom{B}{m}r^{-m} \ge 1+\frac{B}{r}.$$

Therefore, for each _i ∈V_ ,

$$1-\left(\frac{p_i}{p_i+q_i}\right)^B \ge \frac{Bq_i}{p_i+Bq_i}.$$

Multiplying by _pi_ and summing over _i ∈V_ gives

$$L_{\mathrm{PML,weak}} \ge L_{\mathrm{LML,rel}}.$$

Finally, if _B >_ 1, then for every _r >_ 0,

$$\sum_{m=2}^B\binom{B}{m}r^{-m} > 0.$$

Thus the above inequality is strict for every _i_ with _pi, qi >_ 0. Under full support, all such terms have positive weight _pi_ , and hence

$$L_{\mathrm{PML,weak}} > L_{\mathrm{LML,rel}}.$$

This completes the proof. 

### B.3 Generalized Theoretic Guarantee and Proof

**Theorem B.4.** _Consider the exact draft-indexed active-set version of multi-draft speculative sampling with total draft count B. Fix a current decoding step t, and let St ⊆{_ 1 _, . . . , B} be the active set before sampling the next token. Write Jt_ := _|St|. Let the current realized context be ct, and similarly define Pt_ := _Mt_ ( _·|ct_ ) _, Qt_ := _Md_ ( _·|ct_ ) _. For i ∈V, write p_<sup>(</sup> _i_<sup>_t_)</sup> := _Pt_ ( _i_ ) _and qi_<sup>(</sup><sup>_t_)</sup> := _Qt_ ( _i_ ) _. Then the token-level acceptance probability at step t satisfies_ 



$$\mathbb P(A_t\mid c_t,S_t) \ge \sum_{i\in\mathcal V}p_i^{(t)}\left[1-\left(1-\left(1+\frac{p_i^{(t)}}{q_i^{(t)}}\right)^{-1}\right)^{J_t}\right] = 1-\sum_{i\in\mathcal V}p_i^{(t)}\left(\frac{p_i^{(t)}}{p_i^{(t)}+q_i^{(t)}}\right)^{J_t}.$$

_In particular, at the first step of each speculative block one has Jt_ = _B, so_ 

$$\mathbb P(A_t\mid c_t) \ge 1-\sum_{i\in\mathcal V}p_i^{(t)}\left(\frac{p_i^{(t)}}{p_i^{(t)}+q_i^{(t)}}\right)^B.$$

_Proof._ Conditioned on the realized context _ct_ and the active set _St_ , the exact active-set algorithm uses only the _Jt_ active draft streams for both target-side selection and acceptance. Inactive drafts do not participate in the current-step minimum and therefore do not affect the current-step coupling. 

Hence, after conditioning on ( _ct, St_ ), the current step is identical to the setting of Theorem 5.1 with the number of drafts equal to _Jt_ . Applying Theorem 5.1 with _B_ replaced by _Jt_ gives 



$$\mathbb P(A_t\mid c_t,S_t) \ge 1-\sum_{i\in\mathcal V}p_i^{(t)}\left(\frac{p_i^{(t)}}{p_i^{(t)}+q_i^{(t)}}\right)^{J_t}.$$

At the first step of a speculative block, all drafts are active, so _Jt_ = _B_ , which yields the final claim. 

### B.4 Extension of Theorem B.1 to Non-Identically Distributed Proposals

**Proposition B.5.** _Let P be the target distribution on a finite vocabulary V, and let Q_ 1 _, . . . , QB be B proposal distributions. Write_ 



$$p_i := P(i), \quad q_{b,i} := Q_b(i), \quad i\in\mathcal V, \ b\in[B].$$

_Assume first that pi, qb,i >_ 0 _for all i and b. For each i ∈V and b ∈_ [ _B_ ] _, define_ 

$$\alpha_i^{(b)} := p_i\sum_{j\in\mathcal V}\left(\frac{q_{b,j}}{q_{b,i}}-\frac{p_j}{p_i}\right)_+.$$

_Then there exists a common-randomness coupling such that Y ∼ P , X_<sup>(</sup><sup>_b_)</sup> _∼ Qb for each b ∈_ [ _B_ ] _, the proposals X_<sup>(1)</sup> _, . . . , X_<sup>(</sup><sup>_B_)</sup> _are mutually independent, and_ 

$$\Pr\left[Y\in\{X^{(1)},\ldots,X^{(B)}\}\mid Y=i\right] \ge \sum_{b=1}^B\frac{1}{B+\alpha_i^{(b)}}. \tag{15}$$

_Consequently,_ 



$$\Pr\left[Y\in\{X^{(1)},\ldots,X^{(B)}\}\right] \ge \sum_{i\in\mathcal V}p_i\sum_{b=1}^B\frac{1}{B+\alpha_i^{(b)}}. \tag{16}$$

_Proof._ The proof is based on the Poisson matching lemma (Li and Anantharam, 2021). The main difference from the identical-proposal case is that there is no single proposal ordering when the proposal laws are _Q_ 1 _, . . . , QB_ . We therefore augment the sample space by a block label. Define 



$$\tilde{\mathcal V} := \mathcal V\times[B],$$

and introduce the augmented target and proposal distributions

$$\tilde P(i,b) := \frac{p_i}{B}, \quad \tilde Q_b(i,\ell) := \mathbf{1}\{\ell=b\}q_{b,i}.$$

Let 



$$(Y,J) := \tilde Z_{\tilde P}(1), \quad (X^{(b)},b) := \tilde Z_{\tilde Q_b}(1), \quad b=1,\ldots,B,$$

be generated from the same underlying Poisson process on $\tilde{\mathcal V}\times\mathbb R_{\ge0}$. By the mapping theorem, $(Y,J)\sim\tilde P$, and hence $Y\sim P$ and $J$ is uniform on $[B]$ and independent of $Y$. Also, for each $b$, $(X^{(b)},b)\sim\tilde Q_b$, so $X^{(b)}\sim Q_b$. Since the laws $\tilde Q_b$ are supported on disjoint blocks, the corresponding proposal samples are mutually independent. 

Fix _i ∈V_ . Define the acceptance event

$$A := \left\{Y\in\{X^{(1)},\ldots,X^{(B)}\}\right\}.$$

For each $b\in[B]$, let

$$A_b := \left\{(Y,J) = (X^{(b)},b)\right\}.$$

Then $A \supseteq \bigcup_{b=1}^B A_b$, and the events $A_1,\ldots,A_B$ are pairwise disjoint because they occur in different blocks. Therefore,



$$\mathbb P(A\mid Y=i) \ge \sum_{b=1}^B\mathbb P(A_b\mid Y=i) = \sum_{b=1}^B\mathbb P(J=b\mid Y=i)\mathbb P(A_b\mid Y=i,J=b) = \frac{1}{B}\sum_{b=1}^B\Pr\left[\tilde Z_{\tilde P}(1)=\tilde Z_{\tilde Q_b}(1)\ \middle|\ \tilde Z_{\tilde P}(1)=(i,b)\right]. \tag{17}$$

We now apply the exact $j=1$ tail formula in the generalized Poisson matching lemma to the pair $(\widetilde{P},\widetilde{Q}_{b})$. Conditioned on $\tilde{Z}_{\widetilde{P}}(1)=(i,b)$, the local PML parameter is

$$\tilde\alpha_i^{(b)} := \tilde P(i,b)\sum_{\ell=1}^B\sum_{j\in\mathcal V}\left(\frac{\tilde Q_b(j,\ell)}{\tilde Q_b(i,b)}-\frac{\tilde P(j,\ell)}{\tilde P(i,b)}\right)_+ = \frac{p_i}{B}\sum_{j\in\mathcal V}\left(\frac{q_{b,j}}{q_{b,i}}-\frac{p_j}{p_i}\right)_+ = \frac{\alpha_i^{(b)}}{B}.$$

Hence 



$$\Pr\left[\tilde Z_{\tilde P}(1)=\tilde Z_{\tilde Q_b}(1)\ \middle|\ \tilde Z_{\tilde P}(1)=(i,b)\right] \ge 1-\frac{\tilde\alpha_i^{(b)}}{1+\tilde\alpha_i^{(b)}} = \frac{B}{B+\alpha_i^{(b)}}.$$

Substituting this into (17) gives 



$$\mathbb P(A\mid Y=i) \ge \frac{1}{B}\sum_{b=1}^B\frac{B}{B+\alpha_i^{(b)}} = \sum_{b=1}^B\frac{1}{B+\alpha_i^{(b)}}.$$

This proves (15). Averaging over _Y ∼ P_ gives (16). 

## C Drafter Invariance

### C.1 Definitions

For a speculative sampling algorithm _A_ with target model _Mt_ , draft model _Md_ , shared randomness _R_ and context _x_ : _t_ , let _Y_ 1: _τ_ denote the emitted output sequence of _A_ in the current speculative block.

**Definition C.1** ((Daliri et al., 2025)) **.** The algorithm _A_ is said to be _strongly drafter invariant_ if for every 1 _≤ j ≤ τ_ ,

$$\mathbb P\left(Y_{1:j}=y_{1:j}\mid R,x_{:t}\right) = \mathbb P\left(\tilde Y_{1:j}=y_{1:j}\mid R,x_{:t}\right).$$

**Definition C.2** ((Rowan et al., 2025)) **.** The algorithm _A_ is said to be _conditional drafter invariant_ if for every 1 _≤ j ≤ τ_ , letting _X_ 1: _L_ := _X_ 1: _L_ ( _Md_ ) denote the length- _L_ draft sequence by _Md_ , we have

$$\mathbb P\left(Y_{1:j}=y_{1:j}\mid R,x_{:t},X_{1:L}=x_{1:L}\right) = \mathbb P\left(\tilde Y_{1:j}=y_{1:j}\mid R,x_{:t},\tilde X_{1:L}=x_{1:L}\right).$$

#### C.1.1 Proof of Proposition 4.4

We rephrase Proposition 4.4 to a more detailed version as follows.

**Proposition C.3** (Stopping-time drafter invariance) **.** _Let τ denote the number of tokens emitted in one speculative block of Algorithm 3. Fix the initial prompt h_ := _w_ 1: _n and the shared randomness_

_R_ := _{ G_ (k _, c_ ) : _c is any context }._

_Define the_ target-side PFR chain _recursively by_

$$Z_1 := \mathrm{PFR}\left(P(\cdot|h), G(k,h)\right),$$

and for $s\ge 2$,

$$Z_s := \mathrm{PFR}\left(P(\cdot|h\|Z_{1:s-1}), G(k,h\|Z_{1:s-1})\right).$$

_Then, for any stopping-time value τ_ 0 _and every_ 1 _≤ j ≤ τ_ 0 _,_

$$Y_{1:j} = Z_{1:j} \quad\text{almost surely on the event } \{\tau=\tau_0\}.$$

_Equivalently, for every output prefix y_ 1: _j,_

$$\mathbb P\left(Y_{1:j}=y_{1:j}\mid R,h,\tau=\tau_0\right) = \mathbf{1}\{Z_{1:j}=y_{1:j}\}.$$

In particular, for any two draft models $Q$ and $\widetilde{Q}$,

$$\mathbb P\left(Y_{1:j}=y_{1:j}\mid R,h,\tau=\tau_0\right) = \mathbb P\left(\tilde Y_{1:j}=y_{1:j}\mid R,h,\tilde\tau=\tau_0\right),$$

so Algorithm 3 is stopping-time drafter invariant in the sense of Definition 4.3.

_Proof._ Fix ( _R, h_ ) and a stopping-time value _τ_ 0. We first show by induction on _s_ that, on the event _{τ ≥ s}_ ,

$$Y_s = Z_s.$$

For _s_ = 1, the first context is

$$c_1 = h.$$

Hence

$$Y_1 = \mathrm{PFR}\left(P(\cdot|c_1), G(k,c_1)\right) = \mathrm{PFR}\left(P(\cdot|h), G(k,h)\right) = Z_1.$$

Now suppose _s ≥_ 2 and that _Yr_ = _Zr_ holds on _{τ ≥ r}_ for all _r_ = 1 _, . . . , s −_ 1. On the event _{τ ≥ s}_ , the block has reached step _s_ , so the first _s −_ 1 draft tokens were accepted. Therefore

$$\tilde w_{1:s-1} = Y_{1:s-1}.$$

By the induction hypothesis, on _{τ ≥ s}_ we also have

$$Y_{1:s-1} = Z_{1:s-1},$$

and hence

$$c_s = h\|\tilde w_{1:s-1} = h\|Y_{1:s-1} = h\|Z_{1:s-1}.$$

Thus,

$$Y_s = \mathrm{PFR}\left(P(\cdot|c_s), G(k,c_s)\right) = \mathrm{PFR}\left(P(\cdot|h\|Z_{1:s-1}), G(k,h\|Z_{1:s-1})\right) = Z_s.$$

This completes the induction.

Now let 1 _≤ j ≤ τ_ 0. On the event _{τ_ = _τ_ 0 _}_ we have _τ ≥ j_ , so the above induction gives

$$Y_{1:j} = Z_{1:j} \quad\text{almost surely on } \{\tau=\tau_0\}.$$

Therefore,

$$\mathbb P\left(Y_{1:j}=y_{1:j}\mid R,h,\tau=\tau_0\right) = \mathbf{1}\{Z_{1:j}=y_{1:j}\}.$$

Since the right-hand side depends only on $(\mathcal{R},h,\tau_{0})$ and not on the draft model, the same conditional law holds for any other draft model $\widetilde{Q}$ conditioned on $\widetilde{\tau}=\tau_{0}$. This is exactly stopping-time drafter invariance.

### C.2 Multi-Draft Drafter Invariance

For multi-draft speculative sampling scheme _A_ with target model _Mt_ , draft models $M_d^{(1)}, \ldots, M_d^{(B)}$, context _x_ : _t_ , shared randomness _R_ and _b ∈_ [ _B_ ], let $X_{1:L}^{(b)} := X_{1:L}(M_d^{(b)})$ denote the length- _L_ draft sequence by $M_d^{(b)}$ and _Y_ 1: _τ_ denote the emitted output sequence of _A_ in the current speculative block.

**Definition C.4** (Strong drafter invariance) **.** The algorithm _A_ is _drafter invariant_ if for every 1 _≤ j ≤ τ_ , every initial context _x_ : _t_ , every realization of the shared randomness _R_ , and every output prefix _y_ 1: _j_ ,

$$\mathbb P\left\{Y_{1:j}=y_{1:j}\mid R,x_{:t}\right\} = \mathbb P\left\{\tilde Y_{1:j}=y_{1:j}\mid R,x_{:t}\right\},$$

for any two choices of draft models

$$M_d^{(1)},\ldots,M_d^{(B)} \quad\text{and}\quad \tilde M_d^{(1)},\ldots,\tilde M_d^{(B)}.$$

**Definition C.5** (Conditional drafter invariance) **.** We say that the algorithm is _conditionally drafter invariant_ if, for every 1 _≤ j ≤ τ_ , every initial context _x_ : _t_ , every realization of the shared randomness _R_ , every draft sequences $x_{1:L}^{(1)}, \ldots, x_{1:L}^{(B)}$, and every output prefix _y_ 1: _j_ ,

$$\mathbb P\left\{Y_{1:j}=y_{1:j}\mid R,x_{:t},X_{1:L}^{(1)}=x_{1:L}^{(1)},\ldots,X_{1:L}^{(B)}=x_{1:L}^{(B)}\right\} = \mathbb P\left\{\tilde Y_{1:j}=y_{1:j}\mid R,x_{:t},\tilde X_{1:L}^{(1)}=x_{1:L}^{(1)},\ldots,\tilde X_{1:L}^{(B)}=x_{1:L}^{(B)}\right\},$$

for any two choices of draft models

$$M_d^{(1)},\ldots,M_d^{(B)} \quad\text{and}\quad \tilde M_d^{(1)},\ldots,\tilde M_d^{(B)}.$$

That is, conditioned on the shared randomness, the initial context, and the realized draft sequences, the conditional law of the emitted output prefix does not depend on which draft models generated those sequences.

**Definition C.6** (stopping time drafter invariance) **.** Consider a speculative sampling algorithm with target model _Mt_ , draft models $M_d^{(1)}, \ldots, M_d^{(B)}$, initial context _x_ : _t_ , shared randomness _R_ , and block output _Y_ 1: _τ_ , where _τ_ is the number of emitted tokens in the current speculative block.

We say that the algorithm is _stopping time drafter invariant_ if, for every 1 _≤ j ≤ τ_ , every initial context _x_ : _t_ , every realization of the shared randomness _R_ , every block length value _τ_ 0, and every output prefix _y_ 1: _j_ ,

$$\mathbb P\left\{Y_{1:j}=y_{1:j}\mid R,x_{:t},\tau=\tau_0\right\} = \mathbb P\left\{\tilde Y_{1:j}=y_{1:j}\mid R,x_{:t},\tilde\tau=\tau_0\right\},$$

for any two choices of draft models

$$M_d^{(1)},\ldots,M_d^{(B)} \quad\text{and}\quad \tilde M_d^{(1)},\ldots,\tilde M_d^{(B)}.$$

That is, conditioned on the shared randomness, the initial context, and the realized block length, the conditional law of the emitted output prefix does not depend on the draft models.

## D Experiment Details and Full Results

This appendix expands the main-text evaluation along the two axes that mirror the contributions of Section 1: (i) the _single-draft regime_ ( _B_ =1), where we certify that our keyed Poisson sampler preserves acceptance and quality while carrying watermark signal; and (ii) the _multi-draft regime_ ( _B>_ 1), where we extend the unbiasedness/strength guarantees to larger _B_ and benchmark sampling efficiency against the list-coupling scheme of Rowan et al. (2025). 

### D.1 Setup

**Models.** We use two target/drafter pairs that span the two model families used in the prior watermark and list-coupling literature. The headline configuration follows Rowan et al. (2025): target Qwen2.5-7B-Instruct with drafter Qwen2.5-0.5B-Instruct. For instruction-following diagnostics we additionally use lmsys/vicuna-7b-v1.5 paired with the small same-family drafter double7/vicuna-68m; the FastChat v1.1 chat template is injected explicitly because the released checkpoint does not ship a chat_template attribute. All models run in float16 on a single NVIDIA H100 GPU. 

**Datasets.** We evaluate on two tasks chosen to match the coverage of prior work: CNN/DAILYMAIL (summarization, prompted with the System:/INPUT:/OUTPUT: template of Hu and Huang (2024)) and ELI5 (open-ended explanation, Fan et al. (2019)). Each cell uses _n_ =1000 prompts. **Sampling parameters.** Unless stated otherwise we use top _k_ =50, top _p_ =1.0, temperature _T_ =1.0, and max_new_tokens=128. The watermark key is fixed across all runs so that detection is deterministic. 

**Sweeps.** For single-draft we sweep lookahead _L ∈{_ 1 _,_ 2 _,_ 3 _,_ 4 _}_ , matching Hu and Huang (2024). For multi-draft we fix _L_ =4 and sweep draft counts _B ∈{_ 2 _,_ 4 _,_ 6 _,_ 8 _}_ , matching Rowan et al. (2025). Each (MODEL _,_ DATASET _,_ DECODER _, L, B_ ) configuration is run with multiple independent seeds; tables in Appendices D.3–D.4 report mean _±_ std across the 1000 prompts of the cell. 

**Baselines.** We adopt the four-family taxonomy used in the main text (Section 6). For convenience we restate the role of each baseline: • **Quality anchor** — BASIC-UWM: autoregressive Gumbel-style unbiased watermarking with no speculation. Provides the LPPL reference and the watermark-strength ceiling. 

- **Speculation-only references** — VSPS (Leviathan et al., 2023) at _B_ =1, and the INVARIANT ( _InvariantMultiDraftStrategy_ ) of Rowan et al. (2025) at _B>_ 1. These set the efficiency ceiling. 

- **Trade-off frontier** — MWS and MSE (Hu and Huang, 2024), plus MSE-PSEUDO, the dual-key pseudorandom- _r_ variant of He et al. (2026). These mark the Pareto frontier we aim to circumvent. 

- **Ours** — PFR (single-draft), MPFR (multi-draft), and the unwatermarked variant PFRNOWM. 

**Metrics.** We restate the three metric families used in the main text. _Efficiency._ **AATPS** (average accepted tokens per step) and **Token rate** in tokens/s. The latter is hardware-dependent and is reported only as a diagnostic. _Detectability._ **ANLPPT** — the average negative log _p_ -value per token — under three score variants: **ANLPPT-U** (Aaronson and Kirchner, 2023; Hu and Huang, 2024), **ANLPPTLi** (Li et al., 2025), and **ANLPPT-PL** (Lattimore, 2026). We additionally report **TPR@1%FPR** based on the Aaronson Gamma-tail test (Appendix D.5, “Detection statistic”). _Quality._ **LPPL** (per-token log-perplexity under the target), reported as an audit column. We require LPPL parity with BASIC-UWM to certify unbiasedness, and we do not optimise against this metric. 

**Reproducibility.** The exact (seed _,_ MODEL _,_ DATASET _,_ DECODER _, L, B_ ) configurations, software versions (torch, transformers, attention kernel), GPU model, and per-seed result files are released with the paper. 

### D.2 Prompt Templates

For all instruction-tuned targets we apply the model’s native chat template via the HuggingFace apply_chat_template interface. The Vicuna-v1.5 release ships without a chat_template attribute, so we explicitly inject the FastChat v1.1 template before tokenization. 

**CNN/DailyMail (summarization).** 

[ {"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Summarize the following article in 3-5 sentences:\n\n" + article[:1500]} ] 

The article is truncated to 1500 characters before tokenization. 

**ELI5 (open-ended QA).** 

[ {"role": "system", "content": "You are a helpful assistant."}, {"role": "user", 

"content": "Please explain like I’m five:\n\n" + question} 

] 

For each prompt the model generates up to 128 new tokens under the sampling parameters of Appendix D.1. The watermark key is fixed across all runs. 

### D.3 Single-Draft Experiments: Full Results

**Goal.** Hu and Huang (2024) prove that, under speculative sampling, any unbiased reweighting scheme must give up either watermark strength (MSE-style) or acceptance rate (MWS-style); their Theorem 3.1 forbids schemes that strictly improve both axes simultaneously. We claim that our Poisson-process construction sidesteps the trade-off. 

**Protocol.** We follow Hu and Huang (2024): the same metric battery (AATPS, ANLPPT, LPPL) and the same lookahead range _L ∈{_ 1 _,_ 2 _,_ 3 _,_ 4 _}_ . We evaluate on Qwen2.5-7B-Instruct/0.5B and on vicuna-7b-v1.5/vicuna-68m, on both CNN/DAILYMAIL and ELI5. On top of the Hu–Huang decoder set we add (i) our PFR sampler, (ii) the unwatermarked variant PFR-NOWM, (iii) BASIC-UWM as the unbiasedness anchor, and (iv) the pseudorandom- _r_ variant MSE-PSEUDO of He et al. (2026). 

**Headline figure.** Figure 1 (in Section 4) plots every method as a curve in the (AATPS _,_ ANLPPT- _U_ ) plane sweeping _L_ on the headline cell. Figures 3–5 report the same plot on the remaining three cells. PFR dominates the MWS/MSE Pareto frontier on every cell: at every _L_ it sits both higher (greater detection signal) and to the right (greater acceptance) than the trade-off baselines. 

**Unbiasedness audit.** We report LPPL under the target model as an empirical audit of whether the keyed Poisson coupling introduces a measurable likelihood shift. PFR matches BASIC-UWM in LPPL within statistical noise, as shown in the final column of Tables 2–5. Together with the AATPS and ANLPPT results, this supports our empirical claim that coupling-level watermarking preserves both acceptance behavior and detector-visible signal; the exact marginal guarantee follows from the PFR construction. 

**Per-cell tables.** Tables 2–5 report all metrics per ( _L,_ DECODER) for the four (TARGET _,_ DATASET) cells. Each cell reports mean _±_ std across the 1000 prompts of the cell. 

### D.4 Multi-Draft Experiments: Full Per-Cell Results

**Setup.** The main-text multi-draft paragraph (Section 6, “Multi-draft scaling”) summarises a single representative cell (Qwen2.5-7B-Instruct _×_ CNN/DAILYMAIL). Here we extend the 

Figure 3: Single-draft (AATPS, ANLPPT-U) frontier on Qwen2.5-7B-Instruct / Qwen2.5-0.5BInstruct _×_ ELI5. PFR dominates MWS/MSE simultaneously on both axes; attaching the watermark does not decrease AATPS. 



Figure 4: Single-draft (AATPS, ANLPPT-U) frontier on Vicuna-7B-v1.5 / Vicuna-68m _×_ CNN/DAILYMAIL. PFR dominates MWS/MSE simultaneously on both axes; attaching the watermark does not decrease AATPS. 

Figure 5: Single-draft (AATPS, ANLPPT-U) frontier on Vicuna-7B-v1.5 / Vicuna-68m _×_ ELI5. PFR dominates MWS/MSE simultaneously on both axes; attaching the watermark does not decrease AATPS. 

Table 2: Single-draft results on Qwen2.5-7B-Instruct / Qwen2.5-0.5B-Instruct _×_ CNN/DAILYMAIL. Each cell: mean _±_ std across 1000 prompts. 

|_L_|Method|AATPS|Token rate|ANLPPT-U|ANLPPT-Li|ANLPPT-PL|LPPL|
|---|---|---|---|---|---|---|---|
|1|BASIC-UWM|1_._000_±_0_._000|33_._353_±_2_._815|0_._048_±_0_._035|0_._035_±_0_._029|0_._051_±_0_._036|0_._473_±_0_._134|
||VSPS|1_._641_±_0_._070|33_._229_±_1_._944|0_._003_±_0_._005|0_._003_±_0_._006|0_._003_±_0_._006|0_._477_±_0_._136|
||PFR-NOWM|1_._623_±_0_._075|32_._147_±_2_._161|0_._002_±_0_._006|0_._003_±_0_._006|0_._002_±_0_._006|0_._474_±_0_._140|
||PFR|1_._625_±_0_._072|33_._321_±_1_._706|0_._051_±_0_._036|0_._036_±_0_._030|0_._053_±_0_._038|0_._470_±_0_._143|
||MSE|1_._642_±_0_._070|20_._578_±_2_._645|0_._023_±_0_._021|0_._016_±_0_._017|0_._025_±_0_._023|0_._472_±_0_._136|
||MWS|1_._621_±_0_._072|20_._136_±_2_._952|0_._049_±_0_._035|0_._034_±_0_._029|0_._052_±_0_._036|0_._475_±_0_._133|
||MSE-PSEUDO|1_._641_±_0_._072|20_._703_±_2_._420|0_._033_±_0_._028|0_._023_±_0_._023|0_._035_±_0_._029|0_._475_±_0_._138|
|2|BASIC-UWM|1_._000_±_0_._000|33_._353_±_2_._815|0_._048_±_0_._035|0_._035_±_0_._029|0_._051_±_0_._036|0_._473_±_0_._134|
||VSPS|2_._055_±_0_._147|29_._399_±_2_._693|0_._002_±_0_._006|0_._002_±_0_._006|0_._002_±_0_._006|0_._482_±_0_._139|
||PFR-NOWM|2_._014_±_0_._151|30_._119_±_2_._438|0_._002_±_0_._005|0_._003_±_0_._005|0_._002_±_0_._005|0_._474_±_0_._140|
||PFR|2_._016_±_0_._154|29_._746_±_2_._374|0_._051_±_0_._036|0_._036_±_0_._030|0_._053_±_0_._038|0_._471_±_0_._143|
||MSE|2_._056_±_0_._149|16_._954_±_2_._182|0_._016_±_0_._017|0_._012_±_0_._014|0_._018_±_0_._019|0_._475_±_0_._139|
||MWS|2_._012_±_0_._155|17_._915_±_2_._679|0_._048_±_0_._035|0_._034_±_0_._028|0_._052_±_0_._036|0_._473_±_0_._134|
||MSE-PSEUDO|2_._053_±_0_._150|17_._768_±_2_._415|0_._030_±_0_._026|0_._022_±_0_._021|0_._033_±_0_._028|0_._481_±_0_._143|
|3|BASIC-UWM|1_._000_±_0_._000|33_._353_±_2_._815|0_._048_±_0_._035|0_._035_±_0_._029|0_._051_±_0_._036|0_._473_±_0_._134|
||VSPS|2_._327_±_0_._228|26_._272_±_2_._968|0_._002_±_0_._006|0_._002_±_0_._006|0_._003_±_0_._006|0_._481_±_0_._141|
||PFR-NOWM|2_._270_±_0_._228|26_._709_±_2_._682|0_._002_±_0_._006|0_._002_±_0_._006|0_._002_±_0_._005|0_._474_±_0_._140|
||PFR|2_._272_±_0_._225|25_._999_±_2_._742|0_._051_±_0_._036|0_._037_±_0_._030|0_._053_±_0_._038|0_._472_±_0_._144|
||MSE|2_._330_±_0_._228|13_._453_±_1_._603|0_._015_±_0_._017|0_._011_±_0_._014|0_._017_±_0_._018|0_._476_±_0_._140|
||MWS|2_._262_±_0_._222|16_._187_±_2_._509|0_._048_±_0_._035|0_._034_±_0_._028|0_._051_±_0_._036|0_._474_±_0_._134|
||MSE-PSEUDO|2_._337_±_0_._232|14_._933_±_2_._118|0_._029_±_0_._026|0_._021_±_0_._022|0_._032_±_0_._027|0_._480_±_0_._138|
|4|BASIC-UWM|1_._000_±_0_._000|33_._353_±_2_._815|0_._048_±_0_._035|0_._035_±_0_._029|0_._051_±_0_._036|0_._473_±_0_._134|
||VSPS|2_._513_±_0_._288|23_._229_±_3_._176|0_._002_±_0_._006|0_._002_±_0_._005|0_._002_±_0_._006|0_._475_±_0_._134|
||PFR-NOWM|2_._439_±_0_._292|23_._285_±_2_._840|0_._002_±_0_._005|0_._002_±_0_._005|0_._002_±_0_._006|0_._474_±_0_._142|
||PFR|2_._446_±_0_._286|23_._075_±_2_._755|0_._050_±_0_._036|0_._036_±_0_._030|0_._053_±_0_._038|0_._471_±_0_._144|
||MSE|2_._525_±_0_._298|12_._623_±_1_._893|0_._014_±_0_._016|0_._010_±_0_._013|0_._016_±_0_._017|0_._479_±_0_._145|
||MWS|2_._432_±_0_._287|13_._592_±_2_._213|0_._048_±_0_._035|0_._034_±_0_._028|0_._052_±_0_._036|0_._475_±_0_._132|
||MSE-PSEUDO|2_._499_±_0_._287|13_._494_±_1_._934|0_._029_±_0_._026|0_._021_±_0_._021|0_._031_±_0_._027|0_._481_±_0_._141|



Table 3: Single-draft results on Qwen2.5-7B-Instruct / Qwen2.5-0.5B-Instruct _×_ ELI5. Each cell: mean _±_ std across 1000 prompts. 

|_L_|Method|AATPS|Token rate|ANLPPT-U|ANLPPT-Li|ANLPPT-PL|LPPL|
|---|---|---|---|---|---|---|---|
|1|BASIC-UWM|1_._000_±_0_._000|26_._132_±_1_._924|0_._100_±_0_._045|0_._072_±_0_._039|0_._104_±_0_._046|0_._696_±_0_._141|
||VSPS|1_._593_±_0_._060|32_._090_±_1_._889|0_._002_±_0_._005|0_._002_±_0_._005|0_._002_±_0_._005|0_._701_±_0_._133|
||PFR-NOWM|1_._567_±_0_._061|33_._046_±_1_._405|0_._002_±_0_._004|0_._002_±_0_._004|0_._002_±_0_._004|0_._703_±_0_._139|
||PFR|1_._570_±_0_._062|33_._213_±_1_._487|0_._104_±_0_._048|0_._075_±_0_._039|0_._107_±_0_._049|0_._699_±_0_._134|
||MSE|1_._595_±_0_._060|18_._218_±_2_._022|0_._048_±_0_._030|0_._032_±_0_._024|0_._053_±_0_._032|0_._704_±_0_._135|
||MWS|1_._565_±_0_._063|20_._177_±_2_._688|0_._102_±_0_._047|0_._075_±_0_._040|0_._106_±_0_._048|0_._700_±_0_._137|
||MSE-PSEUDO|1_._593_±_0_._062|19_._553_±_2_._107|0_._068_±_0_._038|0_._049_±_0_._032|0_._071_±_0_._039|0_._703_±_0_._145|
|2|BASIC-UWM|1_._000_±_0_._000|26_._132_±_1_._924|0_._100_±_0_._045|0_._072_±_0_._039|0_._104_±_0_._046|0_._696_±_0_._141|
||VSPS|1_._948_±_0_._116|27_._350_±_2_._434|0_._002_±_0_._005|0_._002_±_0_._005|0_._002_±_0_._004|0_._701_±_0_._136|
||PFR-NOWM|1_._890_±_0_._118|28_._719_±_1_._782|0_._002_±_0_._005|0_._002_±_0_._004|0_._002_±_0_._004|0_._698_±_0_._137|
||PFR|1_._895_±_0_._125|28_._851_±_1_._937|0_._104_±_0_._048|0_._075_±_0_._039|0_._107_±_0_._049|0_._699_±_0_._134|
||MSE|1_._956_±_0_._126|14_._867_±_1_._179|0_._036_±_0_._024|0_._024_±_0_._020|0_._040_±_0_._026|0_._704_±_0_._140|
||MWS|1_._888_±_0_._121|16_._985_±_2_._208|0_._102_±_0_._046|0_._074_±_0_._039|0_._105_±_0_._047|0_._700_±_0_._142|
||MSE-PSEUDO|1_._951_±_0_._118|24_._767_±_2_._016|0_._062_±_0_._034|0_._043_±_0_._028|0_._066_±_0_._036|0_._706_±_0_._136|
|3|BASIC-UWM|1_._000_±_0_._000|26_._132_±_1_._924|0_._100_±_0_._045|0_._072_±_0_._039|0_._104_±_0_._046|0_._696_±_0_._141|
||VSPS|2_._159_±_0_._175|23_._619_±_2_._707|0_._002_±_0_._004|0_._002_±_0_._004|0_._002_±_0_._003|0_._706_±_0_._139|
||PFR-NOWM|2_._074_±_0_._167|24_._315_±_2_._065|0_._002_±_0_._004|0_._002_±_0_._005|0_._002_±_0_._004|0_._710_±_0_._139|
||PFR|2_._084_±_0_._174|24_._675_±_2_._059|0_._104_±_0_._049|0_._075_±_0_._041|0_._107_±_0_._049|0_._697_±_0_._135|
||MSE|2_._164_±_0_._175|13_._359_±_2_._005|0_._030_±_0_._023|0_._020_±_0_._019|0_._035_±_0_._025|0_._705_±_0_._135|
||MWS|2_._071_±_0_._169|14_._243_±_1_._924|0_._100_±_0_._046|0_._073_±_0_._040|0_._104_±_0_._047|0_._698_±_0_._138|
||MSE-PSEUDO|2_._169_±_0_._172|21_._339_±_2_._086|0_._061_±_0_._034|0_._043_±_0_._028|0_._064_±_0_._035|0_._709_±_0_._133|
|4|BASIC-UWM|1_._000_±_0_._000|26_._132_±_1_._924|0_._100_±_0_._045|0_._072_±_0_._039|0_._104_±_0_._046|0_._696_±_0_._141|
||VSPS|2_._294_±_0_._220|17_._142_±_3_._485|0_._002_±_0_._005|0_._002_±_0_._005|0_._002_±_0_._004|0_._705_±_0_._137|
||PFR-NOWM|2_._187_±_0_._204|21_._512_±_2_._145|0_._002_±_0_._004|0_._002_±_0_._005|0_._002_±_0_._004|0_._703_±_0_._138|
||PFR|2_._196_±_0_._214|21_._319_±_2_._212|0_._104_±_0_._048|0_._075_±_0_._041|0_._107_±_0_._049|0_._698_±_0_._134|
||MSE|2_._292_±_0_._220|13_._200_±_2_._021|0_._029_±_0_._021|0_._019_±_0_._017|0_._033_±_0_._024|0_._701_±_0_._136|
||MWS|2_._184_±_0_._208|11_._570_±_1_._496|0_._101_±_0_._046|0_._073_±_0_._039|0_._105_±_0_._047|0_._696_±_0_._141|
||MSE-PSEUDO|2_._302_±_0_._214|18_._298_±_1_._942|0_._060_±_0_._033|0_._042_±_0_._028|0_._063_±_0_._035|0_._705_±_0_._132|



Table 4: Single-draft results on Vicuna-7B-v1.5 / Vicuna-68m _×_ CNN/DAILYMAIL. Each cell: mean _±_ std across 1000 prompts. 

|_L_|Method|AATPS|Token rate|ANLPPT-U|ANLPPT-Li|ANLPPT-PL|LPPL|
|---|---|---|---|---|---|---|---|
|1|BASIC-UWM|1_._000_±_0_._000|37_._058_±_0_._848|0_._021_±_0_._024|0_._016_±_0_._019|0_._022_±_0_._025|0_._274_±_0_._190|
||VSPS|1_._557_±_0_._086|48_._890_±_3_._439|0_._002_±_0_._006|0_._003_±_0_._006|0_._002_±_0_._006|0_._275_±_0_._167|
||PFR-NOWM|1_._544_±_0_._088|37_._027_±_5_._064|0_._002_±_0_._006|0_._003_±_0_._006|0_._002_±_0_._005|0_._269_±_0_._121|
||PFR|1_._550_±_0_._090|38_._256_±_6_._092|0_._022_±_0_._024|0_._017_±_0_._019|0_._023_±_0_._025|0_._272_±_0_._128|
||MSE|1_._557_±_0_._088|45_._513_±_4_._490|0_._009_±_0_._013|0_._007_±_0_._011|0_._010_±_0_._015|0_._269_±_0_._123|
||MWS|1_._547_±_0_._091|30_._814_±_4_._078|0_._022_±_0_._024|0_._017_±_0_._020|0_._023_±_0_._026|0_._276_±_0_._192|
||MSE-PSEUDO|1_._555_±_0_._088|27_._597_±_2_._405|0_._015_±_0_._018|0_._012_±_0_._016|0_._016_±_0_._018|0_._279_±_0_._118|
|2|BASIC-UWM|1_._000_±_0_._000|37_._058_±_0_._848|0_._021_±_0_._024|0_._016_±_0_._019|0_._022_±_0_._025|0_._274_±_0_._190|
||VSPS|1_._888_±_0_._179|53_._865_±_5_._770|0_._002_±_0_._006|0_._002_±_0_._006|0_._002_±_0_._006|0_._268_±_0_._129|
||PFR-NOWM|1_._857_±_0_._178|40_._154_±_5_._953|0_._003_±_0_._005|0_._003_±_0_._006|0_._003_±_0_._005|0_._273_±_0_._123|
||PFR|1_._866_±_0_._183|42_._639_±_7_._272|0_._022_±_0_._024|0_._017_±_0_._019|0_._023_±_0_._025|0_._272_±_0_._127|
||MSE|1_._876_±_0_._186|46_._276_±_7_._794|0_._007_±_0_._010|0_._006_±_0_._009|0_._007_±_0_._011|0_._268_±_0_._131|
||MWS|1_._858_±_0_._181|31_._588_±_5_._453|0_._022_±_0_._024|0_._016_±_0_._020|0_._023_±_0_._025|0_._278_±_0_._193|
||MSE-PSEUDO|1_._877_±_0_._182|29_._023_±_4_._118|0_._015_±_0_._018|0_._012_±_0_._015|0_._015_±_0_._020|0_._273_±_0_._127|
|3|BASIC-UWM|1_._000_±_0_._000|37_._058_±_0_._848|0_._021_±_0_._024|0_._016_±_0_._019|0_._022_±_0_._025|0_._274_±_0_._190|
||VSPS|2_._076_±_0_._254|53_._835_±_7_._463|0_._002_±_0_._006|0_._003_±_0_._006|0_._002_±_0_._005|0_._276_±_0_._212|
||PFR-NOWM|2_._044_±_0_._259|42_._513_±_7_._326|0_._003_±_0_._006|0_._003_±_0_._006|0_._002_±_0_._006|0_._274_±_0_._128|
||PFR|2_._056_±_0_._263|41_._813_±_7_._586|0_._022_±_0_._024|0_._017_±_0_._019|0_._023_±_0_._025|0_._272_±_0_._127|
||MSE|2_._076_±_0_._260|38_._713_±_8_._338|0_._006_±_0_._009|0_._005_±_0_._008|0_._006_±_0_._010|0_._266_±_0_._118|
||MWS|2_._043_±_0_._258|28_._960_±_4_._759|0_._021_±_0_._024|0_._016_±_0_._020|0_._022_±_0_._026|0_._277_±_0_._191|
||MSE-PSEUDO|2_._062_±_0_._257|32_._256_±_6_._945|0_._015_±_0_._019|0_._012_±_0_._016|0_._015_±_0_._020|0_._277_±_0_._125|
|4|BASIC-UWM|1_._000_±_0_._000|37_._058_±_0_._848|0_._021_±_0_._024|0_._016_±_0_._019|0_._022_±_0_._025|0_._274_±_0_._190|
||VSPS|2_._194_±_0_._324|53_._940_±_8_._237|0_._002_±_0_._005|0_._002_±_0_._005|0_._002_±_0_._005|0_._271_±_0_._120|
||PFR-NOWM|2_._159_±_0_._326|40_._083_±_7_._877|0_._002_±_0_._005|0_._002_±_0_._005|0_._002_±_0_._005|0_._268_±_0_._117|
||PFR|2_._177_±_0_._323|41_._800_±_9_._355|0_._022_±_0_._023|0_._017_±_0_._019|0_._023_±_0_._025|0_._272_±_0_._127|
||MSE|2_._220_±_0_._330|32_._730_±_6_._784|0_._005_±_0_._008|0_._005_±_0_._008|0_._006_±_0_._009|0_._264_±_0_._119|
||MWS|2_._163_±_0_._319|27_._253_±_4_._410|0_._021_±_0_._024|0_._016_±_0_._019|0_._023_±_0_._025|0_._277_±_0_._191|
||MSE-PSEUDO|2_._183_±_0_._317|33_._007_±_6_._806|0_._014_±_0_._018|0_._011_±_0_._015|0_._014_±_0_._018|0_._277_±_0_._121|



Table 5: Single-draft results on Vicuna-7B-v1.5 / Vicuna-68m _×_ ELI5. Each cell: mean _±_ std across 1000 prompts. 

| _L_ | Method | AATPS | Token rate | ANLPPT-U | ANLPPT-Li | ANLPPT-PL | LPPL |
|---|---|---|---|---|---|---|
| 1 | BASIC-UWM | 1.000 ± 0.000 | 38.536 ± 1.896 | 0.060 ± 0.040 | 0.044 ± 0.033 | 0.062 ± 0.042 | 0.507 ± 0.152 |
|VSPS|1_._410_±_0_._063|46_._306_±_3_._178|0_._002_±_0_._005|0_._003_±_0_._005|0_._002_±_0_._005|0_._511_±_0_._150|
|PFR-NOWM|1_._399_±_0_._063|33_._636_±_4_._757|0_._003_±_0_._006|0_._003_±_0_._007|0_._002_±_0_._005|0_._509_±_0_._152|
|PFR|1_._397_±_0_._065|35_._231_±_5_._397|0_._061_±_0_._043|0_._045_±_0_._038|0_._063_±_0_._042|0_._513_±_0_._162|
|MSE|1_._415_±_0_._062|44_._719_±_3_._192|0_._020_±_0_._020|0_._014_±_0_._017|0_._022_±_0_._022|0_._509_±_0_._147|
|MWS|1_._399_±_0_._064|26_._309_±_3_._816|0_._060_±_0_._041|0_._044_±_0_._034|0_._062_±_0_._042|0_._507_±_0_._151|
|MSE-PSEUDO|1_._416_±_0_._063|28_._987_±_4_._863|0_._040_±_0_._030|0_._029_±_0_._025|0_._042_±_0_._031|0_._504_±_0_._152|
| 2 | BASIC-UWM | 1.000 ± 0.000 | 38.536 ± 1.896 | 0.060 ± 0.040 | 0.044 ± 0.033 | 0.062 ± 0.042 | 0.507 ± 0.152 |
|VSPS|1_._589_±_0_._104|47_._569_±_3_._837|0_._003_±_0_._006|0_._003_±_0_._006|0_._003_±_0_._006|0_._509_±_0_._146|
|PFR-NOWM|1_._562_±_0_._103|34_._678_±_4_._452|0_._002_±_0_._005|0_._002_±_0_._005|0_._002_±_0_._006|0_._505_±_0_._147|
|PFR|1_._558_±_0_._106|34_._425_±_4_._996|0_._061_±_0_._043|0_._044_±_0_._038|0_._063_±_0_._042|0_._513_±_0_._162|
|MSE|1_._587_±_0_._105|33_._648_±_4_._994|0_._012_±_0_._014|0_._009_±_0_._012|0_._014_±_0_._016|0_._509_±_0_._147|
|MWS|1_._560_±_0_._109|23_._481_±_2_._014|0_._060_±_0_._040|0_._043_±_0_._034|0_._062_±_0_._042|0_._510_±_0_._157|
|MSE-PSEUDO|1_._593_±_0_._110|28_._595_±_4_._733|0_._040_±_0_._032|0_._029_±_0_._027|0_._041_±_0_._032|0_._509_±_0_._152|
| 3 | BASIC-UWM | 1.000 ± 0.000 | 38.536 ± 1.896 | 0.060 ± 0.040 | 0.044 ± 0.033 | 0.062 ± 0.042 | 0.507 ± 0.152 |
|VSPS|1_._670_±_0_._134|45_._003_±_5_._451|0_._003_±_0_._006|0_._002_±_0_._005|0_._002_±_0_._006|0_._513_±_0_._157|
|PFR-NOWM|1_._624_±_0_._132|31_._214_±_4_._662|0_._002_±_0_._005|0_._002_±_0_._005|0_._002_±_0_._005|0_._506_±_0_._149|
|PFR|1_._626_±_0_._130|35_._694_±_5_._835|0_._062_±_0_._043|0_._045_±_0_._038|0_._063_±_0_._042|0_._515_±_0_._162|
|MSE|1_._671_±_0_._136|26_._134_±_3_._956|0_._011_±_0_._014|0_._008_±_0_._012|0_._012_±_0_._015|0_._499_±_0_._145|
|MWS|1_._626_±_0_._136|22_._536_±_2_._127|0_._059_±_0_._040|0_._043_±_0_._033|0_._061_±_0_._041|0_._508_±_0_._152|
|MSE-PSEUDO|1_._666_±_0_._134|28_._611_±_4_._748|0_._037_±_0_._028|0_._027_±_0_._023|0_._039_±_0_._029|0_._505_±_0_._148|
| 4 | BASIC-UWM | 1.000 ± 0.000 | 38.536 ± 1.896 | 0.060 ± 0.040 | 0.044 ± 0.033 | 0.062 ± 0.042 | 0.507 ± 0.152 |
|VSPS|1_._697_±_0_._152|43_._287_±_5_._333|0_._002_±_0_._005|0_._002_±_0_._006|0_._002_±_0_._005|0_._510_±_0_._152|
|PFR-NOWM|1_._656_±_0_._145|28_._914_±_4_._147|0_._002_±_0_._005|0_._002_±_0_._005|0_._002_±_0_._005|0_._503_±_0_._149|
|PFR|1_._656_±_0_._146|32_._316_±_5_._921|0_._062_±_0_._043|0_._045_±_0_._038|0_._063_±_0_._042|0_._515_±_0_._162|
|MSE|1_._700_±_0_._154|23_._993_±_3_._469|0_._011_±_0_._014|0_._008_±_0_._012|0_._012_±_0_._015|0_._514_±_0_._150|
|MWS|1_._651_±_0_._149|22_._198_±_3_._679|0_._059_±_0_._039|0_._043_±_0_._033|0_._062_±_0_._041|0_._509_±_0_._153|
|MSE-PSEUDO|1_._703_±_0_._155|26_._004_±_4_._603|0_._037_±_0_._030|0_._027_±_0_._024|0_._039_±_0_._031|0_._508_±_0_._147|



evaluation to the 2 _×_ 2 matrix {Qwen2.5-7B-Instruct, Vicuna-7B-v1.5} _×_ {CNN/DAILYMAIL, ELI5}, using the target/drafter pairs Qwen2.5-7B-Instruct/Qwen2.5-0.5B-Instruct and lmsys/vicuna-7b-v1.5/double7/vicuna-68m. Each cell uses _n_ =1000 prompts, lookahead _L_ =4, and draft counts _B ∈{_ 2 _,_ 4 _,_ 6 _,_ 8 _}_ , with the sampling parameters of Appendix D.1. 

**Decoders.** MPFR is our keyed multi-draft Poisson sampler; INVARIANT is the unwatermarked _InvariantMultiDraftStrategy_ of Rowan et al. (2025) run in the same harness on the same prompt set. The two decoders share the draft/verify mechanism and differ only in whether the per-context watermark key is applied. 

**Per-cell tables.** Tables 10–13 report all quality and watermark-strength metrics per (decoder, _B_ ). Columns: AATPS, token rate in tokens/s (TR), ANLPPT-{U, Li, PL}, and LPPL. The corresponding TPR-vs- _T_ eval curves are reported in Figure 6 of Appendix D.5. 

Table 6: Multi-draft results on Qwen2.5-7B-Instruct _×_ CNN/DAILYMAIL, _L_ =4. 

|Decoder|_B_|AATPS|TR|ANLPPT-U|ANLPPT-Li|ANLPPT-PL|LPPL|
|---|---|---|---|---|---|---|---|
|MPFR|2|2_._797_±_0_._001|25_._11_±_0_._22|0_._051_±_0_._001|0_._036_±_0_._001|0_._053_±_0_._001|0_._474_±_0_._002|
|MPFR|4|3_._123_±_0_._002|27_._50_±_0_._31|0_._051_±_0_._001|0_._036_±_0_._001|0_._053_±_0_._001|0_._474_±_0_._002|
|MPFR|6|3_._294_±_0_._003|28_._50_±_0_._49|0_._050_±_0_._001|0_._036_±_0_._001|0_._053_±_0_._001|0_._474_±_0_._001|
|MPFR|8|3_._409_±_0_._002|29_._13_±_0_._59|0_._051_±_0_._002|0_._036_±_0_._001|0_._053_±_0_._002|0_._474_±_0_._002|
|INVARIANT|2|2_._803_±_0_._007|24_._78_±_0_._14|0_._002_±_0_._000|0_._003_±_0_._000|0_._002_±_0_._000|0_._483_±_0_._005|
|INVARIANT|4|3_._109_±_0_._008|27_._12_±_0_._20|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._484_±_0_._003|
|INVARIANT|6|3_._272_±_0_._010|27_._84_±_0_._60|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._481_±_0_._000|
|INVARIANT|8|3_._384_±_0_._012|28_._62_±_0_._54|0_._002_±_0_._000|0_._003_±_0_._000|0_._002_±_0_._000|0_._476_±_0_._004|



**Speculative-acceptance parity.** Within each cell, MPFR remains close to INVARIANT in AATPS across _B ∈{_ 2 _,_ 4 _,_ 6 _,_ 8 _}_ , with small deviations in both directions depending on the model–dataset cell. This indicates that the target-side keyed-race construction does not introduce a systematic per-step acceptance penalty. Token rate is reported as a hardware- and implementation-dependent diagnostic, 

Table 7: Multi-draft results on Qwen2.5-7B-Instruct _×_ ELI5, _L_ =4. 

|Decoder|_B_|AATPS|TR|ANLPPT-U|ANLPPT-Li|ANLPPT-PL|LPPL|
|---|---|---|---|---|---|---|---|
|MPFR|2|2_._563_±_0_._007|23_._57_±_0_._15|0_._104_±_0_._001|0_._075_±_0_._001|0_._108_±_0_._001|0_._705_±_0_._001|
|MPFR|4|2_._918_±_0_._008|26_._46_±_0_._25|0_._104_±_0_._001|0_._076_±_0_._001|0_._108_±_0_._001|0_._706_±_0_._000|
|MPFR|6|3_._109_±_0_._005|27_._81_±_0_._35|0_._103_±_0_._001|0_._075_±_0_._001|0_._107_±_0_._001|0_._705_±_0_._000|
|MPFR|8|3_._235_±_0_._010|28_._73_±_0_._49|0_._104_±_0_._002|0_._075_±_0_._002|0_._108_±_0_._001|0_._706_±_0_._001|
|INVARIANT|2|2_._523_±_0_._004|22_._73_±_0_._22|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._747_±_0_._005|
|INVARIANT|4|2_._850_±_0_._010|25_._60_±_0_._26|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._736_±_0_._002|
|INVARIANT|6|3_._039_±_0_._004|27_._01_±_0_._32|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._728_±_0_._002|
|INVARIANT|8|3_._156_±_0_._009|28_._09_±_0_._36|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._728_±_0_._002|



Table 8: Multi-draft results on Llama-3.1-8B-Instruct _×_ CNN/DAILYMAIL, _L_ = 4. Mean _±_ std over 3 random seeds, 1000 prompts each. The drafter is Llama-3.2-1B-Instruct, the official distillation of the target sharing the same tokenizer. 

|Decoder|_B_|AATPS|TR|ANLPPT-U|ANLPPT-Li|ANLPPT-PL|LPPL|
|---|---|---|---|---|---|---|---|
|MPFR|2|3_._459_±_0_._015|37_._44_±_0_._57|0_._058_±_0_._001|0_._041_±_0_._000|0_._061_±_0_._001|0_._514_±_0_._002|
|MPFR|4|3_._784_±_0_._013|40_._20_±_0_._28|0_._058_±_0_._000|0_._041_±_0_._000|0_._062_±_0_._001|0_._514_±_0_._003|
|MPFR|6|3_._935_±_0_._005|41_._71_±_0_._30|0_._058_±_0_._000|0_._041_±_0_._000|0_._061_±_0_._001|0_._514_±_0_._003|
|MPFR|8|4_._034_±_0_._005|42_._04_±_0_._81|0_._058_±_0_._001|0_._041_±_0_._000|0_._061_±_0_._001|0_._514_±_0_._003|
|INVARIANT|2|3_._431_±_0_._005|36_._79_±_0_._37|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._514_±_0_._003|
|INVARIANT|4|3_._741_±_0_._007|39_._31_±_0_._29|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._508_±_0_._001|
|INVARIANT|6|3_._894_±_0_._007|40_._51_±_0_._25|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._507_±_0_._001|
|INVARIANT|8|3_._987_±_0_._010|39_._87_±_0_._66|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._505_±_0_._003|



since it also reflects batching, hashing, and watermark-bookkeeping overhead beyond acceptance behavior. 

**Stability of the watermark signal across** _B_ **.** ANLPPT-U, ANLPPT-Li, and ANLPPT-PL for MPFR remain within _±_ 0.001 across _B ∈{_ 2 _,_ 4 _,_ 6 _,_ 8 _}_ on every cell of Tables 10–13. The per-token detection signal therefore does not dilute with the number of drafts, in contrast to naive multi-draft watermarking, which would re-introduce the efficiency–detectability trade-off of Hu and Huang (2024) at the multi-draft level. 

**Distortion-free audit.** LPPL of MPFR outputs falls within _±_ 0.013 nats/token of INVARIANT on every cell. This empirical audit is consistent with the exact marginal-preservation guarantee of the MPFR construction and indicates that the watermark does not introduce a measurable shift in target-model log-perplexity in the multi-draft regime. 

### D.5 Drafter-Substitution Ablation: Full Results

**Drafter conditions.** _D_ 0: Qwen2.5-0.5B-Instruct at _T_ =1.0 (default). _D_ 1: Qwen2.5-1.5B-Instruct at _T_ =1.0 (3 _×_ scale, model swap). _D_ 2: Qwen2.5-0.5B-Instruct at _T_ =0.5 (sharper drafter). _D_ 3: Qwen2.5-0.5B-Instruct at _T_ =1.5 (more diffuse drafter). The target temperature, watermark key, and all other parameters are held fixed across _D_ 0– _D_ 3. 

**Detection statistic.** For the Aaronson Gamma-tail test, the per-token score is $s_{t}=-\log(1-U_{t})$, where $U_{t}$ is the per-token uniform recovered from the watermark code. Under the no-watermark null, the cumulative score $S_{T}=\sum_{t\leq T}s_{t}$ is $\mathrm{Gamma}(T,1)$; we declare detection at FPR$=\alpha$ when $\Pr_{H_{0}}\!\left[\mathrm{Gamma}(T,1)>S_{T}\right]\leq\alpha$, computed via the regularised upper incomplete gamma. We report $\alpha{=}1\%$ throughout.

**Full detection across models and datasets.** Figure 6 extends the default-drafter detection comparison of Figure 2(a) to all four (TARGET _,_ DATASET) cells of the main 2 _×_ 2 result. In every cell, PFR/MPFR (ours) coincide with the strong-watermark ceiling defined by autoregressive BASICUWM and MWS, while MSE and MSE-PSEUDO (He et al., 2026) are uniformly weaker. The size of the gap is dataset-dependent — largest on CNN/DAILYMAIL, smallest on the longer-form ELI5 where every scheme approaches saturation by _T_ eval=128 — but the ranking is invariant. This 

Table 9: Multi-draft results on Llama-3.1-8B-Instruct _×_ ELI5, _L_ = 4. Mean _±_ std over 3 random seeds, 1000 prompts each. 

|Decoder|_B_|AATPS|TR|ANLPPT-U|ANLPPT-Li|ANLPPT-PL|LPPL|
|---|---|---|---|---|---|---|---|
|MPFR|2|3_._103_±_0_._006|34_._29_±_0_._35|0_._135_±_0_._001|0_._099_±_0_._001|0_._139_±_0_._001|0_._811_±_0_._004|
|MPFR|4|3_._455_±_0_._010|37_._79_±_0_._38|0_._135_±_0_._002|0_._099_±_0_._001|0_._139_±_0_._002|0_._812_±_0_._003|
|MPFR|6|3_._635_±_0_._001|39_._59_±_0_._43|0_._135_±_0_._002|0_._099_±_0_._001|0_._139_±_0_._002|0_._812_±_0_._005|
|MPFR|8|3_._749_±_0_._002|39_._76_±_0_._80|0_._135_±_0_._001|0_._098_±_0_._000|0_._139_±_0_._001|0_._811_±_0_._004|
|INVARIANT|2|3_._080_±_0_._011|33_._72_±_0_._60|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._803_±_0_._003|
|INVARIANT|4|3_._408_±_0_._006|37_._11_±_0_._12|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._794_±_0_._004|
|INVARIANT|6|3_._588_±_0_._008|39_._12_±_0_._31|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._795_±_0_._008|
|INVARIANT|8|3_._700_±_0_._008|39_._37_±_0_._58|0_._002_±_0_._000|0_._002_±_0_._000|0_._002_±_0_._000|0_._790_±_0_._003|



Table 10: Multi-draft results on Qwen2.5-7B-Instruct _×_ CNN/DAILYMAIL, _L_ =4. 

|Decoder|_B_|AATPS|TR|ANLPPT-U|ANLPPT-Li|ANLPPT-PL|LPPL|
|---|---|---|---|---|---|---|---|
|MPFR|2|2.799|23.18|0.052|0.037|0.055|0.475|
|MPFR|4|3.124|24.89|0.052|0.037|0.055|0.474|
|MPFR|6|3.298|25.39|0.052|0.037|0.055|0.476|
|MPFR|8|3.410|25.17|0.053|0.037|0.055|0.476|
|INVARIANT|2|2.804|25.03|0.003|0.003|0.002|0.487|
|INVARIANT|4|3.114|26.63|0.002|0.002|0.002|0.481|
|INVARIANT|6|3.275|26.79|0.002|0.003|0.002|0.482|
|INVARIANT|8|3.387|26.38|0.002|0.003|0.002|0.479|



confirms that the detection-strength conclusion drawn from the anchor cell in Figure 2(a) is not specific to a single (TARGET _,_ DATASET) pair. 

**Pairwise ROUGE-L under drafter substitution.** For each prompt _p_ and decoder _d_ we have one realised output token sequence per drafter condition. We compute ROUGE-L F1 over each pair ( _Di, Dj_ ) of drafter conditions on these token sequences, then report the per-prompt minimum over the six pairs (worst pair) averaged across prompts (Table 15). An unbiased verify rule that depends only on the target logits and the watermark key produces identical sequences across all drafters, so this quantity should approach 1. 

## E More on Watermark

In this section, we discuss different watermarks that are related to our scheme. 

### E.1 Gumbel Watermark

We use a common notation for the scored positions throughout this subsection. Let _T_ := _{m_ + 1 _, . . . , n}_ and _M_ := _|T |_ = _n − m_ . For each _t ∈T_ , let _rt_ : _V →_ (0 _,_ 1) be the keyed random function, and define 



$$U_t := r_t(w_t), \quad A_t := -\log(1-U_t).$$

Aaronson’s Gumbel watermark score (Aaronson and Kirchner, 2023) is 



$$S_A := \sum_{t\in T}A_t = \sum_{t\in T}-\log(1-r_t(w_t)).$$

Under the null hypothesis, i.e., when _y_ 1: _n_ is not generated from the watermarked model, the variables ( _Ut_ ) _t∈T_ are independent Unif(0 _,_ 1) random variables. Hence ( _At_ ) _t∈T_ are independent Exp(1) random variables, and 



$$\mathbb E[S_A] = M.$$

If _y_ 1: _n_ is generated from the Gumbel-watermarked model, then

$$\mathbb E[S_A] \ge M + \left(\frac{\pi^2}{6}-1\right)\sum_{t\in T}\mathbb E\left[\mathrm{Entropy}\left(p_t(\cdot)\right)\right],$$



Table 11: Multi-draft results on Qwen2.5-7B-Instruct _×_ ELI5, _L_ =4. 

|Decoder|_B_|AATPS|TR|ANLPPT-U|ANLPPT-Li|ANLPPT-PL|LPPL|
|---|---|---|---|---|---|---|---|
|MPFR|2|2.563|22.38|0.104|0.076|0.108|0.704|
|MPFR|4|2.919|24.48|0.104|0.076|0.107|0.703|
|MPFR|6|3.111|25.54|0.105|0.076|0.108|0.706|
|MPFR|8|3.237|25.83|0.105|0.076|0.108|0.704|
|INVARIANT|2|2.519|23.18|0.002|0.002|0.002|0.750|
|INVARIANT|4|2.852|25.75|0.002|0.002|0.002|0.733|
|INVARIANT|6|3.043|27.11|0.002|0.002|0.002|0.730|
|INVARIANT|8|3.158|27.96|0.002|0.002|0.002|0.725|



Table 12: Multi-draft results on Vicuna-7B-v1.5 _×_ CNN/DAILYMAIL, _L_ =4. 

|Decoder|_B_|AATPS|TR|ANLPPT-U|ANLPPT-Li|ANLPPT-PL|LPPL|
|---|---|---|---|---|---|---|---|
|MPFR|2|2.422|52.10|0.022|0.017|0.022|0.270|
|MPFR|4|2.664|48.28|0.022|0.017|0.023|0.271|
|MPFR|6|2.803|44.44|0.022|0.017|0.023|0.270|
|MPFR|8|2.899|40.76|0.022|0.017|0.023|0.270|
|INVARIANT|2|2.478|58.15|0.002|0.002|0.002|0.287|
|INVARIANT|4|2.690|53.12|0.002|0.002|0.002|0.286|
|INVARIANT|6|2.831|48.41|0.002|0.003|0.002|0.283|
|INVARIANT|8|2.925|44.01|0.002|0.002|0.002|0.288|



Table 13: Multi-draft results on Vicuna-7B-v1.5 _×_ ELI5, _L_ =4. 

|Decoder|_B_|AATPS|TR|ANLPPT-U|ANLPPT-Li|ANLPPT-PL|LPPL|
|---|---|---|---|---|---|---|---|
|MPFR|2|1.889|45.89|0.058|0.043|0.061|0.504|
|MPFR|4|2.133|47.43|0.058|0.042|0.061|0.504|
|MPFR|6|2.278|47.42|0.058|0.042|0.062|0.503|
|MPFR|8|2.377|46.42|0.059|0.043|0.062|0.504|
|INVARIANT|2|1.884|50.29|0.002|0.002|0.002|0.555|
|INVARIANT|4|2.108|53.42|0.002|0.002|0.002|0.552|
|INVARIANT|6|2.248|55.08|0.002|0.003|0.002|0.546|
|INVARIANT|8|2.361|56.00|0.003|0.003|0.002|0.539|



where $p_t = \mathrm{Softmax}(u_t/T)$ and the entropy is measured in nats. 

Since _S_ A _∼_ Gamma( _M,_ 1) under the null hypothesis, the corresponding _p_ -value is 



$$p_A = \mathbb P\{\mathrm{Gamma}(M,1) \ge S_A\} = \frac{\Gamma(M,S_A)}{\Gamma(M)},$$

where Γ( _M_ ) is the gamma function and Γ( _M, S_ A) is the upper incomplete gamma function. The Average Negative Log P-value Per Token (ANLPPT) for Aaronson’s score is 



$$\mathrm{ANLPPT}_A := -\frac{1}{M}\log p_A.$$

Following the _U_ -score framework (Hu and Huang, 2024), one may instead aggregate the keyed uniforms directly: 



$$S_U := \sum_{t\in T}U_t.$$

Under the null hypothesis, _Ut ∼_ Unif(0 _,_ 1). Since for _U ∼_ Unif(0 _,_ 1), 



$$\mathbb E\left[e^{\lambda U}\right] = \frac{e^\lambda-1}{\lambda}, \quad \lambda\ge 0,$$

we have 



$$\mathbb E\left[e^{\lambda S_U}\right] = \left(\frac{e^\lambda-1}{\lambda}\right)^M.$$

Figure 6: **Full detection across** ( **TARGET** _,_ **DATASET** ) **cells.** TPR@1%FPR (Aaronson Gammatail) versus detection token budget _T_ eval at the default drafter _D_ 0, for the seven schemes plotted in Figure 2(a). Each panel is one cell of the main 2 _×_ 2 result: target _∈_ {Qwen2.5-7B-Instruct, Vicuna7B-v1.5} _×_ dataset _∈_ {CNN/DAILYMAIL, ELI5}. PFR/MPFR (ours) match the strong-watermark ceiling (BASIC-UWM, MWS) in every cell, while MSE and MSE-PSEUDO are uniformly weaker. The empirical _H_ 0 (no-watermark) floor sits near the nominal 1% FPR, calibrating the test. 

Table 14: **Output quality.** LPPL _↓_ under target. ROUGE-L _↑_ vs. gold highlights. AATPS _↑_ accepted target tokens per step. 

| Metric | Single-draft baselines VSPS | PFR-NOWM | BASIC-UWM | MSE | MWS | MSE-PSEUDO | Multi-draft (B=4) PFR | INVARIANT | MPFR |
|---|---|---|---|---|---|---|---|---|---|
|LPPL_↓_|0.474|0.469|0.472|0.470|0.475|0.477|**0.465**|0.484|**0.474**|
|ROUGE-L_↑_|0.219|0.222|0.223|0.221|0.223|0.219|**0.223**|0.222|**0.222**|
|AATPS_↑_|2.51|2.46|1.00|2.53|2.43|2.52|**2.46**|3.12|**3.13**|



$$p_U \le \inf_{\lambda\ge 0}\exp\left(M\log\left(\frac{e^\lambda-1}{\lambda}\right)-\lambda S_U\right),$$

Chernoff’s bound gives 



$$\mathrm{ANLPPT}_U := -\frac{1}{M}\log p_U.$$

and the corresponding ANLPPT is 



### E.2 Connection to DeltaGumbel Reweighting

We now relate the above notation to the DeltaGumbel reweighting rule used in (Hu and Huang, 2024). For each scored position _t ∈T_ , let 



$$P_t := P(\cdot\mid w_{:t-1})$$

be the target next-token distribution. Define 



$$g_t(v) := -\log\left(-\log r_t(v)\right), \quad v\in\mathcal V.$$

Table 15: **Output stability under drafter substitution.** Pairwise ROUGE-L F1 between the realised token sequences across each ( _Di, Dj_ ) pair, per-prompt minimum averaged over prompts. An unbiased verify rule produces identical sequences across all drafters, so ROUGE-L _→_ 1. 

|Decoder|min-pair mean ROUGE-L|
|---|---|
|BASIC-UWM (no drafter, vacuous bound)|1.000|
|**PFR**(ours)|**0.990**|
|MWS|0.922|
|PFR-NOWM (no wm)|0.436|
|MSE-PSEUDO|0.426|
|MSE|0.406|
|VSPS (no wm)|0.394|



Then ( _gt_ ( _v_ )) _v∈V_ are independent standard Gumbel random variables. The DeltaGumbel rule selects 



$$a_t^\star := \arg\max_{v\in\mathcal V}\left\{\log P_t(v) + g_t(v)\right\}.$$

Equivalently, for a fixed key, the reweighted distribution at position _t_ is the point mass 



$$Q_t := R_{g_t}(P_t) = \delta_{a_t^\star}.$$

The likelihood-agnostic _U_ -score of (Hu and Huang, 2024) is 



$$U_t := \exp\left(-\exp(-g_t(w_t))\right).$$

By the definition of _gt_ , this is exactly 



$$U_t = r_t(w_t).$$

Therefore, Aaronson’s per-token score is a deterministic transform of the DeltaGumbel _U_ -score: 



$$A_t = -\log(1-r_t(w_t)) = -\log(1-U_t).$$

Thus 



$$S_A = \sum_{t\in T}A_t = \sum_{t\in T}-\log(1-U_t).$$

In particular, if the full vector ( _Ut_ ) _t∈T_ is retained, then Aaronson’s score can be computed exactly from the _U_ -scores, and conversely 



$$U_t = 1-\exp(-A_t).$$

However, the aggregate statistics 



$$\sum_{t\in T}U_t \quad\text{and}\quad \sum_{t\in T}-\log(1-U_t)$$

are not equivalent in general, since they apply different nonlinear transformations before aggregation. 

### E.3 Watermark Score by (Li et al., 2025)

The score of Li et al. (2025) is also computed from the same pivot _rt_ ( _wt_ ). For a parameter ∆, define

$$k_\Delta := \left\lceil\frac{1}{1-\Delta}\right\rceil, \quad q_\Delta := 1-k_\Delta(1-\Delta).$$

Their per-token score is

$$h^\star_{\mathrm{gum},\Delta}(r) = \log\left(\frac{k_\Delta r^\Delta}{1-\Delta}+\mathbf 1\{q_\Delta>0\}\frac{r^{1-q_\Delta}}{q_\Delta}\right),$$

and the corresponding statistic is

$$S_{\mathrm{Li},\Delta} := \sum_{t\in T}h^\star_{\mathrm{gum},\Delta}(r_t(w_t)).$$

We now discuss another watermark score for Aaronson’s Gumbel Watermark, proposed by (Li et al., 2025), which is a statistically optimal score function for the Gumbel watermark under a class-dependent efficiency criterion. We introduce their result using our notation as follows. Their Gumbel pivot is exactly

$$Y_t^{\mathrm{gum}} := r_t(w_t).$$

Under the null hypothesis,

$$Y_t^{\mathrm{gum}} \sim \mathrm{Unif}[0,1].$$

Under the Gumbel-watermarked alternative, conditional on

$$P_t := P(\cdot\mid w_{:t-1}),$$

the pivot satisfies

$$\mathbb P_{H_1}(Y_t^{\mathrm{gum}}\le r\mid P_t) = \sum_{v\in\mathcal V}P_t(v)r^{1/P_t(v)}, \quad r\in[0,1],$$

where terms with _Pt_ ( _v_ ) = 0 are omitted.

Aaronson’s original score corresponds to the per-token score function

$$h_A(r) := -\log(1-r),$$

so that

$$S_A = \sum_{t\in T}h_A(r_t(w_t)).$$

In contrast, Li et al. (Li et al., 2025) consider the distribution class

$$\mathcal P_\Delta := \left\{P : \max_{v\in\mathcal V}P(v) \le 1-\Delta\right\}$$

and derive the optimal Gumbel score

$$h^\star_{\mathrm{gum},\Delta}(r) = \log\left(\frac{k_\Delta r^\Delta}{1-\Delta}+\mathbf 1\{q_\Delta>0\}\frac{r^{1-q_\Delta}}{q_\Delta}\right),$$

where

$$k_\Delta := \left\lceil\frac{1}{1-\Delta}\right\rceil, \quad q_\Delta := 1-k_\Delta(1-\Delta).$$

The corresponding statistic in our notation is

$$S_{\mathrm{Li},\Delta} := \sum_{t\in T}h^\star_{\mathrm{gum},\Delta}(r_t(w_t)).$$

This score is the log-likelihood ratio associated with the least-favorable distribution

$$P_\Delta^\star = (\underbrace{1-\Delta,\ldots,1-\Delta}_{k_\Delta\text{ times}}, q_\Delta, 0, \ldots, 0),$$

with the _q_ ∆ term omitted when _q_ ∆ = 0. Therefore, $h^\star_{\mathrm{gum},\Delta}$ is not the same as Aaronson’s original score _h_ A. Indeed,

$$h_A(r) \to \infty \quad\text{as } r\uparrow 1,$$

whereas

$$h^\star_{\mathrm{gum},\Delta}(r) \to \log\left(k_\Delta+\mathbf 1\{q_\Delta>0\}\right) \quad\text{as } r\uparrow 1.$$

Thus, Li et al.’s score and Aaronson’s original score are based on the same Gumbel pivot _rt_ ( _wt_ ), but they lead to different cumulative detection statistics.

### E.4 Watermark Score by (Lattimore, 2026)

Lattimore (2026) proposed a refined detector for the Gumbel watermark based on a truncated power-law score. In our notation, the same Gumbel pivot is

$$r_t(w_t), \quad t\in T.$$

Instead of Aaronson’s original per-token score

$$h_A(r) := -\log(1-r),$$

Lattimore (Lattimore, 2026) considers

$$h_{\mathrm{PL},\epsilon}(r) = \min\left\{\epsilon^{-1/2}, (1-r)^{-1/2}\right\} - (2-\sqrt\epsilon),$$

and the corresponding statistic is

$$S_{\mathrm{PL},\epsilon} := \sum_{t\in T}h_{\mathrm{PL},\epsilon}(r_t(w_t)).$$

Here the centering term $2-\sqrt\epsilon$ is chosen so that, under the null hypothesis,

$$\mathbb E[h_{\mathrm{PL},\epsilon}(U)] = 0, \quad U\sim\mathrm{Unif}[0,1].$$

Thus, under the null and assuming independence across the scored positions,

$$\mathbb E[S_{\mathrm{PL},\epsilon}] = 0.$$

Both _S_ PL _,ϵ_ and Aaronson’s statistic

$$S_A = \sum_{t\in T}h_A(r_t(w_t))$$

are model-agnostic statistics based on the same Gumbel pivot _rt_ ( _wt_ ). However, they are not equivalent. In particular,

$$h_A(r) \to \infty \quad\text{as } r\uparrow 1,$$

whereas

$$h_{\mathrm{PL},\epsilon}(r) \le \epsilon^{-1/2}-(2-\sqrt\epsilon)$$

is bounded because of the truncation. Therefore, Lattimore’s truncated power-law score and Aaronson’s original score use the same keyed randomness, but lead to different cumulative detection statistics.

## F Algorithm Implementation

**Algorithm 8:** Compute Aaronson score, exact null _p_ -value, and ANLPPT for keyed PFR watermark

```
Input: output sequence w1:N, prompt length n0, labeler Λ, secret key k, reference measure µ
Output: Aaronson score SA, p-value pA, ANLPPT ANLPPTA and M = |T|
SA ← 0
M ← 0
for t = n0 + 1 to N do
  ct ← w:t−1
  ℓt ← Λ(ct)
  Πt ← G(k, ℓt)
  τt(wt) ← FIRSTARRIVAL(wt, Πt, µ)    // recover keyed uniform value for the observed token wt
  rt ← exp(−µ(wt)τt(wt))
  SA ← SA − log(1 − rt)
  M ← M + 1
end
pA ← Γ(M, SA)/Γ(M)    // Under H0, SA ∼ Gamma(M, 1)
ANLPPTA ← −1/M log pA
```

**Algorithm 9:** Watermarkable Speculative Sampling via Poisson Processes

```
Input: lookahead K, output length N, target model family P, draft model family Q, initial
       prefix w1:n, common reference measure µ on Z such that P(·|c), Q(·|c) ≪ µ for all
       contexts c, labeler Λ, secret key k
while n < N do
  h ← w1:n    // freeze block-start prefix
  L ← min{K, N − n}
  for s = 1 to L do    // draft L tokens from shared PFR sources
    cs ← h ∥ ˜w1:s−1
    ℓs ← Λ(cs)    // includes repeated-context masking if used
    Πs ← G(k, ℓs)
    ˜ws ← PFR(Q(·|cs), Πs, µ)
  end
  if n + L < N :
    cL+1 ← h ∥ ˜w1:L
  end
  // Prepare target-side evaluations for c1, . . . , cL and, if needed, cL+1 in parallel
  accepted ← true
  for s = 1 to L do    // Verify each draft token using the same shared Poisson source
    ys ← PFR(P(·|cs), Πs, µ)
    wn+1 ← ys; n ← n + 1    // emit the target PFR winner
    if ys̸ = ˜ws :
      accepted ← false
      break    // correction: later draft contexts are invalid
    end
  end
  if accepted and n < N :
    ℓL+1 ← Λ(cL+1)
    ΠL+1 ← G(k, ℓL+1)
    wn+1 ← PFR(P(·|cL+1), ΠL+1, µ)
    n ← n + 1    // bonus token
  end
end
```

**Algorithm 10:** Watermarkable Multi-Draft Speculative Sampling (Formal)

```
Given: lookahead L, number of drafts B, output length N, target model P, draft model Q, initial
       prompt w1:n, keyed Poisson source generator G, and secret key k
while n < N do
  h ← w1:n; ℓ ← min{L, N − n}
  C0 ← {h}; ν(h) ← B    // root context; all B homogeneous drafts start here
  for s = 1 to ℓ do
    Cs ← ∅
    for c ∈ Cs−1 do
      Π(c) ← G(k, c)    // context-indexed keyed source shared by draft and target at context c
      for i = 1 to ν(c) do
        ˜w(c, i) ← MPFR(Q(·|c), Π(c), i)
        D(c) ← {˜w(c, 1), . . . , ˜w(c, ν(c))}    // distinct next-token proposals from context c
        for u ∈ D(c) do
          ν(c ∥ u) ← |{i ∈ {1, . . . , ν(c)} : ˜w(c, i) = u}|
              // how many drafts move to child context c∥u
          Cs ← Cs ∪ {c ∥ u}
  for c ∈ C0 ∪ · · · ∪ Cℓ−1 do    // compute target-side winner at every internal context
    y(c) ← MPFR(P(·|c), Π(c), 1)    // target-side mapped-Poisson winner at context c
  c⋆ ← h; accepted ← true    // start following the unique realized target path from the root
  for s = 1 to ℓ do
    as ← 1{y(c⋆) ∈ D(c⋆)}    // accept if the target winner is among the drafts at the current context
    wn+1 ← y(c⋆); n ← n + 1    // emit the target-side token, not a draft token
    if as = 0 :
      accepted ← false and break    // first rejection ends the speculative block
    if n = N :
      break
    c⋆ ← c⋆ ∥ y(c⋆)    // move to the next realized context
  if accepted and n < N :    // if all ℓ steps were accepted, emit one extra target token
    Π⋆ ← G(k, c⋆)
    wn+1 ← MPFR(P(·|c⋆), Π⋆, 1)
    n ← n + 1    // bonus token
```
