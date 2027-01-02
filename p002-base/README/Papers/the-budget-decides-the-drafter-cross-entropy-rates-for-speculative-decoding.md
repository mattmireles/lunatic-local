# The Budget Decides the Drafter: Cross-Entropy Rates for Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Taiheng Pan
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-03
> - **Identifier:** arXiv:2612.04869v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.04869v1)
> - **Ingest source:** `README/Papers/pdfs/the-budget-decides-the-drafter-cross-entropy-rates-for-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2612.04869v1))
> - **Source SHA-256:** `1970842785a55d34ad1ab1794e19126d70a91f2e4e06f7bcb333d37de2737b10`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2612.04869v1) — Target and draft rows, Appendices A–F (including equations 12–103) and the accepted-length and distillation estimators in Appendix G; HTML SHA-256 `8fcde7bbe236b43fe2d91f134ebb5a36afe7bb30face0c6e8882f9458d316fed`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Adapting Tree-Structured Speculative Decoding to DeepSeek-V4 for Efficient Inference](./adapting-tree-structured-speculative-decoding-to-deepseek-v4-for-efficient-inference.md) — Charge each extra branch to a fixed proposal and verification budget.
- [PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters](./pastree-pairwise-scored-tree-based-speculative-decoding-for-block-parallel-drafters.md) — Charge each extra branch to a fixed proposal and verification budget.

---

# The Budget Decides the Drafter: Cross-Entropy Rates for Speculative Decoding

Taiheng Pan<sup>1</sup>

> 1The University of Melbourne, Australia. Correspondence to: Taiheng Pan _<_ taiheng.pan@student.unimelb.edu.au _>_ .

_Preprint. December 4, 2026._

## Abstract

Speculative decoding lets a small drafter propose tokens that a large target model verifies without changing its output distribution. Serving systems run one drafter at budgets from three-token chains to trees of hundreds of nodes, yet drafters are trained and compared with a single number. We show that the right number depends on the budget. A single draft token is accepted with a probability set by total variation, whereas a tree of _B_ draft nodes holding the drafter’s most likely prefixes accepts about log _B/CT_ ( _q_ ) tokens, with _CT_ ( _q_ ) the drafter’s cross-entropy on the target’s text. We prove this rate for dependent text. The budget also picks the protocol, with sampled chains at small budgets and trees at large ones, and the protocol sets how sharp the drafter should be. We set a drafter’s sharpness by raising its probabilities to a power. Across thirteen drafters in three families, the best sharpness is higher for eight-token chains than for 256-node trees. With every choice fixed before testing, a sharpness calibrated for a 256-node tree costs under 1% more target calls on an eight-node tree than recalibrating, but 3% to 7% more on an eight-token sampled chain. On three larger Qwen3 and Gemma drafters, sharpness chosen from ten calibration responses cuts the tree’s target calls on held-out responses by 10% to 14% over the untempered drafter. In vLLM with a Llama-3.2-1B draft model at temperature 1.5, sampled drafting runs 1.94 times faster than autoregressive decoding and default greedy drafting runs slower. Drafters should therefore be evaluated at their serving budget and tuned for its protocol.

## 1. Introduction

Speculative decoding (Leviathan et al., 2023; Chen et al., 2023) lets a cheap drafter guess the next tokens of a large target model. The target checks all guesses in one forward pass and keeps the longest prefix it agrees with, and a rejection step makes the output distribution exactly the target’s. Each target call can then emit several tokens, although wall-clock gains also depend on drafting and verification costs. In vLLM (Kwon et al., 2023) with a Llama-3.2-1B draft model at decoding temperature 1.5, however, the default greedy drafting runs slower than decoding without a drafter, while sampled drafting from the same drafter runs 1.94 times faster. The drafter and its budget of three tokens are the same in both runs, and only the way the draft tokens are chosen differs. Greedy drafting is the limit of the tempered drafters below as _β_ grows without bound, so this gap is already a question of how sharp the drafter should be. 

Drafters are used in two regimes. Serving engines such as vLLM draft a short chain of three to five tokens. Methods such as EAGLE-2 (Li et al., 2024b) and Sequoia (Chen et al., 2024) grow a tree of dozens to hundreds of nodes and let the target pick a path through it. Yet a drafter is usually trained with one loss, judged by one number and run as trained. The loss is typically cross-entropy against the target, and the number is typically the acceptance rate of a single token. We show that the right number depends on the budget. In practice the budget also picks the protocol, with short sampled chains at small budgets and trees at large ones, and the protocol in turn sets how sharp the drafter should be. 

We temper a drafter by raising its next-token probabilities to a power _β_ and renormalizing, so a larger _β_ gives a sharper drafter. For each drafter we count the target calls needed to regenerate the same complete responses with a sampled chain of eight tokens and with a 256-node tree. In all thirteen drafters of three model families the chain’s best _β_ on our grid is higher than the tree’s. A chain and a large tree differ in both protocol and budget, so we also compare them at the same eight nodes, with every choice and criterion fixed before testing. Reusing the large tree’s _β_ on an eight-node tree then costs under 1% more target calls than choosing _β_ for the small tree, while reusing it on a sampled chain of eight costs 3.4% to 6.5% more than the chain’s own choice at _T_ = 1 and 7.9% to 16.4% more at _T_ = 0.6. Ten calibration responses suffice to choose _β_ for both protocols without building a tree, and on the larger Qwen3 and Gemma drafters the chosen _β_ cuts the target calls of 256-node trees by 10% to 14%. 

Matching the drafter to its protocol also changes how distillation objectives compare. Without tempering, the forward-KL drafter needs 11% fewer target calls than the total-variation drafter on Qwen3 trees and 3% more on sampled chains. Once each drafter is tempered for its protocol, the tree gap falls to 3% and the chain gap reverses to under 1%. On Llama both tempered differences are under 1%. 

Two results explain these findings. The first is an identity for trees that holds at every budget: the target accepts tokens until the draft cost _−_ log _q_ of its own text first reaches the largest draft cost in the tree (Figure 2). For a tree of the _B_ prefixes that the drafter finds most likely, this threshold grows like log _B_ . The tree then accepts about log _B/CT_ ( _q_ ) tokens, with _CT_ ( _q_ ) the average of _−_ log _q_ over text sampled from the target at temperature _T_ . Forward-KL distillation minimizes this quantity. For memoryless text the rate follows from results on Tunstall codes applied to a mismatched source (Fabris et al., 1996), and we prove it when each token depends on earlier ones. Lists of independently sampled drafts reach the same rate under a tail condition (Theorem 2). In a model with a fresh target row at every prefix, recursive rejection sampling already reaches the best rate among token-by-token verifiers (Theorem 7 in Appendix B). 

The second result concerns tempering. A single sampled draft token is accepted with probability 1 _−_ E TV( _pT , q_ ), and total variation can rank drafters opposite to cross-entropy. In the exact example of Figure 1 only the budget changes, and the better tree drafter switches at _B_ = 12. A solvable model shows how the two protocols pull the sharpness apart. A sampled chain of any length is best when the drafter matches the median of the target’s next-token probability, and a tree of any budget is best at its mean. Either protocol can prefer the sharper drafter in this model, and all thirteen real drafters show the chain preferring it. 

**Contributions.** (i) A first-passage identity for trees at every budget, the cross-entropy rate for dependent text, sampled lists and consecutive rounds, and a median and mean model for tempering (Sections 3 and 4). (ii) The different sharpness that one drafter needs on a sampled chain and on a _q_ -priority tree in three model families, a test with every choice fixed in advance that attributes it to the protocol at a matched number of nodes, and a choice of the sharpness of new drafters from ten responses made before testing (Sections 5.2 to 5.4). (iii) A remeasurement of distillation objectives after tempering, a check of the consecutive-rounds identity on complete responses, and serving speed in vLLM and SGLang (Sections 5.5 to 5.7). 

## 2. Setup

Let the target row $p(\cdot\mid h)$ and the draft row $q(\cdot\mid h)$ be the target’s and the drafter’s next-token distributions after a prefix $h$, both at decoding temperature $T$, over a vocabulary $\mathcal{V}$ of size $V$. For a draft prefix $h=x_{1:d}$ write $p(h)=\prod_{t\leq d}p(x_{t}\mid x_{<t})$ and $q(h)=\prod_{t\leq d}q(x_{t}\mid x_{<t})$. A round of speculative decoding drafts a set of prefixes, calls the target once on all of them, and emits the accepted draft tokens followed by one token from the target.

**Definition 1** (Lossless rounds and accepted length) **.** A round is lossless if, averaged over the drafting and verification randomness, the emitted text is distributed as the target’s own continuation. Its accepted length _X_ is the number of accepted draft tokens, excluding the final target token, and _A_ ( _B_ ) = E _X_ for a budget of _B_ draft nodes. 

**Protocols.** We study three protocols (Figure 1, left). A _chain_ drafts _k_ tokens one after another, either by sampling from _q_ or by taking arg max _q_ . A _q-priority tree TB_ ( _q_ ) keeps the _B_ non-root prefixes with the largest draft probability _q_ ( _h_ ). It is the global form of the dynamic trees of EAGLE-2. The target samples a continuation and accepts its longest prefix inside the tree, so a tree _T_ accepts on average its coverage

$$A(T)=\sum_{h\in T} p(h).\tag{1}$$



A _sampled list_ draws _K_ independent paths of length _D_ from _q_ and verifies them token by token with recursive rejection sampling (Miao et al., 2024; Sun et al., 2023). This verifier tries the candidates in turn against the remaining target mass and keeps the paths that agree with the accepted token. Its budget counts unmerged nodes, _KD ≤ B_ . 

**Sharpness and what we count.** A tempered drafter _qβ_ ( _· | h_ ) _∝ q_ ( _· | h_ )<sup>_β_</sup> is sharper than _q_ when _β >_ 1 and flatter when _β <_ 1. The exponent _β_ is an inverse temperature, and we call it the drafter’s sharpness. The word temperature always means the decoding temperature _T_ . At a fixed root we measure the coverage (1). Over complete responses we count the target calls needed to generate the same text (Section 5). 

**The two kinds of criteria.** The large-budget quantity is the drafter’s cross-entropy rate along the target’s own text,

$$\frac{1}{n}\sum_{t=1}^n -\log q(Y_t\mid Y_{<t}) \xrightarrow{\text{P}} C_T(q),\quad Y\sim p_T.\tag{2}$$



Its finite-depth averages equal the target’s entropy plus the KL divergence from target to drafter. The first term does not depend on the drafter, so _CT_ ( _q_ ) ranks drafters as the forward-KL distillation loss on target samples does. The single-token quantities are 

$$\alpha_{\mathrm{rand}}(q)=\mathbb{E}\sum_x \min\{p(x),q(x)\}=1-\mathbb{E}\,\mathrm{TV}(p,q),$$
$$\alpha_{\mathrm{det}}(q)=\mathbb{E}_p\,p\Big(\arg\max_x q(x)\Big).\tag{3}$$



for one sampled and one greedy draft token (Leviathan et al., 2023). A sampled token succeeds when the two distributions overlap, and a greedy token succeeds when the target likes the drafter’s favorite. 

_Figure 1._ **The budget decides the drafter.** Left: three ways to spend _B_ = 6 draft nodes after “The cat”. The _q_ -priority tree keeps the six prefixes with the largest draft probability _q_ ( _h_ ), written inside each kept box, and the sampled list of _K_ = 2 paths of length _D_ = 3 pays twice for its repeated first token. On the target’s continuation “sat on the floor” each protocol accepts three tokens, and in the tree “floor” falls below the budget cut. Middle: accepted tokens of _q_ -priority trees for the two drafters of Proposition 4. Drafter A wins at small budgets. Drafter B has the lower cross-entropy and first wins at _B_ = 12 and is better for all sufficiently large budgets. Right: the best speedup over all budgets when each node costs _γ_ target calls. The preferred drafter switches at _γ_<sup>_∗_</sup> = 29 _/_ 652.

## 3. First passage and the cross-entropy rate

A _q_ -priority tree keeps the _B_ prefixes that the drafter finds most likely. Write _Sn_ = _−_ log _q_ ( _Y_ 1: _n_ ) for the draft cost of the first _n_ target tokens and _θB_ for the largest draft cost of a prefix in the tree, its threshold. The tree contains every prefix of draft cost below _θB_ , none above it, and some of those at equality, with ancestors chosen before descendants. Let _T≥_ ( _t_ ) and _T>_ ( _t_ ) be the first _n ≥_ 1 with _Sn ≥ t_ and with _Sn > t_ , and let _bB_ be the target probability of the tree’s prefixes of draft cost exactly _θB_ . 

**Theorem 1** (First passage at every budget) **.** _(i) For every target, every drafter and every B ≥_ 1 _, a q-priority tree with B prefixes of positive draft probability satisfies A_ det( _B_ ; _q_ ) = E _T≥_ ( _θB_ ) _−_ 1 + _bB and_

$$E\,T_{\ge}(\theta_B)-1 \le A_{\mathrm{det}}(B;q) \le E\,T_{>}(\theta_B)-1.\tag{4}$$



_The two sides are equal if and only if the target almost surely visits no prefix of draft cost exactly θB. (ii) Suppose the target row p and the drafter row r do not change with the prefix, on a finite vocabulary of V ≥_ 2 _tokens with r >_ 0 _. Let ℓ_ = _−_ log _r_ ( _Y_ ) _with Y ∼ p, C_ = E _ℓ and m_ 2 = E _ℓ_<sup>2</sup> _. Then for every B ≥_ 1

$$\frac{\theta_B}{C}\le A_{\mathrm{det}}(B)+1 \le \frac{\theta_B}{C}+\frac{m_2}{C^2}.\tag{5}$$



_and_ log[ _B_ (1 _− r_ max)] _≤ θB ≤_ log[( _V −_ 1) _B_ + 1] _. (iii) Suppose in addition that neither the law of ℓ nor the law of −_ log _r_ ( _X_ ) _with X ∼ r is supported in d_ Z _for some d >_ 0 _. Then as B →∞_

$$A_{\mathrm{det}}(B)=\frac{\log B+\log H(r)+\rho}{C}-1+o(1),\tag{6}$$



In part (ii) _C_ = _CT_ ( _q_ ), and we write _C_ for _CT_ ( _q_ ) from here on. In the setting of (iii) the threshold is log( _B H_ ( _r_ ))+ _o_ (1) and the draft cost at exit exceeds it by _ρ_ on average, more so when a few tokens carry most of the draft cost. The identity in (i) needs no independence and no probability floor. Parts (ii) and (iii) apply Lorden’s inequality (Lorden, 1970) and renewal theory to it (Appendix F). 

**Assumption 1.** (i) The vocabulary is finite and _q_ ( _x | h_ ) _≥ ε >_ 0 for every prefix _h_ and token _x_ . (ii) The limit (2) holds in probability with a constant _C >_ 0. 

Condition (i) is a uniform floor over all prefixes, and Appendix F.11 weakens it for trees. Condition (ii) allows dependence across positions. 

**Theorem 2** (Cross-entropy rate) **.** _Under Assumption 1, the q-priority tree satisfies_

$$A_{\mathrm{det}}(B;q)=\frac{\log B}{C}+o(\log B).\tag{7}$$



_Suppose in addition that the list verifier never reads unread suffixes or future rows, that the surviving candidate heads are conditionally i.i.d. given the current row, and that K and D are fixed before sampling and charged for KD unmerged nodes (Appendix C.2). If_ (R) _the expected number of further tokens accepted with a single remaining candidate is bounded uniformly over legal reachable histories, the sampled list with the best K and D satisfies_

$$A_{\mathrm{list}}(B;q):=\max_{KD\le B} E\min(L_K,D)=\frac{\log B}{C}+o(\log B).\tag{8}$$





_In words:_ to first order the drafter enters only through its cross-entropy on the target’s own text. For fixed memoryless rows the tree part also follows from the analysis of Tunstall codes designed for one source and applied to another (Fabris et al., 1996). In the finite Markov model of Appendix C.6 lists and trees share the first-order term and separate at order log log _B/C_ . 

For trees the threshold is within a constant of log _B_ under the floor, so by (4) and (2) the target leaves after about log _B/C_ tokens (Appendices C.1 and C.3). 

Condition (R) is needed, since for _q_ = _p_ a single chain accepts all _B_ tokens (Appendices D.5 and C.4). 

**Token-by-token verification.** The list rate is also an upper bound in a fresh-row model. When every prefix draws a fresh target row and the drafter differs from it on average, recursive rejection sampling reaches the best rate among verifiers that decide each token without reading ahead and keep only the agreeing drafts (Theorem 7 in Appendix B). Each accepted token cuts the surviving drafts by the drafter’s probability of that token. Block verification (Sun et al., 2025) reads ahead along a path and lies outside this class. 

**Corollary 3** (Consecutive rounds) **.** _Decode M nonempty responses with N tokens in total, growing a q-priority tree of B nodes from the full prefix at the start of every round. Let RB be the number of rounds, one target call each, and S the total draft cost −_ log _q of the responses. (i) For every budget, N/RB_ = ( _S/RB_ ) _/_ ( _S/N_ ) _. (ii) Under Assumption 1(i), if B →∞, M_ log _B/N →_ 0 _and S/N → C_ pool _>_ 0 _, then N/_ ( _RB_ log _B_ ) _→_ 1 _/C_ pool _._ 




_Figure 2._ **The tree exits at the first passage over** _θB_ **.** Each token of the target’s text after “The cat” in Figure 1 adds its draft cost _−_ log _q_ , and each box sits at the running total _Sn_ . The _q_ -priority tree with _B_ = 6 contains every prefix of cost below _θB_ = 1.90. Its other three prefixes lie off the target’s path and are not drawn. The total stays below _θB_ for sat, on and the, and floor lifts it to 2.29. The tree accepts _T≥_ ( _θB_ ) _−_ 1 = 3 tokens, as in Theorem 1(i). As _B_ grows, _θB_ grows like log _B_ and each target token adds _CT_ ( _q_ ) on average, so the tree accepts about log _B/CT_ ( _q_ ) tokens. 

Over consecutive rounds the output per target call is the mean draft cost of a round divided by the pooled cross-entropy _C_ pool = _S/N_ , and each full round costs log _B_ nats up to a bounded error (Appendix D.4). At practical budgets such as _B_ = 256 the identity (i) is exact, and Section 5.6 uses it on replays. 

## 4. Budget-dependent rankings

**Proposition 4** (Opposite rankings) **.** _Let the target emit_ = = _i.i.d. tokens from p_ (0.5 _,_ 0.3 _,_ 0.2) _, and let qA_ (0.6 _,_ 0.39 _,_ 0.01) _and qB_ = (0.29 _,_ 0.4 _,_ 0.31) _. Then α_ rand( _qA_ ) = 0.81 _>_ 0.79 = _α_ rand( _qB_ ) _and α_ det( _qA_ ) = 0.50 _>_ 0.30 = _α_ det( _qB_ ) _, while C_ ( _qA_ ) = 1.459 _>_ 1.128 = _C_ ( _qB_ ) _. Hence qB wins at all large budgets in both protocols of Theorem 2. For q-priority trees the first reversal is at B_ = 12 _, with A_ det = 759 _/_ 400 _against_ 2 _._ Drafter A puts almost no mass on the third token. This costs little in total variation and much more in cross-entropy, because a deep tree must eventually follow the target into its less likely tokens. Since _q_ = _p_ is best at every budget, such reversals occur among imperfect drafters, and every practical drafter is imperfect. For a fixed protocol and budget the exact training objective can be written down. For a chain of length _k_ with sampled drafting it is

$$J_k(q)=\sum_{d=1}^k \mathbb{E}_{Y\sim p}\prod_{t=1}^d \min\left\{1,\frac{q(Y_t\mid Y_{<t})}{p(Y_t\mid Y_{<t})}\right\},\tag{9}$$



the expected number of accepted tokens. It has an unbiased estimator from target paths, and for a smooth finite-dimensional drafter family it is differentiable almost everywhere (Appendix C.8). 

**Tempering.** The tempered drafters _qβ_ of Section 2 are the simplest family that lets the two criteria disagree. The cross-entropy of _qβ_ is convex in _β_ , and its minimizer _β_ 0 matches one moment of the target. The single-token optimum satisfies a different, quantile-type condition, and either optimum can be the larger one (Appendix C.9). A solvable model shows how a chain and a tree pull the sharpness apart. 

**Proposition 5** (Median and mean) **.** _Let the alphabet be {_ 1 _,_ 0 _}, let the target row at every prefix be_ ( _Uh,_ 1 _− Uh_ ) _with Uh an independent copy of a random variable U on_ [0 _,_ 1] _, and let m_ = E _U . Let the drafter use the row_ ( _x,_ 1 _−x_ ) _at every prefix. A sampled chain of any length k ≥_ 1 _has the largest expected accepted length exactly when x is a median of U . A q-priority tree of any budget B ≥_ 1 _with x_ = _m has the largest expected accepted length among all ancestor-closed trees of B nodes._ 

In this model the chain optimum does not depend on the chain length, and the tree optimum is at the mean for every finite budget. At small budgets other values of _x_ can be optimal for the tree as well. With _U ∈{_ 0.6 _,_ 0.9 _}_ and Pr( _U_ = 0.9) = 3 _/_ 5 the median 0.9 is optimal for trees with _B ≤_ 6 and for no _B_ from 7 to 256, while the mean is 0.78. Swapping the two probabilities puts the median 0.6 below the mean 0.72, so either protocol can prefer the sharper drafter (Appendix C.10). Section 5.2 tests the order on real drafters. 

**From budgets to deployment.** Measure the time of a round in target calls as 1 + _γB_ + _δD_ ( _B_ ), where _γ_ is the marginal cost of a node, _δ_ the cost of a serial drafter step and _D_ ( _B_ ) the number of such steps. The speedup over autoregressive decoding is

$$S(B)=\frac{1+A(B)}{1+\gamma B+\delta D(B)},\qquad S(0)=1.\tag{10}$$



**Corollary 6** (Deployment) **.** _Let δ_ = 0 _and A_ ( _B_ ) = log _B/C_ + _o_ (log _B_ ) _. As γ →_ 0 _,_

$$\max_B S(B)=(1+o(1))\frac{\log(1/\gamma)}{C},\qquad \frac{\log B^*}{\log(1/\gamma)}\to 1.\tag{11}$$



_For a fixed feasible set and gain curve with B/_ (1 + _δD_ ( _B_ )) _nondecreasing, the smallest and largest optimal budgets are nonincreasing in γ._ 

In this latency model cheap verification calls for large trees and a drafter with low cross-entropy, and expensive verification calls for short drafts. For the drafters of Proposition 4 an exact rational computation places a deployment reversal at _γ_<sup>_∗_</sup> = 29 _/_ 652: both reach a speedup of 1.956, with 7 and 12 nodes (Figure 1, right). 

## 5. Experiments

### 5.1. Setup and two ways to count

We use three target and drafter families: Qwen3-8B with Qwen3-0.6B (Qwen Team, 2025), Llama-3.1-8B-Instruct with Llama-3.2-1B-Instruct (Grattafiori et al., 2024), and Gemma-3-12B with Gemma-3-1B and Gemma-3-270M (Gemma Team, 2025). Prompts come from GSM8K (Cobbe et al., 2021) and Alpaca (Taori et al., 2023). The target samples one response per prompt at _T_ = 1 (and at _T_ = 0.6 for one test in Section 5.4), and every drafter is scored on the same text. Thirteen drafters have tree replays. Eight are development drafters: the original, forward-KL and total-variation drafters of Qwen3 and Llama and the two original Gemma drafters. Five are new drafters with the sharpness chosen before testing (Section 5.3). Three of them are larger Qwen3 and Gemma drafters, Qwen3-1.7B, Qwen3-4B and Gemma-3-4B, and the other two are Llama-3.2-3B and a reverse-KL Llama drafter. A tempered drafter _qβ_ scales the drafter’s output logits by _β_ , so verification stays exact. Each round of decoding makes one target call, and we report the target calls needed to generate the same complete responses. This count differs from the mean accepted length at fixed positions, because a round starts wherever the previous round stopped (Table 3). 

Chains are scored by their exact expected number of target calls, computed by dynamic programming over round starts. Trees are replayed round by round, each round growing a 256-node _qβ_ -priority tree from the current prefix. Development and new drafters are evaluated on two disjoint sets of 100 held-out responses (Appendix G). 

### 5.2. Chains prefer a sharper drafter than trees

Section 4 allows either order of the two best values of _β_ , and we test the order on real drafters. On all eight development drafters the chain’s best _β_ is higher than the tree’s, and the order holds in all 20000 resamples of responses (Figure 3 and Table 5). Chains of three, five and eight tokens choose the same _β_ , as the chain optimum does for every length in the model of Proposition 5. The best _β_ itself lies on either side of one. The original Qwen3 drafter is best sharpened to _β_ = 1.75 on chains and flattened to 0.8 on trees, while Gemma-3-1B is best untempered on chains and flattened to 0.5 on trees. 

At its tree optimum the original Qwen3 drafter needs 12.9% fewer target calls on trees than at _β_ = 1.5 near its chain optimum. At its chain optimum it needs 11.2% fewer target calls on chains than at 0.8. The five new drafters with tree replays follow the same order, so the order holds for all thirteen drafters. It never reverses in the resamples, and for Llama-3.2-3B the two optima coincide at _β_ = 1 in 2% of them. 




_Figure 3._ **Chains and trees prefer a different sharpness of the same drafter.** Total target calls over 100 held-out responses for the original drafter of each family, relative to the best _β_ of each protocol, marked by an open circle. Top: sampled chains of eight tokens. Bottom: 256-node _q_ -priority trees, replayed round by round. 

### 5.3. Ten responses choose the sharpness of new drafters

For eight new drafters we chose _β_ for both protocols from ten calibration responses each. For chains we minimized the expected target calls of the calibration text over the grid. For trees we used two rules that build no tree, the cross-entropy minimizer and its refinement from the second-order term of Theorem 1(iii). All choices were fixed before any tempered tree was replayed on these drafters. On all eight drafters the chain choice needs the fewest target calls on 100 held-out responses, and it saves 0.2% to 2.3% against the fixed setting _β_ = 1.2 (Table 7). 

Five of the eight drafters received tempered tree replays (Figure 9 and Table 8). On the larger Qwen3 and Gemma drafters both tree rules choose 0.6, and the tree at 0.6 needs 10.4% to 13.8% fewer target calls than the untempered drafter. It also needs 4.1% to 10.4% fewer than at the chain’s choice, while the chain needs 3.3% to 3.9% fewer at its own choice than at 0.6. On the two Llama drafters the chain choice is _β_ = 1, and their trees save up to 3.7% against it. Most of the gain comes from tempering the tree at all, and a separate _β_ for each protocol adds a further 0.2% to 4.0% of the combined target calls over the best shared _β_ in a post hoc comparison of the thirteen drafters (Appendix G). We chose this cross comparison after seeing the chain results (Appendix G). 

### 5.4. The protocol sets the sharpness at a matched budget

The comparison of Section 5.2 changes the protocol and the budget together. In deployment they move together: small budgets go to sampled chains and large ones to trees, and in SGLang the fastest draft shrinks from a tree to a chain as the load grows (Section 5.7). To separate them we ask whether a sharpness calibrated for a 256-node tree carries over to eight draft nodes, spent either on a tree or on a sampled chain. For the original Qwen3 and Llama drafters at _T_ = 1 we chose every _β_ on an eleven-point grid from 0.5 to 1.75 by full replay on 30 calibration responses, fixed the choices and the criteria, and then counted target calls on 100 held-out responses (Appendix G). 

On an eight-node tree the large tree’s _β_ needs 0.26% more target calls than the best _β_ on the grid for Qwen3 and no more for Llama (Figure 4). The one-sided 95% upper bounds are 0.68% and 0.30%, and they account for picking the best grid point. On an eight-token sampled chain the same _β_ needs 6.51% and 3.36% more target calls than the chain’s own calibrated _β_ , or 4.94% [4.30 _,_ 5.58] on average. A separate _β_ for each tree budget saves nothing over one shared _β_ , _−_ 0.07% on average, and neither family shows a crossover. On these drafters the best sharpness follows the protocol and not the size of the tree. The budget changes how much a wrong sharpness costs: on the Qwen3 test responses, _β_ = 1.5 needs 3.5% more target calls than _β_ = 1 on the eight-node tree and 12.3% more on the 256-node tree (Table 10). 

We repeated the test at the decoding temperature of the SGLang experiments, _T_ = 0.6, with new target responses and every _β_ chosen again on the responses to the same 30 calibration prompts. The sharpness chosen for a 256-node tree costs at most 0.7% more target calls on an eight-node tree than the best _β_ there (Figure 4). On an eight-token sampled chain it costs 16.4% more for Qwen3 and 7.9% more for Llama than the chain’s own choice, against 6.5% and 3.4% at _T_ = 1. For Qwen3 both trees choose the lowest value of the grid, so its best tree sharpness may lie below 0.5. Lowering the temperature leaves the chain’s best _β_ at 1.5 and 1.1, while the best _β_ of the 256-node tree drops from 0.9 to 0.5 for Qwen3 and to 0.6 for Llama. In all four cases the large tree prefers a drafter temperature _T/β_ between 1.0 and 1.2 (Appendix G).

_Figure 4._ **Reusing a sharpness calibrated for a** 256 **-node tree.** Extra target calls on 100 held-out responses when the large tree’s _β_ is reused with eight draft nodes, for the original Qwen3 and Llama drafters at two decoding temperatures. Left: on an eight-node tree, against the best _β_ on the grid, with one-sided 95% upper bounds in parentheses. Right: on an eight-token sampled chain, against the chain’s own calibrated _β_ , with 95% intervals. Labels give _β_ 256 / _β_ chain. All choices were fixed before testing.<sup>_†_</sup> For Qwen3 at _T_ = 0.6 both trees choose 0.5, the lowest value of the grid, so the two choices coincide at its edge.

_Figure 5._ **Tempering removes most of the gap between distillation objectives.** Total target calls relative to the original drafter at _β_ = 1, untempered (open) and at the best _β_ for the protocol (filled, _β_ written). Chains: 400 held-out responses. Trees: 100 held-out responses, with _β_ chosen on the same responses. When the untempered and tempered points coincide, only the filled point is shown.

### 5.5. Tempering removes most of the gap between distillation objectives

We distill Qwen3-0.6B and Llama-3.2-1B on responses of their targets with four objectives: forward KL, total variation, reverse KL and the chain objective _J_ 5 of (9). At _β_ = 1 the objectives rank differently on chains and on trees. On 329 shared Qwen3 roots with eight draft nodes, the interaction between protocol and objective is +0.230 [+0.156 _,_ +0.308] accepted tokens, with total variation ahead of forward KL on a sampled chain and behind it on a tree (Appendix G). 

Over complete responses at _β_ = 1 the split persists. On chains total variation needs 2.88% [2.49 _,_ 3.26] fewer target calls than forward KL on Qwen3 and 2.24% [2.03 _,_ 2.44] fewer on Llama, over 400 held-out responses. On trees forward KL needs 11.33% [9.96 _,_ 12.75] fewer target calls than total variation on Qwen3 and 3.18% [2.36 _,_ 4.12] fewer on Llama, over 100 held-out responses. 

Tempering each drafter for its protocol changes these comparisons (Figure 5). On chains the selected values of _β_ are 1.5 for forward KL and 1.1 for total variation on Qwen3, and 1.2 and 1 on Llama. Forward KL then needs 0.77% [0.44 _,_ 1.10] fewer target calls than total variation on Qwen3, while total variation still needs 0.63% [0.37 _,_ 0.91] fewer on Llama. On trees the best values are 0.8 for forward KL and 0.6 for total variation on Qwen3, and 1 and 0.8 on Llama. The forward-KL lead then falls to 2.89% [2.05 _,_ 3.74] on Qwen3 and 0.53% [ _−_ 0.15 _,_ 1.24] on Llama. Most of the gap between untempered objectives comes from comparing drafters that sit at different distances from their own best _β_ . 

### 5.6. Pooled cross-entropy orders drafters over complete responses

Theorem 2 describes one tree grown at a fixed root, while decoding grows a new tree after every round, and over complete responses the output per target call factors exactly as _N/R_ = ( _S/R_ ) _/_ ( _S/N_ ) (Corollary 3). Across the 45 tree configurations of the three families on the development responses, the order by output per call agrees with the order by pooled cross-entropy in 283 of 318 pairs within a family. 

At fixed roots the order differs. At 329 matched Qwen3 roots the original drafter’s trees rank last of five, although its pooled cross-entropy ranks second (Table 1). Over complete responses it moves to second, and the order of the five drafters is consistent with the pooled cross-entropy, with two adjacent pairs not separated (Table 4). Drafting difficulty persists along a response, and at these roots real trees accept about twice the first-order value log _B/C_ (Proposition 8(iii) in Appendix B). The identity of Theorem 1(i) accounts for this gap: from the drafter’s own threshold and sampled target text it misses the exact coverage at _B_ = 256 by 0.05 tokens on average. A rule from the second-order term of Theorem 1(iii) also chooses the tree’s sharpness with lower regret than the cross-entropy rule (Appendix G). 

### 5.7. Serving favors sampled drafting and short drafts under load

With separate draft models in vLLM, sampled drafting emits more tokens per round than greedy drafting at every decoding temperature, and at _T_ = 1.5 the Llama-3.2-1B draft model beats autoregressive decoding only with sampled drafting (Appendix G). With EAGLE-3 heads (Li et al., 2025) in SGLang the fastest draft shrinks as the batch grows, as Corollary 6 predicts when each node costs more. At batch 8 the 8-node tree is fastest in all twelve combinations of family, head and temperature, and at batch 32 the three-token chain is fastest in all twelve (Table 16). 

## 6. Related work

**Verification.** Speculative sampling (Leviathan et al., 2023; Chen et al., 2023) accepts one sampled token with probability 1 _−_ TV. Multi-draft verification was cast as optimal transport by SpecTr (Sun et al., 2023; Khisti et al., 2025; Hu et al., 2025), and block verification (Sun et al., 2025) reads ahead along a chain. Tree methods include SpecInfer (Miao et al., 2024), Sequoia (Chen et al., 2024) and the EAGLE family (Li et al., 2024a;b; 2025). EAGLE-2 builds its tree layer by layer, and our rate carries over when each layer keeps at least _B_ nodes (Appendix C.14). Yan et al. (2025) fit how the best number of verified paths falls with the batch size, as Corollary 6 predicts. 

**Limits.** Tunstall codes designed for one memoryless source and applied to another lose the KL divergence between the two in rate (Fabris et al., 1996), with bounds on the lengths of individual codewords. For matched sources renewal theory gives the second-order term of Tunstall parsing trees (Janson, 2012; Drmota et al., 2010). We add dependent text, sampled lists and an upper bound for token-by-token verification in a fresh-row model, and in (6) we separate the threshold correction set by the drafter from the overshoot set by the target text. Yin et al. (2024) bound the rejections of a chain through total variation. Pankratov & Alistarh (2026) model the token tree as a branching random walk. For acceptance probabilities i.i.d. across prefixes, a drafter that knows the target accepts log _B_ over the target’s entropy to first order, and other drafters at least log _B_ over a cross-entropy, with dependent text and sampled drafts left open. Theorem 2 gives the matching upper bound for the _q_ -priority tree, removes the independence assumption and covers sampled lists. The exponential races of Kobus & Gündüz (2025) reach a denominator near a KL divergence. They share randomness, so Theorem 7 in Appendix B does not cover them. Hu et al. (2026) bound exact path verifiers by the tree’s target coverage, and we use such a verifier for deterministic trees. 

**Training drafters.** DistillSpec (Zhou et al., 2024) distills drafters with several divergences and finds that the best one depends on task and decoding strategy. Our results give one reason: single-token and large-budget acceptance are different measures of a drafter. Hu et al. (2026) train tree drafters with a cross-entropy weighted by the target mass leaving the tree at each node. Zou et al. (2026) train drafters to maximize the acceptance of sampled draft paths. Samarin et al. (2026) train EAGLE-3 heads for single-token acceptance and get longer sampled chains than with forward KL. All three fix one protocol, while we ask how the objective should change with the budget and the protocol it is spent on. HedgeSpec (Liu et al., 2026) selects drafters online from verified trajectories, while we choose the sharpness by protocol. 

## 7. Conclusion

A single draft token is judged by total variation and a large tree by the drafter’s cross-entropy on the target’s text, and we proved the cross-entropy rate for dependent text, sampled lists and consecutive rounds. The budget therefore decides how a drafter should be measured, and in practice it also picks the protocol. The protocol then sets the sharpness. A sampled chain and a large tree prefer a different sharpness of the same drafter in all three families, and the difference remains at a matched budget of eight nodes. Tempering for the protocol removes most of the gap between distillation objectives. Each protocol’s sharpness can be chosen from ten calibration responses without building a tree: a chain takes the _β_ with the fewest expected target calls, and a tree the _β_ that minimizes the drafter’s cross-entropy or its second-order refinement. A smaller tree can keep this _β_ , but a chain needs its own. 

## AI Use Statement

We used a large language model assistant for writing and language polishing, and for retrieving and screening candidate related work (subsequently verified against the primary sources). All research decisions, experiments, and reported results are our own, and we take full responsibility for the content of this paper. 

## Impact Statement

This paper presents work whose goal is to advance the field of Machine Learning. There are many potential societal consequences of our work, none which we feel must be specifically highlighted here. 

## References

- Andrieu, C., Lee, A., and Vihola, M. Uniform ergodicity of the iterated conditional SMC and geometric ergodicity of particle Gibbs samplers. _Bernoulli_ , 24(2):842–872, 2018. 

- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_ , 2023. 

- Chen, Z., May, A., Svirschevski, R., Huang, Y., Ryabinin, M., Jia, Z., and Chen, B. Sequoia: Scalable, robust, and hardware-aware speculative decoding. In _Advances in Neural Information Processing Systems_ , 2024. 

- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_ , 2021. 

- Drmota, M., Reznik, Y. A., and Szpankowski, W. Tunstall code, Khodak variations, and random walks. _IEEE Transactions on Information Theory_ , 56(6):2928–2937, 2010. 

- Fabris, F., Sgarro, A., and Pauletti, R. Tunstall adaptive coding and miscoding. _IEEE Transactions on Information Theory_ , 42(6):2167–2180, 1996. 

- Gemma Team. Gemma 3 technical report. _arXiv preprint arXiv:2503.19786_ , 2025. 

- Grattafiori, A. et al. The Llama 3 herd of models. _arXiv preprint arXiv:2407.21783_ , 2024. 

- Hu, S., Ren, X., Lu, Z., and Zhou, P. Where draft trees lose target mass: Exit-guided speculative decoding. _arXiv preprint arXiv:2610.11750_ , 2026. 

- Hu, Z., Zheng, T., Viswanathan, V., Chen, Z., Rossi, R. A., Wu, Y., Manocha, D., and Huang, H. Towards optimal multi-draft speculative decoding. In _International Conference on Learning Representations_ , 2025. 

- Janson, S. Renewal theory in the analysis of tries and strings. _Theoretical Computer Science_ , 416:33–54, 2012. 

- Khisti, A., Ebrahimi, M. R., Dbouk, H., Behboodi, A., Memisevic, R., and Louizos, C. Multi-draft speculative sampling: Canonical decomposition and theoretical limits. In _International Conference on Learning Representations_ , 2025. 

- Kobus, S. and Gündüz, D. Speculative sampling via exponential races. In _Findings of the Association for Computational Linguistics: ACL 2025_ , 2025. 

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In _ACM Symposium on Operating Systems Principles_ , 2023. 

- Leviathan, Y., Kalman, M., and Matias, Y. Fast inference from transformers via speculative decoding. In _International Conference on Machine Learning_ , 2023. 

- Li, C. T. and El Gamal, A. Strong functional representation lemma and applications to coding theorems. _IEEE Transactions on Information Theory_ , 64(11):6967–6978, 2018. 

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE: Speculative sampling requires rethinking feature uncertainty. In _International Conference on Machine Learning_ , 2024a. 

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-2: Faster inference of language models with dynamic draft trees. In _Conference on Empirical Methods in Natural Language Processing_ , 2024b. 

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _Advances in Neural Information Processing Systems_ , 2025. 

- Liu, H., Huang, J., Jia, Z., Park, Y., and Wang, Y.-X. Not-a-bandit: Provably no-regret drafter selection in speculative decoding for LLMs. In _International Conference on Learning Representations_ , 2026. 

- Lorden, G. On excess over the boundary. _The Annals of Mathematical Statistics_ , 41(2):520–527, 1970. 

- Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Zhang, Z., Wong, R. Y. Y., Zhu, A., Yang, L., Shi, X., et al. SpecInfer: Accelerating large language model serving with tree-based speculative inference and verification. In _ACM International Conference on Architectural Support for Programming Languages and Operating Systems_ , 2024. 

- Pankratov, S. and Alistarh, D. Speculative decoding speed-of-light: Optimal lower bounds via branching random walks. In _Conference of the European Chapter of the Association for Computational Linguistics_ , pp. 6404–6418, 2026. 

- Qwen Team. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_ , 2025. 

- Samarin, A., Krutikov, S., Shevtsov, A., Skvortsov, S., Fisin, F., and Golubev, A. LK losses: Direct acceptance rate optimization for speculative decoding. In _International Conference on Machine Learning_ , 2026. 

- Sun, Z., Suresh, A. T., Ro, J. H., Beirami, A., Jain, H., and Yu, F. SpecTr: Fast speculative decoding via optimal transport. In _Advances in Neural Information Processing Systems_ , 2023. 

- Sun, Z., Mendlovic, U., Leviathan, Y., Aharoni, A., Ro, J. H., Beirami, A., and Suresh, A. T. Block verification accelerates speculative decoding. In _International Conference on Learning Representations_ , 2025. 

- Taori, R., Gulrajani, I., Zhang, T., Dubois, Y., Li, X., Guestrin, C., Liang, P., and Hashimoto, T. B. Stanford Alpaca: An instruction-following LLaMA model. https://github.com/tatsu-lab/stanford_alpaca, 2023. 

- Tunstall, B. P. _Synthesis of Noiseless Compression Codes_ . PhD thesis, Georgia Institute of Technology, 1967. 

- Yan, S., Zhu, M., Jiang, G.-q., Wang, J., Chen, J., Zhang, W., Liao, X., Cui, X., Zhang, C., Song, Z., and Zhu, R. Scaling laws for speculative decoding. _arXiv preprint arXiv:2505.07858_ , 2025. 

- Yin, M., Chen, M., Huang, K., and Wang, M. A theoretical perspective for speculative decoding algorithm. In _Advances in Neural Information Processing Systems_ , 2024. 

- Zhou, Y., Lyu, K., Rawat, A. S., Menon, A. K., Rostamizadeh, A., Kumar, S., Kagy, J.-F., and Agarwal, R. DistillSpec: Improving speculative decoding via knowledge distillation. In _International Conference on Learning Representations_ , 2024. 

- Zou, X., Li, J., Huang, J., and Zhou, P. Variational speculative decoding: Rethinking draft training from token likelihood to sequence acceptance. _arXiv preprint arXiv:2602.05774_ , 2026. 

## A. Notation

| Symbol | Meaning |
|---|---|
| $p=p_{T}(\cdot\mid h)$, $q=q(\cdot\mid h)$ | target and drafter next-token distributions at temperature $T$ |
| $p(h)$, $q(h)$ | probability of a prefix $h$ under the target and the drafter |
| $q_{\beta}\propto q^{\beta}$ | tempered drafter |
| $B$ | budget, the number of draft nodes ($KD$ unmerged nodes for lists) |
| $A(B)=\mathbb{E}X$ | expected accepted draft tokens per round, without the final target token |
| $\mathcal{T}_{B}(q)$ | $q$-priority tree, the $B$ prefixes with the largest $q(h)$, Section 2 |
| $C_{T}(q)$ | cross-entropy rate of the drafter on target samples, equation (2) |
| $\alpha_{\mathrm{rand}},\alpha_{\mathrm{det}}$ | single-token acceptance, equation (3) |
| $S_{n}=-\log q(Y_{1:n})$, $\theta_{B}$ | draft cost of the first $n$ target tokens, largest draft cost of a prefix in $\mathcal{T}_{B}(q)$ |
| $T_{\geq}(t)$, $T_{>}(t)$ | first $n\geq 1$ with $S_{n}\geq t$ and with $S_{n}>t$ |
| $\ell$, $m_{2}$, $\rho$, $H(r)$ | token cost $-\log r(Y)$, its second moment, $m_{2}/(2C)$, entropy of the drafter |
| $F_{B}=V+(V-1)B$ | frontier size of a tree with $B$ selected non-root prefixes and the root |
| $I$, $\Psi$, $H(m)$ | full-scheme, local and deterministic denominators, equation (49) |
| $d_{r}$ | average KL from target to drafter, $C-\mathbb{E}H(\mathbf{P})$ |
| $\gamma,\delta,D(B)$ | cost per node, cost per serial drafter step, number of serial steps |

**Recursive rejection sampling.**

With current target row $p_{1}=p$ and candidates $x_{1},\dots,x_{k}$ drawn from $q$, candidate $j$ is accepted with probability $\min\{1,p_{j}(x_{j})/q(x_{j})\}$. After a rejection the row is updated to

$$
p_{j+1}=\frac{(p_{j}-q)_{+}}{\|(p_{j}-q)_{+}\|_{1}}, \tag{12}
$$

and if all candidates fail the verifier samples from $p_{k+1}$. The output token has law $p$. On a candidate acceptance, the paths whose heads agree with the accepted token continue. If all candidates reject, the residual token is emitted and the round ends.

## B. Token-by-token verification and the first-order rate

**Theorem 7 (Token-by-token converse).**

Consider $K$ independent paths from $q$ in a model where each prefix receives a fresh row type, with q≥ε and a positive average mismatch. Let a verifier, at every reached state, (a) choose the output token without reading unread suffixes or future rows, (b) output the current target distribution after averaging over the current candidate heads and its own randomness, and (c) introduce no new candidates, keep only the paths that agree with the output and end the round after a correction. Then

$$
\mathbb{E}L_{K}\leq\frac{\log K}{C}+o(\log K), \tag{13}
$$

and recursive rejection sampling attains this bound.

In words: no verifier of this kind can make independently sampled drafts beat the cross-entropy rate, because every accepted token cuts the surviving drafts by the drafter’s probability of that token. The theorem leaves out verifiers that read ahead along a path, such as block verification (Sun et al., 2025), and these can be faster. With fresh target rows no lossless verifier exceeds $\log B/d_{r}$ to first order, where $d_{r}=C-\mathbb{E}H(\mathbf{P})$ is the average KL from target to drafter. A resampling construction (Andrieu et al., 2018) reaches this rate but may need serial target calls (Appendix C.12), and lookahead on the draft rows reaches it in some structured posteriors (Appendix C.13). Its best rate in general is open.

**Beyond the first-order rate.**

Three constructions isolate what the rate leaves open: competition from off-path branches, the state in which the target leaves the tree, and the weighting of responses.

**Proposition 8 (Three effects beyond the first-order rate).**

(i) For a point-mass target there are two drafters with identical records along the target path, down to every target and draft row on it, whose $q$-priority trees accept $8$ and $1$ tokens at $B=256$. (ii) Let a target emit tokens that follow the hidden chain $(1-a)I+a\mathbf{1}\pi^{\top}$ with π=(0.9,0.1), drafted by $r=(0.9,0.1)$. For $a=1$ and $a=0.1$ the one-step law and the rate $3.076\log B$ coincide, yet at $B=64$ the trees accept $10.78$ and $22.31$ tokens. (iii) Let each response ω satisfy $A_{\omega}(B)/\log B\to 1/C(\omega)$. If $\{A_{\omega}(B)/\log B\}$ is uniformly integrable over responses, then $A(B)/\log B\to\mathbb{E}[1/C(\omega)]\geq 1/\mathbb{E}[C(\omega)]$.

In part (i) the thresholds of Theorem 1(i) differ, $5.55$ and $0.95$ nats, because off-path branches compete for the budget. The records along the target path leave out only the threshold $\theta_{B}$, and the drafter computes it from its own tree without calling the target. Theorem 1(i) then turns $\theta_{B}$ and target text into the accepted length (Section 5.6). In part (ii) the thresholds coincide and the exit state makes the difference (Appendix F.8). In part (iii) two drafters can be ranked one way by the pooled cross-entropy and the other way by $\mathbb{E}[1/C(\omega)]$ and by their large trees (Proposition 41). The coefficient $\mathbb{E}[1/C(\omega)]$ belongs to trees grown at fixed roots. Over consecutive rounds on a whole batch of text the pooled cross-entropy governs the output per target call (Corollary 3).

## C. Proofs

### C.1 The frontier and the deterministic-tree rate

Throughout this appendix the vocabulary has V≥ 2 symbols. The constant ε is independent of the prefix and the budget. Write

$$
q_{\max}=1-(V-1)\varepsilon,\qquad a=-\log q_{\max}>0,\qquad b=\log(1/\varepsilon).
$$

Every target-path draft cost therefore belongs to $[a,b]$. A fixed tie-breaking rule is used when two prefixes have the same draft probability.

**Lemma 9 (Frontier sandwich).**

Let $\mathcal{F}_{B}$ contain the first prefix outside $\mathcal{T}_{B}(q)$ on each infinite path. Then $\mathcal{F}_{B}$ is a complete prefix code with $F_{B}=V+(V-1)B$ words, its draft probabilities sum to one, and

$$
\frac{\varepsilon}{F_{B}}\leq q(w)\leq\frac{1}{\varepsilon F_{B}}\qquad(w\in\mathcal{F}_{B}). \tag{14}
$$

**Proof.**

Start with the root’s $V$ children as the frontier. Selecting a prefix for the tree replaces that frontier word by its $V$ children. This adds $V-1$ frontier words and preserves the sum of their draft probabilities. The largest currently available prefix is also the largest remaining prefix in the entire infinite tree, since each descendant has smaller probability than its ancestor. This procedure constructs precisely $\mathcal{T}_{B}(q)$.

Initially the largest frontier probability is at most $1$ and the smallest is at least ε, so their ratio is at most 1/ε. Suppose the largest probability before an expansion is π. Every old frontier probability is at least επ by induction, and each new child has probability at least επ. Every probability after the expansion is at most π. The ratio bound is thus preserved. The frontier has total probability one, so its minimum is at least $\varepsilon/F_{B}$ and its maximum is at most $1/(\varepsilon F_{B})$. ∎

**Proof of the tree part of Theorem 2.**

Let $Y\sim p_{T}$ be a complete target continuation, and define

$$
S_{n}=\sum_{t=1}^{n}-\log q(Y_{t}\mid Y_{<t}),\qquad\tau_{B}=\min\{n\geq 1:Y_{1:n}\notin\mathcal{T}_{B}(q)\}.
$$

Saturating verification accepts $X_{B}=\tau_{B}-1$ draft tokens. The exit prefix belongs to $\mathcal{F}_{B}$, so

$$
|S_{\tau_{B}}-\log F_{B}|\leq b. \tag{15}
$$

Set $t_{B}=\log F_{B}$ and $C=C_{T}(q)$. For 0<η<1, take $n_{-}=\lfloor(1-\eta)t_{B}/C\rfloor$ and $n_{+}=\lceil(1+\eta)t_{B}/C\rceil$. Monotonicity of $S_{n}$ gives

$$
\{\tau_{B}\leq n_{-}\}\subseteq\{S_{n_{-}}\geq t_{B}-b\},\qquad\{\tau_{B}\geq n_{+}\}\subseteq\{S_{n_{+}}\leq t_{B}+b\}.
$$

The two probabilities tend to zero by Assumption 1(ii). Indeed, their thresholds divided by $n_{-}$ and $n_{+}$ tend respectively to C/(1-η)>C and C/(1+η)<C. Consequently $\tau_{B}/t_{B}\to 1/C$ in probability. Since $S_{n}\geq an$,

$$
0\leq\frac{\tau_{B}}{t_{B}}\leq\frac{t_{B}+b}{at_{B}}.
$$

This deterministic bound gives uniform integrability. Thus $\mathbb{E}\tau_{B}/t_{B}\to 1/C$. Finally $t_{B}/\log B\to 1$, which proves (7). The argument does not require independent positions.

### C.2 The list interface and its conditional tail condition

The sampled-list statements use the following operational interpretation. Conditional on the revealed history and the current row, the $k$ surviving candidate heads are independent with law $q$. Proposal randomizations in the unread suffixes remain independent conditional on the common proposal tree. If future rows are random and shared at common prefixes, integrating out those rows need not leave entire suffixes independent. The required operational statement is that the heads are conditionally independent each time the next common row is revealed, and the unrevealed environment keeps its specified conditional law. The output decision may read the current heads and current rows. It may not read suffix tokens, future row types, or future random seeds. No new candidate is introduced. After a candidate is accepted, every candidate with the accepted head is retained, including a previously rejected candidate with that head. Its unread suffix is still valid because its suffix has not been examined. If all candidates are rejected, the residual token is emitted and the round ends. A residual token that happens to agree with a rejected head does not restart that candidate.

For completeness, the row update (12) is exact. If the current residual is $r$, one proposal accepts token $x$ with mass $\min\{r(x),q(x)\}$. The rejection mass is $z=\sum_{x}(r(x)-q(x))_{+}=\operatorname{TV}(r,q)$. Conditional on rejection, the new row is $(r-q)_{+}/z$. Therefore the accepted mass plus $z$ times the new row is $r$. Iterating this identity proves that the output, including the final correction, has the original target law. If $z=0$, rejection has probability zero and the undefined residual is never used. This is the standard recursive rejection construction (Leviathan et al., 2023; Miao et al., 2024; Sun et al., 2023).

Condition (R) is imposed on the operational history just described. Let $L^{(1)}$ be the number of additional successes of the one-candidate recursive-rejection chain, under the conditional law of its unobserved future. We assume

$$
\mathcal{H}=\sup_{\text{legal reachable histories with one candidate}}\mathbb{E}[L^{(1)}\mid\text{history}]<\infty. \tag{16}
$$

The supremum does not condition on an entire unrevealed future environment. The distinction matters in persistent environments. 

Two uniform estimates will be useful. At a state with $k$ candidates, write $N_{x}$ for the number with head $x$. For every $u>0$, the conditional Hoeffding bound and a union bound give

$$
\Pr\left(\max_{x}|N_{x}/k-q(x)|>u\mid\text{history and current row}\right)\leq 2Ve^{-2ku^{2}}. \tag{17}
$$

This bound controls all heads before the verifier chooses its output. There is no assumption that the chosen count is an unbiased binomial variable. Also, every residual row $r$ satisfies $\sum_{x}\min\{r(x),q(x)\}\geq\varepsilon$. To see this, choose a coordinate with r(x)≥ 1/V≥ε. Each subsequent proposal therefore rejects with conditional probability at most 1-ε, and the probability that all $k$ proposals reject is at most $(1-\varepsilon)^{k}$.

At k≥ 2, the first two heads differ with conditional probability at least $\delta_{0}=2\varepsilon^{2}$. On this event the process either dies or retains at most $k-1$ candidates, regardless of the accepted head. Candidate counts never increase. Successive conditioning consequently bounds the mean time to reach one candidate or death from k≤ m by $(m-1)/\delta_{0}$. Adding (16) gives the bound

$$
\mathbb{E}[\text{remaining accepted length}\mid k\leq m,\text{history}]\leq(m-1)/\delta_{0}+\mathcal{H}. \tag{18}
$$

No independence between these count-reduction events is needed. 

### C.3 Proof of the list part of Theorem 2

First let the $K$ proposal paths have unlimited depth, and write $L_{K}$ for the number of successes before correction. Put $n=\log K$, $m=\lceil n^{1/2}\rceil$, and $u=n^{-1/8}$. Stop after the first attempt that kills the process or leaves fewer than $m$ candidates. Denote this number of attempts by $T_{K}$. Set $\rho=(1+q_{\max})/2<1$. For all sufficiently large $K$, whenever k≥ m and the count event in (17) is good, a successful step with head $Y$ satisfies

$$
\varepsilon/2\leq k^{\prime}/k\leq\rho,\qquad\left|\log(k/k^{\prime})+\log q(Y)\right|\leq 2u/\varepsilon. \tag{19}
$$

Let $J_{K}=\lceil\log(K/m)/|\log\rho|\rceil+1=O(\log K)$. If no bad count event or complete rejection occurs before stopping, the process stops within $J_{K}$ attempts. A union bound over these attempts, each conditional on its history, bounds the probability of any exception by

$$
J_{K}\left(2Ve^{-2mu^{2}}+(1-\varepsilon)^{m}\right)=o(1).
$$

On the complementary event all $T_{K}$ attempts succeed, and the final count lies between ε m/2 and $m$. Summing (19) along the accepted path gives

$$
S_{T_{K}}=\log K-\log k_{T_{K}}+O(u\log K)=\log K+o(\log K). \tag{20}
$$

Complete the path after a rejection by its correct residual token and then ordinary target sampling. At each reached history, the row identity above makes this completed path a target continuation. The non-lookahead interface ensures that revealing the next environment and candidate suffixes preserves their specified conditional laws. Hence the $S_{t}$ in (20) is evaluated on a path governed by (2), even though a token conditional on acceptance alone need not have the target law. Since $S_{t}$ is increasing, the same two deterministic-threshold argument used for trees yields $T_{K}/\log K\to 1/C$ in probability.

We next justify convergence of expectations. Choose a fixed $m_{0}$ so large that, for every $k\geq m_{0}$ and every current row,

$$
\Pr\{\max_{x}N_{x}\leq\rho k\mid\text{history}\}\geq 1/2.
$$

This follows from (17) with a fixed positive deviation. On this event a successful step contracts the count by ρ, and failure ends the process. Thus, for $m\geq m_{0}$, $T_{K}$ is stochastically dominated by the time needed for $J_{K}$ successes in independent Bernoulli$(1/2)$ trials. One can construct this domination by using a fresh uniform random variable at each attempt and the conditional probability lower bound. In particular,

$$
\mathbb{E}T_{K}=O(\log K),\qquad\mathbb{E}T_{K}^{2}=O((\log K)^{2}).
$$

The normalized stopping times are uniformly integrable, so $\mathbb{E}T_{K}/\log K\to 1/C$. Before this stopping time the number of successes differs from $T_{K}$ by at most one. After it, the expected remaining length is at most $(m-1)/\delta_{0}+\mathcal{H}=o(\log K)$ by (18). Markov’s inequality controls this remainder in probability as well. We have proved

$$
\frac{L_{K}}{\log K}\longrightarrow\frac{1}{C}\text{ in probability and in }L^{1},\qquad\mathbb{E}L_{K}=\frac{\log K}{C}+o(\log K). \tag{21}
$$

Truncating the same paths at a predetermined depth $D$ gives the exact coupling $L_{K,D}=\min(L_{K},D)$. If $D/\log K\to t\in[0,\infty]$, uniform integrability in (21) gives

$$
\frac{\mathbb{E}L_{K,D}}{\log K}\longrightarrow\min\{t,1/C\}.
$$

For every ξ>0, (21) and the finite expectations at each fixed $K$ supply a constant $c_{\xi}$ such that $\mathbb{E}L_{K}\leq(1/C+\xi)\log K+c_{\xi}$ for all K≥ 1. Since KD≤ B implies K≤ B, this proves the upper bound in (8). For the lower bound, choose any fixed $t>1/C$ and set $D=\lceil t\log B\rceil$ and $K=\lfloor B/D\rfloor$. Then $\log K\sim\log B$ and $D/\log K\to t$, giving the lower bound. Both $K$ and $D$ are selected before the candidates are sampled.

### C.4 A finite-state sufficient condition for (R)

Let the current state be $s$ in a finite set. The target and proposal rows are $p_{s}$ and $q_{s}$. After emitting $x$, the next state has law $Q(s^{\prime}\mid s,x)$. This next state is revealed only after the token decision and is conditionally independent of the verification randomness. Define the target transition matrix and single-candidate success kernel by

$$
M_{ss^{\prime}}=\sum_{x}p_{s}(x)Q(s^{\prime}\mid s,x),\qquad R_{ss^{\prime}}=\sum_{x}\min\{p_{s}(x),q_{s}(x)\}Q(s^{\prime}\mid s,x). \tag{22}
$$

Assume $M$ is irreducible, $q_{s}(x)\geq\varepsilon$, and at least one state has $p_{s}\neq q_{s}$. Since $q_{s}$ is positive, $\min\{p_{s}(x),q_{s}(x)\}>0$ exactly when $p_{s}(x)>0$. Thus $R$ and $M$ have the same directed support, and $R$ is irreducible. Its row sum is $1-\operatorname{TV}(p_{s},q_{s})$, with a strict deficit in at least one row.

To see directly that ρ(R)<1, choose a leaking state $s_{0}$. From each state there is an $R$-positive path to $s_{0}$. There are finitely many states, so some integer $n_{0}$ and ζ>0 give a probability at least ζ of absorption within $n_{0}$ attempts from every state. Consequently $\|R^{jn_{0}}\|_{\infty}\leq(1-\zeta)^{j}$. The Neumann series converges and

$$
U=\left\|(I-R)^{-1}\mathbf{1}\right\|_{\infty}<\infty.
$$

The vector $(I-R)^{-1}\mathbf{1}$ counts attempts up to and including the failed attempt. The expected number of accepted tokens is $(I-R)^{-1}R\mathbf{1}=(I-R)^{-1}\mathbf{1}-\mathbf{1}$. Thus (R) holds with $\mathcal{H}\leq U-1$. The conditional future law after every legal history depends only on the current state, so this bound is uniform over the histories required in (16).

The stationary distribution π of $M$ gives

$$
g(s)=\sum_{x}p_{s}(x)(-\log q_{s}(x)),\qquad C=\sum_{s}\pi_{s}g(s).
$$

The finite-state Markov additive law of large numbers gives (2). Aperiodicity is not needed. This sufficient condition concerns the stated finite-state model. A generic hidden-state description of difficulty does not by itself make $-\log q$ a finite-state additive reward.

### C.5 Proof of the token-by-token converse

For Theorem 7, each new physical prefix receives an independent type Θ with rows $(p_{\Theta},q_{\Theta})$. Duplicate paths at a shared prefix see the same type. The uniform floor holds for all types, and

$$
C=\mathbb{E}\sum_{x}p_{\Theta}(x)(-\log q_{\Theta}(x)),\qquad\eta=\mathbb{E}\operatorname{TV}(p_{\Theta},q_{\Theta})>0.
$$

The interface in Appendix C.2 applies. In particular, current candidate heads are conditionally independent, future types are not inspected, and the output law at each history and current type, averaged over the candidate heads and verification randomness, is $p_{\Theta}$. Merely having the correct law after averaging over an entire round is not this requirement.

Give a live count $k$ the potential $\phi(k)=\log k$ and give death potential zero. At the current history and type, let $a_{x}$ be the probability of accepting token $x$ and continuing, and let $b_{x}$ be the probability of emitting it as a correction and stopping. Then $a_{x}+b_{x}=p_{\Theta}(x)$. Let $f=\sum_{x}b_{x}$. On acceptance of $Y$, the new count is at most $N_{Y}$. Set $u_{k}=k^{-1/4}$ and $\delta_{k}=2V\exp(-2\sqrt{k})$. For sufficiently large $k$, the good count event implies

$$
\log(k/k^{\prime})\geq-\log q_{\Theta}(Y)-u_{k}/\varepsilon.
$$

On its complement the potential drop is nonnegative and the omitted draft cost is at most $b$. A correction drops the potential by $\log k$. Therefore

$$
\begin{aligned}
\mathbb{E}[\phi(k)-\phi(k^{\prime})\mid\text{history},\Theta] &\geq\sum_{x}a_{x}(-\log q_{\Theta}(x))+f\log k-e_{k} \\
 &\geq g(\Theta)+f(\log k-b)-e_{k},\qquad e_{k}=u_{k}/\varepsilon+b\delta_{k}\longrightarrow 0.
\end{aligned} \tag{23}
$$

The error bound does not depend on the particular local verifier. The current fresh type is independent of the history and count before it is revealed. Averaging (23) over it therefore gives a drift at least $C-e_{k}$ whenever $\log k\geq b$.

Fix 0<ξ<C and choose $m$ with $e_{k}\leq\xi$ and $\log k\geq b$ for all $k>m$. Stop on reaching k≤ m or death. Summing the drift up to a bounded truncation of this time and using nonnegative terminal potential gives an expected number of attempts at most $\log K/(C-\xi)$. Monotone convergence removes the truncation. For 2≤ k≤ m, the same count-reduction argument as before gives at most $(m-1)/\delta_{0}$ expected attempts until one candidate or death. At one candidate, statewise correctness bounds its successful mass at token $x$ by both $p_{\Theta}(x)$ and $q_{\Theta}(x)$, hence its acceptance probability is at most $1-\operatorname{TV}(p_{\Theta},q_{\Theta})$. Fresh types make its conditional failure probability at least η. The remaining expected number of attempts is at most 1/η. We obtain the uniform bound

$$
\mathbb{E}L_{K}\leq\frac{\log K}{C-\xi}+\frac{m-1}{\delta_{0}}+\frac{1}{\eta}. \tag{24}
$$

First let K→∞, and then let $\xi\downarrow 0$. This proves (13), uniformly over the specified verifiers. Recursive rejection satisfies the interface, has $\mathcal{H}\leq 1/\eta$, and attains the coefficient by (21).

This is a converse for independent proposal paths and a particular non-lookahead interface. It does not cover shared-randomness coupling of proposal candidates, correction states that change the future target law, or a verifier that reads future proposal tokens or rows before committing the current token. 

### C.6 Proof of the second-order list expansion

**Proposition 10 (Second-order gap).**

In the finite Markov model of Appendix C.4, with recursive rejection lists that keep every matching candidate and are charged for $KD$ unmerged nodes,

$$
\begin{aligned}
A_{\mathrm{list}}(B) &=\frac{\log B-\log\log B}{C}+O(1), \\
A_{\mathrm{det}}(B) &=\frac{\log B}{C}+O(1).
\end{aligned} \tag{25}
$$

Charged for $KD$ unmerged nodes, these sampled lists match the deterministic tree at first order and fall behind it by $\log\log B/C$ at second order. The bounded term of the list does not converge to a constant in general (Proposition 38), while Theorem 1 gives a constant for trees with fixed non-lattice i.i.d. rows. Lattice trees can oscillate as well.

We now use the finite Markov model of Appendix C.4, with all model parameters fixed as B→∞. The list keeps all matching unread suffixes. We first prove the stronger intermediate statement

$$
\mathbb{E}L_{K}=\frac{\log K}{C}+O(1). \tag{26}
$$

Let $h$ solve the finite Poisson equation $h-Mh=g-C\mathbf{1}$. Shift it so that 0≤ h≤ H, with $H=\max h-\min h$. A solution exists because π g=C. Use live-state potential $\Phi(k,s)=\log k+H-h(s)$ and death potential zero.

Take $u_{k}=k^{-1/4}$ in (17). On its good event, $|\log(k/N_{x})+\log q_{s}(x)|\leq 2u_{k}/\varepsilon$ for every head. On its complement the absolute difference, whenever an acceptance occurs, is at most $\log k+b$. Thus the conditional expected error in replacing the accepted logarithmic count drop by the accepted draft cost is at most

$$
e_{k}=2k^{-1/4}/\varepsilon+2V(\log k+b)e^{-2\sqrt{k}}.
$$

Let $f_{k}$ be the probability of complete rejection, so that $f_{k}\leq(1-\varepsilon)^{k}$. The accepted and correction token masses sum to $p_{s}$, and a next state given a token follows $Q$. Expanding the two cases and using $g-h+Mh=C$ gives

$$
\begin{aligned}
\mathbb{E}[\Delta\Phi\mid k,s] &=C+f_{k}(\log k+H) \\
 &\quad-f_{k}\mathbb{E}[-\log q_{s}(Y)+h(S^{\prime})\mid\text{correction}]+r_{k,s},\qquad|r_{k,s}|\leq e_{k}.
\end{aligned} \tag{27}
$$

If $f_{k}=0$, its product is understood as zero. In particular,

$$
\bigl|\mathbb{E}[\Delta\Phi\mid k,s]-C\bigr|\leq b_{k}:=e_{k}+(1-\varepsilon)^{k}(\log k+H+b)=O(k^{-1/4}). \tag{28}
$$

Choose a fixed $m_{0}$ large enough for these bounds and for the uniform count-contraction probability of at least $1/2$. Partition counts $k\geq m_{0}$ into bands

$$
I_{j}=[m_{0}\rho^{-j},m_{0}\rho^{-(j+1)})\qquad(j\geq 0).
$$

Number attempts from $t=0$, and let $k_{t}$ be the count just before attempt $t$. Candidate counts never increase. One contraction by ρ leaves the current band permanently, so the expected number of attempts in each band is at most two. Let $T$ be the first attempt after which the count is below $m_{0}$ or the process dies. Then

$$
\mathbb{E}\sum_{t<T}b_{k_{t}}\leq 2\sum_{j\geq 0}\sup_{k\in I_{j}}b_{k}<\infty, \tag{29}
$$

uniformly in $K$. The first term is dominated by a geometric series in $\rho^{j/4}$, and both exponential terms are summable.

The negative-binomial domination gives $\mathbb{E}T=O(\log K)$. Sum (27) up to $T\wedge n$ and then let n→∞. For fixed $K$ the stopped potentials are bounded by $\log K+H$, and (29) bounds the total drift error. Initial potential is $\log K+O(1)$ and terminal potential lies between zero and $\log m_{0}+H$. Hence $C\mathbb{E}T=\log K+O(1)$. The number of successes before $T$ differs from $T$ by at most one. The small-count remainder has a uniformly bounded expectation by (18). This proves (26).

We also need a truncation estimate. The large-count time is dominated by the waiting time for 

$$
n_{K}=\left\lceil\frac{\log(K/m_{0})}{|\log\rho|}\right\rceil+1
$$

Bernoulli$(1/2)$ successes. If $G$ has the geometric distribution on $1,2,\ldots$ with parameter $1/2$, then $\mathbb{E}e^{\theta G}=e^{\theta}/(2-e^{\theta})$ for $0<\theta<\log 2$. Consequently, for some constants $c_{1},c_{2}$ independent of $K$, $\mathbb{E}e^{\theta T}\leq c_{1}K^{c_{2}}$. At counts below $m_{0}$, every count decrease has a uniform geometric tail, and the single-candidate absorption time has an exponential tail because ρ(R)<1. Equivalently, the finitely many states $(k,s)$ with $1\leq k<m_{0}$ form a transient finite-state chain. After reducing θ if needed, its remaining lifetime has a uniform exponential moment. Conditional expectation at $T$ yields

$$
\mathbb{E}e^{\theta L_{K}}\leq c_{3}K^{c_{2}},\qquad\mathbb{E}(L_{K}-D)_{+}\leq c_{4}K^{c_{2}}e^{-\theta D}. \tag{30}
$$

The last bound follows by summing $\Pr(L_{K}>D+j)\leq c_{3}K^{c_{2}}e^{-\theta(D+j)}$ over integers j≥ 0. Finitely many small values of $K$ are absorbed into the constants.

Now put $a_{C}=1/C$. Equation (26) gives

$$
\mathbb{E}\min(L_{K},D)\leq\min\{D,a_{C}\log K+c_{0}\}
$$

with a constant $c_{0}$ valid for every $K$. If $D<(a_{C}/2)\log B$, the first bound is already smaller than the claimed asymptotic upper bound for large $B$. Otherwise K≤ B/D implies

$$
\mathbb{E}\min(L_{K},D)\leq a_{C}\log B-a_{C}\log D+c_{0}\leq a_{C}\log B-a_{C}\log\log B+O(1).
$$

For the matching lower bound, fix $c>\max\{1/C,c_{2}/\theta\}$, set $D=\lceil c\log B\rceil$, and $K=\lfloor B/D\rfloor$. The tail in (30) is $o(1)$, so

$$
\mathbb{E}\min(L_{K},D)=a_{C}\log K+O(1)=a_{C}\log B-a_{C}\log\log B+O(1).
$$

This proves the first formula in (25) under the stated hard budget of $KD$ unmerged nodes.

### C.7 The deterministic bounded remainder and the comparison

For the deterministic formula in Proposition 10, assume the actual target-path draft cost has the finite Markov additive representation just used. The reference may vary with the state. Write $\ell_{t}=-\log q(Y_{t}\mid Y_{<t})$, denote the Markov state after $t$ emitted tokens by $W_{t}$, and use the same Poisson solution $h$. In the natural target-path filtration,

$$
S_{n}-Cn+h(W_{n})-h(W_{0})
$$

is a martingale. For z≥ 0, define the natural threshold time $T(z)=\inf\{n\geq 0:S_{n}\geq z\}$. It is a stopping time bounded by $\lceil z/a\rceil$. Its overshoot is at most $b$, so optional stopping gives

$$
\frac{z-H}{C}\leq\mathbb{E}T(z)\leq\frac{z+b+H}{C}.
$$

Set $t_{B}=\log F_{B}$. The pathwise frontier bound (15) and strictly positive increments imply

$$
T((t_{B}-b)_{+})\leq\tau_{B}\leq T(t_{B}+b).
$$

This sandwich does not require $\tau_{B}$ itself to be a stopping time in the natural filtration. In particular, the proof does not expose future row information from the entire constructed tree before applying optional stopping. The preceding bounds yield

$$
\frac{\log F_{B}-b-H}{C}-1\leq A_{\mathrm{det}}(B)\leq\frac{\log F_{B}+2b+H}{C}-1. \tag{31}
$$

Thus $A_{\mathrm{det}}(B)=\log B/C+O(1)$. Subtracting the list formula gives

$$
A_{\mathrm{det}}(B)-A_{\mathrm{list}}(B)=\frac{\log\log B}{C}+O(1).
$$

This comparison concerns the specified RRS list charged for $KD$ unmerged nodes and the complete deterministic tree. It is not an upper bound over all random trees or all verifiers, and it does not apply to a budget that charges only distinct nodes.

An $O(1)$ remainder need not converge to a constant. For example, take $r=(1/2,1/2)$, a target that always emits symbol $1$, and breadth-first tie breaking with symbol $1$ first. At $B_{d}=2^{d+1}-2$ the tree has all nodes through depth $d$, so $A_{\mathrm{det}}(B_{d})=d$. The next selected node is $1^{d+1}$, so $A_{\mathrm{det}}(B_{d}+1)=d+1$. The corresponding remainders after subtracting $\log B/\log 2$ tend to $-1$ and $0$. The finite exact-rational checks in checks/second_order_check.py of the supplementary material verify this example and the formula $\mathbb{E}L_{K,D}=\sum_{d=1}^{D}[1-(1-s^{d})^{K}]$ for a point-mass target with proposal probability $s$. They are checks of finite identities, not a substitute for the preceding general proof.

### C.8 The ranking reversal and the chain objective

**Proof of Proposition 4.**

The coordinatewise overlaps are

$$
\sum_{i}\min(p_{i},q_{A,i})=\frac{1}{2}+\frac{3}{10}+\frac{1}{100}=\frac{81}{100},\qquad\sum_{i}\min(p_{i},q_{B,i})=\frac{29}{100}+\frac{3}{10}+\frac{1}{5}=\frac{79}{100}.
$$

The largest coordinates of $q_{A}$ and $q_{B}$ are the first and second coordinates, respectively. Their greedy single-token acceptance values are therefore $1/2$ and $3/10$. Direct substitution gives

$$
C_{A}=-\tfrac{1}{2}\log(3/5)-\tfrac{3}{10}\log(39/100)-\tfrac{1}{5}\log(1/100)\approx 1.458929411038147,
$$

$$
C_{B}=-\tfrac{1}{2}\log(29/100)-\tfrac{3}{10}\log(2/5)-\tfrac{1}{5}\log(31/100)\approx 1.128060993863644.
$$

The decimal displays are floating-point evaluations. The strict inequality does not depend on them, since

$$
\exp\{10(C_{A}-C_{B})\}=\left(\frac{29}{60}\right)^{5}\left(\frac{40}{39}\right)^{3}31^{2}=\frac{19711214189}{720725850}>1.
$$

Both proposals have the uniform floor $1/100$. A single remaining candidate has a fixed acceptance probability strictly below one, so condition (R) holds. Theorem 2 applies to both protocols and gives the eventual strict preference for $q_{B}$.

For the finite tree calculation, initialize a maximum-priority queue with the three one-token words. Removing a word $w$ adds $p(w)$ to the accepted length and inserts the three children with priorities $q(w)q_{i}$ and target masses $p(w)p_{i}$. Every queue operation and sum can be performed with rational numbers. The resulting first twelve values are

$$
\begin{array}{lcccccccccccc}\hline \hline  B&1&2&3&4&5&6&7&8&9&10&11&12\\ \hline  A_{\mathrm{det}}(B,q_{A})&\frac{1}{2}&\frac{4}{5}&\frac{21}{20}&\frac{6}{5}&\frac{27}{20}&\frac{59}{40}&\frac{313}{200}&\frac{41}{25}&\frac{343}{200}&\frac{179}{100}&\frac{741}{400}&\frac{759}{400}\\ A_{\mathrm{det}}(B,q_{B})&\frac{3}{10}&\frac{1}{2}&1&\frac{109}{100}&\frac{23}{20}&\frac{121}{100}&\frac{34}{25}&\frac{151}{100}&\frac{31}{20}&\frac{33}{20}&\frac{7}{4}&2\\ \hline \hline \end{array}
$$

This proves that the first strict reversal occurs at $B=12$. The computation is an exact rational enumeration, not a numerical grid. It is implemented in checks/ranking_reversal_check.py. For each proposal, equal prefix probabilities have the same token counts. This follows by comparing prime factors in the displayed rational coordinates. Equal priorities therefore also have equal target masses, so the values do not depend on the order of ties. The finite calculation and the asymptotic theorem establish the first crossing and the eventual order. They do not by themselves assert that there are no further crossings after $12$.

**Exact chain objective.**

Fix the target, a finite vocabulary and a finite chain length $k$. For a word $y_{1:d}$, the probability that all its tokens are proposed and accepted by single-candidate recursive rejection sampling is

$$
\prod_{t=1}^{d}q(y_{t}\mid y_{<t})\min\left\{1,\frac{p(y_{t}\mid y_{<t})}{q(y_{t}\mid y_{<t})}\right\}=\prod_{t=1}^{d}\min\{p(y_{t}\mid y_{<t}),q(y_{t}\mid y_{<t})\}.
$$

Summing over words and then using $\mathbb{E}X=\sum_{d=1}^{k}\Pr(X\geq d)$ gives (9). Tokens with zero target probability make no contribution to this sum. The ratio in its target-sampling form only needs to be defined on target-supported paths. For one independent target path $Y_{1:k}$, the random variable

$$
\widehat{J}_{k}(Y)=\sum_{d=1}^{k}\prod_{t=1}^{d}\min\left\{1,\frac{q(Y_{t}\mid Y_{<t})}{p(Y_{t}\mid Y_{<t})}\right\}
$$

lies in $[0,k]$ and has expectation $J_{k}(q)$. An average of such variables is an unbiased value estimator.

To state differentiability, let $q=q_{\theta}$ have continuously differentiable coordinates on an open subset of a finite-dimensional parameter space. On each compact parameter neighborhood the finite path sum is locally Lipschitz, since the minimum of two locally Lipschitz functions is locally Lipschitz. It is therefore differentiable almost everywhere. At a parameter at which the relevant minima are differentiable, its derivative is the expectation of the pathwise derivative of $\widehat{J}_{k}$, because the path sum is finite and the target law does not depend on θ. If an additional random initial context is averaged over, exchanging this derivative and that expectation requires an integrable bound on the local derivatives. Unbiased estimation of the value does not require that derivative assumption.

### C.9 Tempering, calibration and distinct-node cost

**Convexity and calibration.**

First fix a strictly positive reference vector $r$. Put $\ell_{i}=\log r_{i}$, $Z(\beta)=\sum_{i}e^{\beta\ell_{i}}$ and $r_{\beta,i}=e^{\beta\ell_{i}}/Z(\beta)$ for β≥ 0. Let $\mathbf{P}$ be the target row and $m=\mathbb{E}\mathbf{P}$. The expected cross-entropy is

$$
C(\beta)=\log Z(\beta)-\beta\sum_{i}m_{i}\ell_{i}.
$$

Differentiating this finite sum gives

$$
C^{\prime}(\beta)=\sum_{i}r_{\beta,i}\ell_{i}-\sum_{i}m_{i}\ell_{i},\qquad C^{\prime\prime}(\beta)=\operatorname{Var}_{r_{\beta}}(\ell_{i})\geq 0.
$$

It is strictly convex at every finite β if $r$ is nonuniform. A finite interior minimizer $\beta_{0}>0$ consequently satisfies

$$
\mathbb{E}\left[\sum_{i}q_{\beta_{0}}(i\mid H)\log q(i\mid H)\right]=\mathbb{E}\left[\sum_{i}p(i\mid H)\log q(i\mid H)\right]. \tag{32}
$$

Here the outer expectation is over the target’s context law, held fixed while β changes. For a fixed reference this reduces to $\sum_{i}r_{\beta_{0},i}\log r_{i}=\sum_{i}m_{i}\log r_{i}$. For varying contexts the same calculation is averaged over contexts, provided differentiation is dominated by integrable first and second log-probability moments. A common uniform floor is a sufficient condition. The second derivative is the expected conditional variance. Thus a common sharpness matches one average moment. It does not generally match every row or recover the whole vector $m$. At β=0 the correct condition is the one-sided inequality $C^{\prime}(0)\geq 0$. A minimizer can also occur only as β→∞. For a uniform reference every sharpness gives the same proposal.

**The single-token condition and two opposite orders.**

For an unrestricted proposal $s$ the single-token objective is the concave function $\alpha(s)=\sum_{i}\mathbb{E}\min(\mathbf{P}_{i},s_{i})$. Its coordinatewise supergradient intervals are

$$
\left[\Pr(\mathbf{P}_{i}>s_{i}),\Pr(\mathbf{P}_{i}\geq s_{i})\right].
$$

At a positive simplex maximizer there is a common multiplier λ belonging to every one of these intervals. Concavity makes this simplex condition both necessary and sufficient. Boundary coordinates have the corresponding one-sided conditions. On the sharpness curve the tangent is

$$
\dot{r}_{\beta,i}=r_{\beta,i}(\ell_{i}-\mu_{\beta}),\qquad\mu_{\beta}=\sum_{i}r_{\beta,i}\ell_{i}.
$$

At an interior local optimum with no atoms at the thresholds, the necessary condition is

$$
\sum_{i}\Pr(\mathbf{P}_{i}>r_{\beta,i})r_{\beta,i}(\ell_{i}-\mu_{\beta})=0.
$$

With atoms, zero must belong to the interval of tangent projections of the displayed supergradients. The left derivative must be nonnegative and the right derivative nonpositive. These are only necessary conditions on the curved family, since its objective need not be concave in β.

For an explicit example, take $r=(4/5,1/5)$ and write $U=\mathbf{P}_{1}$. For a binary proposal $(x,1-x)$, $\alpha=1-\mathbb{E}|U-x|$, so a median of $U$ maximizes acceptance. Let $U=3/5$ with probability $3/5$ and $U=9/10$ with probability $2/5$. Its unique median is $3/5$ and its mean is $18/25$. Hence

$$
\beta_{\rm single}=\frac{\log(3/2)}{\log 4}<\frac{\log(18/7)}{\log 4}=\beta_{0}.
$$

Instead assign probabilities $2/5$ and $3/5$ to the same two target rows. The unique median becomes $9/10$ and the mean becomes $39/50$. Now

$$
\beta_{\rm single}=\frac{\log 9}{\log 4}>\frac{\log(39/11)}{\log 4}=\beta_{0}.
$$

All values are exact analytic expressions. These two examples prove that neither ordering of the optima is universal. 

**Proposition 11 (Sharpening is free under distinct-node cost).**

Fix a strictly positive reference $r$ and a finite β≥ 0. Let target rows be i.i.d. across prefixes with $\mathbb{E}\,\operatorname{TV}(\mathbf{P},r_{\beta})>0$. Draw $K$ independent paths of length $D$ from $r_{\beta}$, verify them by recursive rejection, choose $K$ and $D$ before sampling, and charge the expected number of distinct non-root prefixes in the list. The best accepted length under expected cost at most $B$ is $\log B/\min_{0\leq\lambda\leq\beta}C(\lambda)+o(\log B)$.

**The model for Proposition 11.**

Fix $r_{i}>0$ and a finite β≥ 0. At every prefix the reference proposal is the same vector $s=r_{\beta}$. Target rows are independent and identically distributed across prefixes, independently of the drafting randomness, and $\eta=\mathbb{E}\operatorname{TV}(\mathbf{P},s)>0$. Draw $K$ independent length-$D$ paths from $s$ and apply the recursive rejection list protocol. Both integers are chosen before drawing the paths. Let $N(K,D)$ be the number of distinct non-root prefixes in the whole generated list. The budget constraint is $\mathbb{E}N(K,D)\leq B$. Generating duplicate paths is free in this mathematical cost model. We optimize over these predetermined integers $K,D$. We do not condition on a favorable realized tree or resample until a hard distinct-node budget holds.

**Lemma 12 (Expected occupancy exponent).**

For a fixed positive vector $s$, define

$$
c(v,s)=-\sum_{i}v_{i}\log s_{i},\qquad h_{s}(c)=\max_{v\in\Delta_{V}}\{H(v)-(c(v,s)-c)_{+}\}.
$$

If D→∞ and $\log K/D\to c\in(0,\infty)$, then

$$
\frac{\log\mathbb{E}N(K,D)}{D}\longrightarrow h_{s}(c).
$$

**Proof.**

Let $n_{d}$ be the expected number of occupied prefixes at depth $d$. Independence of the paths gives

$$
n_{d}=\sum_{w\in\mathcal{V}^{d}}\{1-(1-s(w))^{K}\}.
$$

For 0≤ x≤ 1,

$$
(1-e^{-1})\min(1,Kx)\leq 1-(1-x)^{K}\leq\min(1,Kx).
$$

The lower bound follows from $(1-x)^{K}\leq e^{-Kx}$ and $1-e^{-u}\geq(1-e^{-1})\min(1,u)$. The upper bound follows from the union bound and the trivial bound by one. For a depth-$D$ word of empirical type $v$, its probability is $e^{-Dc(v,s)}$. Its type class has between $(D+1)^{-V}e^{DH(v)}$ and $e^{DH(v)}$ words, and there are at most $(D+1)^{V}$ types. Applying the preceding inequality to every type shows that $D^{-1}\log n_{D}$ differs by $O(\log(D+1)/D)$ from

$$
\max_{v\text{ a }D\text{-type}}\{H(v)-(c(v,s)-D^{-1}\log K)_{+}\}.
$$

The objective is continuous on the compact simplex, and the types become dense. Its maximum therefore converges to $h_{s}(c)$. Every occupied prefix has an occupied descendant at the next depth, so $n_{d}$ is nondecreasing. Consequently $n_{D}\leq\mathbb{E}N(K,D)\leq Dn_{D}$, completing the proof. ∎

**Optimization over $K$ and $D$.**

Put $C=-\sum_{i}m_{i}\log s_{i}>0$. The list-length argument in Appendix C.3, specifically (21), gives $L_{K}/\log K\to 1/C$ in probability and in mean in the present fresh-row model. Its small-population bound also makes $\mathbb{E}L_{K}$ bounded when $K$ is bounded. These facts use η>0. For $\log K/D\to c\in(0,\infty)$, bounded truncation gives

$$
\frac{\mathbb{E}\min(L_{K},D)}{D}\longrightarrow\min(1,c/C).
$$

Lemma 12 then gives the acceptance per logarithmic cost 

$$
\frac{\mathbb{E}\min(L_{K},D)}{\log\mathbb{E}N(K,D)}\longrightarrow\frac{\min(1,c/C)}{h_{s}(c)}.
$$

The equivalent representation 

$$
h_{s}(c)=\max_{v}\min\{H(v),c-\operatorname{KL}(v\|s)\}
$$

shows that $h_{s}$ is nondecreasing and concave, with $h_{s}(0)=0$. For completeness, the minimum is jointly concave in $(v,c)$. Mixing maximizers at two values of $c$ proves concavity after maximization. If c≤ C, concavity gives $h_{s}(c)/c\geq h_{s}(C)/C$. If c≥ C, monotonicity gives $h_{s}(c)\geq h_{s}(C)$. Thus the last ratio is maximized at $c=C$ and its maximum is $1/h_{s}(C)$.

There are two unbounded endpoint regimes to check. If $\log K/D\to\infty$ and D→∞, then $K(\min_{i}s_{i})^{D}\to\infty$. Every depth-$D$ word is occupied with probability tending uniformly to one, so $\log\mathbb{E}N(K,D)/D\to\log V$. The acceptance is at most $D$. This gives a ratio at most $1/\log V\leq 1/h_{s}(C)$. If $\log K/D\to 0$ and K→∞, fix $a>0$ and take

$$
d=\left\lceil\frac{(1+a)\log K}{H(s)}\right\rceil\leq D
$$

for all sufficiently large $K$. Under the product law $s$, the total mass of depth-$d$ words with $-\log s(w)\geq(1+a/2)\log K$ tends to one by the law of large numbers. On these words $Ks(w)\leq K^{-a/2}$. The occupancy bound therefore gives $n_{d}\geq(1-e^{-1})(1-o(1))K$, and hence $\log\mathbb{E}N(K,D)\geq(1-o(1))\log K$. Using $\mathbb{E}\min(L_{K},D)\leq\mathbb{E}L_{K}\sim\log K/C$ gives a ratio at most $1/C\leq 1/h_{s}(C)$. Bounded $K$ or bounded $D$ gives bounded acceptance and cannot improve a positive logarithmic coefficient. Every optimizing sequence has a subsequence in one of these cases, so they prove the upper bound.

For the lower bound, fix $a>0$ and choose

$$
D=\left\lfloor\frac{\log B}{h_{s}(C)+a}\right\rfloor,\qquad K=\lfloor e^{CD}\rfloor.
$$

The occupancy lemma makes $\mathbb{E}N(K,D)\leq B$ for all large $B$. The truncated list limit gives $\mathbb{E}\min(L_{K},D)/D\to 1$. Letting $a\downarrow 0$ proves

$$
\sup_{K,D:\,\mathbb{E}N(K,D)\leq B}\mathbb{E}\min(L_{K},D)=\frac{\log B}{h_{s}(C)}+o(\log B). \tag{33}
$$

**The plateau identity.**

Now set $s=r_{\beta}$ and $z=\sum_{i}m_{i}\log r_{i}$. Since $C(\beta)=\log Z(\beta)-\beta z$, direct substitution gives

$$
h_{r_{\beta}}(C(\beta))=\max_{v}\{H(v)-\beta(z-\textstyle\sum_{i}v_{i}\log r_{i})_{+}\}.
$$

For any 0≤λ≤β, the nonnegativity of $\operatorname{KL}(v\|r_{\lambda})$ gives

$$
H(v)\leq C(\lambda)+\lambda\left(z-\sum_{i}v_{i}\log r_{i}\right).
$$

Subtracting β times the positive part of the expression in parentheses proves $h_{r_{\beta}}(C(\beta))\leq C(\lambda)$. Let $\lambda_{*}$ minimize the continuous convex function $C$ on $[0,\beta]$. If $0<\lambda_{*}<\beta$, take $v=r_{\lambda_{*}}$. Its log-reference moment is $z$ and its entropy is $C(\lambda_{*})$, so it attains the upper bound. If $\lambda_{*}=0$, the optimality condition is $V^{-1}\sum_{i}\log r_{i}\geq z$. The uniform vector then attains $\log V=C(0)$. If $\lambda_{*}=\beta>0$, the condition is $\sum_{i}r_{\beta,i}\log r_{i}\leq z$. Taking $v=r_{\beta}$ makes the objective exactly C(β). The case β=0 is immediate. We have proved

$$
h_{r_{\beta}}(C(\beta))=\min_{0\leq\lambda\leq\beta}C(\lambda).
$$

Together with (33), this proves Proposition 11 in the stated expected-cost model. If the unrestricted minimum over β≥ 0 is achieved at a finite $\beta_{0}$, every finite $\beta\geq\beta_{0}$ has the same first-order denominator. This is a first-order plateau, not equality of finite-budget values or of generation costs. If $\mathbf{P}=r_{\beta}$ almost surely, the mismatch condition fails and a single chain can accept linearly in $B$ instead.

### C.10 Median and mean sharpness in a binary model

This section states Proposition 5 precisely and proves it. 

**Proposition 13 (Binary drafts for a sampled chain and a priority tree).**

Consider a single round starting at a fixed, previously unexamined root, and count accepted draft tokens as in Section 2. Assume the following.

1. The alphabet is $\{1,0\}$. Each physical prefix $h$ receives an independent copy $U_{h}$ of a random variable $U$ on $[0,1]$, and the target row at $h$ is $(U_{h},1-U_{h})$. Given this environment the target uses its usual autoregressive law. Write $m=\mathbb{E}U$. Atoms, including at zero and one, are allowed.

2. The drafter uses the same row $q_{x}=(x,1-x)$ at every prefix and has no access to the target environment.

3. A sampled chain proposes k≥ 1 tokens from $q_{x}$ with fresh independent draws. Its verifier uses single-candidate speculative sampling in draft order. Given proposal $z$ at $h$, it accepts with probability $\min\{1,p(z\mid h)/q_{x}(z)\}$ using fresh randomness. At the first rejection it emits a correction drawn in proportion to $(p(\cdot\mid h)-q_{x})_{+}$ and ends the round. If all $k$ proposals are accepted, it emits a bonus target token.

4. The tree protocol uses the global $q_{x}$-priority tree of Section 2. It keeps the B≥ 1 highest-priority nonroot prefixes of positive probability, with ancestors first in a fixed tie order independent of the environment. Verification follows the target continuation until its first token outside the tree.

Sampled chain. Put $\alpha(x)=1-\mathbb{E}|U-x|$ and $\mathcal{M}=\{x\in[0,1]:\Pr(U\leq x)\geq\tfrac{1}{2},\ \Pr(U\geq x)\geq\tfrac{1}{2}\}$. The expected accepted length is $\sum_{d=1}^{k}\alpha(x)^{d}$, and its maximizers over $x\in[0,1]$ are exactly the median set $\mathcal{M}$.

Priority tree. At every finite budget $B$, taking $x=m$ maximizes the expected accepted length. It attains the optimum over all ancestor-closed trees of $B$ nonroot nodes chosen independently of the target environment, including random choices of such trees. Other values of $x$ can attain the same optimum.

**Proof.**

Given a fresh row $U_{h}=u$, the probability of both proposing and accepting token $z$ is $\min\{q_{x}(z),p(z\mid h)\}$. Summing over the two symbols gives $1-|u-x|$. Condition on the identities of the accepted tokens so far and on all randomness used to decide their acceptance. The prefix reached is selected by events at its strict ancestors. Its own row still has the law of $U$, the next proposal still has law $q_{x}$, and the next uniform acceptance draw is fresh. A pre-sampled chain can be exposed lazily because the verifier does not inspect its suffix before its current decision. The conditional probability of one more acceptance is therefore α(x) whenever the chain is still alive and fewer than $k$ proposals have been checked. Iterating gives $\Pr(X\geq d)=\alpha(x)^{d}$ for 1≤ d≤ k, and summing the tail probabilities gives the mean.

The sum of powers is strictly increasing in $\alpha\in[0,1]$. The function $f(x)=\mathbb{E}|U-x|$ is convex with one-sided derivatives $f^{\prime}_{-}(x)=2\Pr(U<x)-1$ and $f^{\prime}_{+}(x)=2\Pr(U\leq x)-1$. These follow from one-sided difference quotients bounded by one in absolute value. The minimum occurs exactly at the points with $f^{\prime}_{-}(x)\leq 0\leq f^{\prime}_{+}(x)$. This gives all of $\mathcal{M}$, including an interval of medians when the law puts half its mass on either side of a gap. The derivative argument extends $f$ to the real line, so it also covers medians at the endpoints.

For a fixed word $w$ let $a(w)$ and $b(w)$ count its ones and zeros. Given the environment, the target probability $p(w)$ is a product of row coordinates along the word, read at distinct prefixes. Independence therefore gives $w_{m}(w):=\mathbb{E}p(w)=m^{a(w)}(1-m)^{b(w)}$. For a deterministic tree $\mathcal{T}$, the coverage identity (1) gives $\mathbb{E}X=\sum_{w\in\mathcal{T}}w_{m}(w)$. For a random tree independent of the environment the same identity holds given the tree. Independence of the tree selection matters here, since a selection that used the target rows could change their law by conditioning on membership.

The sum of any $B$ word masses is at most the sum of the $B$ largest masses. For $0<m<1$ each child has strictly smaller mass than its parent, so the $B$ largest nonroot masses form an ancestor-closed tree. Equal masses at the cutoff may be resolved by the tie order without changing the sum. The draft $q_{m}$ ranks words by exactly $w_{m}(w)$ and thus attains the bound. If $m=0$ or $m=1$, the target is deterministic almost surely. Selecting its first $B$ prefixes accepts $B$ tokens, the largest possible value. Averaging over independently randomized trees cannot increase either bound. ∎

**Lemma 14 (Monotone tree coverage).**

In the setting of Proposition 13, for every $B$ the expected accepted length of the $q_{x}$-priority tree is nondecreasing in $x$ on $(0,m]$ and nonincreasing on $[m,1)$.

**Proof.**

For $0<x<1$ the tree ranks words by increasing cost a(w)+λ(x)b(w) with $\lambda(x)=\log(1-x)/\log x$, and λ is strictly increasing in $x$. The target mass ranks words by the same cost with λ(m) in place of λ(x). Take $x_{1}<x_{2}$, a word entering the top $B$ at $x_{2}$ relative to $x_{1}$ and a word leaving it. Their cost difference, entering minus leaving, is affine in λ, nonnegative at $\lambda(x_{1})$ and nonpositive at $\lambda(x_{2})$. It therefore stays nonpositive at every $m\geq x_{2}$ and nonnegative at every $m\leq x_{1}$. Both trees have exactly $B$ nodes, so equally many words enter and leave. When $m\geq x_{2}$ every entering word has target mass at least that of every leaving word, and pairing them shows that the coverage does not decrease from $x_{1}$ to $x_{2}$. The case $m\leq x_{1}$ is symmetric. The argument allows ties at either comparison point, and continuity of the mass of each fixed tree in the target mean extends it to $m=0$ and $m=1$. ∎

**Consecutive rounds.**

In this model every round starts at a fresh prefix, so the rounds are independent and identically distributed. The long-run output per target call is therefore one plus the expected accepted length of a single round, and Proposition 13 also orders the drafters by output per call.

**Remark 1 (Sharpness and reachability).**

Let the reference row be $r=(r_{1},1-r_{1})$ with $0<r_{1}<1$. For finite β≥ 0 as in Appendix C.9,

$$
x(\beta)=\frac{r_{1}^{\beta}}{r_{1}^{\beta}+(1-r_{1})^{\beta}},\qquad x^{\prime}(\beta)=x(\beta)(1-x(\beta))\log\frac{r_{1}}{1-r_{1}}.
$$

If $r_{1}>1/2$, the image is $[1/2,1)$ and increasing β sharpens the row by increasing $x$. If $r_{1}<1/2$, the image is $(0,1/2]$ and sharpening decreases $x$. For $r_{1}=1/2$ every β gives the same row. For a nonuniform reference and an attainable $0<x<1$ the inverse map is $\beta=\log(x/(1-x))/\log(r_{1}/(1-r_{1}))$. For the chain, every attainable median is optimal, and only those medians are optimal when one is attainable. If the median interval lies beyond the included endpoint $1/2$ on the other side, take β=0. If the only median is the excluded deterministic endpoint in the sharpening direction, the chain supremum is approached only as β→∞. For the tree, an attainable mean attains the unrestricted optimum. If the mean lies across the included endpoint $1/2$, then β=0 attains the restricted optimum by Lemma 14. If the mean equals the excluded deterministic endpoint, let $s$ be the draft probability of the favored symbol. For $s^{B}>1-s$ its first $B$ pure prefixes outrank any word containing the other symbol, so a finite β attains the unrestricted tree optimum. On a finite grid it suffices to compare the two grid values that bracket the mean for the tree, or the median set for the chain. Finite tree rankings can be constant on intervals of $x$, since only words of length at most $B$ can be kept and their order changes only where the affine costs cross.

**Two orders of the optimal sharpness.**

Take $r_{1}=4/5$ and let $U$ take the values $3/5$ and $9/10$. If $\Pr(U=9/10)=3/5$, the unique median is $9/10$ and the mean is $39/50=0.78$. The chain optimum $\log 9/\log 4$ then exceeds the mean-matched tree optimum $\log(39/11)/\log 4$. If $\Pr(U=9/10)=2/5$, the unique median is $3/5$ and the mean is $18/25=0.72$. The chain optimum $\log(3/2)/\log 4$ is then below the mean-matched tree optimum $\log(18/7)/\log 4$. Both comparisons hold for every $k$ and $B$ with this choice of tree optimizer. A plateau of optimal tree drafters can include the chain optimizer at some budgets. In the first example a direct computation over word classes shows that $x=0.9$ attains the tree optimum for B≤ 6 and for no $B$ from $7$ to $256$.

At $B=256$ both examples separate the chain optimizer from every tree optimizer. Write $1^{j}$ and $0^{j}$ for the two constant words of length $j$. At $x=0.60$ the tree includes $0^{4}$, since $0.4^{4}>0.6^{8}$ and there are only $254$ nonroot words of length at most seven. It excludes $1^{13}$, since all those $254$ words and the two words $1^{8}$ and $1^{7}0$ strictly outrank it. At $m=0.72$, however, $0.72^{13}>0.28^{4}$, so the selected words fail to attain the sum of the $256$ largest target masses. Lemma 14 then excludes every x≤ 0.60 from the tree optimum in this example. At $x=0.90$ the tree includes $1^{15}$, since $0.9^{15}>0.1$. It excludes $0^{2}$, since the $253$ words with one zero and at most $21$ ones, together with at least four pure words of ones, all strictly outrank it. At $m=0.78$ one has $0.78^{15}<0.22^{2}$, so the selected words again fail the upper bound, and Lemma 14 excludes every x≥ 0.90.

**Relation to the rate and the converse.**

Appendix C.9 identifies the single-token median and the cross-entropy mean with the same two distributions. Proposition 13 extends the median to every sampled-chain length and the mean to every finite tree budget. Averaged over the row environment the target text is an independent Bernoulli sequence with parameter $m$, so the draft cross-entropy is $C(x)=-m\log x-(1-m)\log(1-x)$, minimized uniquely at $x=m$. The set of finite-tree maximizers can strictly contain that point. For fixed $0<x<1$ the draft has a uniform floor and the target-path cost obeys the law of large numbers of Theorem 2. The fresh row types also match the setting of Theorem 7 when the average mismatch $\mathbb{E}|U-x|$ is positive. That theorem concerns many independent candidates, while the chain here uses a single candidate and ordinary tokenwise rejection sampling.

**Scope.**

These are single-round objectives averaged over fresh environments. The two examples exhibit a mechanism that can produce either order of the optimal sharpness. Showing that Qwen3, Llama or Gemma follows this mechanism would require separate evidence about their context-dependent rows. In this model the cross-entropy optimum always attains the finite-tree maximum, so a real tree optimum strictly better than the cross-entropy optimum at a smaller β needs an explanation beyond the model.

### C.11 Deployment under the stated cost model

With a serial drafting cost 0<δ<1 the best speedup of sampled lists tends to 1/δ as γ→ 0, so the cross-entropy matters most for cheap drafters such as EAGLE heads (Li et al., 2024a; Li et al., 2025).

**The asymptotic part of Corollary 6.**

Write $a=1/C_{T}(q)$ and $L=\log(1/\gamma)$. The assumption is $A(B)=a\log B+o(\log B)$ on integer budgets tending to infinity. Take $B_{\gamma}=\lfloor 1/(\gamma L)\rfloor$. Then $\gamma B_{\gamma}\to 0$ and $\log B_{\gamma}=L-\log L+o(1)$, so

$$
\sup_{B}S_{\gamma}(B)\geq S_{\gamma}(B_{\gamma})=aL(1+o(1)).
$$

For every $e>0$ there is a finite $M_{e}$ such that $1+A(B)\leq(a+e)\log B+M_{e}$ for all B≥ 1. When B≤ 1/γ this envelope is at most $(a+e)L+M_{e}$. When x=γ B>1, it gives

$$
S_{\gamma}(B)\leq\frac{(a+e)(L+\log x)+M_{e}}{1+x}\leq(a+e)L+M_{e}+(a+e).
$$

Thus the upper limit divided by $L$ is at most $a+e$. Letting $e\downarrow 0$ proves the speedup asymptotic.

For every fixed $b>0$, budgets with $\log B\leq(1-b)L$ have normalized speedup at most $(a+e)(1-b)+o(1)$ and cannot maximize once $e$ is small enough. Budgets with $\log B\geq(1+b)L$ have $x\geq e^{bL}$. The preceding envelope tends uniformly to zero there, since $(L+\log x)/(1+x)$ decreases for $x\geq e^{bL}$ once $L$ is large. Every maximizing budget therefore satisfies $\log B^{*}/L\to 1$. This also gives $B^{*}\to\infty$. Substitution into the already proved speedup limit yields

$$
\frac{S_{\gamma}(B^{*})}{aL}=\frac{1+o(1)}{1+\gamma B^{*}}\longrightarrow 1,
$$

so $\gamma B^{*}\to 0$ as well. No sharper equivalent for $B^{*}$ is implied by the assumed $o(\log B)$ remainder.

**Monotone optimal budgets.**

Now fix the entire feasible budget set, the gain curve $A(B)$ and the non-node cost c(B)=1+δ D(B)>0. For $B_{2}>B_{1}$,

$$
\frac{S_{\gamma}(B_{2})}{S_{\gamma}(B_{1})}=\frac{1+A(B_{2})}{1+A(B_{1})}\frac{c(B_{1})+\gamma B_{1}}{c(B_{2})+\gamma B_{2}}.
$$

The derivative of the final fraction has the sign of $B_{1}c(B_{2})-B_{2}c(B_{1})$, which is nonpositive under the stated condition on $B/c(B)$. Each larger budget therefore has a single-crossing comparison against each smaller budget. To include ties, suppose a smaller cost parameter admits an optimal $B_{1}$ and a larger cost parameter admits $B_{2}>B_{1}$. Optimality and the monotone ratio force equality of the two speeds at both parameters, so both budgets are optimal at both. This proves monotonicity of both the smallest and largest maximizers whenever they exist. The option $B=0$ has constant speed one and every positive-budget speed decreases with γ, so it respects the same ordering. This argument does not compare models or values of β whose feasible sets or gain curves change with γ.

The bound A(B)≤ B holds when the budget charges all draft nodes that can be accepted. Therefore γ≥ 1 and δ≥ 0 imply

$$
S_{\gamma}(B)=\frac{1+A(B)}{1+\gamma B+\delta D(B)}\leq 1.
$$

This conclusion is about the specified work and cost units. 

**Exact certificate for the deployment crossing.**

For the two rational proposals of Proposition 4, let $A_{A}(B)$ and $A_{B}(B)$ be the complete priority-tree values. Exact rational queue enumeration gives $A_{A}(7)=313/200$ and $A_{B}(12)=2$. At both endpoints of the interval $J=[11/250,9/200]$, exact rational comparison over every integer 1≤ B≤ 4096 gives the unique maximizers $7$ and $12$:

$$
\begin{array}{ccccc}\hline \hline \gamma&B_{A}^{*}&S_{A}(B_{A}^{*})&B_{B}^{*}&S_{B}(B_{B}^{*})\\ \hline  11/250&7&855/436&12&375/191\\ 9/200&7&513/263&12&150/77\\ \hline \hline \end{array}
$$

For any competing budget, comparing it with the specified maximizer and clearing the positive denominators gives an affine inequality in γ. Strict inequalities at both endpoints prove strict inequalities throughout $J$. The arithmetic and enumeration are implemented in checks/deployment_certificate.py. This is an exact rational certificate, not a floating-point search over costs.

An analytic bound excludes every omitted budget. Both proposals have $q_{\min}\geq 1/100$ and $q_{\max}\leq 3/5$. From Lemma 9 and the exit-time bound,

$$
1+A_{i}(B)\leq\frac{\log(3+2B)+\log 100}{\log(5/3)}<2\{\log(3+2B)+5\}.
$$

For γ≥ 1/25 this gives

$$
S_{i,\gamma}(B)<g(B):=\frac{2\{\log(3+2B)+5\}}{1+B/25}.
$$

The derivative is negative for B≥ 4096, since $2(25+B)/(3+2B)<5<\log(3+2B)+5$. Also $\log 8195<10$, so $g(4096)<750/4121<1$. Thus every $B>4096$ loses to the autoregressive option throughout $J$. The logarithm inequalities can be certified with rational Taylor bounds. The series for $e$, bounded after its fourth term by a geometric tail starting at $1/5!$, gives

$$
e\leq\sum_{j=0}^{4}\frac{1}{j!}+\frac{1/5!}{1-1/6}<\frac{261}{96}<\frac{25}{9},
$$

which implies $\log(5/3)>1/2$. The finite positive sums $\sum_{j=0}^{7}5^{j}/j!>100$ and $\sum_{j=0}^{20}10^{j}/j!>8195$ imply $\log 100<5$ and $\log 8195<10$.

We have therefore certified the full-budget envelopes on $J$:

$$
S_{A}^{*}(\gamma)=\frac{513/200}{1+7\gamma},\qquad S_{B}^{*}(\gamma)=\frac{3}{1+12\gamma}.
$$

The difference $S_{B}^{*}(\gamma)-S_{A}^{*}(\gamma)$ has the sign of 87-1956γ. They cross at

$$
\gamma^{*}=\frac{29}{652},\qquad S_{A}^{*}(\gamma^{*})=S_{B}^{*}(\gamma^{*})=\frac{489}{250}=1.956.
$$

The lower-cost side prefers $q_{B}$ and the higher-cost side prefers $q_{A}$, with both speeds greater than one. The certificate proves a unique crossing inside $J$. It makes no claim that this is the only crossing over the whole positive cost axis.

### C.12 An exact target-anchor construction

Fix a realized autoregressive target and a block length $d$. Write $P_{d}$ for its law on $\mathcal{V}^{d}$ and $R_{d}$ for a proposal law that is positive on the support of $P_{d}$. Draw $Z_{0}\sim P_{d}$ and $Z_{1},\ldots,Z_{K}\sim R_{d}$ independently. With $W_{j}=P_{d}(Z_{j})/R_{d}(Z_{j})$, choose an index according to

$$
\Pr(J=j\mid Z_{0},\ldots,Z_{K})=\frac{W_{j}}{\sum_{i=0}^{K}W_{i}},\qquad 0\leq j\leq K. \tag{34}
$$

Output the whole block $Z_{J}$. Count $d$ accepted draft tokens if J≥ 1 and zero if $J=0$. This conservative count ignores accidental matches with the anchor. The kernel is the iterated sampling-importance-resampling kernel of Andrieu et al. (2018, Section 2). Its exact invariance is an existing sampling result. We include the calculation to specify the resource and output interfaces.

**Exactness for every finite $K$.**

Put $N=K+1$ and use $R_{d}^{\otimes N}$ as a reference law for all coordinates. The density of the actual input law is $W_{0}$. For a bounded test function $f$, the output expectation is

$$
\mathbb{E}_{R_{d}^{\otimes N}}\left[W_{0}\frac{\sum_{i=0}^{K}W_{i}f(Z_{i})}{\sum_{i=0}^{K}W_{i}}\right].
$$

Define the integrand to be zero when the denominator is zero. Under the actual input law the anchor has positive weight almost surely. The weighted average is invariant under permutations of the coordinates. Exchangeability therefore permits replacing its multiplier $W_{0}$ by $N^{-1}\sum_{i}W_{i}$. The expectation becomes

$$
\frac{1}{N}\mathbb{E}_{R_{d}^{\otimes N}}\sum_{i=0}^{K}W_{i}f(Z_{i})=\mathbb{E}_{P_{d}}f.
$$

Thus the output block has law $P_{d}$ for every realized target, not merely after averaging its posterior.

**A finite failure bound.**

The same symmetry gives

$$
\Pr(J=0)=\frac{1}{N}\mathbb{E}_{R_{d}^{\otimes N}}\frac{\sum_{i}W_{i}^{2}}{\sum_{i}W_{i}}.
$$

For any λ>0, the terms with $W_{i}\leq\lambda$ contribute at most λ inside the expectation. Each remaining term satisfies $W_{i}^{2}/\sum_{j}W_{j}\leq W_{i}$. Hence

$$
\Pr(J=0)\leq P_{d}\left\{\log\frac{P_{d}(Y)}{R_{d}(Y)}>\log\lambda\right\}+\frac{\lambda}{K+1}. \tag{35}
$$

The expected accepted draft length is consequently at least $d$ times one minus this upper bound, clipped at zero. This does not assert that the finite-$K$ kernel is an optimal coupling.

**The rate and its converse in the independent-row model.**

For the rate statement, let the target rows at all prefixes be independent with a common law Π. Let the proposal be a fixed full-support vector $r$, independent of the environment, and set

$$
d_{r}=\mathbb{E}_{\mathbf{P}\sim\Pi}\operatorname{KL}(\mathbf{P}\|r)>0,\qquad C=-\sum_{x}m_{x}\log r_{x},\qquad m=\mathbb{E}\mathbf{P}.
$$

Then $d_{r}=C-\mathbb{E}H(\mathbf{P})$. Under the joint law of the environment and a target path, the increments of $\log(P_{d}(Y)/r^{\otimes d}(Y))$ are independent with mean $d_{r}$. They are integrable because the vocabulary is finite and $r$ has full support. For any fixed η>0, take

$$
d=\left\lfloor\frac{\log B}{d_{r}+2\eta}\right\rfloor,\quad K=\left\lfloor\frac{B}{d}\right\rfloor,\quad\lambda=\exp\{d(d_{r}+\eta)\}.
$$

The probability in (35) tends to zero by the law of large numbers and λ/(K+1)→ 0. Thus the lower limiting coefficient is at least $1/(d_{r}+2\eta)$. Letting η decrease to zero gives $1/d_{r}$.

For completeness, the matching upper bound uses the candidate support and is independent of the verifier’s computation. Suppose candidate path lengths $\ell_{j}$ are fixed before sampling, each path has marginal law $r^{\otimes\ell_{j}}$ independent of the target environment, and $\sum_{j}\ell_{j}\leq B$. Paths need not be mutually independent for this bound. Let $M_{t}$ be the number with $\ell_{j}\geq t$. For each environment define

$$
E_{t}=\left\{y:\log\frac{P_{t}(y)}{r^{\otimes t}(y)}\geq t(d_{r}-\eta)\right\}.
$$

If X≥ t, the output prefix must occur among the candidate prefixes. Target losslessness and a union bound imply

$$
\Pr(X\geq t\mid\text{environment})\leq P_{t}(E_{t}^{c})+M_{t}r^{\otimes t}(E_{t})\leq P_{t}(E_{t}^{c})+M_{t}e^{-t(d_{r}-\eta)}.
$$

The averaged first term is at most $e^{-c_{\eta}t}$ for some $c_{\eta}>0$. Indeed, for $0<s<1$ the negative exponential moment of one increment is

$$
\mathbb{E}_{\mathbf{P}}\sum_{x}\mathbf{P}_{x}^{1-s}r_{x}^{s}<\infty,
$$

its derivative at zero is $-d_{r}$, and a Chernoff bound applies. Summing the tail after an integer $n$ and using $\sum_{t}M_{t}\leq B$ gives

$$
\mathbb{E}X\leq n+\frac{e^{-c_{\eta}(n+1)}}{1-e^{-c_{\eta}}}+Be^{-(d_{r}-\eta)(n+1)}. \tag{36}
$$

Take $n=\lceil\log B/(d_{r}-\eta)\rceil$ and then let η decrease to zero. Together with the anchor construction this proves the coefficient $1/d_{r}$ for this resource class. If $d_{r}=0$, the target equals $r$ almost surely and a matching chain accepts $B$ tokens instead.

**Why this is not a one-call speculative decoder.**

The anchor must be an exact, conditionally independent target block. It can require $d$ new serial target calls. Counting its $d$ nodes by replacing Kd≤ B with (K+1)d≤ B leaves the node coefficient unchanged, but does not remove those calls. The procedure must output the whole selected block, including the whole anchor on failure, and then continue from the original target conditional law. Emitting only the first anchor token and discarding its suffix after selection does not follow from the block-invariance proof. A previously observed path or an approximate sampler state is not an exact anchor without a separate conditional-law argument.

### C.13 Lookahead on draft rows can beat the cross-entropy rate

The token-by-token converse does not extend to verifiers that read ahead. Let the vocabulary have $V$ tokens and let the drafter be uniform at every prefix. At every prefix, independently, the target row is uniform on a subset of $s$ tokens drawn uniformly at random, with $1<s<V$. The posterior mean is uniform, so $C=\log V$ and $d_{r}=\log(V/s)$. Draw $K$ independent uniform paths of length $d$ and read the target rows on their prefixes, which a single pass over the draft tree provides. Call a path supported if each of its tokens lies in the support of the target row at its prefix. If some path is supported, output the first supported path and count its $d$ tokens as accepted. Otherwise sample one token from the root row and end the round.

Fix the environment. Every prefix has exactly $s$ supported children, so the target law of a length-$d$ block is uniform on the $s^{d}$ supported paths. A uniform draft path is supported with probability $(s/V)^{d}$, and conditional on being supported it is uniform on the same set. The first supported path among independent drafts therefore has the target block law, and the fallback token has the target’s first-token law. The output is exact for every environment, and

$$
\mathbb{E}X\geq d\Big[1-\big(1-(s/V)^{d}\big)^{K}\Big].
$$

Take $d=\lfloor(1-\eta)\log B/\log(V/s)\rfloor$ and $K=\lfloor B/d\rfloor$ for a fixed η>0. Then $K(s/V)^{d}\to\infty$, so $\mathbb{E}X\geq(1-o(1))(1-\eta)\log B/d_{r}$. Together with (36) this gives the coefficient $1/d_{r}=1/\log(V/s)$, which exceeds $1/C=1/\log V$. The construction uses no target anchor and no target call outside the draft tree. It relies on the special structure of this posterior, and the best rate of such lookahead for a general posterior is open.

### C.14 Layer-wise generation and the charged budget

Consider the following precise layer-wise procedure. At each depth expand the $k$ generated prefixes with largest $q$ probability, or all generated prefixes if fewer than $k$ are available. Expand every vocabulary child of each selected parent. Continue to depth $D$ and retain the $B$ largest-probability nodes from the entire generated pool. Use a fixed tie order compatible with the global $q$-priority tree. The final verification budget is $B$. The cost of generating the larger pool is separate.

Put $a=-\log(1-(V-1)\varepsilon)$ and $b=\log(1/\varepsilon)$. The conditions

$$
k\geq B,\qquad D\geq\left\lceil\frac{\log(V+(V-1)B)+b}{a}\right\rceil
$$

ensure that the generated pool contains $\mathcal{T}_{B}(q)$. To see this, every ancestor of a top-$B$ node is itself in the top $B$, because every edge probability is strictly below one. At any depth there are at most $B$ such nodes, so layer pruning cannot remove one before it is expanded. Induction over depth proves inclusion. Lemma 9 bounds the depth of every required node by the stated $D$. The final selection therefore recovers $\mathcal{T}_{B}(q)$ exactly. The generated pool can have order $VBD$ nodes, so equality of final verification budgets does not imply equality of construction cost.

There is a concrete loss when the width is too small. Take $p=q$ uniform on V≥ 2 tokens. At depth $d$ the generated pool has

$$
n_{d}=\min(V^{d},Vk)
$$

nodes. All nodes at that depth have probability $V^{-d}$ and shallower nodes have higher priority. If $N_{d}$ nodes are retained, then

$$
A_{\mathrm{layer}}(B)=\sum_{d}N_{d}V^{-d},\qquad 0\leq N_{d}\leq\min(V^{d},Vk),\qquad\sum_{d}N_{d}=B
$$

whenever the depth supplies at least $B$ nodes. The infinite-pool sum is bounded by

$$
\sum_{d\geq 1}\min(1,VkV^{-d})=\log_{V}k+O_{V}(1).
$$

It equals $j+1+1/(V-1)$ when $k=V^{j}$. Thus fixed width permits only bounded acceptance in this example. If $k=\lfloor B^{\alpha}\rfloor$ for 0<α<1, choose, for example,

$$
D\geq\lceil\log_{V}(Vk)\rceil+\lceil B/(Vk)\rceil+2.
$$

This generates at least $B$ nodes. The final retained depth exceeds $\log_{V}k$ by a quantity tending to infinity since B/k→∞. The unretained geometric tail is then bounded, and

$$
A_{\mathrm{layer}}(B)=\frac{\alpha\log B}{\log V}+O_{V}(1).
$$

The full priority tree instead has coefficient $1/\log V$. These statements are about the stated generation rule. They do not certify a particular EAGLE-2 implementation without a separate check of its expansion, depth, scoring, tie handling and cost rules.

## D. Constructions

### D.1 Identical target-path records and different tree values

We prove Proposition 8(i) with vocabulary $\{0,1\}$, and Figure 6 draws the construction at $B=7$. The target is p(·∣ h)=(1,0) at every prefix, so its only path is $000\cdots$. Drafter $q_{A}$ is uniform at every prefix. Drafter $q_{B}$ is uniform at $h=0^{j}$, including the root, and is $(999/1000,1/1000)$ at every prefix containing a $1$. Both drafters have the common global lower bound $1/1000$. Every full target row and draft row observed along a target path is identical in the two models. In particular, every draft cost on that path is $\log 2$.

Figure 6: Records on the target’s path do not determine the tree. The vocabulary is $\{0,1\}$ and the target always emits $0$. Both drafters give probability $0.5$ to every token of the target’s text $0,00,000,\dots$, so every record along it is the same. Each tree keeps the $B=7$ prefixes with the largest $q(h)$. (a) The uniform drafter $q_{A}$ keeps the target’s text up to $000$ and accepts 3 tokens. (b) The drafter $q_{B}$ puts $0.999$ on token $0$ at every prefix that contains a $1$. The branch $1,10,100,\dots$ keeps $q(h)$ near $0.5$ and fills the budget, so $00$ with $q(h)=0.25$ stays outside and the tree accepts 1 token. At $B=256$ the counts are $8$ and $1$ (Proposition 8(i)).

Resolve ties by generation order, expanding the child $0$ before the child $1$. Under $q_{A}$, the word $0^{d}$ is selected at position $2^{d}-1$. Therefore

$$
A_{A}(B)=\lfloor\log_{2}(B+1)\rfloor.
$$

Under $q_{B}$, the first two selected nodes are $0$ and $1$. The off-path chain $1,10,100,\ldots$ has successive probabilities $\tfrac{1}{2}(999/1000)^{j}$. Before any of the first $256$ selections, an unselected word on this chain has probability greater than $1/4$, because

$$
(999/1000)^{254}\geq 1-254/1000=746/1000>1/2.
$$

The competing target word $00$ has probability $1/4$ and cannot be selected in the first $256$ nodes. Thus $A_{B}(B)=1$ for 2≤ B≤ 256. At $B=256$ the two values are $8$ and $1$. Any predictor based only on the target-path records has the same input law in these two models. The sum of its two expected absolute errors is at least $7$ by the triangle inequality. The example is a population nonidentifiability statement, not a claim about insufficient sample size. The target is a point mass. Corollary 15 below gives a finite-sample counterpart for a target with full support.

The preceding argument is analytic and uses rational inequalities. The existing finite-tree certificate enumerates the same nodes with exact rational arithmetic. It checks the ordering implementation and does not supply an asymptotic argument.

**Corollary 15 (Finite target-path records under full support).**

There is an i.i.d. target with full support on three tokens and two full-support drafters with the same target-path cross-entropy rate $\log 3$ for which, at a budget of $256$ non-root nodes,

$$
V_{A}:=A_{\mathrm{det}}(256;q_{A})\geq 4,\qquad V_{B}:=A_{\mathrm{det}}(256;q_{B})<1.0001
$$

under every ancestry-compatible priority tie rule. Fix such a rule. In model $i\in\{A,B\}$, let $R_{i,n}$ contain the $n$ target tokens from the root and the full target and draft rows at the root and every reached prefix through depth $n$ (including the terminal row). Let $\widehat{V}=f(R_{i,n},U)$ be any real-valued measurable predictor, with an optional independent random seed $U$. The same $f$ is used in both models, without the model label or off-path queries. For every n≥ 1,

$$
\max_{i\in\{A,B\}}\mathbb{E}_{i}\bigl|\widehat{V}-V_{i}\bigr|\ \geq\ \tfrac{1}{2}(V_{A}-V_{B})(1-10^{-4})^{n}. \tag{37}
$$

The expectation is over the target path and the predictor’s seed. At $n=1000$ this lower bound exceeds $1.35720$ tokens for every tie rule and $1.80955$ for generation order with children $0,1,2$.

**Proof.**

Put $e=1/10000$, $s=9999/20000$, and $p=(s,s,e)$. Let $q_{A}$ be uniform at every prefix. Let $q_{B}$ be uniform except at prefixes $h$ with $|h|<256$ that contain a $2$, where its row is $(999/1000,1/2000,1/2000)$. All rows have full support. Beyond the first $256$ draws every path has draft cost $\log 3$ per token in both models. The total deviation from $n\log 3$ is bounded uniformly in $n$ and in the path, since only finitely many bounded costs can differ. Thus the rate in (2) equals $\log 3$ on every path, in particular almost surely.

By (1), each complete level contributes one. The uniform tree first takes all $3+9+27+81=120$ prefixes through depth four, then $136$ of the $243$ words at depth five. This proves $V_{A}\geq 4$. Generation order takes the lexicographically first $136$: the $81$ starting with $0$, the $27$ starting with $10$, the $27$ starting with $11$, and $12000$. Hence its exact value is

$$
\begin{aligned}
V_{A} &=4+s+2s^{2}+es^{4} \\
 &=\frac{7999770004000599960001}{1600000000000000000000}\simeq 4.999856252500375.
\end{aligned}
$$

For $q_{B}$, the three depth-one words have mass $1/3$. The $253$ words $20^{j}$, 1≤ j≤ 253, each have draft mass at least

$$
\tfrac{1}{3}(999/1000)^{253}\geq\tfrac{1}{3}(1-253/1000)>1/9.
$$

A word of depth at least two starting with $0$ or $1$ has mass at most $1/9$. A word branching off the displayed chain before its last node has mass at most $1/6000$. Descendants of its last node have strictly smaller mass than that node, since all edge probabilities are less than one. Thus exactly the three depth-one words and the displayed chain are selected, for every tie rule. Their target masses give the exact rational value

$$
\begin{aligned}
V_{B} &=1+e\sum_{j=1}^{253}s^{j}=1+\frac{es(1-s^{253})}{1-s} \\
 &\simeq 1.000099980002<1+e,
\end{aligned}
$$

where the strict upper bound uses $s<1/2$.

Couple the two records by using the same target path and seed. If the $n$ tokens contain no $2$, an event of probability $(1-e)^{n}$, the two records and predictions coincide. On that event the sum of the two absolute errors is at least $V_{A}-V_{B}$ by the triangle inequality. Taking expectations and then half the sum proves (37). For $n=1000$, use $(1-e)^{1000}\simeq 0.904832894$, the exact $V_{B}$ above, and either $V_{A}\geq 4$ or its generation-order value. ∎

**What a longer record can distinguish.**

With the terminal row observed, the coupled records coincide exactly when no $2$ occurs in the first $\min(n,255)$ tokens. A first $2$ at depth at most $255$ reveals a nonuniform row under $q_{B}$, and a later first $2$ cannot do so. For this known pair of models the exact minimax absolute error is therefore

$$
\inf_{f}\max_{i\in\{A,B\}}\mathbb{E}_{i}|\widehat{V}-V_{i}|=\tfrac{1}{2}(V_{A}-V_{B})(1-e)^{\min(n,255)}.
$$

Indeed, on a token string where a row distinguishes the models, return the value of the identified model, and on a shared record return the midpoint. This attains the lower bound under both models. For $m$ independent root paths of $n$ tokens each, the elementary lower bound uses $(1-e)^{mn}$ and the exact two-model risk uses $(1-e)^{m\min(n,255)}$ in place of the single-path factors.

**What suffices.**

The records of Corollary 15 lack one quantity, the threshold $\theta_{B}$ of Theorem 1. It is the draft cost of the $B$th prefix that the drafter selects, so expanding the drafter alone determines it and no evaluation of the target is needed. In the two models of the corollary the thresholds at the root are $5\log 3\simeq 5.49$ and $\log 3+253\log(1000/999)\simeq 1.35$ nats. Given $\theta_{B}$, Theorem 1(i) writes the accepted length as $\mathbb{E}T_{\geq}(\theta_{B})-1+b_{B}$, where $T_{\geq}(\theta_{B})$ is the first time the draft cost of the target’s text reaches the threshold. Target text continued from a root therefore gives an unbiased sample of $T_{\geq}(\theta_{B})-1$, and an average over roots estimates $A_{\mathrm{det}}(B;q)$ up to the boundary term $b_{B}$ without verifying a single tree node. The boundary term vanishes when the target almost surely visits no prefix of draft cost exactly $\theta_{B}$. Choosing among drafters at a budget $B$ thus needs target text and each drafter’s own tree, while target-path records alone cannot decide it.

### D.2 The two-state persistence calculation

For Proposition 8(ii), let π=(9/10,1/10) and

$$
Q_{a}=(1-a)I+a\mathbf{1}\pi^{\top},\qquad 0<a\leq 1.
$$

Draw the root state from π. At each prefix independently draw its child states from the row of $Q_{a}$ indexed by the parent state. The realized target row at state $s$ is the point mass on token $s$. Thus, after averaging the environment, the target output is the stationary Markov chain with initial law π and transition $Q_{a}$. The drafter is the fixed vector r=π and is not given the realized state tree. The one-node posterior row law is the same for every $a$.

The Markov ergodic theorem gives the common target-path cost rate

$$
C=-\tfrac{9}{10}\log(9/10)-\tfrac{1}{10}\log(1/10)=0.3250829733914482\ldots,\qquad C^{-1}=3.0761377305228823\ldots.
$$

The $r$-priority tree is independent of $a$. Its exact mean coverage is

$$
A_{a}(B)=\sum_{x_{1:d}\in\mathcal{T}_{B}(r)}\pi_{x_{1}}\prod_{t=2}^{d}Q_{a}(x_{t-1},x_{t}). \tag{38}
$$

Here the sum runs over all non-root nodes, not just leaves. To reproduce the finite value, initialize a priority queue with nodes $0$ and $1$ carrying proposal masses $r_{i}$ and target masses $\pi_{i}$. Pop the largest proposal mass, breaking ties by insertion order. Add its target mass to the total, then insert its children in token order $0,1$. A child $j$ of a node ending in $i$ receives proposal mass $r(h)r_{j}$ and target mass $P(h)Q_{a}(i,j)$. Stop after $B$ pops. All inputs and arithmetic are rational for $a=1$ and $a=1/10$.

At $B=64$, (38) gives

$$
A_{1}(64)\approx 10.780577350275376,\qquad A_{1/10}(64)\approx 22.313997962683487.
$$

The finite sums are checked with exact rational arithmetic. The displayed logarithms and decimal conversions are floating-point evaluations, and no Monte Carlo estimate is used. Persistence changes these finite values while keeping the coefficient of the fixed $r$-priority tree unchanged. This statement does not keep the best value over all possible trees unchanged. In this example the averaged target entropy rate is $\sum_{i}\pi_{i}H(Q_{a}(i,\cdot))$, which does depend on $a$.

### D.3 Mixtures of response environments

The precise condition for Proposition 8(iii) concerns the normalized acceptance, rather than the unnormalized expression $\log B/C(\omega)$. Let a response environment ω be drawn once and retained throughout the response. Suppose

$$
\frac{A_{\omega}(B)}{\log B}\longrightarrow\frac{1}{C(\omega)}\quad\text{for almost every }\omega,\qquad 0<C(\omega)<\infty,
$$

and suppose the family $\{A_{\omega}(B)/\log B:B\geq 2\}$ is uniformly integrable under the environment law. Vitali’s convergence theorem then gives

$$
\frac{\mathbb{E}_{\omega}A_{\omega}(B)}{\log B}\longrightarrow\mathbb{E}_{\omega}\frac{1}{C(\omega)}. \tag{39}
$$

If $\mathbb{E}C(\omega)<\infty$, convexity of $x\mapsto 1/x$ gives

$$
\mathbb{E}[1/C(\omega)]\geq 1/\mathbb{E}[C(\omega)].
$$

These are standard convergence and Jensen arguments. A convenient sufficient condition is an integrable $G$ with $A_{\omega}(B)\leq G(\omega)\log B$ for all B≥ 2. In the deterministic-tree case, a common vocabulary and a common positive proposal floor give such a bound directly from (15). If the floor varies with ω, the common bound is unavailable. Conditional first-order limits alone do not justify interchanging the environment expectation and B→∞. In particular, integrability of $1/C$ alone does not establish uniform integrability of the actual normalized acceptance.

### D.4 Consecutive rounds

Part (i) of Corollary 3 is an identity and needs no floor. Part (ii) follows from a bound that holds for every realized text.

**Lemma 16 (Rounds and draft cost).**

In the setting of Corollary 3, assume a vocabulary of size V≥ 2 and the floor q(x∣ h)≥ε>0 of Assumption 1(i). Follow each response through the tree of every round and emit through its first token outside the tree, or stop at the end of the response. Set $t_{B}=\log(V+(V-1)B)$ and $b=\log(1/\varepsilon)$. For every realized set of texts with $t_{B}>b$,

$$
\frac{S}{t_{B}+b}\ \leq\ R_{B}\ \leq\ \frac{S}{t_{B}-b}+M.
$$

The limit of Corollary 3(ii) follows, and it holds in probability when the assumptions on the texts hold in probability.

**Proof.**

In each round that emits its first token outside the tree, the emitted block is a frontier word of the tree grown at that round’s start. By Lemma 9 its conditional draft cost lies in $[t_{B}-b,t_{B}+b]$. A round cut inside the tree emits a prefix of a frontier word, so its cost is at most $t_{B}+b$, and there is at most one such round per response. The blocks partition each response and their conditional costs add up to $S$ by the chain rule. Thus $(R_{B}-M)(t_{B}-b)\leq S\leq R_{B}(t_{B}+b)$. The limit follows since $t_{B}/\log B\to 1$ for fixed $V$. ∎

The weights with which responses are pooled depend on the quantity measured. Give the two environments of Proposition 41 equally many tokens in long responses, with the end condition above. At a root drawn equally from the two environments, $q_{B}$ has the larger mean coverage for all sufficiently large budgets. Over the complete texts $q_{A}$ has the larger limiting output per call after normalization by $\log B$, because its token-pooled cross-entropy is lower. The same pair of drafters, the same protocol and the same budget thus change winner with the quantity measured, for long texts of equal length and sufficiently large budgets.

### D.5 A stationary renewal counterexample for lists

Let independent cycles consist of one active location followed by $L$ quiet locations, with

$$
\Pr(L\geq n)=n^{-\zeta},\qquad n\geq 1,\qquad 1<\zeta<2.
$$

Then $\mathbb{E}L=\sum_{n\geq 1}n^{-\zeta}<\infty$. Construct the stationary version by choosing the cycle containing the origin with probability proportional to its length and choosing the origin uniformly within that cycle. Cycle lengths include both $2$ and $3$, so the stationary renewal process is ergodic. Let all prefixes at the same depth share this time environment. At every location set $q=(1/2,1/2)$. Set $p=q$ at quiet locations and $p=(1,0)$ at active locations.

Every target path has total draft cost $S_{n}=n\log 2$, so the cross-entropy rate exists with no fluctuation. The stationary mean total variation is $1/[2(1+\mathbb{E}L)]>0$. Nevertheless, the probability that the next $B$ locations are all quiet is

$$
\frac{\mathbb{E}(L-B+1)_{+}}{1+\mathbb{E}L}=\frac{\sum_{n=B}^{\infty}n^{-\zeta}}{1+\sum_{n=1}^{\infty}n^{-\zeta}}.
$$

On this event a single candidate of length $B$ is accepted in full. Thus the admissible choice $K=1,D=B$ gives

$$
A_{\mathrm{list}}(B)\geq\frac{B\sum_{n=B}^{\infty}n^{-\zeta}}{1+\sum_{n=1}^{\infty}n^{-\zeta}}=\Omega(B^{2-\zeta}), \tag{40}
$$

which exceeds logarithmic growth. This identifies the missing expected-lifetime control rather than a failure of the path law of large numbers. 

The same conclusion holds with strictly positive mismatch at every location. At the $j$th quiet location replace $p$ by

$$
p_{j}=\left(\frac{1}{2}+\frac{1}{8(j+1)^{2}},\frac{1}{2}-\frac{1}{8(j+1)^{2}}\right).
$$

The conditional probability of accepting any consecutive quiet segment is at least

$$
c_{\mathrm{surv}}=\prod_{j=1}^{\infty}\left(1-\frac{1}{8(j+1)^{2}}\right)>0.
$$

Positivity follows from summability of the subtracted terms. Multiplying (40) by this constant preserves the lower bound. The marked renewal environment remains stationary and ergodic, the proposal floor remains $1/2$, and the target-path cost remains exactly $n\log 2$. Condition (R) fails in both versions.

## E. Full-scheme limits

### E.1 The information and query interfaces

This appendix compares three classes in a fixed posterior model. The comparison concerns accepted draft nodes in one round. It does not identify a number of target-model calls or a wall-clock speedup. 

Fix the information available before drafting. Let Θ describe the unknown target probability system, and let $p_{\Theta}^{(d)}$ denote its distribution on words of length $d$. The drafter knows the law of Θ but not its realization. It draws a prefix-closed tree $\mathcal{T}$ independently of Θ, with at most $B$ non-root nodes almost surely. Write $\mathcal{T}_{d}$ for its depth-$d$ nodes and $N_{d}=|\mathcal{T}_{d}|$. Thus $\sum_{d}N_{d}\leq B$ on every realization.

In the unrestricted class, verification may use the full target system and arbitrary computation. Its output, together with a correct continuation, must have law $p_{\Theta}$ for each fixed environment, after averaging over tree and verification randomness. Denote that completed output by $Y$. The accepted count must satisfy

$$
\{X\geq d\}\subseteq\{Y_{1:d}\in\mathcal{T}_{d}\}. \tag{41}
$$

This condition excludes counting unproposed tokens as accepted drafts. No conditional exactness given the realized random tree is imposed. A sequence-level coupling can require residual state for its correct continuation. It is therefore not automatically a standard round that can be restarted from only the emitted prefix. 

This distinction is material. The fixed-tree ceiling of Hu et al. (2026, Theorem 1 and Appendix A.1) assumes a target continuation that remains target-distributed after conditioning on the realized tree and its auxiliary control randomness. That interface gives the coverage ceiling in (1). Our unrestricted class only fixes the target marginal after averaging the tree randomness. It can couple the selected output with the random tree and is a larger class. 

### E.2 Two information-spectrum bounds

Define the predictive word law and information density by

$$
Q_{d}(y)=\mathbb{E}_{\Theta}p_{\Theta}^{(d)}(y),\qquad Z_{d}=\log\frac{p_{\Theta}^{(d)}(Y_{1:d})}{Q_{d}(Y_{1:d})},\qquad Y\mid\Theta\sim p_{\Theta}. \tag{42}
$$

Zero-probability words are omitted from these expressions. All probabilities involving $Z_{d}$ average both the environment and the target path. For dependent environments, $Q_{d}$ is the full predictive law. It need not be a product of one-step posterior means.

**Lemma 17 (Information-spectrum bounds).**

Every scheme in the unrestricted class satisfies, for each real $a$,

$$
\Pr(X\geq d)\leq\Pr(Z_{d}<a)+e^{-a}\mathbb{E}N_{d}. \tag{43}
$$

Conversely, for integers d≥ 1 and M≥ 1 with Md≤ B, there is an unrestricted lossless scheme satisfying, for every a≥ 0,

$$
\mathbb{E}X\geq d\left[1-\Pr(Z_{d}>a)-\exp\{-Me^{-a}\}\right]_{+}. \tag{44}
$$

**Proof.**

For a fixed environment, let

$$
A_{\Theta}=\{y:p_{\Theta}^{(d)}(y)\geq e^{a}Q_{d}(y)\}.
$$

If X≥ d, either $Y_{1:d}\notin A_{\Theta}$ or $\mathcal{T}_{d}$ intersects $A_{\Theta}$. For each fixed word with $Q_{d}(y)>0$, Markov’s inequality gives

$$
\Pr_{\Theta}(y\in A_{\Theta})\leq e^{-a}\mathbb{E}_{\Theta}\frac{p_{\Theta}^{(d)}(y)}{Q_{d}(y)}=e^{-a}.
$$

The tree is independent of the environment. Averaging the union bound over its depth-$d$ words proves (43).

For the lower bound, draw $M$ independent words from $Q_{d}$ and use the union of their prefixes as the tree. Its size is at most $Md$. We use the finite random-set matching formula underlying multi-draft optimal transport (Sun et al., 2023). If a target law is $p$ and the candidates are independent with law $q$, the maximum matching probability is

$$
\alpha^{*}(p,q,M)=1-\max_{A}\{p(A)-1+(1-q(A))^{M}\}.
$$

This is the finite coupling theorem, applied to the set of candidate values. Duplicates do not change the formula. It is an existing transport principle rather than a new contribution here. 

Set $R=e^{a}$ and $\eta=p\{p(y)>Rq(y)\}$. For every set $A$, with $x=q(A)$,

$$
p(A)\leq\eta+\min(1,Rx),\qquad(1-x)^{M}\leq e^{-Mx}.
$$

On 0≤ x≤ 1/R, the convex function $Rx-1+e^{-Mx}$ is bounded above by the larger of its endpoint values, namely $e^{-M/R}$. On x≥ 1/R, the expression $\min(1,Rx)-1+e^{-Mx}$ is at most the same value. Consequently,

$$
\alpha^{*}(p,q,M)\geq 1-\eta-e^{-M/R}.
$$

Apply this to $p=p_{\Theta}^{(d)}$ and $q=Q_{d}$, using an optimal sequence coupling for each environment. On a matched word, accept all $d$ draft tokens. On the other event, claim no matched draft prefix and complete the output according to the remaining target law. The target marginal is exact for every environment. Averaging over environments proves (44). ∎

The lower-bound construction can require the entire length-$d$ target distribution and a large transport plan. It is not a claim that one target pass on the sampled tree suffices. The upper bound remains valid if such extra queries or computation are prohibited.

### E.3 Independent posterior rows and the unrestricted limit

At every finite token prefix $h$, draw a row $\mathbf{P}_{h}$ independently from a common posterior Π. These rows form the environment. Let

$$
m=\mathbb{E}_{\Pi}\mathbf{P},\qquad I=\mathbb{E}_{\Pi}\operatorname{KL}(\mathbf{P}\|m)=H(m)-\mathbb{E}_{\Pi}H(\mathbf{P}). \tag{45}
$$

Assume V≥ 2 and $m_{i}>0$ for every token. Individual target rows may have zero entries. Let $A_{\rm all}(B)$ be the largest Bayes expected accepted count over the unrestricted class above.

**Proposition 18 (Unrestricted posterior rate).**

If $I>0$, then

$$
A_{\rm all}(B)=\frac{\log B}{I}+o(\log B).
$$

If $I=0$, then $A_{\rm all}(B)=B$.

**Proof.**

Independence of the rows gives $Q_{d}=m^{\otimes d}$. Along a target path, every newly visited row is independent of all previously visited rows. Therefore

$$
Z_{d}=\sum_{t=1}^{d}Z_{t}^{(1)},\qquad Z_{t}^{(1)}\overset{\rm iid}{\sim}\log\frac{\mathbf{P}(Y)}{m(Y)},\quad Y\mid\mathbf{P}\sim\mathbf{P},
$$

and $\mathbb{E}Z_{t}^{(1)}=I$. The moment-generating function is

$$
M(s)=\mathbb{E}_{\Pi}\sum_{i}\mathbf{P}_{i}^{1+s}m_{i}^{-s},\qquad s>-1.
$$

It is finite on a neighborhood of zero and differentiable there, with $M(0)=1$ and $M^{\prime}(0)=I$. This follows from the finite alphabet, positive $m$, and the boundedness of $x^{1+s}|\log x|$ on $[0,1]$ for $s$ in a compact neighborhood of zero. Terms with $x=0$ are defined by continuity.

Fix 0<δ<I. Chernoff’s inequality gives constants $c_{+}(\delta),c_{-}(\delta)>0$ such that

$$
\Pr\{Z_{d}>d(I+\delta)\}\leq e^{-dc_{+}(\delta)},\qquad\Pr\{Z_{d}<d(I-\delta)\}\leq e^{-dc_{-}(\delta)}.
$$

For example, the two exponents can be any positive values obtained from 

$$
s(I+\delta)-\log M(s),\qquad-s(I-\delta)-\log M(-s),
$$

respectively, at sufficiently small $s>0$.

Take $d=\lfloor\log B/(I+2\delta)\rfloor$, $M=\lfloor B/d\rfloor$, and a=d(I+δ) in (44). Both error terms tend to zero, since

$$
\log M-a\geq\frac{\delta}{I+2\delta}\log B-O(\log\log B)\longrightarrow\infty.
$$

It follows that $\liminf A_{\rm all}(B)/\log B\geq 1/(I+2\delta)$.

For the converse, sum (43) over depths greater than an integer $D$, with a=d(I-δ). The first $D$ tail probabilities are at most one. The node budget gives

$$
\mathbb{E}X\leq D+\frac{e^{-c_{-}(\delta)(D+1)}}{1-e^{-c_{-}(\delta)}}+Be^{-(I-\delta)(D+1)}.
$$

Set $D=\lceil\log B/(I-\delta)\rceil$. The last two terms are $O(1)$, uniformly over all allowed schemes. Hence $\limsup A_{\rm all}(B)/\log B\leq 1/(I-\delta)$. Letting δ decrease to zero proves the result.

If $I=0$, nonnegativity of KL implies $\mathbf{P}=m$ almost surely. A length-$B$ chain drawn from $m$ can then be accepted in full. The node budget also gives X≤ B, proving equality. ∎

### E.4 The deterministic benchmark

In the same independent-row model, averaging a fixed tree’s target coverage over the environment yields its coverage under the IID source $m$. The optimal deterministic tree is thus the $m$-priority tree. Its entropy rate is the classical Tunstall result (Tunstall, 1967), applied to non-root node counting. This is a citation and direct corollary, not a new coding theorem. With

$$
F_{B}=V+(V-1)B,\qquad m_{\min}=\min_{i}m_{i},
$$

the corresponding finite bounds and first-order term are

$$
\frac{\log F_{B}+\log m_{\min}}{H(m)}-1\leq A_{\rm det}^{\rm opt}(B)\leq\frac{\log F_{B}}{H(m)}-1,\qquad A_{\rm det}^{\rm opt}(B)=\frac{\log B}{H(m)}+O(1). \tag{46}
$$

The node-count conversion also follows directly from Lemma 9 applied to the matched IID source, together with the exit-word entropy identity. For a fixed positive reference drafter $r$, its $r$-priority tree instead has denominator

$$
C(m,r)=-\sum_{i}m_{i}\log r_{i}=H(m)+\operatorname{KL}(m\|r).
$$

The distinction is between an optimal deterministic tree given the posterior and a particular tree ordered by a possibly miscalibrated drafter. 

### E.5 A precise local class and its rate

We now restrict the independent-row model to the following recursively generated local class. At each reached node, the current budget and draft-side state have been fixed before its target row is read. The state may depend on the token prefix, ancestor seeds, and remaining budget. It does not contain information about the unvisited target rows or descendant seeds. A new seed $U$, independent of the current row and all fresh descendant rows, chooses the children, their integer budgets, and a response function $g$. The response obeys

$$
Y=g(\mathbf{P},U),\qquad Y\mid\mathbf{P}\sim\mathbf{P}
$$

at every possible pre-arrival state. All verifier randomness is included in $U$. The current output is accepted exactly when its token is among the proposed children. Otherwise it is a correction and the round ends. At the selected child the same interface is restarted with a fresh row and a fresh seed. Child budgets cannot be selected using descendant seeds. All these choices can be generated recursively before verification, so the proposed tree remains independent of the environment.

This class is more specific than all verifiers that read only the current target row. In particular, it does not include arbitrary correlated descendant seeds, selection based on future subtrees, or residual state that changes the fresh-row law. The interface is what permits the entropy argument below. 

For a single valid representation, define

$$
r_{u}(i)=\Pr_{\Pi}\{g(\mathbf{P},u)=i\},\qquad h(g,U)=H(Y\mid U)=\mathbb{E}H(r_{U}),
$$

and let

$$
\kappa_{\rm loc}=\inf_{U\perp\mathbf{P},\ Y=g(\mathbf{P},U),\ Y\mid\mathbf{P}\sim\mathbf{P}}H(Y\mid U)=I+\Psi(\mathbf{P}\mathbin{\to}Y). \tag{47}
$$

The excess functional information Ψ and the representation identity are due to Li & El Gamal (2018, Section VI). We use natural logarithms. In particular, 

$$
I\leq\kappa_{\rm loc}\leq H(m).
$$

These information quantities are existing definitions and identities. The result below concerns their operation under the stated tree interface. 

**Proposition 19 (Local posterior rate).**

If $\kappa_{\rm loc}>0$, the optimal expected accepted count $A_{\rm loc}(B)$ in this local class satisfies

$$
A_{\rm loc}(B)=\frac{\log B}{\kappa_{\rm loc}}+o(\log B),\qquad A_{\rm loc}(B)\leq\frac{\log F_{B}}{\kappa_{\rm loc}}-1. \tag{48}
$$

**Proof.**

Condition on all drafting seeds. The exit word $W$, including the correction token, belongs to the complete frontier code of the realized tree. The code has at most $F_{B}$ words, so

$$
H(W\mid U_{\rm all})\leq\log F_{B}.
$$

Given the seeds, the row-averaged transition probability at a visited node is $r_{U_{t}}(Y_{t})$. Independent fresh target rows and the restriction on descendant seeds give the entropy chain rule

$$
H(W\mid U_{\rm all})=\mathbb{E}\sum_{t=1}^{X+1}-\log r_{U_{t}}(Y_{t}).
$$

Before the new seed at a reached node is drawn, that state’s response representation has conditional mean entropy at least $\kappa_{\rm loc}$. The event that this node is reached depends only on preceding rows and seeds. Taking expectations term by term therefore gives

$$
H(W\mid U_{\rm all})\geq\kappa_{\rm loc}\mathbb{E}(X+1).
$$

This proves the upper bound. The sums are finite because X≤ B.

For achievability, fix any representation with entropy $h=h(g,U)$ and an integer cutoff $B_{0}>V$. At a node with budget $b\geq B_{0}$, draw its seed and propose all $V$ children. Assign child $i$ the budget

$$
b_{i}=\lfloor(b-V)r_{U}(i)\rfloor.
$$

The cost is $V+\sum_{i}b_{i}\leq b$ on every realization. Output $g(\mathbf{P},U)$ and continue in that child’s subtree. If $b<B_{0}$, draw the correct target token and stop without accepting another draft token.

Let τ be the number of accepted steps and let $b_{t}$ be the remaining budget along the chosen path. If a token has $r_{U}(i)=0$, it is selected with probability zero. On every other selected token,

$$
\log(b+1)-\log(b_{i}+1)\leq-\log r_{U}(i)+\eta_{B_{0}},\qquad\eta_{B_{0}}=\log\frac{B_{0}+1}{B_{0}-V}.
$$

The conditional expectation of the right side is $h+\eta_{B_{0}}$. Since τ≤ B and the terminal budget satisfies $b_{\tau}+1\leq B_{0}$, summing the conditional inequalities yields

$$
A_{\rm loc}(B)\geq\mathbb{E}\tau\geq\frac{[\log(B+1)-\log B_{0}]_{+}}{h+\eta_{B_{0}}}.
$$

For a fixed representation, take $B_{0}=\lceil(\log B)^{2}\rceil$ for sufficiently large $B$. Then $\log B_{0}=o(\log B)$ and $\eta_{B_{0}}\to 0$. Finally choose representations with $h$ arbitrarily close to $\kappa_{\rm loc}$. This proves the matching first-order term without requiring the infimum to be attained. ∎

The seed is shared between drafting and verification. It couples the proposed children to the later target response after averaging the unknown row. Exponential races provide a particular shared-randomness mechanism (Kobus & Gündüz, 2025, Section 3 and Algorithm 5). That mechanism is not asserted to minimize (47). The accepted-rank entropy optimized in that paper and the conditional entropy H(Y∣ U) in this appendix are distinct objects. The exact local rate here relies on optimization over valid response representations and the stated budget construction.

### E.6 The inequality chain and its domain

For a fixed posterior with $m>0$, a fixed positive reference $r$, and $I>0$, the preceding results imply

$$
I\leq I+\Psi\leq H(m)\leq C(m,r). \tag{49}
$$

The four denominators refer respectively to the unrestricted coupling class, the fresh-seed local class, the posterior-optimal deterministic tree, and the $r$-priority tree. They do not describe four implementations with the same oracle access or cost. In particular, the first optimum permits sequence-level target information, the second permits optimized shared randomness, and the last fixes the ordering rule to $r$.

The measured discrepancy of an actual drafter is 

$$
\mathbb{E}\operatorname{KL}(\mathbf{P}\|r)=I+\operatorname{KL}(m\|r).
$$

It equals $I$ only when the drafter is calibrated to the posterior mean. When $I=0$, the unrestricted and local classes have value $B$, so their logarithmic formulas are replaced by this linear boundary case.

### E.7 Dependent environments and an information rate

Return to the arbitrary environment model of Appendix E.1. Suppose there is a deterministic $I_{\rm rate}>0$ such that

$$
\frac{Z_{d}}{d}\longrightarrow I_{\rm rate}\quad\hbox{in probability}, \tag{50}
$$

and, for each $0<\delta<I_{\rm rate}$,

$$
\sum_{d=1}^{\infty}\Pr\{Z_{d}<d(I_{\rm rate}-\delta)\}<\infty. \tag{51}
$$

Stationarity is compatible with these assumptions but does not imply the lower-tail condition.

**Proposition 20 (Information-rate extension).**

Under (50) and (51),

$$
A_{\rm all}(B)=\frac{\log B}{I_{\rm rate}}+o(\log B),\qquad I_{\rm rate}=\lim_{d\to\infty}\frac{I(\Theta\mathbin{;}Y_{1:d})}{d}.
$$

The same conclusion holds if the summability condition is replaced, for every such δ, by

$$
\sum_{d>\lceil\log B/(I_{\rm rate}-\delta)\rceil}^{B}\Pr\{Z_{d}<d(I_{\rm rate}-\delta)\}=o(\log B).
$$

**Proof.**

Fix $0<\delta<I_{\rm rate}$. For the lower bound, take

$$
d=\left\lfloor\frac{\log B-2\log\log B}{I_{\rm rate}+2\delta}\right\rfloor,\quad M=\lfloor B/d\rfloor,\quad a=d(I_{\rm rate}+\delta).
$$

The upper-tail error in (44) tends to zero by convergence in probability. Also $\log M-a\to\infty$. Therefore the lower limit of $A_{\rm all}(B)/\log B$ is at least $1/(I_{\rm rate}+2\delta)$.

For the upper bound, set $D=\lceil\log B/(I_{\rm rate}-\delta)\rceil$ and use (43) at $a=d(I_{\rm rate}-\delta)$. Summing and applying the hard node budget gives

$$
\mathbb{E}X\leq D+\sum_{d=D+1}^{B}\Pr\{Z_{d}<d(I_{\rm rate}-\delta)\}+Be^{-(D+1)(I_{\rm rate}-\delta)}.
$$

The probability sum tends to zero under summability, and it is $o(\log B)$ under the weaker condition. The last term is at most one. Let $B$ grow and then let δ decrease to zero.

It remains to identify the limit as a mutual-information rate. For a finite alphabet, $Z_{d}/d$ is uniformly integrable. Indeed, $Z_{d}\leq-\log Q_{d}(Y_{1:d})$ and

$$
\Pr\{-\log Q_{d}(Y_{1:d})>dt\}\leq V^{d}e^{-dt}.
$$

For $t>\log V$, this is bounded by $e^{-(t-\log V)}$, uniformly in d≥ 1. In the other direction, $\mathbb{E}e^{-Z_{d}}\leq 1$, so $\Pr(-Z_{d}>dt)\leq e^{-dt}$. Integrating these exponential tail bounds proves uniform integrability of both positive and negative parts. Thus convergence in probability gives

$$
\frac{\mathbb{E}Z_{d}}{d}\longrightarrow I_{\rm rate}.
$$

The identity $\mathbb{E}Z_{d}=I(\Theta\mathbin{;}Y_{1:d})$ proves the claimed interpretation. ∎

An explicit sufficient setting is a bounded additive information density driven by a finite irreducible aperiodic Markov chain, 

$$
Z_{d}=\sum_{t=1}^{d}g(W_{t-1},W_{t})+O(1),
$$

with a uniformly bounded remainder. The tilted transition matrix $T_{s}(i,j)=T(i,j)e^{sg(i,j)}$ has a simple leading eigenvalue near $s=0$. Its logarithmic derivative at zero is the stationary mean of $g$. Taking a small negative tilt gives an exponential lower-tail bound and hence (51). A general hidden-state filtering model need not have this finite additive representation. A mean information limit or an almost-sure density limit alone is insufficient to control the expected accepted length.

## F. First-passage formulas for draft-priority trees

A drafter that knows the target accepts about $\log B$ over the target’s entropy (Pankratov & Alistarh, 2026). This entropy limit is close to Tunstall coding (Tunstall, 1967), and for matched sources Theorem 1 reduces to the renewal analysis of such parsing trees (Janson, 2012; Drmota et al., 2010). Figure 2 shows the first passage in the example of Figure 1. For the drafters of Proposition 4 at $B=4096$ the expansion (6) gives $6.96$ and $5.57$ accepted tokens for drafters B and A, exact enumeration gives $6.99$ and $5.51$, and $\log B/C$ gives $7.37$ and $5.70$. This appendix counts non-root draft nodes. The accepted length does not include the extra target token produced when the target leaves the tree. All logarithms are natural. The exact statements below concern a fixed root and a fixed collection of draft rows. Random environments are conditioned on first and averaged afterwards.

### F.1 Exact formulas, ties, and restricted support

Let q(·∣ h) be a normalized distribution on a finite or countable alphabet at each finite prefix $h$. Write

$$
q(h)=\prod_{t=1}^{|h|}q(h_{t}\mid h_{<t}),\qquad s(h)=-\log q(h),
$$

with s(h)=+∞ when $q(h)=0$. A draft-priority tree with budget B≥ 1 contains $B$ positive-probability non-root prefixes of greatest draft probability. Ties must be resolved in an ancestry-compatible order, so an ancestor is selected before its descendant. Such a tree is denoted by $\mathcal{T}_{B}$. This definition allows any choice among boundary prefixes consistent with ancestry. Monotonicity of prefix probabilities alone does not imply that an arbitrary prefix-closed tree is a priority tree.

**Lemma 21 (Existence on a countable alphabet).**

For normalized draft rows with indefinite continuation, a draft-priority tree exists at every finite budget. A uniform positive lower bound on token probabilities is not needed. For a terminating tree, the same statement holds up to its number of positive-probability prefixes.

**Proof.**

Start with the root selected. The frontier consists of unselected children of selected nodes. At every finite stage it is a countable prefix cut with total draft probability one. Expanding a node replaces its mass by the sum of its children’s masses and preserves that total. Every positive summable sequence attains its maximum. Indeed, if its supremum is $m>0$, only finitely many entries can exceed $m/2$, and one of these attains the supremum. Select a maximum frontier node and repeat. Every unselected descendant has probability at most that of its frontier ancestor. The selected frontier node therefore has greatest probability among all unselected prefixes. This proves existence and ancestry compatibility by induction. For a terminating tree the frontier has total mass at most one, and the same argument applies while it is nonempty. ∎

Existence of the $B$th prefix does not imply that a finite cost sublevel set is finite. For example, a deterministic draft has infinitely many prefixes of cost zero. The result is an existence statement, not an algorithm for finding the maximum of an arbitrary countable row.

Let $Y$ follow any target law $p$, with arbitrary dependence on its past. Set $S_{n}=s(Y_{1:n})$ and

$$
T_{\geq}(t)=\inf\{n\geq 1:S_{n}\geq t\},\qquad T_{>}(t)=\inf\{n\geq 1:S_{n}>t\}.
$$

An empty infimum is +∞. Let $\tau_{B}$ be the first target prefix outside $\mathcal{T}_{B}$. Prefix closure gives $A_{\mathrm{det}}(B)=\mathbb{E}(\tau_{B}-1)=\sum_{h\in\mathcal{T}_{B}}p(h)\leq B$. Define the boundary cost and its included target occupation by

$$
\theta_{B}=\max_{h\in\mathcal{T}_{B}}s(h),\qquad E_{B}=\{h\in\mathcal{T}_{B}:s(h)=\theta_{B}\},\qquad b_{B}=\sum_{h\in E_{B}}p(h).
$$

**Theorem 22 (Exact finite-budget first-passage formula).**

For every target law and every draft-priority tree,

$$
A_{\mathrm{det}}(B) =\sum_{n\geq 1}\Pr\{S_{n}<\theta_{B}\}+b_{B}=\mathbb{E}T_{\geq}(\theta_{B})-1+b_{B}, \tag{52}
$$

$$
\mathbb{E}T_{\geq}(\theta_{B})-1 \leq A_{\mathrm{det}}(B)\leq\mathbb{E}T_{>}(\theta_{B})-1. \tag{53}
$$

The upper bound is allowed to be infinite. If $m_{B}=\sum_{n\geq 1}\Pr\{S_{n}=\theta_{B}\}<\infty$, then

$$
A_{\mathrm{det}}(B)=\mathbb{E}T_{>}(\theta_{B})-1-d_{B},\qquad d_{B}=m_{B}-b_{B}\geq 0. \tag{54}
$$

The upper identity without a correction holds exactly when omitted boundary prefixes have zero total target occupation. The two bounds in (53) coincide exactly when $m_{B}=0$. No independence, rate limit, or uniform probability floor is assumed.

**Proof.**

Every positive prefix with cost below $\theta_{B}$ is selected. No prefix with cost above $\theta_{B}$ is selected. At the boundary precisely the prefixes in $E_{B}$ are selected. Summing their target probabilities proves the first sum. Since $S_{n}$ is nondecreasing, $\{T_{\geq}(t)>n\}=\{S_{n}<t\}$ and $\{T_{>}(t)>n\}=\{S_{n}\leq t\}$ for n≥ 1. The tail-sum identity proves the expectation formula and both inequalities. Subtracting the finite boundary occupation proves (54). All sums before that subtraction have nonnegative terms, so Tonelli’s theorem applies even when an upper bound is infinite. Also $T_{\geq}(\theta_{B})\leq\tau_{B}\leq T_{>}(\theta_{B})$ pathwise. ∎

If all finite target-path cost increments are strictly positive, a path visits the boundary at most once and $0\leq b_{B}\leq m_{B}\leq 1$. Without this condition $b_{B}$ is an occupation count, not a probability. For the one-token model $p=q=1$, the tree is a chain of length $B$, $\theta_{B}=0$, $T_{\geq}(0)=1$, $b_{B}=B$, and $T_{>}(0)=\infty$. This example rules out the uncorrected strict first-passage identity under only parent-child monotonicity. Even a uniform finite-alphabet draft requires a correction when the budget stops partway through a depth level.

**Lemma 23 (The finite-tree cost identity).**

Suppose $c(h)=\mathbb{E}_{p}[-\log q(Y_{|h|+1}\mid h)\mid h]$ is finite at the root and every selected prefix. With $\tau_{B}$ denoting the first exit from the selected tree,

$$
\mathbb{E}S_{\tau_{B}} =\sum_{h\in\{\varnothing\}\cup\mathcal{T}_{B}}p(h)c(h), \tag{55}
$$

$$
\bar{c}_{B} :=\frac{\sum_{h\in\{\varnothing\}\cup\mathcal{T}_{B}}p(h)c(h)}{1+A_{\mathrm{det}}(B)}. \tag{56}
$$

If $\bar{c}_{B}>0$, then, with $O_{B}=S_{\tau_{B}}-\theta_{B}\geq 0$,

$$
1+A_{\mathrm{det}}(B)=\frac{\theta_{B}+\mathbb{E}O_{B}}{\bar{c}_{B}}.
$$

**Proof.**

The exit time is at most $B+1$. At step $n$ the cost is incurred exactly when the preceding prefix is the root or a selected node. Conditioning on that prefix and summing gives the first identity. The corresponding sum of visitation probabilities is $1+A_{\mathrm{det}}(B)$. Priority ordering implies that every exit prefix has cost at least $\theta_{B}$, proving the last assertion. ∎

The quantity $\bar{c}_{B}$ is a target-visitation-weighted mean of conditional costs inside this finite tree. It is generally different from the root cross-entropy and from an asymptotic target-path rate. Reporting it as $\mathbb{E}S_{\tau_{B}}/(1+A_{\mathrm{det}}(B))$ is an exact accounting identity. It is not an independent prediction of acceptance at an unseen budget.

**Corollary 24 (Top-$k$ support).**

Let $K(h)$ be an allowed child set at each prefix. Build an exact priority tree with $B$ nodes inside this hereditary allowed subtree, using the original unnormalized prefix probabilities $q(h)$. Assume that at least $B$ positive allowed prefixes exist. Put

$$
\sigma=\inf\{n\geq 1:Y_{n}\notin K(Y_{<n})\}.
$$

For its boundary $\theta_{B}^{K}$ and included boundary mass $b_{B}^{K}$,

$$
A_{K}(B) =\mathbb{E}\min\{\sigma,T_{\geq}(\theta_{B}^{K})\}-1+b_{B}^{K}, \tag{57}
$$

$$
\mathbb{E}\min\{\sigma,T_{\geq}(\theta_{B}^{K})\}-1 \leq A_{K}(B)\leq\mathbb{E}\min\{\sigma,T_{>}(\theta_{B}^{K})\}-1. \tag{58}
$$

If the selected tree includes all allowed boundary prefixes of positive target mass, the upper expression is exact.

**Proof.**

A prefix is allowed exactly when n<σ. Its strict interior inclusion event is therefore $\{n<\sigma,S_{n}<\theta_{B}^{K}\}$. Sum these events and the included boundary mass, then apply the same tail-sum identity. ∎

If scores use the draft after top-$k$ renormalization, the formulas instead use its path costs. The support-exit variable remains necessary. If at every allowed prefix the target assigns mass at least η>0 to omitted tokens, then $\Pr(\sigma>n)\leq(1-\eta)^{n}$ and $A_{K}(B)\leq(1-\eta)/\eta$ for all budgets. A full-support logarithmic rate therefore does not follow for a fixed truncated support.

### F.2 What target-path records omit

In Proposition 8(i), take the stated tie rule that visits the all-zero prefix first at each tied level. At budget $B=256$, the uniform drafter $q_{A}$ has

$$
\theta_{256}(q_{A})=8\log 2,\qquad A_{\mathrm{det}}(256,q_{A})=8.
$$

For $q_{B}$, the first two prefixes are $0$ and $1$. Every subsequent selection up to budget $256$ follows the nearly deterministic zero chain below $1$. Thus

$$
\theta_{256}(q_{B})=\log 2-254\log(999/1000),\qquad A_{\mathrm{det}}(256,q_{B})=1.
$$

To verify the selection order, these chain masses are $\tfrac{1}{2}(999/1000)^{j}$ for 1≤ j≤ 254. They exceed $1/4$, since $(999/1000)^{254}>1-254/1000>1/2$. Every competing continuation of the target’s first zero has mass at most $1/4$, and each off-chain child below the first one has mass at most $1/2000$. Along the only target path both drafts still have $S_{n}=n\log 2$. Hence their distinct thresholds, which depend on off-path draft rows, explain the distinct acceptance lengths. In particular, the exact identity is not a formula for computing $\theta_{B}$ from target-path observations alone.

### F.3 Counting prefixes under the draft law

All counts in this subsection exclude the root and include only positive-probability prefixes. For a fixed draft tree put 

$$
c(h)=-\log q(h),\qquad N(t)=\#\{h\neq\varnothing:c(h)\leq t\},\qquad N(t-)=\#\{h\neq\varnothing:c(h)<t\}.
$$

Under the draft path law write $S_{n}^{q}=-\log q(X_{1:n})$ and $U_{q}(t)=\sum_{n\geq 1}\Pr_{q}(S_{n}^{q}\leq t)$. These are draft-side quantities. Neither $U_{q}$ nor the entropy below is measured on target text.

**Lemma 25 (Change of measure for the prefix count).**

For any normalized draft tree on a finite or countable alphabet,

$$
N(t)=\mathbb{E}_{q}\sum_{n\geq 1}e^{S_{n}^{q}}{\bf 1}\{S_{n}^{q}\leq t\}. \tag{59}
$$

The identity is valid in $[0,\infty]$. If $U_{q}(t)<\infty$, then N(t)<∞ and

$$
N(t)\leq e^{t}U_{q}(t),\qquad U_{q}(t)=e^{-t}N(t)+\int_{0}^{t}e^{-s}N(s)\,ds. \tag{60}
$$

**Proof.**

At depth $n$, a prefix $h$ is sampled with probability $q(h)$. Its contribution after multiplication by $e^{c(h)}$ is one. Sum over prefixes and then over depths by Tonelli’s theorem. The inequality follows from $e^{S_{n}^{q}}\leq e^{t}$ on the event counted. Conversely, $U_{q}(t)=\int_{[0,t]}e^{-s}\,dN(s)$. Integration by parts gives the second identity, including any mass at zero. ∎

**Theorem 26 (IID draft threshold).**

Let $q(x\mid h)=r_{x}$ for a fixed probability vector on a finite or countable alphabet with at least two positive entries. Restrict the alphabet to these entries. Assume

$$
H_{q}=\sum_{x}r_{x}\log(1/r_{x})<\infty.
$$

Let $L=-\log r_{X}$ for X∼ r, and let $\theta_{B}$ be the cost of the $B$th prefix in any probability priority ordering. Then every bounded cost interval contains finitely many prefixes, so $\theta_{B}$ exists for every positive integer $B$.

If there is no $d>0$ such that $L\in d\mathbb{Z}$ almost surely, then

$$
e^{-t}N(t)\longrightarrow H_{q}^{-1},\qquad\theta_{B}=\log B+\log H_{q}+o(1). \tag{61}
$$

The threshold formula holds for any choice among tied prefixes.

Otherwise let $d>0$ be the largest span such that $L\in d\mathbb{Z}$ almost surely, and set

$$
a_{q}=\frac{d}{H_{q}(1-e^{-d})},\qquad r_{d}(t)=t-d\lfloor t/d\rfloor.
$$

Then

$$
e^{-t}N(t)=a_{q}e^{-r_{d}(t)}+o(1),\qquad\theta_{B}\in d\mathbb{Z}, \tag{62}
$$

and

$$
-\log a_{q}+o(1)\leq\theta_{B}-\log B\leq d-\log a_{q}+o(1). \tag{63}
$$

In particular $\theta_{B}/\log B\to 1$ in both cases.

**Proof.**

A nondegenerate discrete probability vector has $r_{\max}=\sup_{x}r_{x}<1$, so $L\geq a=-\log r_{\max}>0$. Consequently $U_{q}(t)\leq\lfloor t/a\rfloor$, and Lemma 25 gives local finiteness. There are infinitely many positive prefixes and only finitely many below each cost bound, which also gives existence of the priority ordering and $\theta_{B}\to\infty$.

Let $\mathcal{U}=\sum_{n\geq 0}\mathcal{L}(S_{n}^{q})$ be the ordinary renewal measure, including its atom at zero, and put $g(v)=e^{-v}{\bf 1}\{v\geq 0\}$. Then

$$
e^{-t}\{N(t)+1\}=\int g(t-s)\,\mathcal{U}(ds). \tag{64}
$$

The function $g$ is directly Riemann integrable and has integral one. The nonarithmetic key renewal theorem gives the first limit in (61). In the arithmetic case the same theorem gives

$$
\int g(t-s)\,\mathcal{U}(ds)=\frac{d}{H_{q}}\sum_{k\in\mathbb{Z}}g(t-kd)+o(1)=a_{q}e^{-r_{d}(t)}+o(1).
$$

We use the classical renewal theorem here, not a new counting principle. The binary Khodak count is already stated by Janson (2012, Theorem 9.1), and its renewal formulation is given there in Theorem A.7. The same argument applies to the finite-mean countable distribution used above. 

For every tie rule, 

$$
N(\theta_{B}-)<B\leq N(\theta_{B}). \tag{65}
$$

In the nonarithmetic case, for each fixed δ>0, $N(t-)$ lies between N(t-δ) and $N(t)$. Apply the count limit and then let $\delta\downarrow 0$ to get $e^{-t}N(t-)\to H_{q}^{-1}$. Sandwiching $B$ proves the inverse formula without excluding exact ties. In the arithmetic case, $N(\theta_{B}-)=N(\theta_{B}-d)$. Substituting the two lattice count asymptotics into (65) proves the stated envelope. ∎

**Remark 2 (Lattice thresholds need not have a constant correction).**

For the uniform binary draft, $N(t)=2^{\lfloor t/\log 2\rfloor+1}-2$ for t≥ 0 and

$$
\theta_{B}=\bigl(\lceil\log_{2}(B+2)\rceil-1\bigr)\log 2.
$$

The lower and upper limits of $\theta_{B}-\log B$ are $-\log 2$ and zero. Thus both endpoints of (63) can occur. A rounded logarithm with an unspecified $o(1)$ inside the rounding operation is less informative at budgets close to a whole tie block. The count sandwich keeps these budgets explicit.

**Lemma 27 (Bounds at every budget without a probability floor).**

For a fixed positive IID draft $r$ on exactly V≥ 2 symbols, put $r_{\max}=\max_{x}r_{x}$ and $a=-\log r_{\max}$. Then, for every B≥ 1,

$$
\max\{a,\log[B(1-r_{\max})]\}\leq\theta_{B}\leq\log[(V-1)B+1]. \tag{66}
$$

The lower bound also applies to a countable IID alphabet. More generally, both bounds hold for any full $V$-ary draft tree with $q(x\mid h)\leq r_{\max}<1$ at every prefix and token.

**Proof.**

Along each draft path the costs increase by at least $a$. Hence there is at most one $S_{n}^{q}$ in each half-open interval $(t-(k+1)a,t-ka]$. Equation (59) gives

$$
N(t)\leq\sum_{k\geq 0}e^{t-ka}=\frac{e^{t}}{1-r_{\max}}.
$$

Use $B\leq N(\theta_{B})$ and the fact that every non-root cost is at least $a$.

For the upper bound, take all prefixes with cost strictly below $\theta_{B}$, together with the root, as internal nodes of a complete $V$-ary tree. Its frontier has $V+(V-1)N(\theta_{B}-)$ nodes. The frontier probabilities sum to one because every draft path exits this finite tree. Every frontier probability is at most $e^{-\theta_{B}}$. Therefore

$$
e^{\theta_{B}}\leq V+(V-1)N(\theta_{B}-)\leq(V-1)B+1.
$$

No bound on the smallest coordinate of $r$ enters this proof. ∎

**Exact finite computations.**

For a finite IID alphabet, the counting recurrence

$$
N(t)=\sum_{x:-\log r_{x}\leq t}\{1+N(t+\log r_{x})\},\qquad N(t)=0\quad(t<0),
$$

and a probability priority queue both determine $\theta_{B}$ at a finite budget. Comparisons of rational prefix probabilities can be made exactly. Floating-point logarithms are not a certificate for the relative order of tied or nearly tied prefixes.

### F.4 Finite-state draft sources

We first specify a deterministic source. The state $J_{n}$ is a known function of the initial state and the emitted prefix. At state $i$, the draft emits $x$ with probability $q_{i}(x)>0$ on its allowed alphabet, then moves to $f(i,x)$. There are finitely many states. Each row has at least two allowed tokens, and the alphabet may be finite or countable. The draft transition matrix is

$$
M^{q}_{ij}=\sum_{x:f(i,x)=j}q_{i}(x).
$$

Assume $M^{q}$ is irreducible, write $\pi^{q}$ for its stationary law, and suppose

$$
H_{q}=\sum_{i}\pi_{i}^{q}\sum_{x}q_{i}(x)(-\log q_{i}(x))<\infty. \tag{67}
$$

This is the entropy rate under the draft’s own path law. The corresponding target transition matrix and target cross-entropy generally have different stationary weights. 

**Theorem 28 (Finite-state draft count and its phases).**

Let $N_{i}(t)$ and $\theta_{B,i}$ start the preceding source in state $i$. Call the cost kernel arithmetic if there are $d>0$ and real numbers $\beta_{i}$ such that every allowed edge satisfies

$$
-\log q_{i}(x)\in\beta_{f(i,x)}-\beta_{i}+d\mathbb{Z}. \tag{68}
$$

In the arithmetic case take the largest possible $d$ and choose representatives of the $\beta_{i}$ modulo $d$.

If the kernel is nonarithmetic, then for every initial state

$$
e^{-t}N_{i}(t)\longrightarrow H_{q}^{-1},\qquad\theta_{B,i}=\log B+\log H_{q}+o(1). \tag{69}
$$

No aperiodicity assumption on $M^{q}$ is needed.

In the arithmetic case let $r_{ij}(t)$ be the representative of $t-\beta_{j}+\beta_{i}$ in $[0,d)$, and let $r^{-}_{ij}(t)$ be its representative in $(0,d]$. Define

$$
\begin{aligned}
c_{i}(t) &=\frac{d}{H_{q}(1-e^{-d})}\sum_{j}\pi_{j}^{q}e^{-r_{ij}(t)}, \\
c_{i}^{-}(t) &=\frac{d}{H_{q}(1-e^{-d})}\sum_{j}\pi_{j}^{q}e^{-r^{-}_{ij}(t)}.
\end{aligned} \tag{70}
$$

Then

$$
e^{-t}N_{i}(t)=c_{i}(t)+o(1),\qquad e^{-t}N_{i}(t-)=c_{i}^{-}(t)+o(1). \tag{71}
$$

In particular the threshold obeys the explicit phase bounds

$$
-\log c_{i}(\theta_{B,i})+o(1)\leq\theta_{B,i}-\log B\leq-\log c_{i}^{-}(\theta_{B,i})+o(1). \tag{72}
$$

A phase-free envelope is

$$
\log\frac{H_{q}(1-e^{-d})}{d}+o(1)\leq\theta_{B,i}-\log B\leq\log\frac{H_{q}(1-e^{-d})}{d}+d+o(1).
$$

**Proof.**

Since there are finitely many nondegenerate rows, $a=\min_{i}[-\log\max_{x}q_{i}(x)]>0$. Thus the counting measures are locally finite. Under the draft law $(J_{n},S_{n}^{q})$ is a Markov additive process with mean cost $H_{q}$ per step. Define

$$
\mathcal{U}_{ij}(A)=\sum_{n\geq 0}\Pr_{i}(J_{n}=j,S_{n}^{q}\in A).
$$

The change of measure gives 

$$
e^{-t}\{N_{i}(t)+1\}=\sum_{j}\int g(t-s)\,\mathcal{U}_{ij}(ds),\qquad g(v)=e^{-v}{\bf 1}\{v\geq 0\}.
$$

The Markov renewal theorem applies to this directly Riemann integrable kernel. Its nonarithmetic limit is $H_{q}^{-1}\sum_{j}\pi_{j}^{q}\int g=H_{q}^{-1}$. One source is Alsmeyer (1994, corrected 1998, Theorem 2.1 and the periodic-chain remark following Corollary 2.2). The finite-state stationary measure is a probability distribution and every initial state has positive stationary mass, so the theorem applies to each state. The same left-limit argument as in Theorem 26 proves the inverse assertion.

For the arithmetic case, the renewal mass into state $j$ is supported on $\beta_{j}-\beta_{i}+d\mathbb{Z}$. The arithmetic Markov renewal theorem gives limiting mass $d\pi_{j}^{q}/H_{q}$ at each successive point of that grid. Convolving with $g$ gives

$$
\frac{d\pi_{j}^{q}}{H_{q}}\sum_{k\geq 0}e^{-r_{ij}(t)-kd}=\frac{d\pi_{j}^{q}e^{-r_{ij}(t)}}{H_{q}(1-e^{-d})}.
$$

For the strict count replace a zero residue by $d$. This proves the two displayed count formulas. To see that they hold as $t$ varies, observe that the union of the state grids has finitely many phases per period. At each phase the arithmetic renewal limit applies. Between successive phases the count is constant and its scaled version changes by the factor $e^{-t}$, exactly as the proposed formula does. The remainder is therefore uniform over a period. Use $N_{i}(\theta_{B,i}-)<B\leq N_{i}(\theta_{B,i})$ for the threshold bounds. Finally $e^{-d}\leq e^{-r^{-}_{ij}(t)}\leq 1$ and $e^{-d}\leq e^{-r_{ij}(t)}\leq 1$ imply the phase-free envelope. ∎

**Remark 3 (Why ordinary one-step nonlatticeness is insufficient).**

Let states $A$ and $B$ alternate deterministically. State $A$ has two equiprobable symbols and state $B$ has three. The one-step costs are $\log 2$ and $\log 3$, whose ratio is irrational. Nevertheless the Markov cost is arithmetic with $d=\log 6$, $\beta_{A}=0$ and $\beta_{B}=\log 2$, and $H_{q}=\tfrac{1}{2}\log 6$. At $t=n\log 6$ the exact non-root counts are

$$
N_{A}(t)=\frac{8}{5}(6^{n}-1),\qquad N_{B}(t)=\frac{9}{5}(6^{n}-1).
$$

Thus even the scaled count at the same phase depends on the initial state. The coboundary condition (68), rather than the marginal increment distribution, is the relevant lattice test. 

**Relation to the stochastic state model.**

The model in Appendix C.4 draws a next state from Q(j∣ i,x) after a token decision. It specifies a law along a sampled path. By itself it does not specify the joint states at all off-path prefixes of one fixed draft tree. Theorem 28 applies directly when that state is a deterministic function of the token prefix. Treating $(x,j)$ as a larger emitted symbol gives a different source with edge probability $q_{i}(x)Q(j\mid i,x)$ and adds the transition surprise to the cost. That is not the token tree in the question.

There is a useful random-tree extension if the off-path construction is specified. It gives convergence in probability. A target-side argument is still required to pass from this threshold limit to an expected acceptance expansion. 

**Proposition 29 (Independent subtree construction).**

Let the state space and token alphabet be finite, and let every $q_{i}(x)$ be positive with at least two tokens. Independently at each node of state $i$, draw the state of its $x$th child with law Q(·∣ i,x). Child states at one node may be dependent, but the descendant trees are conditionally independent given these states. Assume the draft transition matrix $M^{q}_{ij}=\sum_{x}q_{i}(x)Q(j\mid i,x)$ is irreducible. Suppose its Markov cost kernel is nonarithmetic, using (68) on every edge with positive $q_{i}(x)Q(j\mid i,x)$. Define $H_{q}$ by (67). For the random realized prefix count,

$$
e^{-t}N_{i}(t)\longrightarrow H_{q}^{-1}\quad\hbox{in }L^{2},\qquad\theta_{B,i}-\log B\longrightarrow\log H_{q}\quad\hbox{in probability}.
$$

**Proof.**

Put $Z_{i}(t)=e^{-t}N_{i}(t)$ for t≥ 0, and set it to zero for $t<0$. The mean count has the same change-of-measure representation as above, now averaged over the environment, with transition kernel $q_{i}(x)Q(j\mid i,x)$. Hence $m_{i}(t)=\mathbb{E}Z_{i}(t)\to H_{q}^{-1}$. There is a uniform $a=\min_{i,x}[-\log q_{i}(x)]>0$. The interval argument in Lemma 27 gives $0\leq Z_{i}(t)\leq(1-e^{-a})^{-1}$ for every realization.

For $t$ greater than the largest one-step cost, write $\ell_{i}(x)=-\log q_{i}(x)$ and let $J_{x}$ be the child state. The tree recursion is

$$
Z_{i}(t)=Ve^{-t}+\sum_{x}q_{i}(x)Z_{J_{x}}^{(x)}(t-\ell_{i}(x)).
$$

Conditional on the child states the summands have independent descendant randomness. Consequently, with $v_{i}(t)=\operatorname{Var}Z_{i}(t)$,

$$
v_{i}(t)=\sum_{x}q_{i}(x)^{2}\mathbb{E}v_{J_{x}}(t-\ell_{i}(x))+\operatorname{Var}\!\left(\sum_{x}q_{i}(x)m_{J_{x}}(t-\ell_{i}(x))\right).
$$

The last term tends to zero because all the finitely many means converge to the same number and $\sum_{x}q_{i}(x)=1$. Let $v=\max_{i}\limsup_{t\to\infty}v_{i}(t)$, which is finite by the uniform bound, and $\kappa=\max_{i}\sum_{x}q_{i}(x)^{2}<1$. Taking upper limits yields v≤κ v, so $v=0$.

For any fixed δ>0, evaluate the count at $t_{\pm}=\log(BH_{q})\pm\delta$. The normalized counts satisfy $N_{i}(t_{\pm})/B\to e^{\pm\delta}$ in probability. With probability tending to one the $B$th cost lies between these two values. This proves the inverse assertion and handles ties without identifying the selected subset of a boundary level. ∎

### F.5 Removing a global probability floor from the threshold rate

**Theorem 30 (An occupation condition equivalent to the count rate).**

For a fixed normalized draft tree suppose

$$
S_{n}^{q}/n\longrightarrow H\in(0,\infty)\quad\hbox{in probability under }q,\qquad U_{q}(t)<\infty\quad(t<\infty). \tag{73}
$$

Then the following two conditions are equivalent:

$$
\log(1+U_{q}(t))=o(t), \tag{74}
$$

$$
\log N(t)=t+o(t). \tag{75}
$$

Either condition implies

$$
\theta_{B}/\log B\longrightarrow 1. \tag{76}
$$

A sufficient moment condition is $\mathbb{E}_{q}T_{q}(t)^{r}\leq K(1+t)^{m}$ for some fixed r≥ 1, m<∞ and all t≥ 0, where $T_{q}(t)=\inf\{n\geq 1:S_{n}^{q}>t\}$. In particular a uniform (1+δ) moment bound on $T_{q}(t)/(1+t)$ suffices.

**Proof.**

Fix 0<δ<H and let $n=\lfloor t/(H+\delta)\rfloor$. By (73), the probability that $(H-\delta)n\leq S_{n}^{q}\leq(H+\delta)n$ tends to one. Equation (59) restricted to this depth gives

$$
N(t)\geq e^{(H-\delta)n}\Pr_{q}((H-\delta)n\leq S_{n}^{q}\leq(H+\delta)n).
$$

Thus $\liminf_{t\to\infty}\log N(t)/t\geq(H-\delta)/(H+\delta)$. Letting $\delta\downarrow 0$ gives the lower bound one. The upper bound follows from $N(t)\leq e^{t}U_{q}(t)$ and (74).

Conversely suppose (75) holds. For each η>0 there is a finite constant $K_{\eta}$ such that $N(s)\leq K_{\eta}e^{(1+\eta)s}$ for all s≥ 0. Equation (60) then bounds $U_{q}(t)$ by $K_{\eta}e^{\eta t}+K_{\eta}(e^{\eta t}-1)/\eta$. Take logarithms, divide by $t$ and let $\eta\downarrow 0$.

Local finiteness and the LLN give $\theta_{B}\to\infty$. For any fixed $u>0$, $N(\theta_{B}-u)<B\leq N(\theta_{B})$. Using (75) on both sides gives (76). Finally the nonnegative costs imply $T_{q}(t)-1=\sum_{n\geq 1}{\bf 1}\{S_{n}^{q}\leq t\}$ pathwise. For r≥ 1, the stated moment bound and Lyapunov’s inequality give a polynomial bound on $U_{q}(t)$, which implies (74). ∎

**Corollary 31 (Finite alphabets do not need a draft LLN).**

For a full finite alphabet of size V≥ 2, assume only that $U_{q}(t)<\infty$ for every finite $t$. Then the following are equivalent:

$$
\log(1+U_{q}(t))=o(t),\qquad\log N(t)=t+o(t),\qquad\theta_{B}/\log B\longrightarrow 1.
$$

The polynomial occupation moment condition in Theorem 30 is therefore sufficient without any draft-side LLN. Alternatively, the single deterministic condition $\sup_{h,x}q(x\mid h)<1$ implies the threshold rate by Lemma 27, with no lower bound on the smallest token probability.

**Proof.**

Take all prefixes of cost at most $t$, together with the root, as the internal nodes of a complete $V$-ary tree. Local finiteness follows from Lemma 25. Its frontier has $V+(V-1)N(t)$ nodes with total probability one, and every frontier probability is at most $e^{-t}$. Thus

$$
N(t)\geq\frac{e^{t}-V}{V-1}.
$$

This supplies the lower exponential count bound without a draft LLN. The rest of the equivalence between the first two conditions and their implication for the threshold follows from the preceding proof. For the remaining converse, let $m=N(t)$. Then $\theta_{m}\leq t<\theta_{m+1}$ and m→∞ as t→∞. If $\theta_{B}/\log B\to 1$, these inequalities imply $\log m/t\to 1$, including thresholds that meet a whole block of ties. ∎

**Remark 4 (Scope of the weakening).**

The occupation condition is necessary and sufficient for the exponential count rate within the class (73). This is not a claim that the draft LLN is necessary for every conceivable tree. A uniform lower bound on all token probabilities is one convenient way to bound the occupation time. It is not needed by the change of measure or by the threshold rate under the replacement conditions. To obtain a target-side expected acceptance rate from a pathwise first-passage limit, one must separately justify uniform integrability under the target law. The draft occupation assumption alone does not supply that step.

**Proposition 32 (A positive binary draft LLN does not suffice).**

There is a fixed binary draft with both token probabilities strictly positive at every prefix such that $S_{n}^{q}/n\to\log 2$ almost surely, every bounded cost interval has finitely many prefixes, and nevertheless

$$
\liminf_{B\to\infty}\frac{\theta_{B}}{\log B}=0.
$$

**Proof.**

First toss fair binary tokens until the first zero. If it occurs at position $j$, the prefix $1^{j-1}0$ has probability $2^{-j}$. Set $L_{j}=2^{j^{2}}$. After that prefix create a corridor of $L_{j}$ steps. At a corridor node, continuation along token one has probability $1-1/L_{j}$ and token zero has probability $1/L_{j}$. Leaving the corridor, either by a zero or by completing its $L_{j}$ steps, leads to an ordinary fair binary subtree forever. This rule specifies every prefix and makes every row strictly positive.

The first zero has finite index almost surely. Every realized corridor has finite length. After a finite random time all subsequent cost increments equal $\log 2$, proving the asserted almost sure LLN. For a fixed cost bound, only finitely many corridors can be entered because the entrance cost is $j\log 2$. Each has finite length, and every fair subtree has only finitely many nodes under the remaining cost budget. The all-one entrance path also has only finitely many nodes below that budget. Thus the count is locally finite.

The $L_{j}$ corridor prefixes have costs at most

$$
j\log 2-L_{j}\log(1-1/L_{j})\leq j\log 2+2,
$$

using $L_{j}\geq 2$. At $B_{j}=L_{j}$ it follows that

$$
0\leq\frac{\theta_{B_{j}}}{\log B_{j}}\leq\frac{j\log 2+2}{j^{2}\log 2}\longrightarrow 0.
$$

The failure is visible in the occupation condition. Each of these corridor prefixes has probability at least $2^{-j}(1-1/L_{j})^{L_{j}}\geq 2^{-j}/4$, so

$$
U_{q}(j\log 2+2)\geq 2^{j^{2}-j}/4.
$$

Its growth is not subexponential in the cost threshold. ∎

### F.6 Finite-budget bounds and the target renewal constant

Except in the random-tree extension stated below, this section uses a deterministic complete draft tree and a fixed prefix-compatible rule for ties. Its root is not charged to the budget. Write $\tau_{B}=\min\{n\geq 1:Y_{1:n}\notin\mathcal{T}_{B}(q)\}$, so that $A_{\mathrm{det}}(B)+1=\mathbb{E}\tau_{B}$. All draft costs in this section are strictly positive. Thus a target path can meet a specified cost level at most once. In the notation of Lemma 22, the excluded boundary mass satisfies

$$
d_{B}=\sum_{n\geq 1}\Pr(S_{n}=\theta_{B},\ Y_{1:n}\notin\mathcal{T}_{B}(q)),\qquad 0\leq d_{B}\leq\sum_{n\geq 1}\Pr(S_{n}=\theta_{B})\leq 1.
$$

In particular, 

$$
A_{\mathrm{det}}(B)+1=\mathbb{E}T_{>}(\theta_{B})-d_{B},\qquad T_{\geq}(t)\leq\tau_{B}\leq T_{>}(t)\quad(t=\theta_{B}), \tag{77}
$$

with $T_{\geq}(t)=\min\{n\geq 1:S_{n}\geq t\}$ and $T_{>}(t)=\min\{n\geq 1:S_{n}>t\}$.

**Theorem 33 (IID bounds for every budget).**

Suppose $Y_{1},Y_{2},\ldots$ are independent with common law $p$, the reference draft is the fixed distribution $r$, and $\ell=-\log r(Y_{1})>0$ almost surely. Assume $C=\mathbb{E}\ell\in(0,\infty)$ and $m_{2}=\mathbb{E}\ell^{2}<\infty$. For every finite priority tree that exists,

$$
\frac{\theta_{B}}{C}\leq A_{\mathrm{det}}(B)+1\leq\frac{\theta_{B}}{C}+\frac{m_{2}}{C^{2}}. \tag{78}
$$

No common positive lower bound on the probabilities $r_{i}$ is assumed. For a finite alphabet of size $V$, put $r_{*}=\max_{i}r_{i}<1$ and $a=-\log r_{*}$. The threshold bounds from the preceding section give the fully explicit bounds

$$
\frac{\max\{a,\log[B(1-r_{*})]\}}{C}-1\leq A_{\mathrm{det}}(B)\leq\frac{\log[(V-1)B+1]}{C}+\frac{m_{2}}{C^{2}}-1. \tag{79}
$$

The lower bound can be increased to zero and the upper bound decreased to $B$.

**Proof.**

Wald’s identity at $T_{\geq}(\theta_{B})$ gives $C\mathbb{E}T_{\geq}(\theta_{B})=\mathbb{E}S_{T_{\geq}(\theta_{B})}\geq\theta_{B}$. The stopping times have finite means. For example, a fixed positive increment size occurs with positive probability, and waiting for enough such increments is an integrable upper bound. The first inequality then follows from (77).

Lorden’s renewal inequality gives 

$$
0\leq\mathbb{E}[S_{T_{>}(t)}-t]\leq m_{2}/C\qquad(t\geq 0).
$$

Wald’s identity and the other side of (77) prove the upper bound. These are applications of classical results, rather than new renewal inequalities. Lorden (1970, Theorem 1) proves the uniform excess bound. Carlsson and Nerman (1986) give a short alternative proof for nonnegative increments. Partial selection of a cost level does not invalidate either inequality. ∎

**A short proof of the renewal upper bound.**

For completeness, the following is the stationary-delay proof of Carlsson and Nerman. Rescale increments to have mean one and write $U(t)=0$ for $t<0$. The renewal function is subadditive on the real line. For nonnegative arguments this follows by restarting after the first crossing, and for an argument below zero it follows from monotonicity. Let $Z_{1},Z_{2}$ be independent with density $\Pr(\ell>z)$ on z≥ 0. The stationary renewal identity is $\mathbb{E}U(t-Z_{i})=t$ for t≥ 0. It follows directly by convolving the renewal equation with this density. Also $\mathbb{E}Z_{i}=\mathbb{E}\ell^{2}/2$. Subadditivity gives

$$
U(t)\leq U(t+Z_{1}-Z_{2})+U(Z_{2}-Z_{1}).
$$

Condition on $Z_{1}$ in the first term and on $Z_{2}$ in the second. Taking expectations yields $U(t)\leq t+\mathbb{E}Z_{1}+\mathbb{E}Z_{2}=t+\mathbb{E}\ell^{2}$. Rescaling proves the upper bound used above.

**Theorem 34 (IID second-order expansion, including boundary ties).**

Under the assumptions of Theorem 33, suppose first that the target cost law is nonarithmetic. This means that its support is not contained in $a\mathbb{Z}$ for any $a>0$. As $\theta_{B}\to\infty$,

$$
A_{\mathrm{det}}(B)=\frac{\theta_{B}+\rho}{C}-1+o(1),\qquad\rho=\frac{m_{2}}{2C}. \tag{80}
$$

If the draft threshold law is also valid, $\theta_{B}=\log B+\log H_{r}+o(1)$, then

$$
A_{\mathrm{det}}(B)=\frac{\log B+\log H_{r}+\rho}{C}-1+o(1). \tag{81}
$$

Here $H_{r}=-\sum_{i}r_{i}\log r_{i}$ is evaluated under the draft law.

If instead the target costs have maximal arithmetic span $a>0$, then

$$
A_{\mathrm{det}}(B)=\frac{a\lfloor\theta_{B}/a\rfloor}{C}+\frac{m_{2}}{2C^{2}}+\frac{a}{2C}-1-d_{B}+o(1). \tag{82}
$$

Consequently

$$
\left|A_{\mathrm{det}}(B)-\left(\frac{\theta_{B}+\rho}{C}-1\right)\right|\leq\frac{a}{2C}+o(1). \tag{83}
$$

If the draft law is arithmetic with the same span $a$, set $c_{r}=a/[H_{r}(1-e^{-a})]$. Combining its threshold bounds with (83) gives

$$
\liminf_{B\to\infty}\left(A_{\mathrm{det}}(B)-\frac{\log B}{C}\right) \geq\frac{-\log c_{r}+\rho-a/2}{C}-1, \tag{84}
$$

$$
\limsup_{B\to\infty}\left(A_{\mathrm{det}}(B)-\frac{\log B}{C}\right) \leq\frac{a-\log c_{r}+\rho+a/2}{C}-1. \tag{85}
$$

These envelopes need not be attained simultaneously.

**Proof.**

Let $U(t)=\sum_{n\geq 0}\Pr(S_{n}\leq t)=\mathbb{E}T_{>}(t)$ for t≥ 0. The ordinary renewal theorem with finite second moment gives

$$
U(t)=\frac{t}{C}+\frac{m_{2}}{2C^{2}}+o(1)
$$

in the nonarithmetic case. One can obtain the constant by applying the key renewal theorem to $f(u)=\mathbb{E}[(\ell-u)_{+}]\mathbf{1}_{\{u\geq 0\}}$. Its integral is $m_{2}/2$, and the resulting convolution is the mean strict overshoot. Wald’s identity then gives the displayed expansion. The finite second moment makes $f$ integrable and decreasing on the positive half-line, as required by the key renewal theorem.

Blackwell’s renewal theorem also implies that $\sum_{n\geq 1}\Pr(S_{n}=t)\to 0$ in the nonarithmetic case. Indeed, for any fixed η>0, that atom is at most the renewal mass of an interval of length 2η about $t$. Its limiting upper bound is 2η/C. Let η decrease to zero. Hence $d_{B}=o(1)$ even if many distinct words have equal draft probabilities. Substituting in (77) proves (80) and then (81).

For an arithmetic increment law, the lattice renewal theorem gives 

$$
U(t)=\frac{a\lfloor t/a\rfloor}{C}+\frac{m_{2}}{2C^{2}}+\frac{a}{2C}+o(1),\qquad\sum_{n\geq 1}\Pr(S_{n}=ma)\longrightarrow\frac{a}{C}.
$$

For clarity, the strict overshoot at $t=ma$ converges in mean to $(m_{2}+aC)/(2C)$. This follows by summing the residual contributions $\mathbb{E}[(\ell-ka)_{+}]$ over integers k≥ 0 and using the lattice renewal theorem. Between adjacent lattice points the renewal function is constant. These observations give the stated formula for $U(t)$. At a nonlattice threshold $d_{B}=0$, and $a/2-(t-a\lfloor t/a\rfloor)$ lies between $-a/2$ and $a/2$. At a lattice threshold the extra subtraction $d_{B}$ lies between zero and $a/C+o(1)$. Both cases imply (83). ∎

**Two nonarithmetic conditions.**

The draft threshold theorem concerns costs under $r$, whereas Theorem 34 concerns costs under $p$. One condition does not imply the other when $p$ has smaller support. For example, a point-mass target has a constant cost even when the draft cost law is nonarithmetic. On a finite vocabulary, full support of $p$ makes the two cost supports identical and removes this distinction. No rate for the $o(1)$ terms is asserted. Nearly arithmetic laws can converge slowly.

### F.7 The finite-state target correction

Let $(W_{n},S_{n})$ be a finite-state Markov additive process under the target law. Write its one-step kernel as $K_{ij}(d\ell)$, so the next state and positive cost depend on the past only through the current state. Assume costs lie in $[a,b]$ for some 0<a≤ b<∞ and the transition matrix $M_{ij}=\int K_{ij}(d\ell)$ is irreducible. Let π be its stationary law and define

$$
g_{i}=\sum_{j}\int\ell K_{ij}(d\ell),\qquad C=\sum_{i}\pi_{i}g_{i},\qquad h-Mh=g-C\mathbf{1},\qquad\pi h=0. \tag{86}
$$

The Poisson solution is finite and unique with this normalization. The initial state has law α.

**Theorem 35 (Exact Markov correction and its limit).**

Assume the draft priority tree is a deterministic function of the observed root information, and condition on that information, so its threshold $\theta_{B}$ is deterministic and $\tau_{B}\leq B+1$. Assume also, as a separate hypothesis, that there is a filtration $(\mathcal{F}_{n})$ to which $(W_{n},S_{n})$ is adapted, for which $\tau_{B}$ is a stopping time, and under which the conditional law of $(W_{n+1},S_{n+1}-S_{n})$ given $\mathcal{F}_{n}$ is $K_{W_{n},\cdot}$ for every $n$. Here α is the initial state law in this conditional space. Fixing the tree does not imply this hypothesis, because tokens already seen may reveal the next cost. It holds in the usual model that generates the token and the next state from the current state. Put $O_{B}=S_{\tau_{B}}-\theta_{B}$. For every $B$,

$$
C(A_{\mathrm{det}}(B)+1)=\theta_{B}+\mathbb{E}O_{B}+\mathbb{E}h(W_{\tau_{B}})-\alpha h,\qquad 0\leq O_{B}\leq b. \tag{87}
$$

In particular, 

$$
\frac{\theta_{B}+\min_{i}h_{i}-\alpha h}{C}\leq A_{\mathrm{det}}(B)+1\leq\frac{\theta_{B}+b+\max_{i}h_{i}-\alpha h}{C}. \tag{88}
$$

Suppose further that the Markov additive law is nonarithmetic and $\theta_{B}\to\infty$. In precise terms, there is no $d>0$ and state function γ such that every positive-kernel increment from $i$ to $j$ belongs to $\gamma(i)-\gamma(j)+d\mathbb{Z}$ almost surely. Define

$$
\rho=\frac{1}{2C}\sum_{i,j}\pi_{i}\int\ell^{2}K_{ij}(d\ell),\qquad\nu_{j}=\frac{1}{C}\sum_{i}\pi_{i}\int\ell K_{ij}(d\ell). \tag{89}
$$

Then

$$
A_{\mathrm{det}}(B)=\frac{\theta_{B}+\rho+\nu h-\alpha h}{C}-1+o(1). \tag{90}
$$

If $\theta_{B}=\log B+\log H_{q}+o(1)$ also holds under the draft law, the budget expansion is

$$
A_{\mathrm{det}}(B)=\frac{\log B+\log H_{q}+\rho+\nu h-\alpha h}{C}-1+o(1). \tag{91}
$$

The terminal-state correction ν h-α h cannot in general be omitted, even with the stationary initial law α=π.

**Proof.**

The process $S_{n}-Cn+h(W_{n})-h(W_{0})$ is a martingale by (86). Optional stopping at the bounded stopping time $\tau_{B}$ gives (87). The superlevel property gives $0\leq S_{\tau_{B}}-\theta_{B}\leq b$, including a possible unselected boundary word. Bounding the terminal value of $h$ proves (88).

For a deterministic threshold $t$, the Markov renewal theorem gives the limiting crossing pair. It is enough to apply that theorem to the compactly supported functions

$$
f_{i}(u)=\sum_{j}\int(\ell-u)\mathbf{1}_{\{0\leq u<\ell\}}K_{ij}(d\ell),\quad f_{i,j}(u)=\int\mathbf{1}_{\{0\leq u<\ell\}}K_{ij}(d\ell).
$$

The renewal convolution of $f$ is $\mathbb{E}[S_{T_{>}(t)}-t]$. The convolution of $f_{\cdot,j}$ is $\Pr(W_{T_{>}(t)}=j)$. The limiting integrals are respectively ρ and $\nu_{j}$. Thus the expected overshoot tends to ρ, and the terminal state converges to ν. Finite state space and bounded increments also imply convergence of the expectations used here. The required Markov renewal theorem is classical. Alsmeyer (1994, corrected 1998, Theorem 2.1 and its semi-Markov consequence) gives the nonarithmetic theorem under more general recurrence assumptions.

The Markov renewal mass at any single level tends to zero. This follows from its interval version by letting the interval length decrease, just as in the IID proof. Hence the boundary deletion $d_{B}$ is $o(1)$. Applying the martingale identity at $T_{>}(\theta_{B})$ and then subtracting $d_{B}$ proves (90). The threshold law gives (91). ∎

**Draft entropy and the model boundary.**

For a known finite-state unifilar draft, let $f(s,x)$ be the next-state map and $q_{s}$ its row. Its own transition matrix is $M^{q}_{ss^{\prime}}=\sum_{x:f(s,x)=s^{\prime}}q_{s}(x)$. If this matrix is irreducible with stationary law $\pi^{q}$, then

$$
H_{q}=\sum_{s}\pi^{q}_{s}\sum_{x}q_{s}(x)(-\log q_{s}(x)).
$$

This uses the draft’s stationary law rather than the target’s. A fixed reference distribution is a special case. The target kernel may also contain hidden states if the reference tree remains deterministic. If prebuilding a tree reveals future random row states, conditioning on that tree need not preserve the target kernel. The optional-stopping proof at the actual exit time is then unavailable. The next lemma provides a different route when the random threshold concentrates. For an arithmetic Markov additive law, state-dependent phases can persist. In the deterministic-tree model the finite bound (88) remains valid, but a single constant in (91) is not asserted. 

**Lemma 36 (Replacing a concentrating random threshold).**

Consider a random complete draft tree with all realized edge costs at least $a>0$. Draw its target continuation under the same joint model. Let $X_{B}$ denote its saturating accepted length. Suppose deterministic $t_{B}\to\infty$ satisfy

$$
\theta_{B}-t_{B}\longrightarrow 0\ \hbox{in probability},\qquad|\theta_{B}-t_{B}|\leq K
$$

for a fixed finite $K$ and all sufficiently large $B$. Suppose also the unconditional target cost process satisfies the nonarithmetic renewal interval limit

$$
\sum_{n\geq 1}\Pr(S_{n}\in[t-\delta,t+\delta])\longrightarrow 2\delta/C\qquad\hbox{for every fixed }\delta>0.
$$

Then

$$
\mathbb{E}X_{B}=\mathbb{E}T_{>}(t_{B})-1+o(1). \tag{92}
$$

The random threshold need not be independent of the target path.

**Proof.**

On $|\theta_{B}-t_{B}|\leq\delta$, the superlevel property bounds the difference between $X_{B}$ and $\sum_{n\geq 1}\mathbf{1}_{\{S_{n}\leq t_{B}\}}$ by the number of visits to $[t_{B}-\delta,t_{B}+\delta]$. This includes any partial boundary level. On the complementary event, the difference is at most $\lfloor 2K/a\rfloor+2$, since all visits that can contribute lie in $[t_{B}-K,t_{B}+K]$ and successive costs increase by at least $a$. Taking expectations, then the upper limit as B→∞, gives a bound 2δ/C on the absolute difference of the means. Letting δ decrease to zero proves the result. No stopping argument at $\theta_{B}$ is used. ∎

**Corollary 37 (Random finite-type trees).**

Use the random finite-type draft model of Lemma 29. Suppose the target rows are $p_{i}(x)$ and its next-state kernel is the same Q(j∣ i,x) as in that model. Assume the target transition matrix $M_{ij}=\sum_{x}p_{i}(x)Q(j\mid i,x)$ is irreducible and its cost kernel

$$
K_{ij}(d\ell)=\sum_{x}p_{i}(x)Q(j\mid i,x)\delta_{-\log q_{i}(x)}(d\ell)
$$

is nonarithmetic. The draft nonarithmetic condition is imposed separately as in that lemma. For an initial state law α, the expected coverage over both the random tree environment and the target path satisfies

$$
\mathbb{E}X_{B}=\frac{\log B+\log H_{q}+\rho+\nu h-\alpha h}{C}-1+o(1), \tag{93}
$$

with C,h,ρ,ν given by (86) and (89). The same conclusion holds conditional on any fixed root state, replacing α h by that state’s value of $h$.

**Proof.**

Finite state space, a finite full alphabet of size at least two, and positive draft entries give uniform positive lower and upper bounds on every edge cost. Lemma 29 gives $\theta_{B}-t_{B}\to 0$ in probability for $t_{B}=\log B+\log H_{q}$. Lemma 27 bounds $\theta_{B}-\log B$ in a fixed compact interval for every realization. The target Markov renewal theorem supplies the interval limit in Lemma 36. Apply that lemma and then the deterministic-threshold Poisson calculation from Theorem 35. In particular, this proof does not claim that revealing the complete tree preserves the target Markov kernel at the random exit time. ∎

### F.8 The persistence example at its actual finite threshold

Use the two-state example in Appendix D.2, with r=π=(9/10,1/10) and $Q_{a}=(1-a)I+a\mathbf{1}\pi^{\top}$. Introduce a stationary predecessor $W_{0}\sim\pi$ and generate $W_{1}$ from $Q_{a}(W_{0},\cdot)$. This gives the same stationary target word law. Its edge cost is $\ell_{j}=-\log\pi_{j}$ when the new state is $j$. Direct substitution in (86) gives

$$
C=\pi\ell=0.3250829733914482\ldots,\qquad h_{j}=\frac{1-a}{a}(\ell_{j}-C),\qquad\pi h=0.
$$

At $B=64$ the last selected prefix has draft probability $4782969/10^{8}$, so both models have $\theta_{64}=3.04010870259883\ldots$. The exact finite identity is

$$
A_{\mathrm{det}}(64)=\frac{\theta_{64}}{C}-1+\frac{\mathbb{E}O_{64}}{C}+\frac{\mathbb{E}h(W_{\tau_{64}})}{C}.
$$

Its terms, displayed as floating-point evaluations of finite sums, are 

| $a$ | $\theta_{64}/C-1$ | $\mathbb{E}O_{64}/C$ | $\mathbb{E}h(W_{\tau_{64}})/C$ | $A_{\mathrm{det}}(64)$ |
|---|---|---|---|---|
| $1$ | $8.351793085$ | $2.428784265$ | $0$ | $10.780577350$ |
| $1/10$ | $8.351793085$ | $1.368679153$ | $12.593525725$ | $22.313997963$ |

The corresponding mean exit overshoots are $0.789556410697$ and $0.444934288569$. The mean terminal Poisson corrections are zero and $4.093940788184$. Persistence increases acceptance mainly through the terminal Poisson term in this calculation. Its mean overshoot is smaller, not larger. Neither $C$ nor the draft threshold changes. The script checks/overshoot_check.py verifies the stopping identity as an exact identity between rational coefficients of $\log(10/9)$ and $\log 10$. It does not rely on a Monte Carlo estimate or a floating-point residual.

### F.9 A constant is not available for all sampled lists

**Proposition 38 (A lattice obstruction for the list remainder).**

There is a one-state instance covered by the finite-state list model for which

$$
A_{\mathrm{list}}(B)-\frac{\log B-\log\log B}{C}
$$

has no limit. Thus Proposition 10 cannot in general have its $O(1)$ remainder replaced by a scalar constant plus $o(1)$.

**Proof.**

Let the target always emit token $0$, and let the fixed draft satisfy q(0)=s∈(0,1) and $q(1)=1-s$. Here $C=-\log s$. Recursive rejection with all matching candidates retained succeeds precisely while at least one of the original candidates still has the all-zero prefix. For $K$ independent infinite candidates, its accepted length $L_{K}$ satisfies

$$
m(K):=\mathbb{E}L_{K}=\sum_{d\geq 1}\{1-(1-s^{d})^{K}\},\qquad\Pr(L_{K}\geq d)=1-(1-s^{d})^{K}. \tag{94}
$$

A depth-$D$ list accepts $\min\{L_{K},D\}$ and costs $KD$.

Put $K_{0}=CB/\log B$. We first show

$$
A_{\mathrm{list}}(B)=m(\lfloor K_{0}\rfloor)+o(1). \tag{95}
$$

The series in (94) gives $m(K)=\log K/C+O(1)$. It also gives a uniform logarithmic continuity bound $|m(K^{\prime})-m(K)|\leq c_{s}|K^{\prime}/K-1|$ whenever $K^{\prime}\geq K\geq 1$. For example, differentiate the same expression with real $K$ and use $-\log(1-s^{d})\leq s^{d}/(1-s)$. The sum $\sum_{d}Ks^{d}e^{-Ks^{d}}$ is uniformly bounded by splitting it at $Ks^{d}=1$ and bounding the resulting two geometric tails.

For a lower bound choose $D=\lceil\log B/C+\sqrt{\log B}\rceil$ and $K=\lfloor B/D\rfloor$. Then $K/K_{0}\to 1$ and $\mathbb{E}(L_{K}-D)_{+}\leq Ks^{D+1}/(1-s)=o(1)$. For an upper bound, the lower construction first implies that the optimizing depth satisfies $D\geq(\log B-\log\log B)/C-O(1)$, since accepted length is at most $D$. Hence every optimizer has $K\leq(1+o(1))K_{0}$. Monotonicity and the logarithmic continuity bound prove (95).

Write $b=1/s$ and define the continuous, period-one function

$$
F_{b}(x)=-x+\sum_{j\geq 1}(1-e^{-b^{x-j}})-\sum_{j\leq 0}e^{-b^{x-j}},\qquad 0\leq x\leq 1. \tag{96}
$$

The two tails converge uniformly, and shifting indices shows $F_{b}(1)=F_{b}(0)$. Replacing $(1-s^{d})^{K}$ by $e^{-Ks^{d}}$ in (94) changes the sum by $o(1)$. Indeed the error is at most a fixed multiple of $\sum_{d}Ks^{2d}e^{-Ks^{d}}=O(K^{-1})$. Writing $\log_{b}K=n+x$ and shifting $d=n+j$ therefore gives $m(K)=\log_{b}K+F_{b}(\{\log_{b}K\})+o(1)$. Using (95), we obtain the explicit oscillating remainder

$$
A_{\mathrm{list}}(B)=\frac{\log B-\log\log B}{C}+\frac{\log C}{C}+F_{b}\!\left(\left\{\log_{b}\frac{CB}{\log B}\right\}\right)+o(1). \tag{97}
$$

For $s=1/16$, direct rational Taylor bounds for the exponentials give

$$
-0.303134<F_{16}(0)<-0.303133,\qquad-0.280572<F_{16}(1/2)<-0.280571.
$$

These disjoint bounds are certified by checks/overshoot_check.py. It sums the positive-index terms through $j=20$, bounds the remaining tail by a geometric series, and bounds the negative-index terms by the positive Taylor series for $e^{x}$ with a geometric remainder. The omitted terms with exponential arguments at least $256$ are bounded using $e>2$. Finally $\log_{b}(CB/\log B)$ increases without bound and its increments along integer $B$ tend to zero. There are subsequences approaching both phases. The remainder cannot converge. ∎

**What this obstruction does and does not prove.**

The example rules out a universal scalar constant under the paper’s current finite-state assumptions. It does not rule out a separate nonarithmetic list theorem. Such a theorem would also have to resolve the verifier’s small-candidate dynamics and the optimal truncation boundary. The target overshoot constant alone does not supply those quantities. The general list statement should retain $O(1)$.

### F.10 Certified comparison of the two IID drafters

For Proposition 4, the exact inputs are $p=(1/2,3/10,1/5)$, $r_{A}=(3/5,39/100,1/100)$, and $r_{B}=(29/100,2/5,31/100)$. The constants, evaluated numerically, are

$$
\begin{array}{crrr}\hline \hline &C&\log H_{r}&\rho\\ \hline  A&1.458929411&-0.328817440&1.589514152\\ B&1.128060994&0.084861767&0.572831165\\ \hline \hline \end{array}
$$

The finite tree values and the inequalities are exact or certified by rational intervals. The renewal constants and displayed logarithms are evaluated numerically. Their second-order expressions cross at a budget near four, which is outside a range in which an unspecified $o(1)$ term certifies an ordering.

The finite bounds give a genuine certificate whenever 

$$
\frac{\theta_{B}(r_{B})}{C_{B}}-\frac{\theta_{B}(r_{A})}{C_{A}}-\frac{m_{2,A}}{C_{A}^{2}}>0. \tag{98}
$$

At budget $12$ the left side is approximately $-1.625279$, so these bounds do not locate the observed small-budget crossing. At budgets $16384$ and $65536$ it is respectively greater than $0.119393$ and $0.345069$. Exact rational priority ordering and rational enclosures for every logarithm certify both positive signs.

There is also a certificate that does not enumerate either large tree. The universal threshold bounds yield 

$$
A_{\mathrm{det}}(B,r_{B})-A_{\mathrm{det}}(B,r_{A})\geq\frac{\log(3B/5)}{C_{B}}-\frac{\log(2B+1)}{C_{A}}-\frac{m_{2,A}}{C_{A}^{2}}.
$$

The right side exceeds $0.133470$ at $B=10^{7}$. Its derivative is positive for B≥ 1, since $C_{A}>C_{B}$. Hence $r_{B}$ wins for every $B\geq 10^{7}$. This is a valid but loose eventual-ordering certificate.

If the desired quantity is the first strict reversal budget itself, finite exact renewal or priority enumeration is much sharper. The first twelve exact coverages give $A_{A}(B)>A_{B}(B)$ for 1≤ B≤ 11 and

$$
A_{A}(12)=759/400<2=A_{B}(12).
$$

Thus the first crossing is certified as $12$, not predicted by the asymptotic formula. This finite certificate does not assert that later budgets cannot recross before the eventual-ordering range.

### F.11 A first-order corollary without a uniform probability floor

**Corollary 39 (From threshold growth to accepted length).**

Fix a full-support priority-tree problem. Suppose its deterministic thresholds satisfy $\theta_{B}/\log B\to 1$. Under the target law suppose

$$
S_{n}/n\longrightarrow C\quad\hbox{in probability},\qquad 0<C<\infty,
$$

and the family $\{T_{>}(t)/(t+1):t\geq 1\}$ is uniformly integrable. Then

$$
\frac{A_{\mathrm{det}}(B)}{\log B}\longrightarrow\frac{1}{C}.
$$

Thus a uniform lower bound on every token probability is not necessary for the deterministic-tree conclusion. It can be replaced by threshold growth on the draft side and this passage-time integrability condition on the target side.

**Proof.**

For δ>0 with δ<1/C, set $n_{\pm}(t)=\lfloor t(1/C\pm\delta)\rfloor$. The target law of large numbers gives $\Pr\{S_{n_{-}(t)}\geq t\}\to 0$ and $\Pr\{S_{n_{+}(t)}\leq t\}\to 0$. By monotonicity these bounds imply both $T_{\geq}(t)/t\to 1/C$ and $T_{>}(t)/t\to 1/C$ in probability. Uniform integrability of the upper passage time gives convergence of both expectations after division by $t$. Apply (53) at $t=\theta_{B}$ and use $\theta_{B}/\log B\to 1$. ∎

One sufficient target-side condition is a bounded (1+δ)th moment of $T_{>}(t)/(t+1)$ uniformly in $t$, for some δ>0. In the fixed i.i.d. model, the renewal theorem supplies the needed expectation limit under a positive finite mean even without this particular sufficient condition. The threshold results above give draft-side conditions that do not require a uniform probability floor. A target law of large numbers alone does not justify passing to expectations, and a draft law of large numbers alone does not exclude excessive occupation on rare branches.

The exact finite-budget theorem, the i.i.d. second-order theorem, and this corollary have different assumptions. They should not be combined into one claim that a generic autoregressive model has an i.i.d. overshoot constant. In particular, the exact theorem needs no entropy-rate limit at all. The second-order theorem needs separate renewal hypotheses under the draft and target path laws. 

### F.12 Response environments and conditional root contexts

Let Ω be sampled once at the beginning of a response. Conditional on Ω=ω, the target and drafter are fixed stochastic processes. The environment may include an observed root context and the initial state of a finite-state model. It does not include the future target continuation. For each root, construct its own budget-$B$ priority tree and let $A_{\omega}(B)$ be its conditional expected accepted length. Define $A(B)=\mathbb{E}_{\Omega}A_{\Omega}(B)$ using a fixed distribution of root contexts. The threshold $\theta_{B}(\omega)$ is a function of that same environment.

**Proposition 40 (Averaging first and second orders).**

Suppose that, for almost every ω, $0<C_{\omega}<\infty$ and

$$
\frac{A_{\omega}(B)}{\log B}\longrightarrow\frac{1}{C_{\omega}}.
$$

If the family $\{A_{\Omega}(B)/\log B:B\geq 2\}$ is uniformly integrable, then

$$
\frac{A(B)}{\log B}\longrightarrow a:=\mathbb{E}_{\Omega}\frac{1}{C_{\Omega}}<\infty.
$$

An integrable random upper bound on this family is a sufficient condition. Without uniform integrability, Fatou’s lemma still gives

$$
\liminf_{B\to\infty}\frac{A(B)}{\log B}\geq\mathbb{E}_{\Omega}\frac{1}{C_{\Omega}},
$$

with the right side allowed to be infinite.

For a second-order statement, suppose instead that

$$
A_{\omega}(B)=\frac{\log B}{C_{\omega}}+\beta_{\omega}+R_{B}(\omega),\qquad R_{B}(\omega)\longrightarrow 0
$$

almost surely. If $\mathbb{E}(1/C_{\Omega})<\infty$, $\mathbb{E}|\beta_{\Omega}|<\infty$ and the family $\{R_{B}(\Omega):B\geq 2\}$ is uniformly integrable, then

$$
A(B)=a\log B+\mathbb{E}\beta_{\Omega}+o(1).
$$

An integrable bound on $|R_{B}|$ is sufficient. Uniform integrability of the first-order normalization alone does not justify this second conclusion.

**Proof.**

The conditional assertions are pointwise convergence statements on the environment probability space. Uniform integrability upgrades the first convergence to convergence in $L^{1}$. Fatou’s lemma applies without that condition because accepted lengths are nonnegative. For the second assertion, uniform integrability and pointwise convergence of $R_{B}$ give $\mathbb{E}|R_{B}|\to 0$. Taking expectations in the displayed expansion proves the claim. The normalized first-order error is $(\beta+R_{B})/\log B$ and may converge in $L^{1}$ even when $R_{B}$ does not. These are distinct requirements. ∎

For example, suppose each conditional model is an i.i.d. target with a fixed reference draft distribution. Assume the nonarithmetic renewal and boundary-tie conditions needed for the conditional expansion 

$$
\theta_{B}(\omega)=\log B+\log H_{q}(\omega)+o(1),\qquad A_{\omega}(B)=\frac{\theta_{B}(\omega)+\rho_{\omega}}{C_{\omega}}-1+o(1),
$$

with $\rho_{\omega}=\mathbb{E}[\ell^{2}\mid\omega]/(2C_{\omega})$ and $\ell=-\log q(Y)$. Proposition 40 gives

$$
A(B)=\mathbb{E}_{\Omega}\left[\frac{\log B+\log H_{q}(\Omega)+\rho_{\Omega}}{C_{\Omega}}\right]-1+o(1) \tag{99}
$$

provided the stated integrability and second-order uniform integrability hold. Those conditions are additional to the conditional renewal theorem. For a finite mixture they follow directly from the corresponding conditional expansions. 

For a Markov-additive conditional model the analogous substitution uses its full initial-state correction. In the notation $h-Mh=g-C$, π h=0, let α be the initial-state law, ν the limiting state law at passage, and ρ the limiting mean overshoot. Then the conditional constant to average is

$$
\beta_{\omega}=\frac{\log H_{q}(\omega)+\rho_{\omega}+\nu_{\omega}h_{\omega}-\alpha_{\omega}h_{\omega}}{C_{\omega}}-1.
$$

All quantities in this expression belong to the same conditional root. If an arithmetic model has a bounded oscillatory term rather than a constant, that term must also remain inside the expectation. 

At a finite budget the conditional threshold must likewise remain paired with the reciprocal rate. Whenever the quantities are integrable, 

$$
\mathbb{E}\frac{\theta_{B}(\Omega)+\rho_{\Omega}}{C_{\Omega}}=\mathbb{E}[\theta_{B}(\Omega)+\rho_{\Omega}]\,\mathbb{E}\frac{1}{C_{\Omega}}+\operatorname{Cov}\left(\theta_{B}(\Omega)+\rho_{\Omega},\frac{1}{C_{\Omega}}\right).
$$

There is no reason for this covariance to vanish. Estimates from different root populations cannot be substituted for the paired expectation. Moreover, variation of finite response averages does not by itself establish the existence of different asymptotic component rates. 

**Proposition 41 (An exact reversal between pooled and reciprocal rates).**

Let two environments have probability $1/2$ each. In both environments the target emits independent tokens from $p=(1/2,1/2)$. Drafter $q_{A}$ uses $(1/16,15/16)$ in both environments. Drafter $q_{B}$ uses $(1/2,1/2)$ in the first environment and $(1/256,255/256)$ in the second. Then

$$
\mathbb{E}C_{A}<\mathbb{E}C_{B},\qquad\mathbb{E}\frac{1}{C_{A}}<\mathbb{E}\frac{1}{C_{B}}.
$$

Consequently the pooled forward-KL criterion prefers $q_{A}$, whereas $q_{B}$ has larger expected priority-tree acceptance for all sufficiently large budgets.

**Proof.**

Put $h=\log 2$. The three component rates are

$$
C_{A}=4h-\tfrac{1}{2}\log 15,\qquad C_{B,1}=h,\qquad C_{B,2}=8h-\tfrac{1}{2}\log 255.
$$

The inequalities $8<15<16$ give $2h<C_{A}<5h/2$, and $255<256$ gives $C_{B,2}>4h$. Thus $\mathbb{E}C_{B}>5h/2>C_{A}$. On the other hand,

$$
\mathbb{E}\frac{1}{C_{B}}=\frac{1}{2h}+\frac{1}{2C_{B,2}}>\frac{1}{2h}>\frac{1}{C_{A}}.
$$

All proposal probabilities are at least $1/256$. The ordinary first-order priority-tree theorem applies in every component, including arithmetic components. Averaging over two components proves that the difference of expected acceptances divided by $\log B$ has a strictly positive limit. The target entropy is $h$ in both environments, so subtracting it gives the same ordering for pooled forward KL. ∎

### F.13 Training for the mixture coefficient

**Proposition 42 (When forward KL agrees with the mixture criterion).**

Suppose each environment has a target entropy rate $H_{\omega}>0$ and a cross-entropy decomposition

$$
C_{q}(\omega)=H_{\omega}+D_{q}(\omega),\qquad D_{q}(\omega)\geq 0.
$$

Assume the expectations below are finite, including $\mathbb{E}(1/H_{\Omega})$. In an unrestricted family containing $q=p$, that choice minimizes $\mathbb{E}C_{q}$ and maximizes $J(q):=\mathbb{E}[1/C_{q}]$.

The same agreement holds in a restricted family if it contains a pointwise minimizer $q_{\star}$, meaning $C_{q_{\star}}(\omega)\leq C_{q}(\omega)$ almost surely for every feasible $q$. A sufficient special case is $C_{q}(\omega)=u(\omega)+v(\omega)t(q)$ with v(ω)>0 and all rates positive. Minimizing $t$ then solves both problems. Without such a condition the two optima can differ, even for a family consisting of two strictly positive drafters.

**Proof.**

In the unrestricted case $C_{p}=H$ and $C_{q}\geq H$ pointwise. The function $x\mapsto 1/x$ is decreasing on positive numbers. These pointwise inequalities can be integrated, proving both optima. The same argument proves the claim for a pointwise minimizer and its scalar special case. Proposition 41 supplies the restricted-family counterexample. No uniqueness is asserted from a rate identity alone. If target entropy is zero, the reciprocal criterion can be infinite and the present finite-rate statement does not apply. ∎

The population distribution of environments in $J$ is part of the criterion. Pooling all tokens weights a response by its length. The pooled average estimates the ratio of expected total loss to expected length. It agrees with $\mathbb{E}C$ under the stated response law when the length is uncorrelated with the response rate, for example when lengths are fixed, and otherwise the pooling weights must be corrected. The same care is needed for round-start contexts in a deployment model.

**Proposition 43 (A consistent sample objective and its finite-length bias).**

Let $q_{\vartheta}$ be a differentiable drafter family and fix a parameter $\vartheta$. Conditional on an environment, suppose the target cost and its parameter gradient form a stationary ergodic sequence

$$
L_{t}=-\log q_{\vartheta}(Y_{t}\mid Y_{<t}),\qquad G_{t}=\nabla_{\vartheta}L_{t}.
$$

The target law and environment law do not depend on $\vartheta$. Assume in a parameter neighborhood that $0<a_{0}\leq L_{t}\leq b_{0}<\infty$ and $\|G_{t}\|\leq G_{0}$, with constants shared across environments. For the gradient statement assume in addition that for every $\vartheta^{\prime}$ in this neighborhood and every $t$ the conditional mean of $L_{t}(\vartheta^{\prime})$ given the environment is the same number $C_{\vartheta^{\prime}}(\omega)$. Without this the limit of the sample gradient need not be $\nabla C_{\vartheta}$, as costs of the form $1+\vartheta-\arctan(t\vartheta)/t$ show. Define

$$
\widehat{C}_{n}=\frac{1}{n}\sum_{t=1}^{n}L_{t},\qquad\widehat{G}_{n}=\frac{1}{n}\sum_{t=1}^{n}G_{t}.
$$

For $M$ independent response environments and target samples, set

$$
\widehat{J}_{M,n}=\frac{1}{M}\sum_{m=1}^{M}\frac{1}{\widehat{C}_{m,n}},\qquad\nabla\widehat{J}_{M,n}=-\frac{1}{M}\sum_{m=1}^{M}\frac{\widehat{G}_{m,n}}{\widehat{C}_{m,n}^{2}}.
$$

As M→∞ and n=n(M)→∞, these quantities converge in probability to

$$
J(\vartheta)=\mathbb{E}\frac{1}{C_{\vartheta}(\Omega)},\qquad\nabla J(\vartheta)=-\mathbb{E}\frac{\nabla C_{\vartheta}(\Omega)}{C_{\vartheta}(\Omega)^{2}}.
$$

This is pointwise consistency at the chosen parameter, not a claim of uniform optimization consistency.

For each environment and finite $n$, stationarity gives $\mathbb{E}[\widehat{C}_{n}\mid\omega]=C_{\omega}$. The exact upward bias is

$$
\mathbb{E}\left[\frac{1}{\widehat{C}_{n}}\,\middle|\,\omega\right]-\frac{1}{C_{\omega}}=\mathbb{E}\left[\frac{(\widehat{C}_{n}-C_{\omega})^{2}}{C_{\omega}^{2}\widehat{C}_{n}}\,\middle|\,\omega\right]. \tag{100}
$$

In particular this bias lies between $\operatorname{Var}(\widehat{C}_{n}\mid\omega)/(C_{\omega}^{2}b_{0})$ and $\operatorname{Var}(\widehat{C}_{n}\mid\omega)/(C_{\omega}^{2}a_{0})$. The finite-sample gradient need not be unbiased and has no corresponding one-sided sign guarantee.

**Proof.**

The conditional ergodic theorem gives $\widehat{C}_{n}\to C_{\omega}$ and $\widehat{G}_{n}\to\nabla C_{\vartheta}(\omega)$ almost surely. Differentiating the stationary expectation is justified by the bound on $G_{t}$. The positive lower bound on $L_{t}$ bounds the reciprocal by $1/a_{0}$ and its gradient norm by $G_{0}/a_{0}^{2}$. Dominated convergence therefore applies both to the conditional limits and to the environment average. For each $n$, independence across responses bounds the variance of the sample average by a constant times $1/M$. Chebyshev’s inequality completes the triangular limit in the statement. The same argument applies coordinate by coordinate to the gradient.

For positive $x$ and $C$ the exact algebraic identity

$$
\frac{1}{x}=\frac{1}{C}-\frac{x-C}{C^{2}}+\frac{(x-C)^{2}}{C^{2}x}
$$

implies (100) after taking the conditional expectation. Bounding $1/\widehat{C}_{n}$ between $1/b_{0}$ and $1/a_{0}$ proves the two variance bounds. Differentiation gives the displayed empirical gradient, whose ratio of correlated random quantities is generally biased at finite $n$. ∎

For independent costs with variance $v_{\omega}$, the bias bounds are of order $1/n$. More precisely the same identity gives

$$
\left|\operatorname{Bias}_{\omega}(1/\widehat{C}_{n})-\frac{\operatorname{Var}(\widehat{C}_{n}\mid\omega)}{C_{\omega}^{3}}\right|\leq\frac{\mathbb{E}[|\widehat{C}_{n}-C_{\omega}|^{3}\mid\omega]}{C_{\omega}^{3}a_{0}}.
$$

For bounded independent costs this remainder is $O(n^{-3/2})$. For stationary dependent costs, the variance includes the temporal covariances. A nonstationary start can make $\widehat{C}_{n}$ biased for the limiting rate, so the one-sided claim must not be carried over unchanged.

If no common positive lower bound is available, replacing $1/\widehat{C}_{n}$ by $1/\max\{\widehat{C}_{n},\eta_{n}\}$ with $\eta_{n}\downarrow 0$ preserves pointwise conditional consistency whenever $C_{\omega}>0$. It does not by itself provide an integrable envelope over environments. Uniform integrability, or a suitable bound on the probability of very small estimated rates, is still needed for consistency of the population mean and gradient. The reciprocal weights can otherwise amplify rare nearly zero rates without bound.

The random-product construction below is a bounded-cost specialization of the established reciprocal-mean estimator analyzed by Moka, Kroese and Juneja (2019), equation (1). It is included to delimit the fixed-sample impossibility claim, not as a new unbiased-estimation method. 

**Proposition 44 (Fixed-sample impossibility and an unbiased randomized construction).**

There is no statistic of a fixed finite number $n$ of independent samples from an arbitrary unknown positive bounded cost law that is unbiased for the reciprocal of its mean for every such law. This remains true if the statistic uses additional randomness independent of the unknown law.

An unbounded random sample count changes the conclusion. Suppose the costs are conditionally independent and identically distributed with $0<a_{0}\leq L_{i}\leq b_{0}$, and $a_{0}<b_{0}$. Set $r=1-a_{0}/b_{0}<1$. Choose $r^{2}<s<1$ and draw $K$ independently with $\pi_{k}=\Pr(K=k)=(1-s)s^{k}$, $k=0,1,\ldots$. Then

$$
Z=\frac{1}{b_{0}\pi_{K}}\prod_{i=1}^{K}\left(1-\frac{L_{i}}{b_{0}}\right) \tag{101}
$$

is a nonnegative unbiased estimator of $1/C$, has finite variance, and uses $\mathbb{E}K=s/(1-s)$ samples. If the costs are differentiable with a common gradient bound in a parameter neighborhood and the target law is fixed, its pathwise derivative is also unbiased for $\nabla(1/C)$ and has finite second moment. The same bounds can be shared across environments to estimate $J$ and its gradient without bias.

**Proof.**

For the impossibility claim restrict attention to laws supported on two distinct values $a_{0},b_{0}$, with $\Pr(L=b_{0})=t$. The expectation of any integrable statistic of $n$ samples is a polynomial in $t$ of degree at most $n$. Extra independent randomness only replaces each statistic value by its conditional expectation. The desired mean is $1/[a_{0}+(b_{0}-a_{0})t]$, which cannot equal a polynomial on $(0,1)$. Indeed multiplying a hypothetical polynomial by its nonconstant linear denominator would give the constant polynomial one, an impossibility.

For the construction, let $P_{k}=\prod_{i=1}^{k}(1-L_{i}/b_{0})$ and $P_{0}=1$. Independence yields $\mathbb{E}P_{k}=(1-C/b_{0})^{k}$. Nonnegativity permits summation, giving

$$
\mathbb{E}Z=\frac{1}{b_{0}}\sum_{k=0}^{\infty}(1-C/b_{0})^{k}=\frac{1}{C}.
$$

Moreover $0\leq P_{k}\leq r^{k}$, so

$$
\mathbb{E}Z^{2}=\frac{1}{b_{0}^{2}}\sum_{k=0}^{\infty}\frac{\mathbb{E}P_{k}^{2}}{\pi_{k}}\leq\frac{1}{b_{0}^{2}(1-s)}\sum_{k=0}^{\infty}(r^{2}/s)^{k}<\infty.
$$

The geometric mean sample count is the value in the statement. If $\|\nabla L_{i}\|\leq G_{0}$, direct differentiation of the product gives $\|\nabla P_{k}\|\leq kG_{0}r^{k-1}/b_{0}$ for k≥ 1. This bound is summable in $k$ and its square divided by $\pi_{k}$ is summable because $r^{2}<s$. It justifies interchanging the derivative, expectation and series and proves the gradient assertions. The constants $a_{0},b_{0},s$ are held fixed while differentiating. ∎

The construction is a mathematical alternative to a fixed-length plug-in estimator. It can be expensive when $a_{0}/b_{0}$ is small. It also requires independent draws of the conditional cost law. Products of consecutive correlated token costs do not have the factorized expectation used in the proof. Thus it does not supply an unbiased estimator for an arbitrary stationary autoregressive response from a single observed trajectory.

A second-order training objective also needs the draft-side constant. In the conditional i.i.d. model its target-side contribution $\rho/C=\mathbb{E}_{p}\ell^{2}/(2C^{2})$ has a direct plug-in estimator. The term $\log H_{q}/C$ additionally needs $H_{q}$, obtainable from the known fixed draft row or from a separate suitable draft-sampling model. In a general autoregressive model, target-path logs alone need not identify $H_{q}$. For instance let the target always emit token zero. Let both drafters use $(1/2,1/2)$ until the first token one occurs. After that event one drafter remains uniform and the other always uses $(1/4,3/4)$. All target-path rows and costs are identical. Under draft sampling the event occurs almost surely in finite time, so the two draft entropy rates are $\log 2$ and the strictly smaller binary entropy of $1/4$. Off-target access or additional model assumptions are therefore required for that second-order objective in this observation model.

### F.14 Deployment with a genuine second-order expansion

**Proposition 45 (The optimal budget and speed under fixed overhead).**

Suppose a fixed acceptance curve on integer budgets satisfies

$$
1+A(B)=a\log B+d+r(B),\qquad a>0,\qquad r(B)\longrightarrow 0.
$$

Let the per-round cost be c+γ B with fixed $c>0$, and define

$$
S_{\gamma}(B)=\frac{1+A(B)}{c+\gamma B},\qquad z_{\gamma}=W\left(\frac{c}{\gamma}e^{d/a-1}\right),\qquad B_{0}(\gamma)=\frac{c}{\gamma z_{\gamma}}.
$$

Here $W(x)$ is the positive solution of $W(x)e^{W(x)}=x$. Then every integer maximizer $B^{*}(\gamma)$ satisfies, as $\gamma\downarrow 0$,

$$
\begin{aligned}
\frac{B^{*}(\gamma)}{B_{0}(\gamma)} &\longrightarrow 1, \\
\max_{B\geq 1}S_{\gamma}(B) &=\frac{a}{c}z_{\gamma}+o(1) \\
 &=\frac{a}{c}\left[\log\frac{1}{\gamma}-\log\log\frac{1}{\gamma}+\log c+\frac{d}{a}-1\right]+o(1).
\end{aligned} \tag{102}
$$

The Lambert formula is the exact interior maximizer only for the continuous logarithmic proxy with $r=0$. The result for the actual curve is asymptotic and does not certify a finite-budget maximizer.

**Proof.**

For the continuous proxy $S^{0}_{\gamma}(B)=(a\log B+d)/(c+\gamma B)$, differentiating shows that its unique positive stationary maximum satisfies

$$
\frac{c}{\gamma B}=\log B+\frac{d}{a}-1.
$$

For small γ its solution is $B_{0}>1$. Substitution gives $S^{0}_{\gamma}(B_{0})=az_{\gamma}/c$. If $B=tB_{0}$, direct algebra gives the exact loss from the proxy maximum,

$$
S^{0}_{\gamma}(B_{0})-S^{0}_{\gamma}(tB_{0})=\frac{a}{c}\frac{z_{\gamma}}{z_{\gamma}+t}(t-1-\log t). \tag{103}
$$

Rounding $B_{0}$ to an integer changes this value by $o(1)$.

For each fixed γ>0, the objective tends to zero as B→∞, so an integer maximizer exists. The proxy value at the rounded $B_{0}$ diverges as $\gamma\downarrow 0$, and the true value differs there by $o(1)$. Thus any actual maximizing budgets tend to infinity. At those budgets the difference between true and proxy values is at most $|r(B)|/c=o(1)$. Comparing the actual maximum with the rounded proxy maximum proves that the maximum values differ by $o(1)$.

Equation (103) consequently tends to zero at $t=B^{*}/B_{0}$. This forces t→ 1. To see this, if $t\leq z_{\gamma}$ the factor $z_{\gamma}/(z_{\gamma}+t)$ is at least $1/2$, so $t-1-\log t\to 0$. If $t>z_{\gamma}\to\infty$, then $t-1-\log t\geq t/2$ eventually, and the gap is at least $az_{\gamma}/(4c)$, a contradiction. Finally, solving $z_{\gamma}+\log z_{\gamma}=\log(c/\gamma)+d/a-1$ gives $z_{\gamma}=\log(1/\gamma)-\log\log(1/\gamma)+\log c+d/a-1+o(1)$. ∎

For the response mixture in (99), the coefficients are 

$$
a=\mathbb{E}\frac{1}{C_{\Omega}},\qquad d=\mathbb{E}\frac{\log H_{q}(\Omega)+\rho_{\Omega}}{C_{\Omega}}.
$$

Thus the constant in the optimal speed uses a paired second-order expectation. Markov initial-state corrections enter $d$ in the same way.

An $o(1)$ remainder controls the value and the relative budget as above. It does not justify the stronger assertion $c/(\gamma B^{*})=z_{\gamma}+o(1)$. The proxy gap also gives a quantitative alternative. Put $\epsilon_{\gamma}=\sup_{B_{0}/2\leq B\leq 2B_{0}}|r(B)|$, with the supremum over integer budgets. Comparing with a nearest integer to $B_{0}$ and using $t-1-\log t\geq(t-1)^{2}/8$ on $[1/2,2]$ yields

$$
\left|\frac{B^{*}}{B_{0}}-1\right|=O\left(\sqrt{\epsilon_{\gamma}}+\frac{1}{B_{0}}\right).
$$

Consequently $r(B)=o((\log B)^{-2})$ is sufficient for $c/(\gamma B^{*})=z_{\gamma}+o(1)$ even without differentiability. Another sufficient extra condition is a differentiable extension with

$$
B\log B\,r^{\prime}(B)\longrightarrow 0
$$

and a maximizing continuous budget in the interior. At such a budget, writing $z=c/(\gamma B^{*})$, the first-order condition is

$$
z+\log z=\log(c/\gamma)+d/a-1+\frac{r(B^{*})}{a}-\frac{z+1}{a}B^{*}r^{\prime}(B^{*}).
$$

The relative-budget result gives $z\sim\log B^{*}$. The last two terms therefore tend to zero, and the derivative of $z+\log z$ is at least one. It follows that $z-z_{\gamma}=o(1)$. Without such local control, optimizing a small but irregular remainder can shift the maximizing budget by more than this finer scale.

For a concrete obstruction at the level of acceptance curves, take $a=c=1$, $d=0$, $b_{n}=\exp(n^{3})$ and $\delta_{n}=1/n$ for n≥ 32. Add to $\log B$ disjoint triangular bumps of height $2/n^{2}$, centered at $b_{n}(1+\delta_{n})$, with support $[b_{n}(1+3\delta_{n}/4),b_{n}(1+5\delta_{n}/4)]$. Their sum is an $o(1)$ remainder. Its slope on the $n$th support has magnitude $8/(nb_{n})$, so the resulting numerator is increasing for large $B$. At $\gamma_{n}=1/[b_{n}(n^{3}-1)]$ the proxy optimum is $b_{n}$. The bump center loses $(1+o(1))/(2n^{2})$ in proxy value and gains $(2+o(1))/n^{2}$ from the bump. A true maximizer must therefore lie on a bump. The relative-budget conclusion places it on the $n$th bump for all large $n$, so $B^{*}/b_{n}-1\geq 3/(4n)$. Consequently $1/(\gamma_{n}B^{*})-(n^{3}-1)$ tends to minus infinity. Rounding budgets to integers does not change these estimates. This is a counterexample to an inference from an expansion alone, not a claim that a particular priority tree has this acceptance curve.

All deployment claims above fix the acceptance curve and the distribution of round-start contexts. If changing the budget changes that distribution, or if serial drafting adds a budget-dependent overhead, these formulas do not follow from the same offline curve. The option of emitting only the target token can be retained. It does not alter the small-γ asymptotics when the speculative optimum diverges.

### F.15 Attribution of the classical tools

The first-passage tail sum and the finite-tree change of measure are elementary identities. The renewal limits used here are classical. Blackwell (1953, Theorem 1) supplies the interval renewal theorem, extending his 1948 result. Wald’s stopped-sum identity is due to Wald (1945), and the uniform overshoot inequality is due to Lorden (1970). The short nonnegative-increment argument reproduced above is from Carlsson and Nerman (1986). The IID prefix count has the same renewal structure as the classical Khodak and Tunstall code counts. See Janson (2012, Section 9 and Appendix A). The finite-state renewal input is Alsmeyer (1994, corrected 1998, Theorem 2.1). These results are used as inputs, not claimed as new renewal or coding theorems. The statements here specify their consequences and their limits for the draft-tree, target-path, and response-mixture models. 

## G. Experimental details

**Scoring.** Responses are sampled from the target at _T_ = 1 and every response position is scored at _T ∈{_ 0.3 _,_ 0.6 _,_ 1 _,_ 1.5 _,_ 2 _}_ with full-vocabulary rows. When _β_ is selected from data it is selected on half of the prompts and evaluated on the other half. 

**Tempering at fixed positions.** Figure 7 scores single-token acceptance and the drafter’s cross-entropy at fixed positions of the target’s text. Sharpening the drafter helps a single sampled token, and the gain grows with temperature in both families. For Qwen3 the gain rises from 0.05 points at _T_ = 0.3 to 14.7 points at _T_ = 2, and for Llama from zero to 8.7 points. The Llama drafter is closer to its target, with KL 0.24 at _T_ = 1 against 0.55 for Qwen3. The cross-entropy is smallest at _β_ = 0.6, 0.8 and 1.5 for _T_ = 0.6, 1 and 2, with 0.6 at the edge of the grid. Single-token acceptance is largest at _β_ = 1.5, 1.5 and 2. 




_Figure 7._ **Tempering helps one token and hurts the cross-entropy.** Left: gain in single-token acceptance from the best _β_ over _β_ = 1, with _β_ chosen on half of the prompts and evaluated on the other half. Middle and right: single-token acceptance and the drafter’s cross-entropy as functions of _β_ for Qwen3, with full-vocabulary rows at 348 positions of the target’s own text. Each curve is relative to its own optimum, marked by a circle, and the dashed line marks the untempered drafter _β_ = 1. Both vertical axes are cut near the optima, so points far from them lie outside the panels, at most 68 points below and 2.6 nats above. 

**Trees.** Roots are placed at several positions of each response. Accepted lengths of deterministic trees use (1). Restricting each node to its 32 most likely children changes the mean coverage over the roots by at most 0.03% at _T ≤_ 1 and 0.96% at _T_ = 2 for every budget up to 256, while single trees can change more. Sampled children are drawn without replacement from _qβ_ and verified with recursive rejection, and their accepted lengths are exact expectations over the verifier. 

**Thresholds of real trees.** From _B_ = 16 to 256 the threshold lies about 1.3 nats below log _B_ at _T_ = 0.6, 0.6 below at _T_ = 1, and 1.1 to 1.5 above at _T_ = 2. The signs agree with the logarithm of the drafter’s mean entropy at the roots, _−_ 1.1, _−_ 0.4 and +1.3, a comparison that Theorem 1(iii) motivates. Across the 1645 trees of Section 5.5 the offset has correlation 0.93 with the logarithm of the mean draft entropy of the tree’s nodes, with fitted slope 0.90. 

**Accepted length without verifying a tree.** Theorem 1(i) turns a drafter’s own thresholds and a sample of target text into an estimate of the accepted length. At each of the $329$ roots of Section 5.5 we take the threshold $\theta_{B}$ of the drafter’s tree, which needs the drafter only, and sample $16$ continuations of $160$ tokens from the target. The estimate is the mean number of positions $n$ at which the draft cost of the continuation up to $n$ is at most $\theta_{B}$. No continuation is still below the threshold at its last token. Table 1 compares the estimate with the coverage computed by evaluating the target on every node. At $B=64$ and $B=256$ the two agree within $0.14$ tokens for all five drafters and give the same order, with the original drafter last, where the pooled cross-entropy would place it second. With the common threshold $\log B$ in place of each drafter’s own, the mean absolute error at $B=256$ rises from $0.05$ to $3.9$ tokens. This cruder estimate still orders the five drafters correctly at $B=256$, with reverse KL and the chain objective $0.04$ tokens apart, and swaps these two at $B=64$. At $B=8$ they agree within $0.33$ tokens, which does not separate the four distilled drafters, whose trees differ by at most $0.17$. At $B=1$ the accepted token is the boundary prefix itself, so the comparison is an equality test between two half-precision forward passes and the estimate is not usable. The same continuations give the chain value $J_{8}$ of (9) at these roots, the mean of $\sum_{d\leq 8}\prod_{t\leq d}\min\{1,q(Y_{t}\mid Y_{<t})/p(Y_{t}\mid Y_{<t})\}$ over the sampled text. A sampled chain of eight accepts $3.74$, $4.27$, $4.33$, $4.34$ and $4.32$ tokens for the original, forward KL, total variation, reverse KL and chain drafters, so with eight nodes the three other objectives are ahead of forward KL on the chain and behind it on the tree.

_Table 1._ Qwen3 drafters at _T_ = 1 on 329 roots. Tree is the coverage from evaluating the target on every node. Estimate uses the drafter’s thresholds and sampled target text only. 

| drafter | B = 8 tree | B = 8 estimate | B = 64 tree | B = 64 estimate | B = 256 tree | B = 256 estimate |
|---|---|---|---|---|---|---|
| original | 3.950 | 3.932 | 10.719 | 10.654 | 14.044 | 14.142 |
| forward KL | 4.248 | 4.158 | 12.392 | 12.461 | 16.659 | 16.706 |
| total variation | 4.078 | 4.268 | 11.701 | 11.577 | 15.543 | 15.558 |
| reverse KL | 4.118 | 4.435 | 11.213 | 11.348 | 14.503 | 14.536 |
| chain J5 | 4.095 | 4.425 | 11.436 | 11.366 | 14.914 | 14.965 |

**Trees at fixed roots.** These results use Qwen3 roots at several positions of each response. In a chain or in a fixed tree with widths (4 _,_ 2 _,_ 2 _,_ 1 _,_ 1), children sampled from the sharpened drafter _q_ 1.5 help, with +8.7% on the chain at _T_ = 1 and +20.1% at _T_ = 2. Without sharpening they barely help, and on the chain at _T_ = 2 they lose 8.6%. The adaptive _q_ -priority tree accepts two to three times more than any fixed shape, and sampling its last child changes the result by between _−_ 2.9% and +3.6%. In a model tree with real (target, drafter) rows and an independent row at every node, the tree accepts 5.8 tokens at _B_ = 64 against 9.3 for real trees. Shuffling rows within each response raises the model value to 8.7, and keeping the text order raises it to 10.8. The cross-entropy of single responses ranges from 0.24 to 1.37 nats between the 10th and 90th percentiles. At _B_ = 256 and _T_ = 1 the draft cost is 0.24 nats per accepted token and 3.9 nats at the exit, and the tree’s threshold averages 4.96 nats, below log 256 = 5.55. Trees rebuilt from _q_ 0.8 and _q_ 1.5 at the same roots agree at _B_ = 1, because tempering keeps the top token. The root cross-entropy is 0.839, 0.846 and 1.009 nats for _β_ = 0.8, 1 and 1.5. The tree from _q_ 1.5 falls behind by 2.3% at _B_ = 8, 6.9% at _B_ = 64 and 8.4% at _B_ = 256, and the tree from _q_ 0.8 is ahead by 0.4% to 1.3% from _B_ = 4 on. 

_Figure 8._ **Sampled and sharpened drafts in vLLM.** Left and middle: tokens emitted per round with a separate draft model, the accepted draft tokens plus the target’s token, for greedy drafting (the vLLM default), sampled drafting, and sampled drafting from _q_ 1.5. Right: single-request speed of EAGLE-3 heads at _T_ = 1.5 relative to autoregressive decoding, with the same three drafting rules. 

**Serving.** The vLLM runs (Kwon et al., 2023) use a separate draft model with greedy or sampled drafting and with standard or block rejection sampling. Speed is the single-request output rate relative to autoregressive decoding on the same prompt, averaged over 45 prompts. With the Llama-3.2-1B draft model and three draft tokens at _T_ = 1.5, greedy drafting reaches 0.80 times the speed of autoregressive decoding and sampled drafting 1.94 times. With a separate draft model, sampled drafting emits more tokens per round than greedy drafting at every decoding temperature (Figure 8). EAGLE-3 heads accept fewer tokens per round than the separate draft models but run faster, because a drafting step costs far less. This is the regime of small _δ_ in Corollary 6. 

**Distillation.** Training prompts come from the GSM8K training split and from Alpaca. Evaluation prompts are $500$ GSM8K test questions and Alpaca instructions that do not occur among the training prompts. The target samples $6000$ responses of up to $384$ tokens at $T=1$, and we store its top $64$ probabilities at every position together with the remaining mass. Each objective fine-tunes all drafter parameters for two epochs with learning rate $10^{-5}$ and batch size $8$. All four Qwen3 drafters raise single-token acceptance by about three points, and only forward KL lowers the cross-entropy, from $0.76$ to $0.67$ nats. The chain objective uses the unbiased estimator $\prod_{t\leq d}\min\{1,q/p\}$ along target paths. It did not win on its own protocol, accepting $3.19$ tokens in a sampled chain of five, below the $3.24$ of total variation. Chains are scored on $400$ held-out responses with $103585$ tokens and full-vocabulary rows. Trees use $329$ root positions from $98$ responses to the first $100$ evaluation prompts, the same positions for every drafter. Shares of responses compare per-response means. In vLLM chains of three or five tokens the four distilled Qwen3 drafters differ by less than $0.08$ tokens per round. At the matched Qwen3 roots, total variation, reverse KL and the chain objective gain $3\%$ to $4\%$ over the original drafter at $B=8$ and $10.7\%$, $3.3\%$ and $6.2\%$ at $B=256$, against $18.6\%$ for forward KL. The lead of forward KL over total variation grows from $0.17$ accepted tokens at $B=8$ to $1.1$ at $B=256$. With eight draft nodes at these roots, the total-variation drafter minus the forward-KL drafter accepts $+0.060$ $[-0.021,+0.140]$ tokens on a sampled chain and $-0.170$ $[-0.261,-0.085]$ on a tree. At fixed positions a sampled chain of eight accepts $4.51$ tokens with total variation and $4.42$ with forward KL, ahead on $75\%$ of the responses, while with greedy drafting forward KL is ahead, $4.13$ to $4.10$.

**Distillation on Llama.** Llama-3.2-1B is distilled on 6000 responses of Llama-3.1-8B to the same training prompts and evaluated on the same held-out prompts. With the learning rate 10<sup>_−_5</sup> used for Qwen3 every objective got worse during warm-up and was still recovering when training ended, so we chose between 3 _×_ 10<sup>_−_6</sup> and 10<sup>_−_6</sup> by the forward-KL loss on 100 validation responses that are disjoint from the evaluation prompts. This selected 10<sup>_−_6</sup> , at which all four objectives improve on their own loss. Table 2 reports the result. At _β_ = 1 total variation gives the best sampled chains, 4.76 tokens against 4.64 for forward KL, and forward KL the best trees, ahead of total variation by 2.9% at _B_ = 256 on 90% of the responses. Section 5.5 compares the two after tempering. Forward KL lowers the cross-entropy from 0.850 to 0.822 nats and the other objectives leave it between 0.848 and 0.872. On trees forward KL is ahead of the original drafter by 3.5% at _B_ = 8 and 4.9% at _B_ = 256, and ahead of total variation and reverse KL at _B_ = 256 on 90% and 95% of the responses. The run at 10<sup>_−_5</sup> gives the same ordering between forward KL and total variation, with forward KL ahead by 4.5% on trees at _B_ = 256 and total variation ahead by 1.7% on sampled chains, but there the chain objective ends below its starting value. 

_Table 2._ Llama-3.2-1B distilled with four objectives at learning rate 10<sup>_−_6</sup> , _T_ = 1. Chains are expected accepted tokens of a chain of eight on 400 held-out responses. Trees are coverage on 329 root positions. 

| drafter | cross-entropy | chain, k=8 random | chain, k=8 greedy | tree coverage B=8 | B=64 | B=256 |
|---|---|---|---|---|---|---|
| original | 0.850 | 4.559 | 3.677 | 3.786 | 9.403 | 12.802 |
| forward KL | 0.822 | 4.637 | 3.734 | 3.919 | 9.794 | 13.428 |
| total variation | 0.848 | 4.761 | 3.737 | 3.883 | 9.580 | 13.047 |
| reverse KL | 0.872 | 4.738 | 3.736 | 3.837 | 9.314 | 12.718 |
| chain J5 | 0.855 | 4.742 | 3.737 | 3.874 | 9.543 | 12.952 |



**Chains over whole responses.** The chain values of Section 5.5 weight every position with at least eight tokens left equally. In decoding a round starts right after the previous one ends, so positions enter with their probability of starting a round. For each held-out response we compute these probabilities exactly by dynamic programming over round starts. The conditional acceptance of each sampled target token _y_ is min _{_ 1 _, q_ ( _y_ ) _/p_ ( _y_ ) _}_ , with both rows taken from the full-vocabulary log-softmax and not from the top-64 training labels. A rejection outputs the target’s correction and the next round starts at the following position. A fully accepted chain adds the target’s bonus token, and the last round is cut at the end of the response. Table 3 reports three weightings. Weighting responses by their expected number of rounds alone lowers the forward-KL value on Qwen3 from 4.424 to 3.690, and weighting positions within a response by their probability of starting a round lowers it further to 3.454. In the Qwen3 forward-KL replay, 75.2% of the rounds after the first follow a rejection and 24.8% follow a fully accepted chain. Table 3 uses the stored drafter rows, computed in bfloat16 for Qwen3 and with a different batching for Llama. On these rows total variation needs 2.90% fewer rounds than forward KL on Qwen3 and 2.28% fewer on Llama. Section 5.5 recomputes all rows in float32. The gaps are then 2.88% [2.49 _,_ 3.26] and 2.24% [2.03 _,_ 2.44], with paired bootstrap intervals from 20000 resamples of responses. 

**Tempered chains.** For each drafter we choose _β_ from _{_ 0.6 _,_ 0.7 _,_ 0.8 _,_ 0.9 _,_ 1 _,_ 1.1 _,_ 1.2 _,_ 1.35 _,_ 1.5 _,_ 1.75 _,_ 2 _}_ by the expected rounds of a sampled chain of eight on one half of the responses, split by prompt, and evaluate it on the other half. Both halves select the same _β_ for every drafter, 1.5 for forward KL and 1.1 for total variation on Qwen3 and 1.2 and 1 on Llama. On Qwen3 forward KL then needs 0.77% fewer rounds than total variation, with a paired bootstrap interval of [0.44% _,_ 1.10%] from 20000 resamples of responses at the selected values of _β_ . On Llama total variation needs 0.63% fewer, with [0.37% _,_ 0.91%]. Tempering lowers the rounds of forward KL by 3.8% on Qwen3 and 1.6% on Llama, and those of total variation by at most 0.2%. Chains of three and five tokens select the same _β_ . 

_Table 3._ Sampled chains of eight at _T_ = 1 on 400 held-out responses: accepted draft tokens per round under three weightings of the round start, and expected rounds per response. Uniform: every position with eight tokens left. Round starts: the same positions weighted by their probability of starting a round. Whole responses: all rounds, with the last round cut at the end of the response. 

| family | drafter | accepted per round uniform | accepted per round round starts | accepted per round whole responses | rounds per response |
|---|---|---|---|---|---|
| Qwen3 | forward KL | 4.424 | 3.454 | 3.419 | 58.79 |
| Qwen3 | total variation | 4.513 | 3.590 | 3.552 | 57.09 |
|Llama|forward KL|4.637|4.170|4.125|48.71|
|Llama|total variation|4.761|4.290|4.244|47.60|



**Trees over whole responses.** We replay each of the 400 held-out Qwen3 responses round by round. Every round grows a 256-node _q_ -priority tree from the full prefix, follows the response through the tree, and emits the accepted tokens and the first token outside the tree. A round that reaches the end of the response inside the tree is cut there. Given the text the replay is deterministic and calls only the drafter. Trees are computed in float32 and match the node-by-node _q_ -priority construction exactly on test contexts, while the matched-root trees of Table 1 use bfloat16. On ten responses at _β_ = 1 the two precisions give the same 291 rounds in total. Table 4 reports the result. In every group the tokens of the rounds add up to the response length, and their draft costs add up to the total draft cost of the responses within a relative 10<sup>_−_4</sup> . Forward KL needs 10.1% fewer rounds than the original drafter, with a paired bootstrap interval of [9.2% _,_ 11.1%] from 20000 resamples of responses. The original drafter needs 1.1% fewer rounds than total variation, with [ _−_ 0.05% _,_ 2.2%], and the chain objective and reverse KL are not separated, with [ _−_ 0.6% _,_ 0.7%]. A proxy that weights the 329 matched roots by an estimated number of rounds, _Li/_ (1 + _A_<sup>¯</sup> _i_ ) for response _i_ with _Li_ the midpoint of its known length range and _A_<sup>¯</sup> _i_ the mean coverage of its roots, predicts about 10.0% more tokens per call for forward KL and the same order of the five drafters at _B_ = 256. At this single budget the tokens per call are 1.24 to 1.39 times the first-order value log 256 over the pooled cost, and one budget cannot test the limit. The replay counts target calls, not wall-clock time, and does not cover the fixed-width serving trees of SGLang. On all 400 Llama responses, forward KL needs 3.5% fewer rounds than the original drafter, with [3.0% _,_ 4.0%], and 2.8% fewer than total variation, with [2.4% _,_ 3.2%], both at _β_ = 1. After tempering for trees the lead over total variation is 0.53% [ _−_ 0.15 _,_ 1.24] on the development responses (Section 5.5). The three Llama drafters follow the order of the pooled cross-entropy, 0.822, 0.847 and 0.849 nats for forward KL, total variation and the original drafter. 

_Table 4._ Consecutive replay of 256-node _q_ -priority trees over 400 held-out responses per family at _T_ = 1 (103585 Qwen3 tokens and 99509 Llama tokens). Tokens per call: output tokens per target call. Accepted: draft tokens accepted per round. Cost: mean draft cost of the response tokens in nats. Rounds: change in the number of rounds relative to the original drafter of the same family at _β_ = 1. 

| drafter | β | tokens per call | accepted | cost | log 256/cost | rounds |
|---|---|---|---|---|---|---|
|_Qwen3_|||||||
| original | 1.0 | 9.221 | 8.255 | 0.758 | 7.313 | – |
|original|0.8|9.388|8.422|0.752|7.378|_−_1_._8%|
|original|1.5|8.200|7.229|0.911|6.087|+12_._5%|
|forward KL|1.0|10.260|9.297|0.671|8.259|_−_10_._1%|
| total variation | 1.0 | 9.118 | 8.152 | 0.813 | 6.818 | +1.1% |
|reverse KL|1.0|8.675|7.707|0.889|6.238|+6_._3%|
|chain_J_5|1.0|8.682|7.714|0.869|6.383|+6_._2%|
|_Llama_|||||||
|original|1.0|8.548|7.580|0.849|6.535|–|
|forward KL|1.0|8.856|7.889|0.822|6.746|_−_3_._5%|
|total variation|1.0|8.608|7.640|0.847|6.544|_−_0_._7%|



**Gemma.** Gemma-3-12B samples one response of up to 384 tokens at _T_ = 1 to each of the 400 held-out prompts, without top- _k_ or top- _p_ truncation, for 96836 tokens. Its output layer has 64 more rows than those of the drafters. These rows are image placeholders. The target puts at most 2.5 _×_ 10<sup>_−_8</sup> of its mass on them, and no response contains them. The drafters are used as released, with no distillation. All Gemma models run with eager attention, because in float32 the SDPA kernel of PyTorch returned wrong logits for their head size of 256 at some sequence lengths. On the Qwen3 and Llama drafters the two kernels agree to 6 _×_ 10<sup>_−_5</sup> for lengths from 90 to 600. Tree replay passes explicit masks for the sliding-window layers of Gemma, and at 7 positions and three values of _β_ per drafter the trees match full forward passes without a cache. 

**Tempering for chains and trees.** The comparison in Section 5.2 uses 100 of the 400 held-out responses, drawn once at random, with the same prompts in every family. Chains are scored as in Table 3 and trees are replayed as in Table 4. The chain grid is _{_ 0.6 _,_ 0.7 _,_ 0.8 _,_ 0.9 _,_ 1 _,_ 1.1 _,_ 1.2 _,_ 1.35 _,_ 1.5 _,_ 1.75 _,_ 2 _}_ for the development drafters, and Table 5 lists the tree values of _β_ . Two groups of tree values were added after a first grid placed the tree optimum at its lower edge. For Gemma we added _β_ = 0.4 and 0.5, and for the forward-KL and total-variation drafters of Qwen3 and the total-variation drafter of Llama we added 0.5 to 0.7. Before these additions the chain optimum was already above the tree optimum for every drafter. Chains of three and five tokens select the same _β_ as chains of eight. Section 5.6 compares the order by tokens per call with the order by pooled cross-entropy over the 45 tree groups of the three families. In 25 of the 35 exceptions one drafter is flattened to _β ≤_ 0.7, and the flatter drafter emits more tokens per call than its pooled cross-entropy suggests. 

_Table 5._ Best tempering for a sampled chain of eight and for a 256-node tree at _T_ = 1, over 100 held-out responses per drafter. Development drafters use one set of 100 responses and new drafters (Section 5.3) another. Chain grids are 0.6 to 2 for development drafters and 0.4 to 1.75 for new drafters. Tree values of _β_ are the replayed subsets of these grids, with ties going to the smaller _β_ . The last column gives the share of 20000 resamples of the responses with the chain optimum above the tree optimum. 

| family | drafter | responses | tree β grid | best chain β | best tree β | chain above tree |
|---|---|---|---|---|---|---|
|Qwen3|original 0.6B|development|0.6, 0.8, 1, 1.2, 1.5|1.75|0.8|100%|
|Qwen3|forward KL|development|0.6, 0.7, 0.8, 1, 1.2, 1.5|1.5|0.8|100%|
|Qwen3|total variation|development|0.5, 0.6, 0.7, 0.8, 1, 1.2|1.1|0.6|100%|
|Llama|original 1B|development|0.6, 0.8, 1, 1.2, 1.5|1.1|0.8|100%|
|Llama|forward KL|development|0.8, 1, 1.2, 1.5|1.2|1|100%|
|Llama|total variation|development|0.6, 0.7, 0.8, 1, 1.2|1|0.8|100%|
|Gemma|1B|development|0.4, 0.5, 0.6, 0.8, 1, 1.2, 1.5|1|0.5|100%|
|Gemma|270M|development|0.4, 0.5, 0.6, 0.8, 1, 1.2, 1.5|1.35|0.6|100%|
|Qwen3|Qwen3-1.7B|new|0.5 to 1|0.9|0.5|100%|
|Qwen3|Qwen3-4B|new|0.5, 0.6, 0.7, 0.8, 1|0.8|0.6|100%|
|Gemma|Gemma-3-4B|new|0.5 to 1|0.9|0.5|100%|
|Llama|reverse KL|new|0.6 to 1|1|0.7|100%|
|Llama|Llama-3.2-3B|new|0.7 to 1|1|0.8|98_._0%|



In the resamples for Llama-3.2-3B the two optima are equal in the other 2.0%, and the order never reverses for any drafter. Its tree optimum is 0.8 and 0.9 with equal rounds. 

**Selection rules for the tree’s sharpness.** Both rules use the drafter rows on calibration responses and no tree. With _Cβ_ the mean draft cost _−_ log _qβ_ of the calibration text, _m_ 2 _,β_ its mean square and _H_<sup>¯</sup> _β_ the mean drafter entropy over the same positions, the cross-entropy rule takes the _β_ with the smallest _Cβ_ . The second-order rule takes the _β_ with the largest [log 256 + log _H_<sup>¯</sup> _β_ + _m_ 2 _,β/_ (2 _Cβ_ )] _/Cβ_ , the value of (6) with _B_ = 256. Ties go to the _β_ closer to 1 and then to the smaller one. The entropy is computed exactly from the logits. Table 6 compares the rules on the eight development drafters. We draw ten of the 100 responses 10000 times, choose _β_ on them, and measure the extra total tree rounds of the choice on the other 90 responses against the best replayed _β_ there. The theory fixes the entropy term only for a constant row, and with the mean of log _H_ in place of log _H_<sup>¯</sup> the mean regret rises to 3.10%. A full replay on calibration responses costs a tree at every round. On the same draws with 70 test responses, the second-order rule has mean regret 0.144%, 0.140% and 0.137% with 10, 20 and 30 calibration responses, against 0.193%, 0.112% and 0.081% for a full replay. The rule beats a replay of ten responses and is overtaken by a replay of twenty. 

**Sharpness for new drafters.** The candidate pool has eight drafters with the tokenizer of their target: the reverse-KL and _J_ 5 drafters of Qwen3 and of Llama, Qwen3-1.7B and Qwen3-4B for Qwen3-8B, Llama-3.2-3B-Instruct for Llama3.1-8B-Instruct and Gemma-3-4B for Gemma-3-12B, the last four as released. The 300 held-out prompts outside the development responses are split once with a fixed seed into 100 test responses and a random order of the other 200. The first 

_Table 6._ Regret of the tree’s _β_ chosen from ten calibration responses: extra tree rounds on the other 90 responses against the best replayed _β_ , in percent, mean over 10000 draws. The tree values of _β_ are those replayed before the test of Section 5.3, three fewer for the distilled drafters than in Table 5. 

| family | drafter | β = 1 | fixed 0.8 | cross-entropy | second order | second order, mean log H | replay of ten |
|---|---|---|---|---|---|---|---|
|Qwen3|original|1.26|0.00|0.11|0.00|7.75|0.29|
|Qwen3|forward KL|0.19|0.00|0.19|0.08|0.00|0.15|
|Qwen3|total variation|7.27|0.00|0.00|0.00|0.00|0.00|
|Llama|original|1.83|0.00|1.76|0.62|6.32|0.28|
|Llama|forward KL|0.00|0.71|0.00|0.00|0.71|0.24|
| Llama | total variation | 2.75 | 0.00 | 0.13 | 0.01 | 0.00 | 0.13 |
| Gemma | 1B | 17.08 | 8.11 | 0.73 | 0.40 | 7.30 | 0.38 |
| Gemma | 270M | 13.31 | 4.47 | 0.72 | 0.02 | 2.74 | 0.07 |
||mean|5.46|1.66|0.46|0.14|3.10|0.19|



ten responses of this order are the calibration set, and the first 30 give a second set of predictions not used here. On the calibration responses we computed every rule’s _β_ and wrote all choices into a file before any tempered tree was replayed on these drafters. Older stored statistics of the reverse-KL and _J_ 5 drafters of Qwen3 at several values of _β_ were not opened before that point. The two tree rules choose the same _β_ for six of the eight drafters. Tree replays were planned for the two drafters with different choices, Llama reverse KL and Llama-3.2-3B, with a replay of the full grid on the calibration responses as a further reference. This reference chose a _β_ inside the replayed set for both. The cross comparison of Table 8 on the three larger Qwen3 and Gemma drafters was chosen after the chain results were seen, and the other three candidates were tested on chains only. On Gemma-3-4B the selected 0.6 needs 2.1% more target calls than 0.5, and no lower value was replayed. On Llama-3.2-3B the tree saves 0.5% against the chain choice, and the interval includes zero (Table 8). On the two Llama drafters the two rules are not separated, with the second-order choice ahead by 0.14% [ _−_ 0.56 _,_ 0.84] and 0.00% [ _−_ 0.59 _,_ 0.55] of the tree rounds. Gemma-3-4B was replayed with eager attention. Before its replays the layered trees matched a node-by-node construction at 18 contexts and passed the certificate without a cache at 28 pairs of context and _β_ . Its test contexts are at most 517 tokens long, below its sliding window of 1024. 

_Table 7._ Chains on the 100 test responses for the eight new drafters. Choice: _β_ chosen from ten calibration responses by the expected rounds of the chain. For every drafter it equals the choice by single-token acceptance and the best grid _β_ on the test responses. Saved: fewer rounds at the choice than at the fixed setting _β_ = 1.2 and than at _β_ = 1, with 95% intervals from 20000 resamples of prompts. Predicted: saving against _β_ = 1 on the calibration responses. 

| family | drafter | choice | saved vs 1.2 | saved vs 1 | predicted vs 1 |
|---|---|---|---|---|---|
|Qwen3|reverse KL|1|0_._37% [0_._10_,_0_._63]|–|0_._00%|
|Qwen3|_J_5|1.1|0_._16% [0_._04_,_0_._28]|0_._03% [_−_0_._10_,_0_._16]|0_._22%|
|Qwen3|Qwen3-1.7B|0.9|0_._92% [0_._50_,_1_._34]|0_._17% [0_._00_,_0_._33]|0_._35%|
|Qwen3|Qwen3-4B|0.8|2_._34% [1_._70_,_2_._97]|0_._81% [0_._47_,_1_._16]|1_._24%|
|Llama|reverse KL|1|2_._11% [1_._58_,_2_._68]|–|0_._00%|
|Llama|_J_5|1|1_._44% [0_._88_,_2_._06]|–|0_._00%|
|Llama|Llama-3.2-3B|1|1_._30% [0_._82_,_1_._88]|–|0_._00%|
|Gemma|Gemma-3-4B|0.9|1_._35% [1_._04_,_1_._68]|0_._31% [0_._18_,_0_._45]|0_._38%|



**Reusing a calibration.** The test of Section 5.4 uses the original Qwen3-0.6B and Llama-3.2-1B drafters at _T_ = 1 and the grid _{_ 0.5 _,_ 0.6 _,_ 0.7 _,_ 0.8 _,_ 0.9 _,_ 1 _,_ 1.1 _,_ 1.2 _,_ 1.35 _,_ 1.5 _,_ 1.75 _}_ for every protocol. It uses three disjoint sets of responses with the same prompts in both families: the 100 development responses, 30 calibration responses and the 100 test responses of Section 5.3. The eight-node tree uses the same construction and tie order as the 256-node tree, and at eight nodes the layered construction matched the node-by-node construction at 8 contexts and three values of _β_ per drafter. A development check on the development responses came first. There the tree value 0.8 needs 0.00% and 0.02% more target calls on eight-node trees than the best _β_ , and 12.6% and 9.3% more on chains than the chain’s best _β_ , for Qwen3 and Llama. On the calibration responses we replayed both trees and scored the chain over the full grid, and chose four values per family with ties going to the _β_ closer to 1 and then to the smaller one (Table 9). The choices and the criteria were written to a file at 17:03 UTC on 29 November 2026, before any test response was replayed, with md5 checksum cbcec0ce3cf9b087d3c7952bd5b3434b. Earlier 256-node replays of the test responses existed for Qwen3 at _β_ = 0.8, 1 and 1.5 and for Llama at _β_ = 1, and their values were not read before that point. 

_Table 8._ Cross comparison on the 100 test responses. Fewer rounds at the first _β_ than at the second, in percent, with 95% intervals from 20000 resamples of prompts. For the two Llama drafters both tree rules are shown. A dash marks a comparison that is the same as another one in its row. 

| drafter | chain β | tree β | tree at tree β vs chain β | tree at tree β vs β = 0.8 | tree at tree β vs β = 1 | chain at chain β vs tree β |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 0.9 | 0.6 | 9.41 [8.29, 10.50] | 6.18 [5.06, 7.31] | 12.34 [11.15, 13.51] | 3.83 [2.98, 4.72] |
| Qwen3-4B | 0.8 | 0.6 | 4.05 [2.59, 5.48] | – | 10.37 [8.56, 12.08] | 3.33 [2.70, 3.96] |
| Gemma-3-4B | 0.9 | 0.6 | 10.43 [9.01, 11.92] | 7.23 [6.08, 8.49] | 13.81 [12.31, 15.41] | 3.94 [2.94, 4.90] |
| Llama reverse KL | 1 | 0.7 | 3.67 [2.56, 4.86] | 0.14 [−0.55, 0.84] | – | 9.06 [7.60, 10.52] |
| | 1 | 0.8 | 3.53 [2.59, 4.59] | – | – | 2.62 [1.95, 3.29] |
| Llama-3.2-3B | 1 | 0.8 | 0.51 [−0.26, 1.27] | – | – | 5.86 [4.88, 6.86] |
| | 1 | 0.9 | 0.51 [−0.07, 1.13] | 0.00 [−0.55, 0.58] | – | 1.41 [1.08, 1.76] |






_Figure 9._ **Sharpness chosen from ten responses, tested on** 100 **held-out responses.** Target calls saved by each protocol’s own _β_ over the other protocol’s _β_ , with 95% intervals from 20000 resamples of prompts. The labels give the tree and chain _β_ . For the two Llama drafters the tree’s _β_ is the choice of the second-order rule. 

The chain uses the teacher-forced log _qβ_ stored with the eight-node replays. On the development responses these values agree with the float32 rows of Section 5.2 within 1.1 _×_ 10<sup>_−_4</sup> , and the expected target calls agree within a relative 10<sup>_−_7</sup> . Intervals come from 20000 resamples of prompts shared by both families, all values of _β_ and all three settings. For the eight-node tree the best grid point is chosen again in every resample, so the upper bound includes the selection of the best _β_ . Table 10 and Figure 10 give the test curves. On eight-node trees the large tree’s _β_ needs 0.26% and 0.00% more target calls than the best _β_ , with one-sided 95% upper bounds 0.68% and 0.30%. On chains it needs 6.51% [5.49 _,_ 7.57] and 3.36% [2.83 _,_ 3.87] more than _β_ chain, and 4.94% [4.30 _,_ 5.58] on average. Against the shared _βS_ , separate values of _β_ for the two trees save _−_ 0.31% [ _−_ 0.52 _, −_ 0.09] on Qwen3 and 0.16% [ _−_ 0.07 _,_ 0.39] on Llama, _−_ 0.07% [ _−_ 0.23 _,_ 0.09] on average. Neither family has both _R_ 8( _β_ 8) _< R_ 8( _β_ 256) and _R_ 256( _β_ 256) _< R_ 256( _β_ 8) on the test responses. In every replayed response of this test the tokens of the rounds add up to the response length, and their draft costs add up to the teacher-forced cost within a relative 4 _×_ 10<sup>_−_5</sup> . 

_Table 9._ Values of _β_ chosen on the 30 calibration responses by the total target calls of the 256-node tree ( _β_ 256), the sampled chain of eight ( _β_ chain), the eight-node tree ( _β_ 8) and the sum of both trees ( _βS_ ). For Qwen3 the 256-node tree ties at 0.8 and 0.9, and the tie rule picks 0.9. 

| drafter | β256 | βchain | β8 | βS |
|---|---|---|---|---|
|Qwen3-0.6B|0.9|1.5|0.8|0.8|
|Llama-3.2-1B|0.9|1.1|0.8|0.8|



**One shared sharpness.** This post hoc comparison asks how much separate values of _β_ for the two protocols save over one _β_ shared by both. For each drafter with tree replays we take the chain at its best _β_ , the tree at its best replayed _β_ , and the shared _β_ that minimizes the sum of chain and tree target calls among the values of _β_ scored for both protocols. The development drafters use the development responses and the new drafters the test responses. Every choice is made on the scored responses, so the savings favor the separate choice. Table 11 lists the result. On the three larger Qwen3 and Gemma drafters the tree at its best _β_ saves 2.0% to 5.4% against the shared _β_ and 10.4% to 15.6% against the untempered drafter. 

_Table 10._ Total target calls on the 100 test responses: eight-node trees ( _R_ 8), sampled chains of eight ( _C_ 8, expected calls) and 256-node trees ( _R_ 256) at the replayed values of _β_ . The 256-node values at 1 and 1.5 for Qwen3 and at 1 for Llama come from the earlier replays and were read after the choices were fixed. 

| β | Qwen3-0.6B R8 | C8 | R256 | Llama-3.2-1B R8 | C8 | R256 |
|---|---|---|---|---|---|---|
|0.5|5951|9944.9|–|6769|11968.2|–|
| 0.6 | 5562 | 7690.7 | – | 6134 | 7717.2 | – |
|0.7|5460|6718.6|–|5920|6011.2|–|
| 0.8 | 5428 | 6232.1 | 2435 | 5867 | 5299.3 | 2801 |
|0.9|5442|5964.6|2459|5865|4987.5|2787|
|1|5476|5808.6|2496|5892|4860.8|2819|
|1.1|5522|5714.0|–|5921|4825.5|–|
|1.2|5557|5657.3|–|5961|4840.4|–|
|1.35|5603|5614.8|–|6015|4905.1|–|
|1.5|5666|5599.9|2802|6050|4987.5|–|
| 1.75 | 5732 | 5601.8 | – | 6103 | 5131.7 | – |



_Table 11._ Separate against shared _β_ , post hoc. Chain and tree: best _β_ of each protocol. Shared: _β_ with the fewest chain plus tree target calls among the values scored for both. Saved: fewer target calls at the separate values than at the shared one, for the chain, the tree and their sum. 

| family | drafter | chain | tree | shared | saved, chain | saved, tree | saved, sum |
|---|---|---|---|---|---|---|---|
|Qwen3|original|1.75|0.8|1.2|1_._42%|5_._60%|2_._76%|
|Qwen3|forward KL|1.5|0.8|1.2|0_._96%|3_._65%|1_._81%|
|Qwen3|total variation|1.1|0.6|0.8|2_._25%|2_._24%|2_._25%|
|Llama|original|1.1|0.8|1|0_._61%|1_._80%|1_._05%|
|Llama|forward KL|1.2|1|1.2|0_._00%|2_._35%|0_._87%|
|Llama|total variation|1|0.8|1|0_._00%|2_._67%|1_._00%|
|Gemma|1B|1|0.5|0.8|0_._70%|7_._50%|2_._97%|
|Gemma|270M|1.35|0.6|0.8|3_._93%|4_._28%|4_._04%|
|Qwen3|Qwen3-1.7B|0.9|0.5|0.7|1_._20%|3_._58%|1_._93%|
|Qwen3|Qwen3-4B|0.8|0.6|0.7|0_._72%|1_._95%|1_._08%|
| Gemma | Gemma-3-4B | 0.9 | 0.5 | 0.7 | 1.07% | 5.43% | 2.46% |
|Llama|Llama-3.2-3B|1|0.9|1|0_._00%|0_._51%|0_._19%|
|Llama|reverse KL|1|0.7|0.9|0_._23%|1_._71%|0_._78%|



**Reuse at decoding temperature 0.6.** The test of Section 5.4 was repeated at _T_ = 0.6 with the same drafters, grid, prompts, criteria and statistics. The target row and the drafter row are both taken at _T_ = 0.6 and _qβ ∝ qT_<sup>_β_, so</sup><sup>_β_= 1 is the</sup> untempered drafter at the target’s temperature. The targets sampled new responses to the same 400 held-out prompts with the script, chat template, length limit, precision and seed of the responses at _T_ = 1, and only the temperature changed. The mean response length is 258.5 tokens for Qwen3 and 242.4 for Llama, against 259.0 and 248.8 at _T_ = 1. These runs used a second machine with the same GPU type and the same PyTorch 2.8.0 and Transformers 5.23.0, with the four public models downloaded again. At _T_ = 1 the new targets reproduce the stored log-probabilities of three responses per family exactly, and replays of four stored tree configurations on two responses each reproduce the stored rounds and draft costs exactly. At _T_ = 0.6 the layered trees matched the node-by-node construction at _B_ = 8 and _B_ = 256 at four contexts and three values of _β_ per drafter. 

The choices on the 30 calibration responses (Table 12) were written to a file at 06:36 UTC on 30 November 2026, before any test response was replayed at _T_ = 0.6, with md5 checksum f5400cf5cafc72288c6253cb8c278cb0. On the test responses the 256-node tree was replayed at the distinct values among _β_ 8, _β_ 256, _βS_ , _β_ chain and 1. Table 13 and Figure 10 give the test curves, Table 14 the comparisons, and Table 15 sets them beside the results at _T_ = 1. For Qwen3 both trees choose 0.5, the lowest value of the grid, on the calibration responses, and the eight-node tree is also best at 0.5 on the test responses. The best tree sharpness of Qwen3 at _T_ = 0.6 may therefore lie below the grid. In every replayed response the tokens of the rounds add up to the response length, and their draft costs add up to the teacher-forced cost within a relative 10<sup>_−_4</sup> . Every acceptance probability rebuilt from a fresh drafter pass and the stored log _pT_ lies in [0 _,_ 1] and equals the one used by the chain computation. 

_Table 12._ Total target calls on the 30 calibration responses at _T_ = 0.6, with the chosen values. Qwen3: _β_ 256 = _β_ 8 = _βS_ = 0.5 and _β_ chain = 1.5. Llama: _β_ 256 = _β_ 8 = _βS_ = 0.6 and _β_ chain = 1.1. 

| β | Qwen3-0.6B R256 | R8 | C8 | Llama-3.2-1B R256 | R8 | C8 |
|---|---|---|---|---|---|---|
|0.5|957|2052|2586.1|682|1608|1834.1|
|0.6|961|2054|2409.9|662|1604|1677.6|
|0.7|997|2074|2318.0|663|1605|1605.9|
|0.8|1025|2110|2267.2|675|1612|1569.3|
|0.9|1072|2141|2238.1|701|1626|1551.2|
|1|1120|2161|2221.1|717|1639|1542.9|
|1.1|1170|2181|2211.7|749|1644|1540.1|
|1.2|1209|2195|2206.5|773|1645|1541.4|
|1.35|1251|2210|2203.6|802|1652|1547.1|
| 1.5 | 1304 | 2226 | 2203.4 | 840 | 1663 | 1555.4 |
| 1.75 | 1386 | 2244 | 2206.9 | 891 | 1669 | 1568.3 |



_Table 13._ Total target calls on the 100 test responses at _T_ = 0.6. The 256-node tree is replayed at the chosen values and at _β_ = 1.

| β | Qwen3 R8 | C8 | R256 | Llama R8 | C8 | R256 |
|---|---|---|---|---|---|---|
| 0.5 | 5243 | 6455.3 | 2274 | 4612 | 5209.3 | – |
| 0.6 | 5263 | 6047.8 | – | 4622 | 4803.9 | 1806 |
| 0.7 | 5301 | 5832.8 | – | 4626 | 4614.1 | – |
| 0.8 | 5352 | 5710.1 | – | 4643 | 4520.3 | – |
| 0.9 | 5390 | 5638.6 | – | 4651 | 4474.9 | – |
| 1 | 5429 | 5596.6 | 2641 | 4679 | 4456.5 | 1984 |
| 1.1 | 5462 | 5571.1 | – | 4698 | 4453.4 | 2061 |
| 1.2 | 5484 | 5556.3 | – | 4730 | 4457.2 | – |
| 1.35 | 5512 | 5545.4 | – | 4760 | 4469.8 | – |
| 1.5 | 5540 | 5543.8 | 3060 | 4783 | 4486.6 | – |
| 1.75 | 5574 | 5550.2 | – | 4807 | 4518.5 | – |



_Table 14._ Comparisons on the 100 test responses at _T_ = 0.6, in percent of target calls, with 95% intervals from 20000 resamples of prompts shared by both families. The upper bound of the eight-node tree is one-sided and takes the best grid point again in every resample. Averaged over the two families, the chain needs 12.16% [11.18, 13.07] more target calls at β 256 than at β chain.

| comparison | Qwen3-0.6B | Llama-3.2-1B |
|---|---|---|
|eight-node tree at_β_256, extra calls over the best_β_|0_._00|0_._22|
|one-sided95%upper bound|0_._00|0_._70|
| chain at β 256, extra calls over β chain | 16.44 [14.86, 17.93] | 7.87 [7.08, 8.65] |
|separate_β_ for the two trees, saving over_βS_|0_._00|0_._00|
| 256-node tree at β 256, fewer calls than at β chain | 25.69 [24.42, 26.92] | 12.37 [11.01, 13.69] |
| chain at β chain, fewer calls than at β 256 | 14.12 [12.94, 15.20] | 7.30 [6.61, 7.96] |
| 256-node tree at β 256, fewer calls than at β = 1 | 13.90 [12.80, 14.96] | 8.97 [7.57, 10.35] |
| chain at β chain, fewer calls than at β = 1 | 0.94 [0.65, 1.24] | 0.07 [−0.03, 0.17] |



_Table 15._ The reuse test at the two decoding temperatures, on the 100 test responses. Eight-node tree: extra target calls at _β_ 256 over the best _β_ , with the one-sided upper bound. Chain: extra target calls at _β_ 256 over _β_ chain. The last two columns give the fewer target calls of the 256-node tree at _β_ 256 and of the chain at _β_ chain than at _β_ = 1. 

| drafter | T | β256 | βchain | β8 | T/β256 | eight-node tree | chain | tree vs 1 | chain vs 1 |
|---|---|---|---|---|---|---|---|---|---|
|Qwen3-0.6B|1|0.9|1.5|0.8|1.11|0_._26(0_._68)|6_._51|1_._48|3_._59|
| Qwen3-0.6B | 0.6 | 0.5 | 1.5 | 0.5 | 1.20 | 0.00 (0.00) | 16.44 | 13.90 | 0.94 |
|Llama-3.2-1B|1|0.9|1.1|0.8|1.11|0_._00(0_._30)|3_._36|1_._14|0_._73|
|Llama-3.2-1B|0.6|0.6|1.1|0.6|1.00|0_._22(0_._70)|7_._87|8_._97|0_._07|






_Figure 10._ Target calls on the 100 test responses relative to the minimum of each curve, at _T_ = 1 (top) and _T_ = 0.6 (bottom). The 256-node tree is shown at its replayed values of _β_ . The axis is cut at 30%, and Tables 10 and 13 give every value.

**Limitations.** The main replay experiments sample the target at _T_ = 1, and the reuse test of Section 5.4 was repeated at _T_ = 0.6. The sharpness of the thirteen drafters was measured at _T_ = 1 only. Trees are replayed with 256 nodes except in the reuse test. That test adds eight-node trees and covers only the original Qwen3 and Llama drafters. Prompts come from GSM8K and Alpaca. Each distillation objective was trained once per family, so the intervals reflect the sampling of held-out responses and leave out training randomness. Replays count target calls and not wall-clock time. 

**SGLang trees.** These runs measure wall-clock speed and tree shape. They use SGLang 0.5.23 with EAGLE-3 heads trained for SGLang, because the heads used with vLLM have a different format. A tree shape is set by the number of drafting steps, the number of children expanded per step and the number of verified nodes, (3 _,_ 1 _,_ 4), (4 _,_ 4 _,_ 9), (5 _,_ 8 _,_ 17), (6 _,_ 8 _,_ 33) and (7 _,_ 10 _,_ 65) counting the root. Each setting generates 256 tokens per prompt with the end-of-sequence token ignored, on 30 prompts at batch 1 and 64 prompts at batches 8 and 32. The Llama head is available only in float16, so all Llama runs, including autoregressive decoding, use float16. The 64-node trees use a smaller memory pool to fit at batch 32. Heads tempered with _β_ = 0.8 or 1.5 change speed by at most 10% with no consistent sign in 119 of 120 comparisons with the original head. In the remaining one, the 8-node Qwen3 tree at batch 32 and _T_ = 0.6, the original head’s first batch took twice as long as its second. At batch 1 trees of 8 to 64 nodes run within a few percent of each other. 

_Table 16._ SGLang speed relative to autoregressive decoding at the same batch size, original EAGLE-3 heads, _T_ = 0.6. The fastest shape in each column is in bold. 

| shape | nodes | Qwen3 b=1 | b=8 | b=32 | Llama b=1 | b=8 | b=32 |
|---|---|---|---|---|---|---|---|
|chain|3|2.29|1.66|**1.85**|2.27|1.73|**1.64**|
|tree|8|2.77|**1.84**|0.82|2.77|**1.96**|1.16|
|tree|16|2.54|1.76|0.96|2.73|1.73|0.89|
|tree|32|2.73|1.32|0.61|2.98|1.40|0.59|
|tree|64|**2.87**|0.95|0.37|**3.01**|0.96|0.35|
