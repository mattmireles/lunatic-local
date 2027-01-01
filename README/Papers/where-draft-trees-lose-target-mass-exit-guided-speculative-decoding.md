# Where Draft Trees Lose Target Mass: Exit-Guided Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Shijing Hu, Xuancheng Ren, Zhihui Lu, Pan Zhou
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-10-08
> - **Identifier:** arXiv:2610.11750v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2610.11750v1)
> - **Ingest source:** `README/Papers/pdfs/where-draft-trees-lose-target-mass-exit-guided-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2610.11750v1))
> - **Source SHA-256:** `54add4990862a85790181c54920694403fa7473b5baaef7ff3d848a2ad5cf642`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [AdaTree: Serving-Aware Adaptive Tree Construction for Speculative Decoding](./adatree-serving-aware-adaptive-tree-construction-for-speculative-decoding.md) — Charge each extra branch to a fixed proposal and verification budget.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Recurrent Drafter for Fast Speculative Decoding in Large Language Models](./recurrent-drafter-for-fast-speculative-decoding-in-large-language-models.md) — cited in references (arXiv:2403.09919)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (DOI 10.1145/3620666.3651335)

---

# WHERE DRAFT TREES LOSE TARGET MASS: EXIT-GUIDED SPECULATIVE DECODING

**Shijing Hu**<sup>1</sup> **Xuancheng Ren**<sup>1</sup> **Zhihui Lu**<sup>1</sup><sup>_∗_</sup> **Pan Zhou**<sup>2</sup>

<sup>1</sup> Fudan University
<sup>2</sup> Singapore Management University
sjhu24@m.fudan.edu.cn
xcren25@m.fudan.edu.cn
lzh@fudan.edu.cn
panzhou@smu.edu.sg

_∗_ Corresponding author.

## ABSTRACT

Tree-based speculative decoding organizes draft tokens into a bounded tree so that multiple continuations can be verified in one target-model pass. However, the tree is constructed from draft-side scores while its usefulness is ultimately determined by the target model, creating a fundamental draft–target mismatch under a finite tree budget. We study two questions: once a draft tree is fixed, can a better exact verifier accept more draft tokens, and if not, how can target feedback improve the tree itself? We answer both through a target-flow view of the fixed draft tree. We identify a canonical _exit law_ that describes where target continuations leave the tree, and prove that one plus the resulting target coverage is a sharp upper bound on the expected output-block length, including the bonus token, of any exact path verifier. Moreover, every verifier attaining this ceiling must realize the same exit and bonus-token law; representative predraw-and-follow and sequential residual verifiers already attain it. This theory directly yields _Tree Exit Verification_ (TEV), an exact verifier that realizes the canonical law through one exit-node decision and one bonus-token decision, exposing a regular, level-parallel verification procedure. The same exit law also localizes where target probability is missing from the current tree. We use it as node-level feedback to train the drafter on its inference-time draft trees, reallocating finite tree budget toward target-relevant regions. Experiments across dialogue, code, and mathematical reasoning validate the fixed-tree equivalence, show that the _Exit-Guided Draft-Tree Training_ (ExitTrain) improves average output-block length by 13%, and that TEV reduces verifier-stage latency by 15%, yielding 14% end-to-end speedup over DDTree. Together, our results separate the two remaining opportunities in bounded tree speculative decoding: _better draft trees for higher acceptance, and more direct verification for lower latency_ . Code is available at https://github.com/hsj576/TEV.

## 1 INTRODUCTION

Large language models (LLMs) decode autoregressively, requiring an expensive target-model forward pass per token. Speculative decoding reduces this cost by using a lightweight draft model to propose future tokens that the target verifies in parallel (Leviathan et al., 2023; Chen et al., 2023). While early methods draft a single sequence, recent systems organize many draft tokens into a tree, allowing multiple possible continuations to share one target-model verification pass (Miao et al., 2024; Chen et al., 2024; Li et al., 2024b; 2025). Tree speculative decoding can therefore be viewed as three stages: the _drafter_ proposes draft tokens and their scores; the _tree builder_ selects and organizes a limited number of them into a draft tree; and the _verifier_ uses the target model to determine how far generation can safely follow a path in that tree while preserving the target distribution. Existing systems implement verifier differently. DDTree’s predraw-and-follow verifier samples a target token at each tree node and follows a matching drafted child (Ringel & Romano, 2026), whereas EAGLE-style sequential residual verifier tests drafted children sequentially while updating the remaining target probability (Li et al., 2025). DFlash with DDTree provides one concrete realization of this drafter–builder–verifier pipeline (Chen et al., 2026; Ringel & Romano, 2026).

Figure 1: **Target-flow view of tree speculative decoding.** Blue denotes selected draft prefixes, gray dashed branches omitted candidates, red target-probability flow, and green reallocated tree budget. **(a)** Under a finite budget, draft-score-based tree construction can miss target-important branches, causing target mass to exit the tree. **(b)** On a fixed tree, prior exact verifiers realize the same optimal acceptance law through node-wise draws or tests, whereas TEV realizes it by direct exit-node sampling followed by bonus-token sampling. **(c)** Exit-guided training reallocates budget toward high-exit boundaries, improving target-mass coverage and output-block length.

Under a fixed tree budget, the draft tree determines which future prefixes can be verified in a single target forward pass. Among exponentially many possible prefixes, only a small number can appear in the tree. Since the tree must be built _before_ the target model evaluates it, practical builders rely on draft-model scores (e.g., confidence) to decide which branches to keep (Li et al., 2024b; 2025; Ringel & Romano, 2026). Yet the usefulness of those branches is ultimately determined by the target model. When the draft and target prefer different continuations, limited tree budget may be spent on branches that look promising to the drafter but are rarely followed by the target, while target-likely branches remain insufficiently expanded in the tree. Fig. 1(a) illustrates this draft–target tree-allocation gap. Although we use DDTree as our main instantiation, the same mismatch arises whenever draft-side information is used to construct a bounded draft tree before target verification.

This mismatch raises two fundamental questions. _First_ , once a draft tree is fixed, how much freedom remains in exact verification? Recent work like HSD (Zhou et al., 2026) shows that improved verification can increase acceptance for a sampled draft chain. So can another exact verifier similarly accept more tokens from the _same tree_ , or have existing exact verifiers already reached the tree’s maximum achievable acceptance, leaving only execution efficiency to optimize? _Second_ , if existing verifiers already saturate the fixed-tree ceiling, how can target-model feedback improve future draft trees? Can we identify where target probability leaves the tree and use this signal to allocate the limited tree budget more effectively? These questions reveal two opportunities in tree speculative decoding: how much target probability the tree covers, and how efficiently that support is verified.

**Our approach and contributions.** We answer the both questions through a unified target-flow view of the realized draft tree. First, we develop a verifier-independent theory showing that the maximum expected output-block length on a fixed tree is one plus the target probability mass covered by the selected support. This theory exposes a canonical target-exit law, from which we derive _Tree Exit Verification_ (TEV) as a direct and implementation-friendly realization of optimal fixed-tree verification. Finally, we use the same exit law as node-resolved training feedback to improve target-mass coverage under a finite tree budget, thereby increasing draft acceptance. Fig. 1 summarizes these three contributions.

First, we characterize the acceptance limit of exact path verifiers on a fixed tree: the maximum expected output-block length equals one plus its target-mass coverage, and every verifier attaining this bound induces the same canonical exit-node and bonus-token law. DDTree’s predraw-and-follow (Ringel & Romano, 2026) and EAGLE-style exact sequential residual verification (Li et al., 2025) realize this law and thus have identical accepted-path distributions on the same tree. Once verification is saturated, higher acceptance requires better tree coverage, not a different verifier.

Second, we derive _Tree Exit Verification_ (TEV), an exact, direct realization of this optimal law. Rather than using auxiliary per-node samples or sequential residual decisions, TEV samples an exit node directly and then a bonus token from its target residual (Fig. 1(b)). It preserves the fixed-tree acceptance ceiling while enabling sibling-order-invariant, level-parallel, fixed-shape execution: _statistical saturation does not imply computational saturation_ .

Third, we introduce _Exit-guided Draft-Tree Training_ (ExitTrain) to improve finite-budget tree coverage. ExitTrain evaluates the draft tree with the frozen target under actual tree-parent contexts and uses exit mass to reweight draft likelihoods, guiding budget allocation toward high-impact exit boundaries (Fig. 1(c)). Unlike token- or feature-level alignment (Zhang et al., 2025; Hu et al., 2025; Li et al., 2025), position-wise distillation (Lei et al., 2026), or scalar tree-reward optimization (Hu et al., 2026), this supervision localizes uncovered target mass directly on the draft tree.

Finally, we evaluate ExitTrain + TEV across dialogue, code, and mathematical reasoning benchmarks and multiple target-model families, against DFlash (Chen et al., 2026), DDTree (Ringel & Romano, 2026), and Draft-OPD (Lei et al., 2026). Relative to DDTree with the same tree builder and budget, our system improves average output-block length (including the bonus token) by up to **13%** and decode throughput by up to **14%** . Separately, replacing predraw verification with TEV reduces verifier-stage latency by **15%** without changing saturated expected output-block length on a fixed tree. These results support two complementary gains: _better trees for higher acceptance and direct verification for lower latency_ .

## 2 BACKGROUND AND FIXED-TREE SETUP

**Tree speculative decoding.** A _drafter_ proposes candidates, a budget- _B builder_ selects a prefix-closed tree, and one target pass lets a _verifier_ return an accepted path plus a bonus token. Systems combine multi-head, feature-autoregressive, recurrent, or block-diffusion drafting with parallel tree verification (Cai et al., 2024; Li et al., 2024a; Cheng et al., 2024; Chen et al., 2026; Miao et al., 2024; Chen et al., 2024; Li et al., 2024b; 2025; Svirschevski et al., 2024). Builders optimize this support using draft-side expected acceptance (OPT-Tree), block-diffusion marginals (DDTree), or autoregressive correction (DARTree) (Wang et al., 2025; Ringel & Romano, 2026; Li et al., 2026). We instantiate DFlash with DDTree’s cumulative-score best-first builder (Chen et al., 2026; Ringel & Romano, 2026). These construction methods improve which tree is built, whereas our theory asks what any non-anticipating exact verifier can achieve once a prefix tree has been realized.

Figure 2: **Visualization of a fixed-tree.**

**Two representative exact verifiers.** DDTree’s _predraw-and-follow_ independently samples one target token at each node (Ringel & Romano, 2026). Starting at the root, it follows a matching drafted child; otherwise, it stops and returns the sample as the bonus token. EAGLE-style _exact sequential residual verification_ instead tests children in order (Li et al., 2025). After each rejection, it removes that child’s target mass and renormalizes the residual, following the first accepted child or sampling a bonus token if all are rejected. Sec. 3 shows that despite these different computations, both attain the same optimal law on a fixed tree. HSD (Zhou et al., 2026) instead verifies a sampled draft chain.

**Related draft-model training.** Prior work aligns drafters through on-policy or online distillation (Zhou et al., 2024; Liu et al., 2024), feature-, token-, or multistep objectives (Zhang et al., 2025; Hu et al., 2025; Li et al., 2025), tree rewards (Hu et al., 2026), replayed trajectories (Lei et al., 2026), or acceptable-path modeling (Zou et al., 2026). Closest to ours, GTO optimizes a scalar tree reward (Hu et al., 2026), Learning to Draft learns throughput-driven depth and verification-size policies (Zhang et al., 2026), and VAT reweights simulated first-rejection positions (Gu et al., 2026). ExitTrain instead derives normalized node-level supervision from the canonical exit law of each realized finite tree, directly reallocating a fixed tree budget toward uncovered target mass.

## 3 THE CANONICAL EXIT LAW AND THE FIXED-TREE CEILING

We condition on a decoding context and a realized draft tree. By following target probability through this fixed tree, we characterize both the largest expected output-block length any exact verifier can achieve and the unique law attained at that ceiling.

**Fixed-tree setup.** Let _X_ be the token vocabulary and let _p_ ( _· | c_ ) denote the target continuation law given context _c_ . A drafter and budget- _B_ builder produce a finite, rooted, prefix-closed tree _T_ = ( _V, E, r_ ) (Fig. 2), where _V_ is the node set, _E_ is the directed edge set, and _r_ is the root. Set _π_ ( _r_ ) = _ϵ_ , the empty sequence. Let _X_<sup>_∗_</sup> denote the set of finite token sequences. Each node _v_ represents a speculative continuation prefix _π_ ( _v_ ) _∈X_<sup>_∗_</sup> ; for _v̸_ = _r_ , let pa( _v_ ), _xv_ , d( _v_ ) = _|π_ ( _v_ ) _|_ , and Ch( _v_ ) denote its parent, incoming token, depth, and children, so that _π_ ( _v_ ) = _π_ (pa( _v_ )) _∥ xv_ . Here _∥_ denotes sequence–token concatenation, _α ⪯ β_ means that sequence _α_ is a prefix of _β_ , and 1[ _·_ ] denotes an indicator. Sibling tokens are distinct. Set _P_ ( _r_ ) = 1; one target-model tree forward pass gives

$$
p_v(a) := p(a \mid c, \pi(v)), \quad a \in X, \tag{1}
$$

$$
P(v) := P(\mathrm{pa}(v)) p_{\mathrm{pa}(v)}(x_v) = p(\pi(v) \mid c), \tag{2}
$$

where _P_ ( _v_ ) is the target prefix probability. A verifier returns a path ending at _V_ and a bonus token _Y_ . Let _D_ := d( _V_ ) be the number of accepted draft tokens, and let _O_ := _π_ ( _V_ ) _∥ Y_ and _L_ := _|O|_ = _D_ + 1 be the output block and its length, including the bonus token. Let _U_ denote auxiliary control randomness used, for example, by randomized early-stopping decisions and available before target tokens are revealed; randomness represented by the coupled target continuation _Z_ is not included in _U_ . We call the verifier an _exact path verifier_ if there exists a coupling with a target continuation _Z_ = ( _Z_ 1 _, Z_ 2 _, . . ._ ) such that

$$
Z \mid (c, T, U) \sim p(\cdot \mid c), \quad O = Z_{1:L} \text{ a.s.}, \tag{3}
$$

and _L_ is a stopping time with respect to _Ht_ := _σ_ ( _T , U, Z_ 1 _, . . . , Zt_ ). Thus, the realized tree and independent control randomness are available at time zero, but neither may encode future target tokens. The target-prefix identity in Eq. (3) is sufficient for the fixed-tree ceiling and equality characterization below; the stopping-time condition ensures that variable-length blocks compose safely across decoding rounds. Appendix A.1 formalizes random construction and round-wise composition.

### 3.1 TARGET FLOW AND THE CANONICAL EXIT LAW

We first describe how the target model interacts with a _fixed_ draft tree, without referring to any particular verifier. Consider a continuation _Z ∼ p_ ( _· | c_ ) from the target model. Starting from the root, _Z_ follows matching drafted children for as long as its next token is represented in the tree. When the required next token is absent—or when a leaf is reached—the continuation leaves the draft tree. We call its deepest matched node the _exit node_ , denoted by _V_<sup>_⋆_</sup> ( _Z_ ) and illustrated in Fig. 2. Intuitively, the exit node marks _where the draft tree stops covering a target continuation_ .

For a node _v_ , let

$$
A(v) := \{x_u : u \in \mathrm{Ch}(v)\}, \quad \rho(v) := 1 - \sum_{u \in \mathrm{Ch}(v)} p_v(x_u), \quad w(v) := P(v)\rho(v). \tag{4}
$$

Here, _A_ ( _v_ ) contains the draft tokens available after _v_ . _P_ ( _v_ ) is the probability that the target continuation reaches _v_ . Conditioned on reaching _v_ , the _local exit probability ρ_ ( _v_ ) is the fraction of target next-token probability not covered by its drafted children. So _w_ ( _v_ ) is the overall probability that the target reaches _v_ and exits the draft tree there. For a leaf, no drafted child is available, so _ρ_ ( _v_ ) = 1.

**Lemma 1** (Canonical exit law) **.** _The target-induced exit node satisfies_

$$
\Pr(V^\star(Z) = v \mid c, T) = w(v), \quad \sum_{v \in V} w(v) = 1. \tag{5}
$$

The first identity in Lemma 1 says that _w_ ( _v_ ) is exactly the probability that a target continuation remains inside the draft tree up to _v_ and leaves there. The second follows because every target continuation has exactly one exit node in a finite tree. Thus, _{w_ ( _v_ ) _}v∈V_ is a normalized distribution over where the target leaves the draft tree, which we call the _canonical exit law_ . Importantly, this law is determined only by the target model and the fixed draft tree—not by a verifier. See the complete proof and probability-conservation argument in Appendix A.2.

### 3.2 FROM THE EXIT LAW TO THE FIXED-TREE ACCEPTANCE CEILING

Let _D_ A and _L_ A = _D_ A + 1 denote, respectively, the accepted draft-token count and output-block length of an exact path verifier A. Accepting node _u_ requires the target continuation to contain prefix _π_ ( _u_ ), so its acceptance probability is at most _P_ ( _u_ ). Summing these node-wise limits motivates

$$
C_p(T) := \sum_{u \in V \setminus \{r\}} P(u) = \sum_{v \in V} w(v) d(v), \tag{6}
$$

which we call the _target coverage_ of the draft tree.

The first form sums the target probability of every represented non-root prefix. The second, which follows from the exit law, identifies the same quantity as the expected exit depth, i.e., the expected number of accepted draft tokens. Because every round also emits one bonus token, the corresponding expected output-block length at saturation is 1 + _Cp_ ( _T_ ).

For _ρ_ ( _v_ ) _>_ 0, define the residual target distribution

$$
p^{\mathrm{res}}_v(a) := p_v(a)\,\mathbf{1}[a \notin A(v)] / \rho(v), \tag{7}
$$

which removes drafted-child tokens and renormalizes; at a leaf, _p_<sup>res</sup> _v_ = _pv_ . We call a verifier _saturated_ when E[ _D | c, T_ ] = _Cp_ ( _T_ ), equivalently when E[ _L | c, T_ ] = 1 + _Cp_ ( _T_ ). The following theorem gives this sharp ceiling and the unique output law at equality; Appendix A.3 provides the proof.

**Theorem 1** (Fixed-tree ceiling and canonical saturation) **.** _For any exact path verifier_ A _and any non-root node u,_

$$
\Pr\nolimits_A(u \text{ is accepted} \mid c, T) \le P(u). \tag{8}
$$

_Consequently,_

$$
\mathbb{E}[D_A \mid c, T] \le C_p(T), \quad \mathbb{E}[L_A \mid c, T] \le 1 + C_p(T). \tag{9}
$$

_If either length bound is tight, every node-wise bound is tight and, for every v with w_ ( _v_ ) _>_ 0 _,_ 

$$
\Pr\nolimits_A(V = v \mid c, T) = w(v), \quad Y \mid (V = v, c, T) \sim p^{\mathrm{res}}_v. \tag{10}
$$

_Hence, all saturated exact path verifiers induce the same accepted-path and bonus-token law._

The theorem has two implications. First, _Cp_ ( _T_ ) is the maximum expected number of accepted draft tokens, and 1 + _Cp_ ( _T_ ) is the maximum expected output-block length reported by our experimental metric: no exact verifier can recover a drafted token absent from the tree. Second, saturation makes every node-wise bound tight, forcing the exit law _w_ and residual bonus-token law _p_<sup>res</sup> _v_. Saturated verifiers may therefore differ computationally but not in their accepted-path distribution. The representative verifiers in Sec. 2 attain this ceiling (Appendix A.4).

**Corollary 1** (Representative verifiers are saturated) **.** _Predraw-and-follow in DDTree (Ringel & Romano, 2026) and exact sequential residual verification in EAGLE-style tree decoding (Li et al., 2025) both attain the fixed-tree ceiling. Therefore, on the same draft tree and target distributions, they share the canonical exit law, accepted-path distribution, expected accepted draft-token count, and expected output-block length._

Whenever node _v_ is reached, both representative verifiers follow each drafted child _u_ with probability _pv_ ( _xu_ ) and exit with the remaining probability _ρ_ ( _v_ ). They therefore realize the same canonical law despite different internal computations.

### 3.3 WHAT REMAINS AFTER FIXED-TREE SATURATION

The fixed-tree result leaves two opportunities. The same law can be executed more efficiently, motivating TEV in Sec. 4: _statistical saturation does not imply computational saturation_ . Higher output-block length, however, requires increasing _Cp_ ( _T_ ) itself. A large _w_ ( _v_ ) localizes target mass that reaches _v_ but leaves the current tree, motivating the training method in Sec. 5. This result complements HSD (Zhou et al., 2026), which exploits target-to-draft ratios while verifying a random sampled chain rather than conditioning on a realized tree (Appendix A.5).

## 4 TEV: DIRECT VERIFICATION FROM THE CANONICAL EXIT LAW

Sec. 3 resolves the statistical question: saturated exact verifiers share the same canonical exit law and output-block length on a fixed tree. The remaining freedom is computational— _how can this common law be realized efficiently?_ Existing verifiers recover it through per-node draws or sequential child decisions. Tree Exit Verification (TEV) instead realizes it directly.

Theorem 1 specifies the required output: exit at _v_ with probability _w_ ( _v_ ) and then draw the bonus token from _p_<sup>res</sup> _v_. TEV therefore computes the exit distribution, draws one exit node, and samples one residual bonus token. Algorithm 1 in Appendix B gives the complete procedure after the shared target-model tree forward pass produces _{pv}_ . The drafter need not be queried again: it has already determined what appears in the realized tree, while the target distributions determine how probability flows through that support.

Because Algorithm 1 implements the canonical law, its correctness follows from Sec. 3.2; Appendix B.1 gives the proof.

**Corollary 2** (TEV is exact and saturated) **.** _For any context and realized prefix-closed draft tree,_ TEV _is an exact path verifier and attains the fixed-tree ceiling. In particular, we have_

$$
\Pr\nolimits_{\mathrm{TEV}}(u \text{ is accepted} \mid c, T) = P(u) \quad (\forall u \in V \setminus \{r\}), \qquad \mathbb{E}[L_{\mathrm{TEV}} \mid c, T] = 1 + C_p(T). \tag{11}
$$

By Lemma 1, a target continuation exits according to _w_ and produces its next token according to _p_<sup>res</sup> _v_. TEV reproduces these distributions; node _u_ is accepted exactly when the sampled exit lies in its subtree, whose total exit mass is _P_ ( _u_ ).

**Efficiency** . TEV shares the accepted-path law of predraw and sequential residual verification, but removes their per-node samples or data-dependent child tests. It uses node-local reductions, depthwise propagation, and one exit-node and bonus-token draw, yielding a sibling-order-invariant, fixed-shape, level-parallel procedure. Sec. 6.2 evaluates this latency benefit separately from output-block length.

## 5 EXITTRAIN: EXIT-GUIDED DRAFT-TREE TRAINING

Sec. 4 addresses the remaining computational freedom: TEV changes how the canonical law is executed, not the fixed-tree acceptance ceiling. We now turn to the second question from Sec. 1: _how can target feedback build a better draft tree?_ Theorem 1 provides the key: once verification is saturated, higher output-block length requires greater target coverage, and the exit law reveals where that coverage is missing.

Let _H_ be the maximum draft depth. For an expandable node _v_ with d( _v_ ) _< H_ and a missing child token _a ∈A/_ ( _v_ ), write _T ⊕_ ( _v, a_ ) for the tree obtained by adding child ( _v, a_ ). Then

$$
C_p(T \oplus (v, a)) - C_p(T) = P(v)p_v(a), \tag{12}
$$

$$
\sum_{a \notin A(v)} P(v)p_v(a) = P(v)\rho(v) = w(v). \tag{13}
$$

Hence, for an expandable node _v_ , _w_ ( _v_ ) measures the total one-step target coverage currently missing below _v_ . A large _w_ ( _v_ ) means that the target frequently reaches this prefix but substantial next-token probability is not represented by its drafted children. These are precisely the regions where allocating more tree capacity can keep target continuations inside the tree for longer. This expansion interpretation does not apply to a hard-horizon leaf. If _H_ is the maximum draft depth and d( _v_ ) = _H_ , then _ρ_ ( _v_ ) = 1 and _w_ ( _v_ ) = _P_ ( _v_ ); weighting its incoming token rewards a path that already carries target mass to the full horizon rather than missing one-step coverage.

This observation directly suggests our training strategy. Let _qθ_ be the current drafter with parameters _θ_ . For each training context _c_ , _qθ_ and the same tree builder used at inference construct a bounded tree _T_ &#x302; _θ_ ( _c_ ). We keep its structure fixed within the update, evaluate every node with the frozen target model under its actual tree-parent context, and compute the exit probabilities _w_ ( _v_ ). Training therefore receives node-level feedback about where the _current inference-time draft tree_ fails to cover target probability, rather than supervision from only a single draft path.

For a minibatch _B_ of contexts _{ci}i∈B_ , let _T_<sup>_&#x302;_</sup> _i_ = ( _V_<sup>_&#x302;_</sup> _i, E_<sup>_&#x302;_</sup> _i, r_ ) be the realized tree for example _i_ , let _wi_ ( _v_ ) be its detached target-derived exit weight, and let _qθ,d_ ( _· | ci_ ) be DFlash’s position-wise marginal distribution at future draft position _d_ . We reweight the likelihood of the incoming token at each non-root node:

$$
L_{\mathrm{exit}}(\theta) := -\frac{\sum_{i \in B} \sum_{v \in \hat{V}_i \setminus \{r\}} w_i(v) \log q_{\theta, d(v)}(x_v \mid c_i)}{\sum_{i \in B} (|\hat{V}_i| - 1)}. \tag{14}
$$

Consequently, nodes at the same depth share the same draft row even when they have different tree-parent prefixes; in contrast, _pv_ is evaluated under the actual prefix ( _ci, π_ ( _v_ )). All target-derived quantities and the realized tree structure are detached; gradients flow only through the drafter.

Why reinforce the position-wise marginal probability of the incoming draft token of an exit node? In DDTree, a prefix is ranked by cumulative draft scores along its path. Increasing the marginal probability assigned to _xv_ at position d( _v_ ) therefore raises the future priority of _v_ and its descendants, making the builder more likely to retain and further expand that region. Weighting this update by _w_ ( _v_ ) directs future tree budget toward prefixes that the target frequently reaches but the current tree insufficiently expands. Because the top- _B_ builder is discrete, this is a _tree-allocation surrogate_ , not the exact gradient of target coverage; its role is to improve _where_ the bounded tree spends its nodes.

Finally, let _L_ tok denote the standard dense token-prediction loss and let _λ_ exit _≥_ 0 control the exit-guided term. We optimize

$$
L(\theta) = L_{\mathrm{tok}}(\theta) + \lambda_{\mathrm{exit}} L_{\mathrm{exit}}(\theta). \tag{15}
$$

The two terms are complementary: the dense token loss teaches the drafter _what to predict_ , while the exit-guided loss teaches a bounded tree _where to allocate its capacity_ . Our default loss includes hard-horizon leaves, so _w_ ( _v_ ) has two roles: missing-coverage credit at expandable nodes and successful-deep-reach credit at depth _H_ . The root requires separate treatment: _w_ ( _r_ ) measures target mass missed by every first-position draft token, but _r_ has no incoming draft edge and is omitted from _L_ exit. Consequently, the included exit weights sum to 1 _− w_ ( _r_ ) rather than one, and the root-exit mass receives no direct credit from _L_ exit; coverage of missing first-position tokens is addressed through the dense token objective. In this way, the same canonical exit law serves two distinct roles: TEV uses it to realize fixed-tree verification directly, while exit-guided training uses it to improve the tree itself. Sec. 6.2 studies alternative weights, and Appendix C.2 gives an efficient implementation.

## 6 EXPERIMENTS

**Setup.** We evaluate Qwen3-4B/8B (Yang et al., 2025), LLaMA-3.1-8B (Grattafiori et al., 2024), Gemma-4-12B-IT (Gemma Team, 2026), and Qwen3-Coder-30B-A3B (Yang et al., 2025) on MT-Bench (Zheng et al., 2023), HumanEval (Chen et al., 2021), GSM8K (Cobbe et al., 2021), and MATH-500 (Hendrycks et al., 2021). Drafter training uses open-perfectblend (Xu et al., 2024) prompts and online responses rolled out by each corresponding target model (Appendix D).

**Methods.** DDTree uses the released DFlash drafter, cumulative-score best-first builder, and predraw verifier (Chen et al., 2026; Ringel & Romano, 2026); Draft-OPD replaces only the drafter with its position-wise distilled checkpoint (Lei et al., 2026). **ExitTrain + TEV** denotes the complete system combining our exit-guided drafter with TEV. Appendix D gives full details.

**Metrics.** Because all methods preserve the target distribution, we report speedup over autoregressive decoding ( _SR_ ) and average output-block length per draft–verify cycle ( _τ_ = E[ _L_ ]), including the bonus token, at _T ∈{_ 0 _,_ 1 _}_ .

### 6.1 MAIN RESULTS

Table 1 shows that ExitTrain + TEV achieves the highest _τ_ and _SR_ in every reported setting. The Qwen3-4B/8B comparisons provide the most controlled view because they use the same builder and budget and include both DDTree and Draft-OPD. Across the two model sizes and temperatures, ExitTrain + TEV improves average _τ_ over DDTree by 8.8%–13.8% and average _SR_ by 11.5%–13.8%. It also exceeds Draft-OPD by 4.2%–6.9% in _τ_ and 5.5%–7.3% in _SR_ , showing that the gains persist over both the released and position-wise-distilled drafters under greedy and stochastic decoding.

The improvement also transfers across target-model families. On LLaMA-3.1-8B, ExitTrain + TEV improves average _τ_ by 17.7%/10.4% and _SR_ by 16.1%/10.1% at _T_ =0 _/_ 1. The corresponding _τ_ and _SR_ gains are 5.6%/4.8% and 5.7%/4.8% on Gemma-4-12B-IT, and 5.2%/4.3% and 5.2%/4.5% on Qwen3-Coder-30B-A3B. Thus, the advantage remains positive for dense, instruction-tuned, and MoE targets, although its magnitude varies across model families.

The gains also exhibit meaningful task variation. On Qwen3, GSM8K yields the largest increases in _τ_ : 20.5%–22.4% at _T_ =0 and 16.3%–17.8% at _T_ =1, while HumanEval shows smaller but consistent improvements. More broadly, increases in _τ_ translate consistently into higher _SR_ . Because the builder and budget ( _B_ = 64) are fixed, the additional accepted length cannot come from verifying more candidates; it is the empirical signature of better target-prefix coverage, which raises the saturated output-block length 1 + _Cp_ ( _T_ ).

Table 1: Speedup ratio ( _SR_ ) and average output-block length including the bonus token ( _τ_ ) on MT-Bench, HumanEval, GSM8K, and MATH-500. All tree-based systems share the same builder and tree budget _B_ = 64. ExitTrain + TEV combines our exit-guided drafter with TEV.

| Model | Method | MT-Bench _SR ↑_ | MT-Bench _τ ↑_ | HumanEval _SR ↑_ | HumanEval _τ ↑_ | GSM8K _SR ↑_ | GSM8K _τ ↑_ | MATH-500 _SR ↑_ | MATH-500 _τ ↑_ | Average _SR ↑_ | Average _τ ↑_ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | | | |
| _Temperature = 0_ | | | | | | | | | | | |
| Qwen3-4B | DDTree | 3.81 | 5.41 | 5.71 | 8.13 | 5.65 | 8.48 | 6.83 | 9.16 | 5.50 | 7.80 |
| Qwen3-4B | Draft-OPD | 4.16 | 5.73 | 5.96 | 8.35 | 6.11 | 9.30 | 7.02 | 10.14 | 5.81 | 8.38 |
| Qwen3-4B | **ExitTrain + TEV** | **4.28** | **6.17** | **6.09** | **8.74** | **6.91** | **10.22** | **7.23** | **10.26** | **6.13** | **8.85** |
| Qwen3-8B | DDTree | 3.75 | 5.54 | 5.83 | 8.01 | 5.88 | 8.49 | 6.23 | 9.76 | 5.43 | 7.95 |
| Qwen3-8B | Draft-OPD | 3.90 | 5.92 | 6.02 | 8.46 | 6.27 | 9.33 | 6.84 | 10.17 | 5.76 | 8.47 |
| Qwen3-8B | **ExitTrain + TEV** | **4.22** | **6.12** | **6.15** | **8.73** | **7.20** | **10.39** | **7.15** | **10.69** | **6.18** | **8.98** |
| LLaMA-3.1-8B | DDTree | 3.55 | 5.53 | 4.33 | 6.53 | 3.79 | 5.89 | 3.70 | 5.71 | 3.84 | 5.92 |
| LLaMA-3.1-8B | **ExitTrain + TEV** | **3.69** | **5.82** | **4.72** | **7.24** | **4.75** | **7.48** | **4.70** | **7.34** | **4.46** | **6.97** |
| Gemma-4-12B-IT | DDTree | 4.17 | 5.44 | 4.83 | 5.66 | 4.39 | 5.29 | 4.87 | 5.86 | 4.57 | 5.56 |
| Gemma-4-12B-IT | **ExitTrain + TEV** | **4.35** | **5.57** | **5.09** | **5.92** | **4.70** | **5.66** | **5.17** | **6.33** | **4.83** | **5.87** |
| Qwen3-Coder-30B-A3B | DDTree | 3.70 | 4.87 | 7.57 | 9.95 | 5.26 | 6.81 | 5.61 | 7.38 | 5.53 | 7.25 |
| Qwen3-Coder-30B-A3B | **ExitTrain + TEV** | **3.83** | **5.03** | **7.83** | **10.32** | **5.61** | **7.43** | **6.00** | **7.74** | **5.82** | **7.63** |
| _Temperature = 1_ | | | | | | | | | | | |
| Qwen3-4B | DDTree | 3.44 | 5.04 | 5.22 | 7.53 | 5.48 | 7.85 | 5.65 | 7.88 | 4.95 | 7.08 |
| Qwen3-4B | Draft-OPD | 3.74 | 5.26 | 5.49 | 7.80 | 5.88 | 8.58 | 6.08 | 8.50 | 5.30 | 7.54 |
| Qwen3-4B | **ExitTrain + TEV** | **3.98** | **5.86** | **5.64** | **8.06** | **6.47** | **9.25** | **6.26** | **9.08** | **5.59** | **8.06** |
| Qwen3-8B | DDTree | 3.42 | 5.03 | 4.83 | 7.06 | 5.23 | 7.84 | 5.50 | 8.17 | 4.74 | 7.03 |
| Qwen3-8B | Draft-OPD | 3.51 | 5.21 | 4.95 | 7.29 | 5.79 | 8.57 | 5.66 | 8.28 | 4.98 | 7.34 |
| Qwen3-8B | **ExitTrain + TEV** | **3.74** | **5.40** | **5.11** | **7.47** | **6.35** | **9.12** | **5.96** | **8.59** | **5.29** | **7.65** |
| LLaMA-3.1-8B | DDTree | 2.43 | 3.97 | 3.71 | 5.67 | 3.07 | 4.81 | 2.26 | 3.71 | 2.87 | 4.54 |
| LLaMA-3.1-8B | **ExitTrain + TEV** | **2.52** | **4.08** | **3.84** | **5.93** | **3.67** | **5.77** | **2.63** | **4.25** | **3.16** | **5.01** |
| Gemma-4-12B-IT | DDTree | 3.65 | 4.71 | 4.13 | 5.06 | 4.48 | 5.41 | 4.57 | 5.78 | 4.21 | 5.24 |
| Gemma-4-12B-IT | **ExitTrain + TEV** | **3.83** | **4.83** | **4.39** | **5.28** | **4.70** | **5.83** | **4.74** | **6.02** | **4.41** | **5.49** |
| Qwen3-Coder-30B-A3B | DDTree | 3.48 | 4.53 | 7.26 | 9.61 | 5.22 | 6.75 | 5.43 | 7.13 | 5.35 | 7.01 |
| Qwen3-Coder-30B-A3B | **ExitTrain + TEV** | **3.61** | **4.72** | **7.39** | **9.92** | **5.57** | **7.17** | **5.78** | **7.42** | **5.59** | **7.31** |

**Crossing drafter training and verification.** The crossed evaluation in Appendix D.2 confirms this attribution on Qwen3-4B at _T_ =1. Holding Predraw fixed, exit training raises average _τ_ from 7.08 to 8.05 and _SR_ from 4.95 _×_ to 5.55 _×_ ; with TEV, the corresponding changes are 7.09 to 8.06 and 4.97 _×_ to 5.59 _×_ . In contrast, for a fixed drafter, Predraw and TEV differ by at most 0.03 tokens per benchmark, consistent with equal expected output-block length under Theorem 1; the small empirical discrepancies arise from separate finite-sample decoding runs. TEV nevertheless improves average end-to-end _SR_ by 0.4% with the original drafter and 0.7% with the exit-trained drafter. Together, these results separate the two contributions: ExitTrain supplies most of the acceptance gain by improving the tree, while TEV provides orthogonal execution savings, reducing verifier-decision and cache-commit latency by 12.0%–24.3% across the tested budgets (Appendix D.1).

### 6.2 ABLATION STUDY

**Exit-guided training.** We compare the released DFlash checkpoint with three variants trained under matched initialization, data, and compute: token-only finetuning, prefix-weighted training, and exit-guided training. All use the same builder and _B_ = 64. The prefix-weighted control replaces _w_ ( _v_ ) with _P_ ( _v_ ), rescaled to match the total non-root exit weight while retaining the same loss denominator. The two controls therefore separate the benefit of additional training from the benefit of assigning credit specifically to exit boundaries.

Table 2 first shows that additional training is itself useful: token-only finetuning increases average _τ_ from 7.80/7.08 to 8.36/7.47 at _T_ =0 _/_ 1. Exit-guided training then improves over this matched control by a further 5.9%/7.9% in _τ_ and 6.4%/6.3% in _SR_ , demonstrating that its gain is not explained by additional training on open-perfectblend alone. The _SR_ numbers compare the complete systems; the crossed evaluation in Sec. 6.1 shows that TEV contributes only 0.7% end-to-end with the exit-trained drafter, so the dominant improvement comes from training.

Table 2: Effect of the draft-training objective on Qwen3-4B. All three trained drafters share the initialization, the open-perfectblend mixture, the compute budget, the tree builder, and the budget _B_ = 64

| Draft training objective | MT-Bench _SR ↑_ | MT-Bench _τ ↑_ | HumanEval _SR ↑_ | HumanEval _τ ↑_ | GSM8K _SR ↑_ | GSM8K _τ ↑_ | MATH-500 _SR ↑_ | MATH-500 _τ ↑_ | Average _SR ↑_ | Average _τ ↑_ |
|---|---|---|---|---|---|---|---|---|---|---|
| _Temperature = 0_ | | | | | | | | | | |
| Original DFlash drafter | 3.81 | 5.41 | 5.71 | 8.13 | 5.65 | 8.48 | 6.83 | 9.16 | 5.50 | 7.80 |
| Finetuned DFlash drafter | 3.97 | 5.71 | 5.83 | 8.36 | 6.33 | 9.54 | 6.91 | 9.83 | 5.76 | 8.36 |
| Prefix weight _P_ ( _v_ ) | 4.05 | 5.82 | 5.99 | 8.43 | 6.07 | 9.25 | 6.71 | 9.33 | 5.71 | 8.21 |
| **Exit weight _w_ ( _v_ ) (ours)** | **4.28** | **6.17** | **6.09** | **8.74** | **6.91** | **10.22** | **7.23** | **10.26** | **6.13** | **8.85** |
| _Temperature = 1_ | | | | | | | | | | |
| Original DFlash drafter | 3.44 | 5.04 | 5.22 | 7.53 | 5.48 | 7.85 | 5.65 | 7.88 | 4.95 | 7.08 |
| Finetuned DFlash drafter | 3.58 | 5.20 | 5.43 | 7.63 | 6.18 | 8.58 | 5.86 | 8.46 | 5.26 | 7.47 |
| Prefix weight _P_ ( _v_ ) | 3.69 | 5.45 | 5.48 | 7.88 | 6.26 | 8.85 | 5.99 | 8.68 | 5.35 | 7.72 |
| **Exit weight _w_ ( _v_ ) (ours)** | **3.98** | **5.86** | **5.64** | **8.06** | **6.47** | **9.25** | **6.26** | **9.08** | **5.59** | **8.06** |

The prefix-weighted control tests whether target reachability alone provides sufficient tree supervision. It reaches _τ_ = 8.21 _/_ 7.72, whereas exit weighting reaches 8.85/8.06, improvements of 7.8%/4.4%; the corresponding _SR_ gains are 7.4%/4.5%. Moreover, prefix weighting trails token-only finetuning at _T_ =0, despite using target prefix probabilities. The distinction is that _P_ ( _v_ ) measures how often a node is reached, whereas _w_ ( _v_ ) = _P_ ( _v_ ) _ρ_ ( _v_ ) additionally identifies reached boundaries whose selected children leave substantial target mass uncovered (Eq. (13)). The results therefore support localized exit feedback rather than reachability weighting alone.

**Verifier-stage efficiency.** Appendix D.1 and Table 3 isolate verifier execution by holding the drafter, builder, and realized tree fixed and excluding the shared target-model tree forward pass. TEV reduces verifier-decision and cache-commit latency at every tested budget: 12.9%/12.0% at _B_ = 32, 15.2%/14.0% at _B_ = 64, and 24.3%/17.1% at _B_ = 128 for _T_ = 0.6 _/_ 1.0. The increasing advantage at wider trees is consistent with replacing Predraw’s per-node sampling with level-wise probability propagation and one exit-node draw. Because this stage occupies only a small fraction of each decoding cycle, these reductions translate into the smaller end-to-end gains observed in the crossed evaluation.

**Tree-budget robustness.** Appendix D.3 and Table 5 evaluate the _B_ = 64-trained drafter at _B ∈ {_ 32 _,_ 64 _,_ 128 _}_ without budget-specific retraining. ExitTrain + TEV remains best in all six budget–temperature settings: relative to DDTree, it improves _τ_ by 11.6%–13.8% and _SR_ by 11.4%–12.9%; relative to Draft-OPD, the gains are 5.6%–6.9% and 4.5%–6.2%. Its advantage therefore persists for both narrower and wider inference trees, indicating that the learned exit-guided allocation is not tied to the training-time tree size.

## 7 CONCLUSION

We study tree speculative decoding through target probability flow and show that the maximum expected output-block length on a fixed tree is one plus its target-mass coverage. The canonical exit law gives a verifier-independent ceiling: saturating exact verifiers share the same exit and bonus-token law, so missing support cannot be recovered by verification alone. This suggests two complementary directions. TEV realizes the optimal law with a regular, level-parallel procedure to reduce verification cost, while exit-guided training uses node-level exit signals to improve finite-budget coverage and output-block length. Overall, our framework separates _what tree to build_ from _how to verify it efficiently_ .

**Limitations.** ExitTrain incurs one-time training overhead from target rollouts and tree evaluation, but fine-tunes released DFlash checkpoints without architectural or verifier changes and can be amortized during deployment. Our systems results are limited to batch-one decoding with DDTree; alternative builders and high-throughput serving remain future work.

## AI USE STATEMENT

Generative AI tools were used solely for language polishing and improving the clarity and readability of the manuscript. The authors reviewed all AI-assisted edits and take full responsibility for the final content of this work.

## ETHICS STATEMENT

This work studies the efficiency of lossless large language model inference. It does not involve human subjects, private user data, or the collection of new personal information. Our experiments use publicly available models and benchmarks under their respective terms of use. By construction, TEV preserves the output distribution of the target model and does not intentionally modify its capabilities, safety behavior, or intended use. More efficient inference may reduce computational and energy costs, but may also lower the cost of deploying language models at scale. Consequently, downstream uses of our method inherit the potential safety, bias, privacy, and misuse risks of the underlying target models. Users remain responsible for evaluating these risks and complying with the licenses and usage policies of the deployed models and datasets.

## REPRODUCIBILITY STATEMENT

Sections 3–5 provide the definitions, assumptions, fixed-tree results, TEV construction, and exit-guided training objective used in this work. Complete proofs of the fixed-tree ceiling, verifier equivalence, and TEV exactness are provided in Appendices A and B. Additional derivations and implementation details for the exit-guided objective are given in Appendix C, while the model, dataset, training, hardware, and evaluation configurations are documented in Appendix D. An anonymized repository at https://github.com/hsj576/TEV will provide the training and inference code, configuration files, evaluation scripts, and instructions required to reproduce the reported experiments.

## REFERENCES

- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 5209–5235. PMLR, 2024. 3
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_ , 2023. URL https://arxiv.org/abs/2302.01318. 1
- Jian Chen, Yesheng Liang, and Zhijian Liu. DFlash: Block diffusion for flash speculative decoding. In _International Conference on Machine Learning_ , 2026. URL https://icml.cc/virtual/2026/poster/64301. 1, 3, 7
- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. _arXiv preprint arXiv:2107.03374_ , 2021. URL https://arxiv.org/abs/2107.03374. 7
- Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. Sequoia: Scalable and robust speculative decoding. In _Advances in Neural Information Processing Systems_ , volume 37, pp. 129531–129563, 2024. 1, 3
- Yunfei Cheng, Aonan Zhang, Xuanyu Zhang, Chong Wang, and Yi Wang. Recurrent drafter for fast speculative decoding in large language models. _arXiv preprint arXiv:2403.09919_ , 2024. URL https://arxiv.org/abs/2403.09919. 3
- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_ , 2021. URL https://arxiv.org/abs/2110.14168. 7
- Gemma Team. Gemma 4 technical report, 2026. URL https://arxiv.org/abs/2607.02770. 7
- Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, Amy Yang, Angela Fan, et al. The llama 3 herd of models. _arXiv preprint arXiv:2407.21783_ , 2024. URL https://arxiv.org/abs/2407.21783. 7
- Geonmo Gu, Byeongho Heo, HeeJae Jun, Yoohoon Kang, Sangmin Lee, Sangdoo Yun, and Dongyoon Han. Verification-aware training for speculative decoding. _arXiv preprint arXiv:2608.30135_ , 2026. URL https://arxiv.org/abs/2608.30135. 3
- Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the MATH dataset. In _Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks_ , volume 1, 2021. 7
- Shijing Hu, Jingyang Li, Xingyu Xie, Zhihui Lu, Kim-Chuan Toh, and Pan Zhou. GRIFFIN: Effective token alignment for faster speculative decoding. In _Advances in Neural Information Processing Systems_ , volume 38, pp. 125648–125673, 2025. 3
- Shijing Hu, Jingyang Li, Zhihui Lu, and Pan Zhou. Bridging draft policy misalignment: Group tree optimization for speculative decoding. In _International Conference on Learning Representations_ , 2026. URL https://iclr.cc/virtual/2026/poster/10008369. 3
- Haodi Lei, Yafu Li, Haoran Zhang, Shunkai Zhang, Qianjia Cheng, Xiaoye Qu, Ganqu Cui, Bowen Zhou, Ning Ding, Yun Luo, and Yu Cheng. Draft-opd: On-policy distillation for speculative draft models. _arXiv preprint arXiv:2605.29343_ , 2026. URL https://arxiv.org/abs/2605.29343. 3, 7
- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _Proceedings of the 40th International Conference on Machine Learning_ , volume 202 of _Proceedings of Machine Learning Research_ , pp. 19274–19286. PMLR, 2023. 1
- Tianyi Li, Yaxin Luo, Xinyi Shang, and Zhiqiang Shen. DARTree: Speculative diffusion decoding with autoregressive draft trees. _arXiv preprint arXiv:2608.13524_ , 2026. URL https://arxiv.org/abs/2608.13524. 3
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 28935–28948. PMLR, 2024a. 3
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_ , pp. 7421–7432. Association for Computational Linguistics, 2024b. doi: 10.18653/v1/2024.emnlp-main.422. 1, 2, 3
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _Advances in Neural Information Processing Systems_ , volume 38, pp. 136737–136756, 2025. 1, 2, 3, 5
- Xiaoxuan Liu, Lanxiang Hu, Peter Bailis, Alvin Cheung, Zhijie Deng, Ion Stoica, and Hao Zhang. Online speculative decoding. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 31131–31146. PMLR, 2024. 3
- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3_ , pp. 932–949, 2024. doi: 10.1145/3620666.3651335. 1, 3
- Liran Ringel and Yaniv Romano. Accelerating speculative decoding with block diffusion draft trees. _arXiv preprint arXiv:2604.12989_ , 2026. URL https://arxiv.org/abs/2604.12989. 1, 2, 3, 5, 7
- Ruslan Svirschevski, Avner May, Zhuoming Chen, Beidi Chen, Zhihao Jia, and Max Ryabinin. Specexec: Massively parallel speculative decoding for interactive LLM inference on consumer devices. In _Advances in Neural Information Processing Systems_ , volume 37, pp. 16342–16368, 2024. 3
- Jikai Wang, Yi Su, Juntao Li, Qingrong Xia, Zi Ye, Xinyu Duan, Zhefeng Wang, and Min Zhang. Opt-tree: Speculative decoding with adaptive draft tree structure. _Transactions of the Association for Computational Linguistics_ , 13:188–199, 2025. 3
- Tengyu Xu, Eryk Helenowski, Karthik Abinav Sankararaman, Di Jin, Kaiyan Peng, Eric Han, Shaoliang Nie, Chen Zhu, Hejia Zhang, Wenxuan Zhou, Zhouhao Zeng, Yun He, Karishma Mandyam, Arya Talabzadeh, Madian Khabsa, Gabriel Cohen, Yuandong Tian, Hao Ma, Sinong Wang, and Han Fang. The perfect blend: Redefining RLHF with mixture of judges, 2024. URL https://arxiv.org/abs/2409.20370. 7, 21
- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_ , 2025. URL https://arxiv.org/abs/2505.09388. 7
- Jiebin Zhang, Zhenghan Yu, Liang Wang, Nan Yang, Eugene Yu, Zheng Li, Yifan Song, Dawei Zhu, Xingxing Zhang, Furu Wei, et al. Learning to draft: Adaptive speculative decoding with reinforcement learning. In _International Conference on Learning Representations_ , volume 2026, pp. 30798–30819, 2026. 3
- Lefan Zhang, Xiaodan Wang, Yanhua Huang, and Ruiwen Xu. Learning harmonized representations for speculative sampling. In _International Conference on Learning Representations_ , 2025. URL https://iclr.cc/virtual/2025/poster/29560. 3
- Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica. Judging LLM-as-a-judge with MT-Bench and chatbot arena. In _Advances in Neural Information Processing Systems_ , volume 36, pp. 46595–46623, 2023. 7
- Yongchao Zhou, Kaifeng Lyu, Ankit Singh Rawat, Aditya Krishna Menon, Afshin Rostamizadeh, Sanjiv Kumar, Jean-François Kagy, and Rishabh Agarwal. Distillspec: Improving speculative decoding via knowledge distillation. In _International Conference on Learning Representations_ , 2024. URL https://openreview.net/forum?id=rsY6J3ZaTF. 3
- Yuxuan Zhou, Fei Huang, Heng Li, Fengyi Wu, Tianyu Wang, Jianwei Zhang, Junyang Lin, and Zhi-Qi Cheng. Overcoming joint intractability with lossless hierarchical speculative decoding. In _International Conference on Learning Representations_ , 2026. URL https://www.iclr.cc/virtual/2026/poster/10010023. 2, 3, 5, 17
- Xiandong Zou, Jianshu Li, Jing Huang, and Pan Zhou. Variational speculative decoding: Rethinking draft training from token likelihood to sequence acceptance. In _International Conference on Machine Learning_ , 2026. URL https://icml.cc/virtual/2026/poster/66012. 3

## A DETAILED THEORY FOR FIXED-TREE VERIFICATION

This appendix provides the technical details for Section 3. Unless stated otherwise, we condition on a decoding context _c_ and a fixed, finite, rooted, prefix-closed draft tree _T_ = ( _V, E, r_ ). Sibling edges carry distinct draft tokens. For each node _v_ , _pv_ is its target next-token distribution, _P_ ( _v_ ) is its target prefix probability, _ρ_ ( _v_ ) is its local exit probability, and _w_ ( _v_ ) = _P_ ( _v_ ) _ρ_ ( _v_ ) is its exit probability.

### A.1 RANDOM TREES, AUXILIARY RANDOMNESS, AND ROUND-WISE COMPOSITION

The results in Section 3 are stated conditional on a realized draft tree, so the tree builder may itself be deterministic or stochastic. Let _Q_ ( _· | c_ ) denote the conditional law of _T_ , which is constructed before verification, and let _R_ ( _· | c, T_ ) denote the conditional law of auxiliary control randomness _U_ available at time zero. This _U_ may randomize stopping or control decisions but excludes randomness represented by the coupled target continuation. For each realized pair ( _T , U_ ), suppose there exists a measurable conditional coupling Γ _T ,U_ of the output block _O_ , a target continuation _Z_ , and its length _L_ = _|O|_ such that

$$
Z \mid (c, T, U) \sim p(\cdot \mid c), \quad O = Z_{1:L} \quad \Gamma_{T,U}\text{-almost surely}, \tag{16}
$$

and _L_ is a stopping time with respect to _Ht_ = _σ_ ( _T , U, Z_ 1 _, . . . , Zt_ ). Construct the joint coupling by first drawing _T ∼ Q_ ( _· | c_ ), then _U ∼ R_ ( _· | c, T_ ), and finally ( _O, Z, L_ ) from Γ _T ,U_ . For any measurable set _A_ of target continuations,

$$
\Pr(Z \in A \mid c) = \mathbb{E}_{T,U \mid c}[\Pr(Z \in A \mid c, T, U)] \tag{17}
$$

$$
= p(A \mid c). \tag{18}
$$

Moreover, _O_ = _Z_ 1: _L_ almost surely, and _{L ≤ t}_ remains _Ht_ -measurable. Thus, conditional non-anticipating exactness is preserved after marginalizing over random tree construction and auxiliary randomness. In our setting, neither the drafter-constructed tree nor _U_ has access to future target randomness.

**Lemma 2** (Round-wise composition) **.** _At round k, let ck be the current context, Tk the realized tree, Uk the auxiliary control randomness, Z_<sup>( _k_ )</sup> _the coupled target continuation, and Lk the output-block length, so Ok = Z_<sup>( _k_ )</sup><sub>1: _Lk_</sub>. _Suppose each round satisfies Eq. (16) with these round-indexed quantities and Lk is a stopping time with respect to Hk,t := σ( Tk, Uk, Z_<sup>( _k_ )</sup><sub>1</sub>, . . . , Z_<sup>( _k_ )</sup><sub>t</sub> ). Then repeatedly appending the returned blocks preserves the autoregressive distribution induced by p._

_Proof._ For a realized round- _k_ output length _Lk_ = _ℓ_ , the event _{Lk_ = _ℓ}_ is measurable with respect to _Hk,ℓ_ and therefore depends only on ( _Tk, Uk, Z_<sup>( _k_ )</sup><sub>1:ℓ</sub>), not on _Z_<sup>( _k_ )</sup><sub>ℓ+1:</sub>. Because _Z_<sup>( _k_ )</sup> | ( _ck, Tk, Uk_ ) _∼ p_ ( _· | ck_ ), conditioning on the emitted block _Ok_ = _Z_<sup>( _k_ )</sup><sub>1:ℓ</sub> and on the stopping event does not change the target law of the unrevealed continuation beyond conditioning on the emitted prefix itself. Restarting round _k_ + 1 from the updated context therefore uses exactly the same conditional law as ordinary target decoding. Induction over _k_ proves the claim.

### A.2 EXIT PARTITION, PROBABILITY CONSERVATION, AND TARGET COVERAGE

_Proof of Lemma 1._ Let _Z_ = ( _Z_ 1 _, Z_ 2 _, . . ._ ) _∼ p_ ( _· | c_ ). Because _T_ is finite and prefix-closed, there is a unique deepest node _V_<sup>_⋆_</sup> ( _Z_ ) such that _π_ ( _V_<sup>_⋆_</sup> ( _Z_ )) _⪯ Z_ . If _V_<sup>_⋆_</sup> ( _Z_ ) is internal, the next target token cannot equal the draft token of any child; otherwise the continuation would match a deeper node. If _V_<sup>_⋆_</sup> ( _Z_ ) is a leaf, it is automatically the deepest matching node. Hence the events

$$
E_v := \{V^\star(Z) = v\}, \quad v \in V, \tag{19}
$$

are disjoint and exhaustive.

The continuation reaches _v_ with probability

$$
\Pr(\pi(v) \preceq Z \mid c, T) = p(\pi(v) \mid c) = P(v). \tag{20}
$$

Conditioned on reaching _v_ , its next token is outside the drafted child-token set _A_ ( _v_ ) with probability

$$
1 - \sum_{u \in \mathrm{Ch}(v)} p_v(x_u) = \rho(v). \tag{21}
$$

Therefore,

$$
\Pr(E_v \mid c, T) = P(v)\rho(v) = w(v). \tag{22}
$$

Since the events _{Ev}v∈V_ form a partition,

$$
\sum_{v \in V} w(v) = 1. \tag{23}
$$

The exit probabilities also satisfy a local probability-conservation identity:

$$
w(v) + \sum_{u \in \mathrm{Ch}(v)} P(u) = P(v)\rho(v) + \sum_{u \in \mathrm{Ch}(v)} P(v)p_v(x_u) \tag{24}
$$

$$
= P(v). \tag{25}
$$

Thus, target probability reaching _v_ either exits at _v_ or continues through one drafted child. Summing Equation 25 over the subtree rooted at a node _u_ cancels every descendant prefix probability and gives

$$
\sum_{v \succeq u} w(v) = P(u), \tag{26}
$$

where _v ⪰ u_ means that _v_ lies in the subtree rooted at _u_ .

Finally, d( _v_ ) equals the number of non-root nodes on the path from the root to _v_ . Using Equation 26 and exchanging the order of summation,

$$
\sum_{v \in V} w(v) d(v) = \sum_{v \in V} w(v) \sum_{u \in V \setminus \{r\}} \mathbf{1}[v \succeq u] \tag{27}
$$

$$
= \sum_{u \in V \setminus \{r\}} \sum_{v \succeq u} w(v) \tag{28}
$$

$$
= \sum_{u \in V \setminus \{r\}} P(u). \tag{29}
$$

This proves the two equivalent forms of target coverage in Equation 6.

### A.3 PROOF OF THE FIXED-TREE CEILING AND CANONICAL SATURATION

_Proof of Theorem 1._ Let A be an exact path verifier. Under the coupling defined in Sec. 3, let _Z ∼ p_ ( _· | c_ ) be the target continuation and let the verifier output be _O_ = _Z_ 1: _L_ . The ceiling argument uses only this target-prefix identity, not the stopping-time property. For every non-root node _u_ , define

$$
A_u := \{u \text{ is included in the accepted draft path}\}, \tag{30}
$$

$$
F_u := \{\pi(u) \preceq Z\}. \tag{31}
$$

Whenever _Au_ occurs, the verifier output begins with _π_ ( _u_ ) and is a prefix of _Z_ ; therefore _Au ⊆ Fu_ almost surely. Consequently,

$$
\Pr\nolimits_A(A_u \mid c, T) \le \Pr(F_u \mid c, T) = P(u), \tag{32}
$$

which proves Equation 8.

An accepted root-to-node path contains exactly one non-root node for every accepted draft token, so

$$
D_A = \sum_{u \in V \setminus \{r\}} \mathbf{1}[A_u]. \tag{33}
$$

Taking expectations and applying Equation 32 gives

$$
\mathbb{E}[D_A \mid c, T] = \sum_{u \ne r} \Pr\nolimits_A(A_u \mid c, T) \tag{34}
$$

$$
\le \sum_{u \ne r} P(u) = C_p(T). \tag{35}
$$

Since _L_ A = _D_ A + 1, we also have E[ _L_ A _| c, T_ ] _≤_ 1 + _Cp_ ( _T_ ), proving Equation 9. Now suppose that A is saturated. For each non-root node, let

$$
\delta_u := P(u) - \Pr\nolimits_A(A_u \mid c, T) \ge 0. \tag{36}
$$

Saturation implies ∑ _u̸_ = _r δu_ = 0, and hence every _δu_ = 0. Thus

$$
\Pr\nolimits_A(A_u \mid c, T) = P(u) \quad \text{for every } u \ne r. \tag{37}
$$

Since _Au ⊆ Fu_ and both events have the same probability, _Au_ = _Fu_ almost surely. Because the draft tree is finite, these equalities hold simultaneously for all nodes outside a single null event.

Let _Ar_ = _Fr_ be the full sample space. The accepted path terminates at _v_ exactly when _v_ is accepted and none of its children is accepted. The child acceptance events are disjoint, so

$$
\Pr\nolimits_A(V = v \mid c, T) = \Pr\nolimits_A(A_v \mid c, T) - \sum_{u \in \mathrm{Ch}(v)} \Pr\nolimits_A(A_u \mid c, T) \tag{38}
$$

$$
= P(v) - \sum_{u \in \mathrm{Ch}(v)} P(u) \tag{39}
$$

$$
= P(v)\rho(v) = w(v). \tag{40}
$$

Moreover, the simultaneous identities _Au_ = _Fu_ imply that _V_ equals the target-induced exit node _V_<sup>_⋆_</sup> ( _Z_ ) almost surely. Since the verifier output satisfies _O_ = _π_ ( _V_ ) _∥ Y_ = _Z_ 1: _L_ with _L_ = d( _V_ ) + 1, _Y_ is the target token immediately after _π_ ( _V_ ). Therefore, for every internal node _v_ with _w_ ( _v_ ) _>_ 0,

$$
\Pr(Y = a \mid V = v, c, T) = \frac{p_v(a)\mathbf{1}[a \notin A(v)]}{\rho(v)} = p^{\mathrm{res}}_v(a). \tag{41}
$$

At a leaf, _A_ ( _v_ ) = _∅_ and _ρ_ ( _v_ ) = 1, so the conditional law is _pv_ . This proves Equation 10 and the uniqueness of the accepted-path and bonus-token law at saturation.

### A.4 PROOF THAT THE REPRESENTATIVE VERIFIERS ARE SATURATED

We consider the two target-local procedures defined in Section 2. Both operate on the same fixed draft tree and the same target distributions _{pv}_ . Sibling draft tokens are distinct. For the target-induced flow, define _L_<sup>_⋆_</sup> := d( _V_<sup>_⋆_</sup> ( _Z_ ))+1. This is the first index at which the matched node is a leaf or _ZL⋆_ is not a drafted child token, so _{L_<sup>_⋆_</sup> _≤ t}_ is determined by _Z_ 1: _t_ and _L_<sup>_⋆_</sup> is a stopping time. We show that each procedure realizes the joint target-induced exit and bonus-token law; coupling its output to _Z_ 1: _L⋆_ = _π_ ( _V_<sup>_⋆_</sup> ( _Z_ )) _∥ Y_<sup>_⋆_</sup> ( _Z_ ) therefore establishes non-anticipating exactness as well as saturation.

#### A.4.1 PREDRAW-AND-FOLLOW

At every node _v_ , predraw-and-follow independently draws a token _Rv ∼ pv_ . Starting from the root, it follows child _u ∈_ Ch( _v_ ) if _Rv_ = _xu_ ; otherwise it exits at _v_ and returns _Rv_ as the bonus token.

Fix a node _v_ and write its root-to-node path as _r_ = _v_ 0 _, v_ 1 _, . . . , vd_ = _v_ . The procedure reaches _v_ exactly when _Dvi−_ 1 = _xvi_ for all _i_ = 1 _, . . . , d_ . Hence

$$
\Pr(\text{reach } v \mid c, T) = \prod_{i=1}^{d} p_{v_{i-1}}(x_{v_i}) = P(v). \tag{42}
$$

Conditioned on reaching _v_ , the independent draw _Rv_ is outside the drafted child-token set with probability

$$
1 - \sum_{u \in \mathrm{Ch}(v)} p_v(x_u) = \rho(v). \tag{43}
$$

Therefore,

$$
\Pr(\text{exit at } v \mid c, T) = P(v)\rho(v) = w(v). \tag{44}
$$

Conditioned on an internal exit, the bonus token follows _p_<sup>res</sup> _v_; at a leaf it follows _pv_. Thus the accepted-path and bonus-token law matches the target-induced law, so predraw-and-follow is exact. Its expected accepted draft-token count is ∑ _v w_ ( _v_ )d( _v_ ) = _Cp_ ( _T_ ), so its expected output-block length is 1 + _Cp_ ( _T_ ) and it is saturated.

#### A.4.2 EXACT SEQUENTIAL RESIDUAL VERIFICATION

Fix an internal node _v_ reached by the verifier. Let its drafted children be tested in an arbitrary order _u_ 1 _, . . . , uk_ , with draft tokens _x_ 1 _, . . . , xk_ . Define

$$
p_j := p_v(x_j), \quad M_j := \sum_{\ell=1}^{j} p_\ell, \quad M_0 := 0. \tag{45}
$$

Let _g_<sup>(0)</sup> := _pv_ . If child _uj_ is rejected and the rejection event has positive probability, exact residual renormalization removes token _xj_ :

$$
g^{(j)}(a) := \frac{g^{(j-1)}(a)\,\mathbf{1}[a \ne x_j]}{1 - g^{(j-1)}(x_j)}. \tag{46}
$$

At step _j_ , the verifier follows _uj_ with conditional probability _g_<sup>(</sup><sup>_j−_1)</sup> ( _xj_ ). If all children are rejected, it draws the bonus token from _g_<sup>(</sup><sup>_k_)</sup> . A leaf has no child tests and returns a bonus token from _pv_ . For every _j_ with _Mj <_ 1, induction gives

$$
g^{(j)}(a) = \frac{p_v(a)}{1 - M_j}, \quad a \notin \{x_1, \ldots, x_j\}. \tag{47}
$$

Indeed, assuming the identity at _j −_ 1,

$$
g^{(j)}(a) = \frac{p_v(a)/(1 - M_{j-1})}{1 - p_j/(1 - M_{j-1})} = \frac{p_v(a)}{1 - M_j}. \tag{48}
$$

If _Mj_ = 1, rejecting the first _j_ children has probability zero, so no later residual state affects the output.

Before child _uj_ is tested,

$$
g^{(j-1)}(x_j) = \frac{p_j}{1 - M_{j-1}}. \tag{49}
$$

The probability of rejecting the first _j −_ 1 children telescopes to

$$
\prod_{i=1}^{j-1} \left(1 - g^{(i-1)}(x_i)\right) = \prod_{i=1}^{j-1} \frac{1 - M_i}{1 - M_{i-1}} = 1 - M_{j-1}. \tag{50}
$$

Thus, the unconditional probability of following child _uj_ is

$$
(1 - M_{j-1}) \frac{p_j}{1 - M_{j-1}} = p_j = p_v(x_j). \tag{51}
$$

Similarly, the probability of rejecting every child is

$$
\prod_{i=1}^{k} \frac{1 - M_i}{1 - M_{i-1}} = 1 - M_k = \rho(v), \tag{52}
$$

and, whenever _ρ_ ( _v_ ) _>_ 0, the final residual target distribution is

$$
g^{(k)}(a) = \frac{p_v(a)\mathbf{1}[a \notin A(v)]}{\rho(v)} = p^{\mathrm{res}}_v(a). \tag{53}
$$

Hence the local transition kernel is independent of the order of the drafted children: each child _u_ is followed with probability _pv_ ( _xu_ ), while the remaining probability _ρ_ ( _v_ ) exits with bonus-token law _p_<sup>res</sup> _v_. Multiplying the child-transition probabilities along a root-to- _v_ path gives reach probability _P_ ( _v_ ) and exit probability _w_ ( _v_ ). Thus the accepted-path and bonus-token law matches the target-induced law, so the verifier is exact. Its expected accepted draft-token count is _Cp_ ( _T_ ), its expected output-block length is 1 + _Cp_ ( _T_ ), and hence it is saturated.

**Algorithm 1** Tree Exit Verification (TEV) for speculative verification

**Require:** Fixed tree _T_ = ( _V, E, r_ ) and target distributions _{pv}v∈V_ **Ensure:** Accepted path followed by one bonus token

1: _P_ ( _r_ ) _←_ 1
2: **for** each depth _d_ = 0 _,_ 1 _, . . ._ **do**
3: **for all** _v_ at depth _d_ **in parallel do**
4: _ρ_ ( _v_ ) _←_ 1 _−_ ∑ _u∈_ Ch( _v_ ) _pv_ ( _xu_ ); _w_ ( _v_ ) _← P_ ( _v_ ) _ρ_ ( _v_ )
5: _P_ ( _u_ ) _← P_ ( _v_ ) _pv_ ( _xu_ ) for all _u ∈_ Ch( _v_ )
6: Draw _V ∼_ Categorical( _{w_ ( _v_ ) _}v∈V_ )
7: Draw _Y ∼ pV_ if _V_ is a leaf, and otherwise _Y ∼ p_<sup>res</sup> _V_
8: **return** _π_ ( _V_ ) _∥ Y_

### A.5 WHY THE FIXED-TREE RESULT DOES NOT CONTRADICT HSD

The fixed-tree ceiling applies after a draft tree has already been realized. HSD (Zhou et al., 2026) studies a different probability structure: a draft chain _x_ 1: _k_ is sampled from draft distributions _q_ 1 _, . . . , qk_ , and verification retains the target-to-draft ratios

$$
r_t := \frac{p_t(x_t)}{q_t(x_t)}. \tag{54}
$$

For a realized chain, position-wise speculative verification accepts the full chain with probability

$$
\prod_{t=1}^{k} \min\{1, r_t\} \le \min\left\{1, \prod_{t=1}^{k} r_t\right\}. \tag{55}
$$

When ratios above and below one occur along the same chain, position-wise clipping prevents surplus at one position from compensating for a deficit at another; hierarchical chain verification can recover part of this joint compensation.

Our analysis instead conditions on a realized draft tree. At that point, the draft model affects verification through which draft tokens are present in the tree, while the fixed-tree ceiling follows from target prefix events. Even if a verifier also consults draft scores, no exact path verifier can accept a draft token absent from the realized tree. The two results therefore address different stages of speculative decoding and are complementary rather than contradictory.

## B CORRECTNESS OF TREE EXIT VERIFICATION

### B.1 PROOF OF EXACTNESS AND SATURATION OF TEV

_Proof of Corollary 2._ Fix a context _c_ and a realized finite, prefix-closed draft tree _T_ . Let _Z ∼ p_ ( _· | c_ ), let _V_<sup>_⋆_</sup> ( _Z_ ) be its target-induced exit node, and let _Y_<sup>_⋆_</sup> ( _Z_ ) be the target token immediately following _π_ ( _V_<sup>_⋆_</sup> ( _Z_ )).

By Lemma 1, Pr( _V_<sup>_⋆_</sup> ( _Z_ ) = _v | c, T_ ) = _w_ ( _v_ ). Conditioned on an internal exit at _v_ with _w_ ( _v_ ) _>_ 0, the next target token lies outside _A_ ( _v_ ) and therefore follows _p_<sup>res</sup> _v_; conditioned on a leaf exit, it follows _pv_. These are exactly the two distributions used by Algorithm 1. Hence

$$
(V, Y)^{\mathrm{TEV}} \overset{d}{=} (V^\star(Z), Y^\star(Z)). \tag{56}
$$

We may therefore couple the two pairs to be equal almost surely. Under this coupling, set _L_ := d( _V_ ) + 1 = d( _V_<sup>_⋆_</sup> ( _Z_ )) + 1. This is the first index at which the matched node is a leaf or the next target token leaves the drafted child set. Hence _{L ≤ t}_ is determined by _Z_ 1: _t_ and is therefore measurable with respect to _Ht_ = _σ_ ( _T , U, Z_ 1: _t_ ). Moreover,

$$
O = \pi(V) \parallel Y = Z_{1:L} \quad \text{almost surely}. \tag{57}
$$

Thus TEV satisfies the non-anticipating exactness definition (without using any additional early-stopping randomness _U_ ).

For any non-root node _u_ , TEV accepts _u_ exactly when its exit node lies in the subtree rooted at _u_ . Using Equation 26,

$$
\Pr\nolimits_{\mathrm{TEV}}(u \text{ is accepted} \mid c, T) = \sum_{v \succeq u} w(v) = P(u). \tag{58}
$$

Thus TEV attains every node-wise bound in Theorem 1. Finally,

$$
\mathbb{E}[D_{\mathrm{TEV}} \mid c, T] = \sum_{u \in V \setminus \{r\}} \Pr\nolimits_{\mathrm{TEV}}(u \text{ is accepted} \mid c, T) \tag{59}
$$

$$
= \sum_{u \in V \setminus \{r\}} P(u) = C_p(T), \tag{60}
$$

$$
\mathbb{E}[L_{\mathrm{TEV}} \mid c, T] = 1 + C_p(T). \tag{61}
$$

Therefore TEV attains the fixed-tree ceiling and is saturated. If the draft tree is random, the same conclusion follows by conditioning on the realized tree and applying Appendix A.1.

## C ADDITIONAL DETAILS FOR EXIT-GUIDED TRAINING

### C.1 ONE-STEP TARGET-COVERAGE GAIN

Let _v_ be an expandable node and let _a ∈A/_ ( _v_ ) be a missing draft token. Write _u_ = ( _v, a_ ) for the new child and _T_<sup>+</sup> = _T ⊕_ ( _v, a_ ) for the tree obtained by adding only this node. The target prefix probabilities of all existing nodes are unchanged, and the new node has

$$
P(u) = P(v)p_v(a). \tag{62}
$$

Therefore, by the definition of target coverage,

$$
C_p(T^+) - C_p(T) = P(u) = P(v)p_v(a), \tag{63}
$$

which proves Equation 12. Summing over every missing child token gives

$$
\sum_{a \notin A(v)} P(v)p_v(a) = P(v)\left(1 - \sum_{u \in \mathrm{Ch}(v)} p_v(x_u)\right) \tag{64}
$$

$$
= P(v)\rho(v) = w(v), \tag{65}
$$

which proves Equation 13. This is a gross one-step gain before enforcing the fixed tree budget; a budget-preserving update may also need to remove another node.

### C.2 EFFICIENT EVALUATION OF THE EXIT-GUIDED LOSS

Let _N_ denote the multiset of non-root draft-tree nodes in a minibatch, let _c_ ( _v_ ) denote the training context associated with node _v_ , and let the detached weight be _ωv_ = _w_ ( _v_ ). Suppose that the incoming draft token _xv_ is scored by the DFlash position-wise draft-logit row _z_ row( _v_ ) _∈_ R<sup>_|X|_</sup> , where row( _v_ ) indexes the pair consisting of _v_ ’s minibatch example and future position d( _v_ ). Within one training example, this row is shared by all tree nodes at the same depth and is not conditioned on _π_ (pa( _v_ )). Then

$$
\sum_{v \in N} \omega_v \left(-\log q_{\theta,\mathrm{row}(v)}(x_v \mid c(v))\right) = \sum_{v \in N} \omega_v \left(\mathrm{logsumexp}\left(z_{\mathrm{row}(v)}\right) - z_{\mathrm{row}(v), x_v}\right) \tag{66}
$$

$$
= \sum_{m} \left(\sum_{v \in N : \mathrm{row}(v) = m} \omega_v\right) \mathrm{logsumexp}(z_m) - \sum_{v \in N} \omega_v z_{\mathrm{row}(v), x_v}. \tag{67}
$$

Thus, each distinct draft-logit row requires only one log-normalizer, and the second term uses a gather over the selected draft-token logits. The minibatch normalization in Equation 14 is applied after this numerator is computed. This decomposition reuses the batched draft-model language head and avoids materializing a separate normalized vocabulary distribution for every selected tree node.

## D ADDITIONAL EXPERIMENTAL DETAILS

### D.1 VERIFIER-STAGE EFFICIENCY

For each budget _B ∈{_ 32 _,_ 64 _,_ 128 _}_ , we hold the drafter, builder, and realized tree fixed across verifiers and time only verifier decision and cache commit, excluding the shared target-model tree forward pass. Corollary 1 guarantees identical fixed-tree expected acceptance for Predraw and TEV at every budget.

Table 3: Verifier-stage latency per decoding cycle on Qwen3-4B across tree budgets. The measured interval covers verifier decision and cache commit and excludes the shared target-model tree forward pass. For each _B_ , both verifiers use the same drafter, builder, and realized trees.

| _B_ | Verifier | MT-Bench ms↓ | MT-Bench red. | HumanEval ms↓ | HumanEval red. | GSM8K ms↓ | GSM8K red. | MATH-500 ms↓ | MATH-500 red. | Average ms↓ | Average red. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| _Temperature = 0.6_ | | | | | | | | | | | |
| 32 | Predraw | 1.371 | — | 1.435 | — | 1.428 | — | 1.393 | — | 1.407 | — |
| 32 | **TEV** | **1.204** | **12.2%** | **1.245** | **13.2%** | **1.239** | **13.2%** | **1.211** | **13.0%** | **1.225** | **12.9%** |
| 64 | Predraw | 1.392 | — | 1.487 | — | 1.443 | — | 1.488 | — | 1.453 | — |
| 64 | **TEV** | **1.212** | **12.9%** | **1.268** | **14.7%** | **1.193** | **17.3%** | **1.257** | **15.5%** | **1.232** | **15.2%** |
| 128 | Predraw | 1.620 | — | 1.719 | — | 1.681 | — | 1.616 | — | 1.659 | — |
| 128 | **TEV** | **1.246** | **23.1%** | **1.265** | **26.4%** | **1.259** | **25.1%** | **1.248** | **22.8%** | **1.254** | **24.3%** |
| _Temperature = 1.0_ | | | | | | | | | | | |
| 32 | Predraw | 1.337 | — | 1.368 | — | 1.348 | — | 1.411 | — | 1.366 | — |
| 32 | **TEV** | **1.187** | **11.2%** | **1.235** | **9.7%** | **1.184** | **12.1%** | **1.197** | **15.2%** | **1.201** | **12.0%** |
| 64 | Predraw | 1.416 | — | 1.428 | — | 1.398 | — | 1.442 | — | 1.421 | — |
| 64 | **TEV** | **1.200** | **15.3%** | **1.240** | **13.2%** | **1.207** | **13.7%** | **1.240** | **14.0%** | **1.222** | **14.0%** |
| 128 | Predraw | 1.549 | — | 1.545 | — | 1.535 | — | 1.509 | — | 1.534 | — |
| 128 | **TEV** | **1.266** | **18.3%** | **1.276** | **17.3%** | **1.269** | **17.3%** | **1.277** | **15.4%** | **1.272** | **17.1%** |

TEV reduces verifier-stage latency on every benchmark and budget. Averaged over tasks, the reduction grows from 12.9% to 15.2% to 24.3% as _B_ increases from 32 to 64 to 128 at _T_ = 0.6; the corresponding reductions at _T_ = 1.0 are 12.0%, 14.0%, and 17.1%. Because the drafter, realized tree, and target forward pass are fixed within each comparison, these measurements isolate execution of the common canonical law. The widening gap with tree size is consistent with Predraw’s per-node sampling cost, whereas TEV uses level-wise probability propagation followed by one exit-node and one bonus-token draw. Even so, the stage-level reduction is larger than the end-to-end improvement in Table 4 because verifier decision and cache commit constitute only a small fraction of total decoding time.

### D.2 CROSSED DRAFTER–VERIFIER EVALUATION

Table 4 crosses the drafter checkpoint with the verification procedure while holding the DDTree builder, _B_ = 64 budget, target model, decoding distribution, and runtime configuration fixed. The comparison reports end-to-end speedup and output-block length at _T_ = 1; verifier-stage latency is isolated separately in Table 3. We omit _T_ = 0 because its degenerate target distribution reduces verification to greedy decoding rather than the sampling regime for which TEV is designed.

Table 4: Crossed drafter–verifier evaluation on Qwen3-4B at _T_ = 1. Each cell reports end-to-end speedup ratio ( _SR_ ) and average output-block length including the bonus token ( _τ_ ). The builder and tree budget _B_ = 64 are fixed across all four combinations.

| Drafter | Verifier | MT-Bench _SR ↑_ | MT-Bench _τ ↑_ | HumanEval _SR ↑_ | HumanEval _τ ↑_ | GSM8K _SR ↑_ | GSM8K _τ ↑_ | MATH-500 _SR ↑_ | MATH-500 _τ ↑_ | Average _SR ↑_ | Average _τ ↑_ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Original DFlash | Predraw | 3.44 | 5.04 | 5.22 | 7.53 | 5.48 | 7.85 | 5.65 | 7.88 | 4.95 | 7.08 |
| Original DFlash | TEV | 3.47 | 5.07 | 5.22 | 7.52 | 5.51 | 7.88 | 5.67 | 7.90 | 4.97 | 7.09 |
| Exit-trained DFlash | Predraw | 3.95 | 5.86 | 5.61 | 8.05 | 6.44 | 9.23 | 6.22 | 9.06 | 5.55 | 8.05 |
| Exit-trained DFlash | **TEV** | **3.98** | **5.86** | **5.64** | **8.06** | **6.47** | **9.25** | **6.26** | **9.08** | **5.59** | **8.06** |

For a fixed drafter, the empirical _τ_ differences between Predraw and TEV are at most 0.03 tokens, as expected for separate finite-sample runs of two saturated verifiers with the same expected output-block length. TEV nevertheless improves average _SR_ from 4.95 _×_ to 4.97 _×_ with the original drafter and from 5.55 _×_ to 5.59 _×_ with the exit-trained drafter. In contrast, changing the drafter has the dominant effect: under Predraw, exit training increases average _τ_ by 13.7% and _SR_ by 12.1%; under TEV, the gains are 13.7% and 12.5%. This separates improved tree allocation from the smaller verifier-execution gain.

### D.3 TREE-BUDGET ROBUSTNESS

Table 5 varies only the inference-time DDTree budget. All drafter checkpoints are fixed; in particular, ExitTrain is trained with _B_ = 64 and evaluated without retraining at _B ∈{_ 32 _,_ 64 _,_ 128 _}_ . We report each benchmark separately together with the four-benchmark average.

Table 5: Qwen3-4B performance across tree budgets on MT-Bench, HumanEval, GSM8K, and MATH-500. ExitTrain is trained at _B_ = 64 and evaluated at every budget without retraining.

| _B_ | Method | MT-Bench _SR ↑_ | MT-Bench _τ ↑_ | HumanEval _SR ↑_ | HumanEval _τ ↑_ | GSM8K _SR ↑_ | GSM8K _τ ↑_ | MATH-500 _SR ↑_ | MATH-500 _τ ↑_ | Average _SR ↑_ | Average _τ ↑_ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| _Temperature = 0_ | | | | | | | | | | | |
| 32 | DDTree | 3.69 | 5.19 | 5.47 | 7.74 | 5.40 | 8.03 | 6.50 | 8.74 | 5.26 | 7.43 |
| 32 | Draft-OPD | 3.91 | 5.32 | 5.60 | 7.82 | 5.87 | 8.92 | 6.84 | 9.70 | 5.56 | 7.94 |
| 32 | **ExitTrain + TEV** | **4.11** | **5.87** | **5.72** | **8.22** | **6.68** | **9.78** | **6.94** | **9.77** | **5.86** | **8.41** |
| 64 | DDTree | 3.81 | 5.41 | 5.71 | 8.13 | 5.65 | 8.48 | 6.83 | 9.16 | 5.50 | 7.80 |
| 64 | Draft-OPD | 4.16 | 5.73 | 5.96 | 8.35 | 6.11 | 9.30 | 7.02 | 10.14 | 5.81 | 8.38 |
| 64 | **ExitTrain + TEV** | **4.28** | **6.17** | **6.09** | **8.74** | **6.91** | **10.22** | **7.23** | **10.26** | **6.13** | **8.85** |
| 128 | DDTree | 3.95 | 5.77 | 5.93 | 8.57 | 5.86 | 8.82 | 6.89 | 9.60 | 5.66 | 8.19 |
| 128 | Draft-OPD | 4.25 | 6.10 | 6.10 | 8.64 | 6.28 | 9.63 | 7.14 | 10.40 | 5.94 | 8.69 |
| 128 | **ExitTrain + TEV** | **4.40** | **6.50** | **6.28** | **9.10** | **7.15** | **10.60** | **7.43** | **10.72** | **6.31** | **9.23** |
| _Temperature = 1_ | | | | | | | | | | | |
| 32 | DDTree | 3.31 | 4.82 | 5.00 | 7.15 | 5.24 | 7.50 | 5.39 | 7.60 | 4.73 | 6.77 |
| 32 | Draft-OPD | 3.56 | 4.97 | 5.34 | 7.49 | 5.58 | 8.12 | 5.86 | 8.14 | 5.09 | 7.18 |
| 32 | **ExitTrain + TEV** | **3.79** | **5.50** | **5.38** | **7.75** | **6.09** | **8.78** | **6.02** | **8.52** | **5.32** | **7.64** |
| 64 | DDTree | 3.44 | 5.04 | 5.22 | 7.53 | 5.48 | 7.85 | 5.65 | 7.88 | 4.95 | 7.08 |
| 64 | Draft-OPD | 3.74 | 5.26 | 5.49 | 7.80 | 5.88 | 8.58 | 6.08 | 8.50 | 5.30 | 7.54 |
| 64 | **ExitTrain + TEV** | **3.98** | **5.86** | **5.64** | **8.06** | **6.47** | **9.25** | **6.26** | **9.08** | **5.59** | **8.06** |
| 128 | DDTree | 3.50 | 5.32 | 5.42 | 7.93 | 5.74 | 8.35 | 5.75 | 8.38 | 5.10 | 7.50 |
| 128 | Draft-OPD | 3.80 | 5.54 | 5.81 | 8.31 | 5.99 | 8.89 | 6.17 | 8.78 | 5.44 | 7.88 |
| 128 | **ExitTrain + TEV** | **4.06** | **6.08** | **5.77** | **8.45** | **6.60** | **9.66** | **6.36** | **9.30** | **5.70** | **8.37** |

Increasing the budget raises absolute output-block length for every method. ExitTrain + TEV improves average _τ_ from 8.41 to 8.85 to 9.23 at _T_ = 0 and from 7.64 to 8.06 to 8.37 at _T_ = 1 as _B_ grows from 32 to 64 to 128; average _SR_ increases from 5.86 _×_ to 6.13 _×_ to 6.31 _×_ and from 5.32 _×_ to 5.59 _×_ to 5.70 _×_ , respectively. More importantly, its advantage persists at every budget. Relative to DDTree, the gains span 11.6%–13.8% in _τ_ and 11.4%–12.9% in _SR_ ; relative to Draft-OPD, they span 5.6%–6.9% and 4.5%–6.2%. Thus, the drafter trained with _B_ = 64 transfers to both smaller and larger inference trees without budget-specific retraining.

Unless otherwise stated, the main and crossed experiments use a tree budget of _B_ = 64 non-root nodes, BF16 model weights, SDPA for target-model attention, FlashAttention-2 for the drafter, batch size one, and at most 2,048 generated tokens. Every evaluation configuration uses one NVIDIA H20-96G GPU. We evaluate 128 GSM8K examples, all 164 HumanEval problems, 128 MATH-500 examples, and 80 MT-Bench questions; GSM8K, HumanEval, and MATH-500 are repeated three times and MT-Bench twice. Qwen3 models use their chat template with thinking disabled. Speedup ratios are computed against autoregressive decoding measured under the same runtime configuration as the corresponding speculative run.

**Training configuration.** All runs initialize from the official DFlash checkpoints released at https://huggingface.co/collections/z-lab/dflash. We train online with SpecForge using prompts from the open-perfectblend mixture (Xu et al., 2024): the frozen target model generates rollout responses during training, and the drafter is updated on these target-generated trajectories. Training uses one 8 _×_ H20-96G server, with one GPU assigned to target-model rollout and the remaining seven GPUs assigned to draft-model training. All models use learning rate 10<sup>_−_4</sup> and batch size 4. The measured wall-clock training times on this server are approximately 35 hours for Qwen3-4B, 55 hours for Qwen3-8B, 100 hours for Gemma-4-12B-IT, and 80 hours for Qwen3-Coder-30B-A3B. Every training-objective comparison in Sec. 6.2 uses the same initialization, online data pipeline, and compute budget.
