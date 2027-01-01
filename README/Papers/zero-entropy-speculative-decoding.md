# Zero Entropy Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Morris Yau, Chris Re, Percy Liang
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-15
> - **Identifier:** arXiv:2612.25280v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.25280v1)
> - **Ingest source:** `README/Papers/pdfs/zero-entropy-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2612.25280))
> - **Source SHA-256:** `50b4a426c1adcf168e7a4e03ef69425520c77fa2af1bbca41bee6ffffcbf6b3e`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Gumbo: Gumbel Optimized High-Temperature Speculative Sampling](./gumbo-gumbel-optimized-high-temperature-speculative-sampling.md) — Contrast shared random draws with equality in distribution.
- [SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors](./samepath-full-stack-deterministic-llm-inference-across-gpu-generations-and-vendors.md) — Contrast shared random draws with equality in distribution.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Sequoia: Scalable and Robust Speculative Decoding](./sequoia-scalable-and-robust-speculative-decoding.md) — cited in references (arXiv:2402.12374)
- **Papers:** [Coupling without Communication and Drafter-Invariant Speculative Decoding](./coupling-without-communication-and-drafter-invariant-speculative-decoding.md) — cited in references (arXiv:2408.07978)
- **Papers:** [LLM-42: Enabling Determinism in LLM Inference with Verified Speculation](./llm-42-enabling-determinism-in-llm-inference-with-verified-speculation.md) — cited in references (arXiv:2601.17768)
- **Papers:** [DiFR: Inference Verification Despite Nondeterminism](./2025-karvonen-difr-inference-verification-despite-nondeterminism.md) — cited in references (arXiv:2511.20621)
- **Papers:** [Speculative Sampling via Exponential Races](./speculative-sampling-via-exponential-races.md) — cited in references (arXiv:2504.15475)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (arXiv:2406.16858)
- **Papers:** [List-Level Distribution Coupling with Applications to Speculative Decoding and Lossy Compression](./list-level-distribution-coupling-with-applications-to-speculative-decoding-and-lossy.md) — cited in references (arXiv:2506.05632)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (DOI 10.1145/3620666.3651335)

---

# Zero Entropy Speculative Decoding

Morris Yau  
Percy Liang  
Chris Ré

Stanford University

Correspondence: morrisy@stanford.edu

## Abstract

In speculative decoding, a lightweight draft model proposes a sequence of tokens that a target model then verifies in parallel across the sequence dimension. A key challenge of speculative decoding is the entropy of the target can be large, the distribution is unpredictable, and therefore speculation is statistically challenging. However, by fixing the random bits used for stochastic sampling, the target rollout becomes deterministic. In this work we investigate **Zero Entropy Speculative Decoding**, a natural class of inference algorithms that exploits this fixed randomness to accelerate speculation. Our first algorithm, **Zero Entropy Speculation** (ZE), is an _exact_ decoding algorithm that conditions on the fixed randomness to construct its draft tree. On the ten benchmarks of the DFlash-2 model release for Muse Glimmer 30B on a single H100 GPU, ZE achieves 1.15× the decoding throughput of DFlash-2. Our second algorithm, Monotone Zero Entropy Speculation (MZE), relaxes exactness while providing a certifiable counterfactual guarantee: at every prefix of the returned sequence, the next committed token is at least as likely under the target model as the token the target would draw at that prefix using the fixed randomness. Across 2,111 prompts from ten modern benchmarks, MZE achieves a 1.32× end-to-end decoding speedup over DFlash-2, whilst remaining within 1% of exact decoding in aggregate benchmark accuracy.

## 1 Introduction

Speculative decoding accelerates autoregressive generation by using a lightweight drafter to propose a continuation that the target model checks in parallel, allowing several tokens to be accepted in a single target pass (Leviathan et al., 2023; Chen et al., 2023). Subsequent work has explored drafting with additional prediction heads (Ankner et al., 2024) or with a subset of the target model’s layers (Zhang et al., 2024). DFlash uses a lightweight block diffusion model to propose multiple tokens in one forward pass (Chen et al., 2026). Tree-based methods propose several possible continuations and use tree-structured attention to evaluate them together (Spector & Re, 2023; Miao et al., 2024; Li et al., 2024; Chen et al., 2025).

For stochastic generation, Leviathan et al. and Chen et al. independently developed an acceptance-correction scheme that preserves the target distribution. At a fixed prefix, let $p$ and $q$ denote the target and draft distributions. Given a draft token $Y \sim q$, the scheme accepts $Y$ with probability $\min\{1, p_Y/q_Y\}$. On rejection, it draws a replacement token $i$ with probability proportional to $(p_i - q_i)^+ = \max\{p_i - q_i, 0\}$. The returned token $X \sim p$ agrees with the draft token with probability

$$\Pr[X = Y] = 1 - \mathrm{TV}(p, q), \tag{1}$$

where $\mathrm{TV}(p, q) = \frac{1}{2}\sum_i |p_i - q_i|$. The scheme realizes a maximal coupling of $p$ and $q$, attaining the largest possible probability of agreement. However, that does not mean the coupling is optimal for every draw of the random bits used for stochastic sampling (Daliri et al., 2025; Rowan et al., 2026).

**Verification budget and draft trees.** A critical resource in speculative decoding is the _verification budget_, the number of token positions evaluated in a single target pass. For DFlash-2 on Muse Glimmer 30B, the verification budget is 16, a convention we retain throughout our experiments. Rather than proposing a single continuation, the drafter can propose multiple continuations, increasing the likelihood of accepting a long sequence of tokens. These continuations can be organized into a tree, sharing common prefixes (Spector & Re, 2023; Miao et al., 2024; Li et al., 2024; Chen et al., 2025). The challenge is thus to design tree-construction and coupling rules that maximize the expected acceptance length for a fixed verification budget.

**Conditioning the drafter on fixed randomness.** Fix the target, prompt, and sampling rule. Before generation, draw a random bit string, which we call the _fixed randomness_. It specifies independent uniforms $U_{t,i} \sim \mathrm{Uniform}(0, 1)$ for each output position $t$ and vocabulary token $i$. At a prefix $x_{<t}$, let $p$ and $q$ denote the target and draft distributions, and write $U_t = (U_{t,i})_i$. We consider the exponential-race sampling rule (Kobus & Gündüz, 2025), defined by the transformation

$$\Phi(p; U_t)_i = U_{t,i}^{1/p_i}, \tag{2}$$

The key property of this transformation is that, for any fixed distribution $p$,

$$\Pr_{U_t}\left[\arg\max_j \Phi(p; U_t)_j = i\right] = p_i. \tag{3}$$

Once the randomness is fixed, target generation is deterministic: at each prefix, the next target token is $z_t = \arg\max_i \Phi(p; U_t)_i$. Before evaluating the target, the drafter can predict this token by computing $\arg\max_i \Phi(q; U_t)_i$. If $p = q$, the predictions agree for every realization of the randomness.

Daliri et al. (2025) develop drafter-invariant speculative decoding using communication-free couplings with public randomness. Kobus & Gündüz (2025) study speculative sampling through exponential races and their connection to channel simulation. Parallel Token Prediction exposes sampling randomness as a model input so that future tokens can be predicted conditional on that randomness (Draxler et al., 2026). Concurrent work also uses sampling randomness to construct draft trees. Closest to our setting, DICE adds fixed Gumbel perturbations to scaled draft logits and uses the resulting scores to rank paths in a speculative tree (Zeng & Zanette, 2026).

**Zero Entropy Speculation.** We define Zero Entropy Speculation (ZE), a natural family of algorithms that condition the draft distribution on the fixed randomness. Our contribution is a simple tree-construction rule: ZE replaces each draft probability $q_i$ with a normalized weight

$$\Phi_\beta(q; U_t)_i \propto U_{t,i}^{\beta/q_i}, \qquad \beta > 0, \tag{4}$$

assigning zero weight when $q_i = 0$, and ranks paths by the product of these weights. ZE builds the tree best-first, repeatedly adding the highest-scoring continuation whose parent is already in the tree. For every $\beta > 0$, $\Phi_\beta$ has the same maximizer as $\Phi$; increasing $\beta$ concentrates more weight on this token.

The target verifies these proposals against its own exponential-race draws using the same fixed randomness. Starting from the root, ZE follows matching tokens and appends the first target draw missing from the current node’s children as a _bonus token_ (Figure 2). Put another way, for any choice of the fixed randomn tape, ZE reproduces the target rollout defined by that tape.

**Monotone Zero Entropy Speculation** Exact reproduction of the target draw is one possible requirement. Can a weaker certificate enable faster generation while retaining task performance? We introduce Monotone Zero Entropy Speculation (MZE), which permits a controlled departure from the target draw. At every step, MZE may keep the token selected by the fixed randomness or replace it with an equally or more probable token under the target model. Colloquially,

_Monotonicity: What is the next word you would say? Either I predict it correctly, or I give you another word you were at least as likely to say._

MZE commits the longest path from the root on which every token satisfies the above monotonicity condition, then appends the prescribed target draw at its endpoint as a bonus token (Figure 3). MZE relaxes distributional exactness, and its effect on solution quality is the empirical question we evaluate.

**Connection to verifiable inference.** With the random tape fixed, one target prefill of the generated sequence suffices to check either certificate. Related systems check tokens using synchronized seeds (Karvonen et al., 2025), verify intermediate activations via prefill (Ong et al., 2025; Wang et al., 2026), or replay token windows under a fixed numerical schedule (Gond et al., 2026).

**Performance on Muse Glimmer 30B.** Our evaluation uses the released DFlash-2 drafter for Muse Glimmer 30B (Inco AI, 2026). On the matched release evaluation panel for a single NVIDIA H100, the geometric mean of the plotted ZE throughput ratios is 1.15× relative to DFlash-2, with equal weight per benchmark. Across 2,111 randomly selected prompts from ten modern benchmarks, including SuperGPQA, LiveCodeBench-v6, and MMLU-Pro, the end-to-end comparison gives MZE a 1.32× decoding speedup over DFlash-2, with aggregate benchmark accuracy within 0.85% percentage points of exact decoding. End-to-end latency is the key metric here because changing the decoding rule can change both token throughput and response length.

**Figure 1. Exact decoding throughput on Muse Glimmer 30B.** Across 3,229 prompts from ten benchmarks, aggregate throughput on a single H100 is 179.6 tokens/s for ZE ($\beta = 0.25$), 165.6 for Verify-16 Tree, and 154.3 for DFlash-2. See Fig 4 for breakdown by benchmark.

## 2 Methods

In this section we introduce the methods for Zero Entropy Speculation (ZE) and Monotone Zero Entropy Speculation (MZE) in detail. In particular, we will refer to the guarantee on the rollout as a _certificate_ be it exact decoding or monotonicity.

### 2.1 Fixed randomness and certificates

A drafter P generates a rollout, and a _target_ V checks it using trusted access to the target model. Before generation, the request fixes the target weights $\theta$, random bit string $r$, and _certificate predicate_ $C$. The drafter returns a sequence $x$, and the target evaluates $C(\theta, r, x)$, which returns either ACCEPT or REJECT. The certificate specifies the guarantee on the returned sequence; the drafter chooses how to generate it. We suppress the fixed prompt in the notation.

**Fixed-randomness sampling.** The random string specifies uniforms $u_{t,i} \sim \mathrm{Uniform}(0, 1)$, sampled independently across output positions $t$ and vocabulary tokens $i$ before generation and then held fixed. Write $u_t = (u_{t,i})_i$ and let $r_t$ be the randomness assigned to position $t$. We define

$$z_t = \arg\max_i \Phi(p; u_t)_i = \arg\max_{i: p_i > 0} \frac{\log u_{t,i}}{p_i}, \tag{5}$$

with a fixed rule for ties. This is the exponential-race sampler: for any fixed probability vector $p$, independently sampled uniforms give $z_t \sim p$ (Kobus & Gündüz, 2025). An equivalent implementation uses $\arg\max_{i: p_i > 0}\{\log p_i - \log(-\log u_{t,i})\}$, the Gumbel-max rule (Daliri et al., 2025). The index $t$ always denotes a position in the full output sequence. All proposals for that position use the same fixed uniforms.

**Certificates.** For a returned rollout $x = (x_1, \ldots, x_T)$, let

$$p_t = p_\theta(\cdot \mid x_{<t}), \qquad z_t = \arg\max_i \Phi(p_t; u_t)_i. \tag{6}$$

Thus $z_t$ is the token prescribed by the target and fixed randomness at the submitted prefix. Our two certificates are

$$C_{\mathrm{ZE}}(\theta, r, x) = \mathrm{ACCEPT} \iff x_t = z_t \quad \forall t, \tag{7}$$

$$C_{\mathrm{MZE}}(\theta, r, x) = \mathrm{ACCEPT} \iff p_t(x_t) \ge p_t(z_t) \quad \forall t, \tag{8}$$

with REJECT otherwise. ZE is _exact_, and requires the prescribed target token at every position. MZE allows that token to be replaced by an equally or more probable token under the target. Each comparison uses the actual committed prefix, so subsequent counterfactual draws account for any earlier replacements. This is a local probability guarantee; its effect on task accuracy is evaluated empirically.

## 3 Zero Entropy Speculation

ZE uses the fixed randomness to guide speculation. For a draft distribution $q$ given a candidate prefix, define

$$\Phi_\beta(q; u_t)_i = \frac{\exp(\beta \log u_{t,i}/q_i)}{\sum_{j: q_j > 0} \exp(\beta \log u_{t,j}/q_j)}, \qquad \beta > 0, \tag{9}$$

where $t$ is the position of the proposed next token and $\Phi_\beta(q; u_t)_i = 0$ when $q_i = 0$. The highest-scoring token is exactly $\arg\max_i \Phi(q; u_t)_i$. Thus $\beta$ changes the concentration of the scores without changing the prescribed draft draw. The motivation for the parameter $\beta$ is to not only condition on the fixed randomness, but also balance it against the untransformed draft distribution. For instance, if $\beta = \infty$ the draft distribution becomes a point mass on a single continuation just as it is for the target – a mistake in predicting the first target token would be fatal as there is no additional mass allocated for alternative first tokens.

**Algorithm 1** Zero Entropy Speculation (ZE): one round

**Input:** Current output prefix $x$, target $p_\theta$, drafter $q$, fixed randomness $r$

**Input: Verification budget** $K = 16$ (including the anchor), score parameter $\beta > 0$

- 1: Initialize the draft tree T with root $x$
- 2: At each candidate prefix, transform the draft probabilities using $\Phi_\beta(q; u_t)$
- 3: Score each candidate path by the product of its transformed token weights
- 4: Grow T by repeatedly adding the highest-scoring candidate whose parent is already in T, up to $K - 1$ proposed tokens
- 5: Compute $p_v$ for every node $v$ in T by target tree prefill
- 6: $v \leftarrow x$
- 7: **loop**
- 8: **if** $v$ ends at EOS or the output limit **then**
- 9: **return** $v$
- 10: **end if**
- 11: $t \leftarrow |v| + 1$
- 12: $z \leftarrow \arg\max_i \Phi(p_v; u_t)_i$
- 13: **if** $v$ has no child labeled $z$ **then**
- 14: **return** $v$ followed by $z$
- _⊲_ Append the bonus token
- 15: **end if**
- 16: $v \leftarrow$ the child of $v$ labeled $z$
- 17: **end loop**

**Draft Tree** The draft tree is a set of continuations the drafter predicts that is then verified by the target which selects an exact sample. Each tree node represents the current prefix followed by the proposed tokens on the path to that node; its children represent possible next tokens. Best-first construction scores each path by multiplying its per-token scores and repeatedly adds the highest-scoring candidate whose parent is already in the tree, up to $K - 1$ proposed tokens, where $K$ is the verification budget including the anchor. ZE uses $\Phi_\beta$ as these scores. A target tree-prefill pass computes the next-token distribution at every tree prefix, including the root and leaves. In the algorithms, T denotes this tree; each node $v$ denotes its full output prefix, and $p_v = p_\theta(\cdot \mid v)$. The root is the current rollout $x$, so $|v| + 1$ is the next output position. Neither tree construction nor token commitment extends past an end-of-sequence (EOS) token or the output limit.

Algorithm 1 describes one round of generation. ZE starts from the prompt and repeats the rounds from the updated prefix. ZE follows the prescribed target tokens through the tree, then appends one additional prescribed token at the endpoint. This _bonus token_ uses the target distribution already computed there. If the first prescribed token is absent from the tree, the matched path is empty and the round commits only that token.

## 4 Monotone Zero Entropy

MZE builds its best-first tree using the _untransformed drafter probabilities_. It uses the fixed randomness when checking which branches satisfy the monotone certificate. At each tree prefix, let $p$ be the target distribution and $z = \arg\max_i \Phi(p; u_t)_i$ its prescribed draw. A proposed next token $a$ is admissible exactly when $p(a) \ge p(z)$.

MZE selects the longest path starting at the root for which every proposed token is admissible. We choose the longest path as it maximizes tokens per second throughput which is a natural heuristic for progress.

Among equally long paths, it chooses the one whose final node was inserted first during best-first construction. The path may end at any tree node, and the empty path is allowed. MZE then commits the selected path and a bonus token prescribed by the target at its endpoint. Algorithm 2 summarizes one round.

**Figure 2. Zero Entropy Speculation (ZE).** At each position, the target and drafter share the same fixed randomness. The transformation $\Phi$ determines the target draw, while $\Phi_\beta$ transforms the drafter probabilities used to construct the best-first tree. The target evaluates the entire tree in parallel. Starting from the root, ZE follows the path matching the target’s prescribed draws, committing the longest matching prefix and appending the first unmatched target draw as a bonus token.

**Algorithm 2** Monotone Zero Entropy (MZE): one round

**Input:** Current output prefix $x$, target $p_\theta$, drafter $q$, fixed randomness $r$

**Input: Verification budget** $K = 16$ (including the anchor)

- 1: T ← best-first tree rooted at $x$, using untransformed $q$ and at most $K - 1$ proposed tokens
- 2: Compute $p_v$ for every node $v$ in T by target tree prefill
- 3: **for** each node $v$ in T before EOS and the output limit **do**
- 4: $t \leftarrow |v| + 1$; $z_v \leftarrow \arg\max_i \Phi(p_v; u_t)_i$
- 5: **for** each child of $v$ labelled $a$ **do**
- 6: Mark its incoming edge if $p_v(a) \ge p_v(z_v)$
- 7: **end for**
- 8: **end for**
- 9: $v \leftarrow$ a deepest node reachable from the root using only marked edges; allow the root itself
- 10: Break equal-depth ties by earliest best-first insertion
- 11: **if** $v$ ends at EOS or the output limit **then**
- 12: **return** $v$
- 13: **end if**
- 14: **return** $v$ followed by $z_v$
- _⊲_ Append the bonus token

**Figure 3. Monotone Zero Entropy Speculation (MZE).** A best-first tree is constructed using the untransformed drafter probabilities. At each prefix, let $p$ be the target distribution. The fixed randomness determines the target draw $z = \arg\max_i \Phi_\beta(p; u_t)_i$. A proposed token $a$ is admissible if $p(a) \ge p(z)$, where both probabilities are evaluated under the original target distribution at the same prefix. Among all paths satisfying the monotone certificate, MZE selects the longest, highlighted in blue, and appends the prescribed target draw at its endpoint as a bonus token.

**Theorem (Certificate correctness).** _For every fixed target $\theta$ and random string $r$, ZE and MZE produce rollouts accepted by $C_{\mathrm{ZE}}$ and $C_{\mathrm{MZE}}$, respectively. ZE agrees token for token with target sampling using the same randomness, and is therefore distributionally exact under the prescribed independent random-tape law._

_Proof._ Every token on the selected path satisfies the corresponding certificate by construction, and the bonus token is the prescribed target draw, which satisfies both certificates. These conditions hold at every committed prefix, so the target accepts; induction implies the ZE rollout is equivalent to target sampling under the same randomness. □

## 5 Results

In this section we report results for ZE and MZE for exact decoding and end to end decoding respectively. For MZE, we also report the impact on benchmark accuracy.

### 5.1 Zero Entropy Results

**Experimental setting.** We study Muse Glimmer 30B using the DFlash-2 drafter released by Inco AI (Inco AI, 2026). We follow the target sampling configuration of the release, using temperature 1, top-$k = 64$, top-$p = 0.95$, and high reasoning strength. Our experiments use a single NVIDIA H100 80GB GPU, BF16 precision, and batch size one. We use a verification budget of 16 positions, comprising one committed anchor and up to 15 proposed tokens, and set $\beta = 0.25$ for Zero Entropy Speculation (ZE). We consider two evaluation batteries: one for exact decoding throughput and another for end-to-end decoding speed and benchmark performance.

**Exact decoding throughput.** Figure 1 compares autoregression, DSpark (Cheng et al., 2026), DFlash, DFlash-2, Verify-16 Tree, and ZE across 3,229 matched problems from ten benchmarks: GSM8K, HumanEval, MBPP, MATH-500, MT-Bench, AIME 2025, GPQA Diamond, LiveCodeBench v6, Arena-Hard v2, and AlpacaEval. Generation ends at EOS or 4,096 output tokens. Decode throughput is defined as the total number of committed decode tokens divided by the total decoding time, excluding prompt prefill and the initial target token. Capped responses remain included in the aggregate. Across all ten benchmarks, the plotted throughput of ZE exceeds that of DFlash-2 and Verify-16 Tree. The geometric mean throughput ratios, weighting each benchmark equally, are 1.153× relative to DFlash-2 and 1.087× relative to Verify-16 Tree. The advantage over DFlash-2 ranges from 1.117× on MBPP to 1.178× on AlpacaEval; relative to Verify-16 Tree, it ranges from 1.072× on GSM8K to 1.103× on MBPP.

**Figure 4. Exact decoding throughput.** Decode-only throughput for autoregression, DSpark, DFlash, DFlash-2, Verify-16 Tree, and ZE ($\beta = 0.25$) on 3,229 matched problems across ten benchmarks. Throughput excludes prompt prefill and the initial target token and includes capped responses. The geometric mean of the plotted throughput ratios across benchmarks is 1.153× over DFlash-2 and 1.087× over Verify-16 Tree.

### 5.2 Monotone Zero Entropy Results

**End-to-end evaluation.** We select ten established benchmarks spanning instruction following, general and specialized question answering, multistep reasoning, code generation, and competition mathematics. The evaluation battery contains 2,111 prompts: 256 each from IFBench, MMLU-Pro, SuperGPQA, MedXpertQA–Text, MuSR, LiveCodeBench v6, BigCodeBench-Instruct, and BBEH-Mini, together with all 30 problems from AIME 2026 and all 33 problems from HMMT February 2026. The comparison uses a fixed prompt manifest. Figure 5 presents end-to-end decoding speedups for autoregression, DFlash-2, Verify-16 Tree, ZE, and Monotone Zero Entropy (MZE), accounting for up to 32,000 output tokens, including reasoning. Unlike token throughput, end-to-end decoding speed depends on both the rate of token generation and the length of the generated response. Speedup is defined relative to the time required to decode a response, excluding prompt prefill and initial target-token production.

**End-to-end decoding speed.** ZE has a geometric mean speedup of 1.170× over DFlash-2 and 1.084× over Verify-16 Tree in Figure 5. MZE has the largest plotted speedup on every benchmark, with geometric mean speedups of 1.324× over DFlash-2, 1.227× over Verify-16 Tree, and 4.858× over autoregression. Relative to DFlash-2, the MZE speedups range from 1.220× on AIME 2026 to 1.436× on LiveCodeBench v6. Relative to Verify-16 Tree, they range from 1.141× on AIME 2026 to 1.332× on SuperGPQA. All geometric means in this paragraph weight the ten benchmarks equally.

**Figure 5. End-to-end decoding speedup.** Speedups relative to autoregression across 2,111 prompts from ten benchmarks. Autoregression is normalized to 1× on each benchmark. The comparison accounts for up to 32,000 generated tokens, excluding prompt prefill and initial target-token production from decoding time. MZE has an equal-dataset geometric mean speedup of 1.324× over DFlash-2 and 1.227× over Verify-16 Tree.

**Aggregate benchmark performance.** Benchmark accuracy complements the decoding speed comparison. DFlash-2, Verify-16 Tree, and ZE are distributionally exact, so benchmark evaluation is not required to establish their exactness. Nevertheless, different sampling couplings may yield different realized scores on a finite evaluation set. We report benchmark scores using one response per evaluated problem and benchmark-specific grading of the final answer, retaining capped responses. The aggregate score weights each problem equally, rather than weighting each benchmark equally. In Figure 6, DFlash-2, Verify-16 Tree, and ZE are 57.37%, 57.37%, and 57.22%, respectively. The MZE score is 56.51%, approximately 0.71 percentage points below ZE and 0.85 percentage points below DFlash-2 and Verify-16 Tree, using unrounded values. The latter difference corresponds to 18 fewer correct responses across 2,111 problems.

**Figure 6. Aggregate benchmark accuracy.** Fraction of the 2,111 problems answered correctly across ten benchmarks, using each benchmark’s own grading criteria. MZE answers 1,193 problems correctly, compared with 1,211 for both DFlash-2 and Verify-16 Tree, a difference of 0.85 percentage points.

**Performance by benchmark.** Figure 7 reports the individual benchmark scores. Across the eight benchmarks containing 256 problems, MZE’s accuracy difference relative to DFlash-2 ranges from −2.34 percentage points on MMLU-Pro to +0.39 percentage points on MuSR, with identical scores on BigCodeBench-Instruct. The larger percentage-point differences on AIME 2026 and HMMT February 2026 correspond to small differences in the number of correct answers. On AIME, MZE answers 26 of 30 problems correctly, compared with 27 for DFlash-2 and Verify-16 Tree. On HMMT, MZE answers 23 of 33 correctly, compared with 24 for DFlash-2 and 25 for Verify-16 Tree. A single additional correct answer changes the scores on these benchmarks by 3.33 and 3.03 percentage points, respectively. Given our current computational budget, we evaluate one response per problem; additional independent samples and mathematics benchmark editions would enable more precise comparisons. Appendix A examines the increase in acceptance length accompanying these speedups, changes in generation length, and the frequency of reaching the token cap.

**Figure 7. Performance by benchmark.** Individual benchmark scores for the four labelled methods. Each benchmark contains 256 problems except AIME 2026 and HMMT February 2026, which contain 30 and 33 problems, respectively. A single correct answer changes the scores on these two benchmarks by 3.33 and 3.03 percentage points. Scores include capped responses.

### 5.3 Conclusion and Discussion

Our work points at a critical challenge in speculative inference. The entropy of the target model can be large, naturally incompressible, and therefore hard to speculate. We provide a set of algorithms aimed at mitigating this challenge by exploiting the fixed random tape drawn during inference. Moving forward, we hope to further understand the compressibility of the target distribution, how to train draft models that can exploit this compressibility, and how this may translate into faster speculative decoding.

## Acknowledgments

MY and PL acknowledge support from the Defense Advanced Research Projects Agency (DARPA) Artificial Intelligence Quantified (AIQ) program under Cooperative Agreement HR00112520013. CR acknowledges support from NIH under No. U54EB020405 (Mobilize); NSF under Nos. CCF2247015 (Hardware-Aware), CCF1763315 (Beyond Sparsity), CCF1563078 (Volume to Velocity), and 1937301 (RTML); US DEVCOM ARL under Nos. W911NF-23-2-0184 (Long-context) and W911NF-21-2-0251 (Interactive Human-AI Teaming); ONR under No. N000142312633 (Deep Signal Processing); and Stanford HAI under No. 247183. The views and conclusions expressed in this work are those of the authors and do not necessarily reflect the policies or endorsements of the U.S. Government.

## References

- Zachary Ankner, Rishab Parthasarathy, Aniruddha Nrusimha, Christopher Rinard, Jonathan Ragan-Kelley, and William Brandon. Hydra: Sequentially-dependent draft heads for medusa decoding, 2024. URL `https://arxiv.org/abs/2402.05109`.

- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling, 2023. URL `https://arxiv.org/abs/2302.01318`.

- Jian Chen, Yesheng Liang, and Zhijian Liu. Dflash: Block diffusion for flash speculative decoding, 2026. URL `https://arxiv.org/abs/2602.06036`.

- Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. Sequoia: Scalable, robust, and hardware-aware speculative decoding, 2025. URL `https://arxiv.org/abs/2402.12374`.

- Xin Cheng, Xingkai Yu, Chenze Shao, Jiashi Li, Yunfan Xiong, Yi Qian, Jiaqi Zhu, Shirong Ma, Xiaokang Zhang, Jiasheng Ye, Qinyu Chen, Chengqi Deng, Jiping Yu, Damai Dai, Zhengyan Zhang, Yixuan Wei, Yixuan Tan, Wenkai Yang, Runxin Xu, Yu Wu, Zhean Xu, Xuanyu Wang, Muyang Chen, Rui Tian, Xiao Bi, Zhewen Hao, Shaoyuan Chen, Huanqi Cao, Wentao Zhang, Anyi Xu, Huishuai Zhang, Dongyan Zhao, and Wenfeng Liang. Dspark: Confidence-scheduled speculative decoding with semi-autoregressive generation, 2026. URL `https://arxiv.org/abs/2607.05147`.

- Majid Daliri, Christopher Musco, and Ananda Theertha Suresh. Coupling without communication and drafter-invariant speculative decoding, 2025. URL `https://arxiv.org/abs/2408.07978`.

- Felix Draxler, Justus Will, Farrin Marouf Sofian, Theofanis Karaletsos, Sameer Singh, and Stephan Mandt. Parallel token prediction for language models, 2026. URL `https://arxiv.org/abs/2512.21323`.

- Raja Gond, Aditya K Kamath, Ramachandran Ramjee, and Ashish Panwar. Llm-42: Enabling determinism in llm inference with verified speculation, 2026. URL `https://arxiv.org/abs/2601.17768`.

- Inco AI. DFlash 2: Keep Drafting Parallel, August 2026. URL `https://inco.ai/blog/dflash2/`.

- Adam Karvonen, Daniel Reuter, Roy Rinberg, Luke Marks, Adrià Garriga-Alonso, and Keri Warr. Difr: Inference verification despite nondeterminism, 2025. URL `https://arxiv.org/abs/2511.20621`.

- Szymon Kobus and Deniz Gündüz. Speculative sampling via exponential races, 2025. URL `https://arxiv.org/abs/2504.15475`.

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett (eds.), _Proceedings of the 40th International Conference on Machine Learning_, volume 202 of _Proceedings of Machine Learning Research_, pp. 19274–19286. PMLR, 23–29 Jul 2023. URL `https://proceedings.mlr.press/v202/leviathan23a.html`.

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. Eagle-2: Faster inference of language models with dynamic draft trees, 2024. URL `https://arxiv.org/abs/2406.16858`.

- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3_, ASPLOS ’24, pp. 932–949. ACM, April 2024. doi: 10.1145/3620666.3651335. URL `http://dx.doi.org/10.1145/3620666.3651335`.

- Jack Min Ong, Matthew Di Ferrante, Aaron Pazdera, Ryan Garner, Sami Jaghouar, Manveer Basra, Max Ryabinin, and Johannes Hagemann. Toploc: A locality sensitive hashing scheme for trustless verifiable inference, 2025. URL `https://arxiv.org/abs/2501.16007`.

- Joseph Rowan, Buu Phan, and Ashish Khisti. List-level distribution coupling with applications to speculative decoding and lossy compression, 2026. URL `https://arxiv.org/abs/2506.05632`.

- Benjamin Spector and Chris Re. Accelerating llm inference with staged speculative decoding, 2023. URL `https://arxiv.org/abs/2308.04623`.

- Ke Wang, Zishuo Zhao, Xinyuan Song, Zelin Li, Libin Xia, Chris Tong, Bill Shi, Wenjie Qu, Eric Yang, and Lynn Ai. Verillm: A lightweight framework for publicly verifiable decentralized inference, 2026. URL `https://arxiv.org/abs/2509.24257`.

- Guanning Zeng and Andrea Zanette. Speculative decoding is less speculative than you think, 2026. URL `https://arxiv.org/abs/2611.27891`.

- Jun Zhang, Jue Wang, Huan Li, Lidan Shou, Ke Chen, Gang Chen, and Sharad Mehrotra. Draft and verify: Lossless large language model acceleration via self-speculative decoding. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pp. 11263–11282. Association for Computational Linguistics, 2024. doi: 10.18653/v1/2024.acl-long.607. URL `http://dx.doi.org/10.18653/v1/2024.acl-long.607`.

## A Acceptance and Generation Lengths

We examine acceptance lengths and response lengths on the End-to-End battery described in Section 5.1, comprising 2,111 prompts across ten benchmarks. All comparisons use a verification budget of 16 positions, including the committed anchor and up to 15 proposed tokens. The statistics use a common cutoff of 32,000 generated tokens and retain capped responses and final partial verification rounds.

**Acceptance length.** Figure 8 reports the mean number of accepted draft tokens per verification round, excluding the anchor and bonus token. Within each benchmark, acceptance length is defined as the total number of accepted draft tokens divided by the total number of verification rounds. Averaging the ten displayed benchmark means equally yields 3.56, 3.90, 4.31, and 5.79 accepted tokens for DFlash-2, Verify-16 Tree, ZE, and MZE, respectively. The plotted ZE series indicates increases of 21.1% over DFlash-2 and 10.6% over Verify-16 Tree. MZE increases mean acceptance length by 62.5% over DFlash-2 and 48.3% over Verify-16 Tree, with improvements on all ten benchmarks. Relative to DFlash-2, the increase ranges from 44.2% on BigCodeBench-Instruct to 87.1% on MedXpertQA–Text.

**Figure 8. Mean acceptance length.** Accepted draft tokens per verification round, excluding the committed anchor and bonus token. Each bar shows the corresponding benchmark mean.

**Acceptance-length distribution.** Figure 9 shows the distribution of acceptance lengths on SuperGPQA. The fraction of rounds accepting zero draft tokens is 18.8% for DFlash-2, 12.0% for Verify-16 Tree, 6.8% for ZE, and 4.8% for MZE. The corresponding median acceptance lengths are 2, 3, 4, and 5 tokens. ZE primarily reduces the frequency of short acceptances, whereas MZE also increases the frequency of long acceptances. MZE accepts at least ten draft tokens in 19.6% of rounds, compared with 8.6% for DFlash-2 and 9.0% for Verify-16 Tree. Full-length acceptance of 15 draft tokens occurs in 9.1% of MZE rounds, compared with 3.4%, 3.5%, and 3.0% for DFlash-2, Verify-16 Tree, and ZE, respectively.

**Generation length.** Figure 10 reports mean generated tokens per response, including reasoning tokens. The prompt-weighted means of the plotted series are 4,739 for DFlash-2, 4,731 for Verify-16 Tree, 4,732 for ZE, and 5,315 for MZE. MZE generates longer responses on average than DFlash-2 on all ten benchmarks and than Verify-16 Tree on nine of ten. Relative to DFlash-2, the increase in mean response length is 12.1% across the full battery, ranging from 1.9% on HMMT February 2026 to 33.5% on AIME 2026. At the 32,000-token cutoff, 29 DFlash-2 responses (1.37%), 28 Verify-16 Tree responses (1.33%), and 75 MZE responses (3.55%) reach the token limit.

**Figure 9. Acceptance-length distribution on SuperGPQA.** Fraction of verification rounds accepting each possible number of draft tokens, from 0 to 15, excluding the bonus token. Each histogram is normalized by the number of represented rounds.

**Figure 10. Mean generation length.** Mean number of generated tokens per response, including reasoning and final-answer tokens, with a 32,000-token cutoff. Capped responses remain included.

**Acceptance length versus completion cost.** Longer acceptances need not translate proportionally into faster completion, since both the number of tokens committed per round and the number of tokens generated per response matter. Across all verification rounds, including the bonus token but excluding the initial target token, DFlash-2, Verify-16 Tree, and MZE commit on average 4.64, 5.03, and 6.90 tokens per round, respectively. Thus MZE commits 48.5% more tokens per round than DFlash-2, but also generates approximately 12.1% more tokens.
