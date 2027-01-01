# What Must Match for Reproducible Speculative Decoding? Auditing Tokens, Target State, and Draft Trees

> **Paper metadata**
>
> - **Authors:** Yingwei Zhang
> - **Venue/status:** Research Square preprint
> - **Published:** 2026-12-23
> - **Identifier:** DOI 10.21203/rs.3.rs-12228872/v1
> - **Canonical source:** [Primary record](https://api.crossref.org/works/10.21203/rs.3.rs-12228872/v1) · [Publication](https://doi.org/10.21203/rs.3.rs-12228872/v1)
> - **Ingest source:** `README/Papers/pdfs/what-must-match-for-reproducible-speculative-decoding-auditing-tokens-target-state-and-draft-trees.pdf` ([PDF](https://assets-eu.researchsquare.com/files/rs-12228872/v1_covered_5c77271f-851d-4b03-9f72-57aee11d843c.pdf?c=1798047194))
> - **Source SHA-256:** `13392c42d16d3fe40fea931c8e6abcd65e1a9278c7de43183330af79795ec87d`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

The manuscript is a Research Square preprint. Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Evaluating Losslessness in Speculative Decoding Under Finite-Precision Inference](./evaluating-losslessness-in-speculative-decoding-under-finite-precision-inference.md) — Check reproducibility beyond a one-token or aggregate throughput comparison.
- **Papers:** [Coupling without Communication and Drafter-Invariant Speculative Decoding](./coupling-without-communication-and-drafter-invariant-speculative-decoding.md) — cited in references (arXiv:2408.07978)
- **Papers:** [LLM-42: Enabling Determinism in LLM Inference with Verified Speculation](./llm-42-enabling-determinism-in-llm-inference-with-verified-speculation.md) — cited in references (arXiv:2601.17768)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)
- **Papers:** [Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference](./2026-qin-vosti-specifying-implementing-verifying-deterministic-llm.md) — cited in references (arXiv:2609.38981)
- **Papers:** [SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors](./samepath-full-stack-deterministic-llm-inference-across-gpu-generations-and-vendors.md) — cited in references (arXiv:2612.11575)
- **Papers:** [Correctness Forensics for Batch Speculative Decoding: Diagnosing the Ragged Tensor Problem](./correctness-forensics-for-batch-speculative-decoding-diagnosing-the-ragged-tensor.md) — cited in references (arXiv:2510.22876)

---

# What Must Match for Reproducible Speculative Decoding? Auditing Tokens, Target State, and Draft Trees

Yingwei Zhang

2024120902028@std.uestc.edu.cn

University of Electronic Science and Technology of China, Chengdu, China

Corresponding author

## Abstract

A speculative decoder can pass a reproducibility check and still fail the task for which the check was designed. We study three such gaps using paired runs of a serving engine and controlled interventions in small language models. First, at temperature 0.6, vLLM with each of two target models reproduced its own speculative output in 123 comparisons but matched serial sampling in none. Sharing the target sampling rule across modes restored agreement on these repeated tests of eight prompts. Second, after a single change in reduction order, the first token mismatch occurred *after* the changed step in 72 of 80 divergent Qwen3 trajectories and 91 of 99 divergent SmolLM2 trajectories. In four cases across two studies, even the selected token’s FP32 log-probability matched at the intervention while cached keys or values differed. Third, 384 paired runs matched the serial target, yet replay from the serial trajectory disagreed with 76 online draft trees and nine commit lengths. We show how to choose what to compare when the goal is to reproduce a sample, resume generation, or reconstruct speculative execution.

**Keywords:** speculative decoding; numerical reproducibility; delayed visibility; KV cache; LLM inference

**Research Article**

**Posted Date:** December 23rd, 2026

**DOI:** https://doi.org/10.21203/rs.3.rs-12228872/v1

**License:** This work is licensed under a Creative Commons Attribution 4.0 International License. Read Full License

**Additional Declarations:** The authors declare no competing interests.

## 1 Introduction

Consider an engineer validating a speculative decoder against a serial autoregressive (AR) reference. The service returns the expected token with exactly the expected log-probability. Can the engineer save its cache and resume from there? In one of our Qwen3 runs, these two values agreed at step 5, while keys or values in 27 layers differed. The paths emitted the same tokens through step 9. At step 10 one emitted token 6801 and the other emitted 1817. Restoring the reference score vector at step 5 left the later mismatch intact. Restoring the reference cache column instead removed it.

A different problem arises when using serial traces to evaluate speculative execution offline. Suppose we have verified every token, the selected log-probabilities, and the final target cache. Can we infer how many tokens the online decoder committed in each verification round? In a trace we examine below, the online draft omitted a candidate that the offline draft included. Both returned exactly the same target sequence. Only the offline replay predicted that the round would advance two positions.

These examples matter because speculative decoding assigns different roles to the draft and target models. The draft proposes continuations, often organized as a tree, while the target decides which tokens to emit (Leviathan et al., 2023; Miao et al., 2024; Li et al., 2025). A distributional guarantee leaves open how two algorithms use the same random seed. Even when that choice is fixed, finite-precision computations can depend on the layout of the verification batch (He & Thinking Machines Lab, 2025; Wang et al., 2026). Separating these effects requires a reference for the random draws, a reference for the arithmetic, and a definition of the state that the next operation consumes.

We first isolate a cross-mode sampling failure that a within-mode batch test misses. We then use a one-step intervention and independent substitutions of scores and cache entries to measure how often a numerical change becomes visible only in later tokens. Finally, we compare actual online proposals with proposals reconstructed at the same positions on a verified target trajectory. Together, these experiments give counterexamples to three tempting inferences about reproducibility. They also indicate which additional observations would reveal each failure.

Table 1: The comparison depends on the operation being reproduced. Each row assumes fixed model and decoding settings. Agreement in a column applies only at the positions actually checked.

| Operation | Compare | What could still differ? |
|---|---|---|
| Replay a sample | Token IDs, stop position and, when consumed, selected scores | Unselected logits and cache entries on that same prefix |
| Resume the target | Pending token, logical position and key, live target state including committed K/V | Draft history, auxiliary features and proposed siblings |
| Replay a round | Ordered candidate IDs and tree edges at the same prefix, action and commit length | Physical schedule, kernel times and memory traffic |

## 2 What does a match certify?

**A reference execution.** Fix the prompt, weights, tokenizer, numerical format, GPU target, compiled kernels, sampler settings, and stopping rule. We compare executions within a single-device stack. Let prefill emit $y_0$. At decode step $t \ge 1$ the reference consumes $y_{t-1}$, appends one column of keys and values across the target layers, and produces a logit vector $z_t$. Write $C_t$ for the ordered, committed cache, excluding uncommitted speculative rows. With a logical random key $u_t$ and sampling rule $S$,

$$
\begin{aligned}
(z_t, c_t) &= F(C_{t-1}, y_{t-1}, t),\\
C_t &= C_{t-1} \,\|\, c_t,\\
y_t &= S(z_t, u_t).
\end{aligned}
\tag{1}
$$

We suppress the prompt length in the position index. The selected score $\ell_t$ is the log-probability reported for $y_t$ under the specified scoring convention. In our controlled arithmetic experiments it is the selected entry of FP32 log-softmax. A cached prefix ending at $y_{t-1}$ and the pending token $y_t$ together specify where decoding resumes.

**Three comparisons.** A within-mode comparison varies batch layout while the algorithm stays fixed. A cross-mode comparison holds the logical request fixed and switches between serial and speculative decoding. A proposal comparison asks whether an online draft and an offline reconstruction present the same ordered candidate tree at a visited prefix. Table 1 describes the corresponding observables. A difference in a rarely used cache entry may never affect a finite suffix. A difference in an unused sibling may leave even the commit length unchanged. These observations prevent us from treating the three comparisons as interchangeable measures of accuracy.

**Sampling agreement.** For example, a sampler can map a request key, absolute position and vocabulary index to a Gumbel variate $g_{t,i}$ and take $\arg\max_i (z_{t,i}/T + g_{t,i})$ at temperature $T > 0$. This expression assumes a fixed candidate set and tie rule. With ideal independent Gumbels it draws from the target categorical law. Pathwise comparison only requires both executions to apply the same finite mapping to the same inputs. A probability-ratio acceptance test can preserve the target law with a different mapping (Daliri et al., 2024). A fixed seed by itself specifies neither the mapping nor which draw a verification row consumes.

**Proposition 1** (A sufficient condition for target replay). *Assume identical prefill state and pending token. For each reachable node of a finite draft tree, suppose that verification on its ancestor path returns exactly the serial reference logits and new cache column for that logical prefix. Suppose the verifier uses the reference draw and scoring function at each position, follows a matching child if one exists, and emits the target draw at the first miss or leaf. Each round commits exactly the consumed path, leaves all other live target state unchanged, makes progress, and respects the same stopping rule. Then tokens, selected scores and committed target state agree with serial decoding at every round boundary, for any sequence of such trees.*

*Proof.* At the start of a round, the root consumes the serial pending token. The node hypothesis gives the same logits and column as Eq. (1). The common draw therefore selects the same token and score. If a child is followed, its ancestor path is precisely the extended serial prefix, so the argument repeats. At a miss, leaf, or stop, the commit rule retains exactly the columns computed on this path. The last emission remains pending if decoding continues. This restores the hypothesis for the next round. Progress and the common stopping rule complete the induction.

The proposition identifies a dependency that an implementation can test. It places no equality constraint on the proposals of two drafters. It also does not establish that an arbitrary kernel satisfies the node hypothesis. Our controlled tree implementation uses a fixed reduction order, absolute positions, ancestor masking, and attention blocks indexed by logical prefix position. We measure its behavior separately from the serving engine.

## 3 A batch test can miss a change in sampling

**An aggregate score can hide changes to individual requests.** We begin with paired serving records for 64 GSM8K problems (Cobbe et al., 2021). A Qwen3-0.6B target (Yang et al., 2025) ran with EAGLE-3 in vLLM 0.35.0 (Kwon et al., 2023) on an RTX 4060 Laptop GPU. With batch invariance disabled, changing the batch size from 1 to 32 at temperature zero changed 48 token sequences and 34 extracted answers, with a generation budget of 192 tokens. The number scored correct fell from 12 to 11. The one-question net difference hides seven changes of correctness. Four correct answers became incorrect and three incorrect answers became correct. These counts follow from the logged flip total and the two endpoint scores. Appendix A gives the calculation and scoring limitations.

**Keeping the algorithm fixed.** To separate batch effects from the choice of sampler, we analyze a second set of runs on an NVIDIA A800 with Qwen3-1.7B and Qwen3-8B. Both serial AR and EAGLE-3 used the engine’s batch-invariant mode with the same matrix multiplication plugin and BF16 weights. At $T = 0.6$, the within-mode test compared each speculative request with a standalone speculative run of the same prompt and seed. We then kept the speculative configuration and changed the reference to standalone AR.

Table 2: Agreement with the specified single-request reference in vLLM at $T = 0.6$. Each entry gives matching request instances out of three repetitions of batches of 1, 8 and 32. The three archived counters for token sequences, selected scores and target-cache digests agree in each cell. Eight prompts recur across slots and repetitions.

| EAGLE-3 verification | Reference | Qwen3-1.7B | Qwen3-8B |
|---|---|---|---|
| Native rejection | EAGLE-3, native rejection | 123/123 | 123/123 |
| Native rejection | Serial AR | 0/123 | 0/123 |
| Target-coupled verification | Serial AR | 123/123 | 123/123 |

The first two rows of Table 2 differ in the question asked of the verifier. An engine can reproduce its own sampling decisions across batch sizes while making different decisions from the serial sampler. Because different tokens also change the inputs to later layers, the mismatched final caches in the second row alone tell us little about rounding on a common prefix.

**Changing the coupling.** The serial path draws from processed target scores with a position-keyed Gumbel sampler. The native speculative path uses a probability-ratio test. For eligible stochastic requests with complete drafts, we modified the latter to call the target sampler with the corresponding positions and seeds, compare each proposed token with that draw, and emit the target token at the first disagreement. When all candidates agree, the extra target draw supplies the next token. Greedy or incomplete requests retain native handling. This change recovered agreement in the archived comparisons. We have no per-row dispatch log establishing how often a fallback ran.

The eight prompts and fixed keys make this a regression test with repeated scheduling configurations. The archives contain comparison summaries rather than complete per-request tensors. The score comparison used equality of lists of floating-point values, and the KV test compared hashes of the recorded effective prefixes. We reserve claims about FP32 bit patterns for the controlled implementation below. We make no throughput claim for the Python verification change.

## 4 When does a numerical change reach the output?

A change in the sampling rule can obscure a change in arithmetic. We now fix the random draws by logical position and intervene on a single forward pass. The intervention ends immediately. Any later effect must travel through the token history or the retained state, given the fixed sampler and the absence of other persistent state in this evaluator.

### 4.1 Separating current scores from persistent state

We use Qwen3-0.6B and SmolLM2-360M-Instruct (Ben Allal et al., 2025) on the RTX 4060 Laptop GPU. We use a custom BF16 target evaluator with the same arithmetic before and after the intervention. The first study uses the same 64 GSM8K training questions for both models, with 16 logical keys per prompt and temperature 1. We sample $y_0$ at prefill, then decode 16 steps. At step $s = 5$ only, we split each feed-forward down-projection along its input channels into equal halves. Instead of one reduction, we sum two BF16 partial outputs. This computes the same linear map in exact arithmetic. The weights, token prefix and position keys stay fixed.

Let $z, c$ denote the reference logits and newly written column at $s$, and $\tilde{z}, \tilde{c}$ their modified values. From the same pre-step cache we run four continuations. In each, the score vector chooses the current token and the column becomes part of the persistent state.

$$
\underbrace{(z, c)}_{\text{reference}} \qquad
\underbrace{(\tilde{z}, \tilde{c})}_{\text{joint change}} \qquad
\underbrace{(\tilde{z}, c)}_{\text{scores only}} \qquad
\underbrace{(z, \tilde{c})}_{\text{cache only}}. \tag{2}
$$

These are diagnostic substitutions. The two mixed pairs need not be outputs of an ordinary forward pass. Each continuation uses its own emitted tokens and the original operator from $s + 1$ onward. We compare through step 16 or the first reference end-of-sequence token. All 1,024 paths per model had the entire 12-position comparison window available.

**An exact check on attribution.** Let $D$ denote a current token mismatch under the modified scores, $K$ a subsequent mismatch in the cache-only branch, and $J$ any token mismatch under the joint change. Pathwise,

$$
J = D \cup (D^c \cap K). \tag{3}
$$

On $D^c$, the joint and cache-only branches enter the next step with the same token, cache and key, so their entire continuations agree. The scores-only branch then has exactly the reference inputs. On $D$, the joint path has already diverged. This identity specifies which counterfactuals to compare without assuming independence between $D$ and $K$.

### 4.2 Most observed first mismatches are delayed

The modified step changed at least one target KV layer in all 1,024 trajectories per model. In each model, only eight changed the current token. The subsequent eleven steps revealed 72 additional mismatches for Qwen3 and 91 for SmolLM2 (Figure 1). Among trajectories that diverged, the delayed share was $72/80 = 90.0\%$ and $91/99 = 91.9\%$, respectively. Resampling whole prompts gives descriptive 95% intervals of [83.6, 95.8]% and [85.9, 97.2]%. The corresponding fractions of *all* trajectories with delayed divergence were 7.0% and 8.9%. Both quantities depend on the observation horizon. Appendix E extends this test to a second hardware stack, four models and windows of up to 64 positions on math, code and dialogue prompts.

Figure 1: Time to first token mismatch after a single change of reduction order. Each bar counts trajectories, with 1,024 per panel. Offset zero is the modified step. The remaining 944 Qwen3 and 925 SmolLM2 trajectories had no token mismatch by the end of observation.

The cache-only substitution produced 72 and 92 mismatches. The extra SmolLM2 case illustrates the overlap in Eq. (3). The original intervention changed the immediate decision, and retaining just the modified column still led to a later change. Counting both would duplicate one trajectory. When the current token matched, restoring the reference column removed all later token mismatches in the scores-only branch.

### 4.3 Changing the operator and the position

We next use 24 inputs comprising eight math questions, eight technical excerpts and eight Python excerpts. Each prompt has 12 new keys. We intervene separately at steps 2 and 9 on each path and follow the next seven decisions. The two windows for a key share the same reference. We designed this follow-up after inspecting the first study and reused inputs from earlier development. The goal is to compare mechanisms.

Table 3: One-step interventions in 576 paired windows per row and model. KV counts windows with any changed target cache byte at the intervention. Now and Later count disjoint first token mismatches in the joint branch. Cache counts mismatches after restoring the reference score vector at the intervention.

| Changed operator | Qwen3-0.6B KV | Qwen3-0.6B Now | Qwen3-0.6B Later | Qwen3-0.6B Cache | SmolLM2-360M KV | SmolLM2-360M Now | SmolLM2-360M Later | SmolLM2-360M Cache |
|---|---|---|---|---|---|---|---|---|
| Feed-forward projection | 576 | 7 | 40 | 40 | 576 | 12 | 45 | 45 |
| Attention block size | 377 | 1 | 24 | 24 | 247 | 2 | 17 | 18 |
| Native linear operations | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Output projection only | 0 | 6 | 0 | 0 | 0 | 4 | 0 | 0 |

Reducing the attention block size from 64 to 32 also produced delayed mismatches. Replacing the custom linear operations with the native linear path produced no observed changes in this setting. The output projection provides a negative control for the cache mechanism. It reads the last hidden state after the target has produced the KV columns. Splitting this projection changed several current decisions but caused no later first mismatch (Table 3). The result distinguishes a change that can persist through the cache from one that can propagate only through a newly chosen token.

**Does checking the selected score close the gap?** We searched both studies for joint paths where the token and selected FP32 log-probability matched at the modified step yet a later token differed. Table 4 lists all four cases. The selected score was compared by its 32-bit representation. The full logit vector differed in every case. Replacing it with the reference vector and retaining only the altered column reproduced the same first mismatch position in free continuation. This is an existence result for a particular logging rule. The intervening scores need not agree, and we did not estimate the frequency of such failures under production scheduling.

Table 4: Equal current token and selected score with different subsequent tokens. The layer count includes any layer with a changed key or value. IDs identify the paired streams in the supplementary records.

| Model | Intervention | Step | Layers | First mismatch | Stream ID |
|---|---|---|---|---|---|
| Qwen3 | Feed-forward | 5 | 27 | 10 | 14100002 |
| Qwen3 | Feed-forward | 9 | 27 | 14 | 15400489 |
| SmolLM2 | Feed-forward | 2 | 31 | 9 | 15400203 |
| SmolLM2 | Attention | 2 | 6 | 7 | 15400228 |

## 5 What can a partial cache repair recover?

One might respond to a known numerical discrepancy by overwriting the affected cache column. This works if the correction occurs before later columns read it and the current token already agrees. A service may instead discover the discrepancy several steps later. An intervening step can attend to the changed column and write a different column of its own, even when it emits the reference token.

**Delayed intervention.** We revisit the first study at the end of step 9. We retain the 996 Qwen3 and 984 SmolLM2 trajectories still matching the reference tokens and eligible to continue. We deliberately condition on survival under the joint change. We copy reference columns into the altered cache while preserving the remaining columns exactly as they were. With the same logical draws we ask whether the first token mismatch occurs during steps 10–16. All five rewritten columns come from the same reference path. Partial combinations may be unreachable in a standard execution.

Table 5: Paired outcomes after copying only the step-5 column at the end of step 9. Removed and Introduced track opposite changes on the same streams. The last column gives the change in mismatch frequency in percentage points with a prompt bootstrap interval.

| Model | Eligible | No copy | Copy one | Removed | Introduced | Change (pp) |
|---|---|---|---|---|---|---|
| Qwen3 | 996 | 52 | 55 | 21 | 24 | +0.30 [−1.01, 1.71] |
| SmolLM2 | 984 | 59 | 69 | 27 | 37 | +1.02 [−0.61, 2.72] |

The net changes in Table 5 are small and both intervals include zero. The paired counts reveal a different property. For example, the single-column repair on SmolLM2 resolved 27 mismatches while introducing 37 among previously matching continuations. Thus a repair can affect which individual requests reproduce even if the average changes little.

**A counterexample with nested repairs.** For SmolLM2 stream 14100642 we copy the earliest $k$ columns from the five-column interval. For $k = 0, 1, 3, 5$, the first mismatch respectively occurs at step 15, never in the window, at step 15, and never in the window. All four free continuations survive in the records. At step 15 the token IDs are 623, 260, 623 and 260, with 260 as the reference. Increasing the number of correct columns can therefore break token agreement for a fixed draw. This example concerns column replacement without recomputing descendants. It does not apply to restoring a trusted prefix and causally recomputing the entire suffix.

We found this alternating pattern retrospectively on five Qwen3 and thirteen SmolLM2 streams. Four of the SmolLM2 examples have all four free continuations saved. The other cases use first mismatch detection along the reference prefix (Appendix B). The search establishes a counterexample and cannot estimate the probability that an operational repair policy would fail.

## 6 Can a matching target reproduce the draft?

**Online and offline paths.** We compare serial AR with an online schedule that cycles through a single target step, a two-token draft chain, a two-child tree, a seven-node tree, a two-child tree and a single target step. The seven-node tree contains a root and two branches of depth three. We use a Qwen3-0.6B target and an EAGLE-3 drafter, with four logical streams processed together per prompt at temperature 1. We record target features on the AR path. At each prefix we use those features to reconstruct the candidates for every action. For the comparison we select only the position and action *actually visited* online. Thus one disagreement cannot shift all subsequent comparisons to the wrong prefix.

There are 32 GSM8K prompts with 24 output tokens and 64 synthetic arithmetic prompts with eight, collected in two equal waves. Fixed budgets disable natural stopping in this comparison. The 384 paired streams cover 5,120 emitted positions. For each stream the AR and online paths agree on every token, the digest of the selected FP32 score sequence, and the final digests of the valid target K and V arrays. These are endpoint cache checks. We do not infer per-step equality of every intermediate tensor from the final hashes.

Figure 2: One observed round, stream 93, zero-based output index 21. The target draw is 3984. Online verification misses it and emits it immediately. Offline replay finds a matching child, then emits 17090 at the leaf. Both paths ultimately produce the same target tokens.

**A mismatch that changes progress.** The round in Figure 2 illustrates why replaying the target is insufficient for predicting the number of verification rounds. At the current node a matching child lets the verifier consume another target row. Without that child it can still emit the correct token, but the next round must consume it. More generally a difference in an unvisited child need not change progress at all.

Table 6: Online proposals versus reconstruction from AR features at visited non-AR rounds. The last two columns count rounds. The control changes the visited trajectory, so its denominator differs.

| Draft execution | Streams | Rounds | Different trees | Different advances |
|---|---|---|---|---|
| Batched, first collection | 192 | 1,182 | 45 | 6 |
| Batched, second collection | 192 | 1,178 | 31 | 3 |
| Batched, pooled | 384 | 2,360 | 76 | 9 |
| Controlled, same inputs | 384 | 2,356 | 0 | 0 |

The 76 candidate disagreements span 66 streams. Nine streams each have one disagreement in the number of emitted tokens (Table 6). In a follow-up, we generated proposals one request at a time, fused target features one token at a time, and wrote draft cache entries individually. We also obtained the replay features by a full causal pass with target token and cache checks. These changes together sufficed on these inputs. The comparison cannot identify which individual change mattered. We used the slower execution as a diagnostic control and did not measure a deployment advantage.

## 7 Implications for evaluation

**Choose a comparison that matches the intended use.** For a service promising repeatable samples, first compare against the promised reference mode at matched logical draws. If tokens differ, replay the same prefix and compare the processed target scores and draw mapping before attributing the change to arithmetic. For resumption, record the pending token, the logical length, the next draw index and a digest of each live layer’s keys and values. Check these at the point where execution will move to another worker or mode. For offline evaluation of speculative schedules, additionally log candidate IDs, tree edges, the actual action and the number of committed tokens. This last record permits an offline evaluator to test whether it reconstructs the visited round before extrapolating to other actions.

**Can a checker find the affected suffix?** We tested a restricted checker on 32 further math prompts, with eight keys per prompt and five paired conditions on each model. It uses a trusted prefill and assumes that only attention and the output projection may change. It examines local operator inputs and outputs and replays unresolved positions before regenerating a retractable suffix (Appendix C). Of 2,560 comparisons, 1,902 showed a KV or logit difference and 125 changed a token. In 94 of the 125, the first numerical change preceded the first changed token. The checker localized the first visible difference or its absence and restored the measured state in every case. A simpler retrospective check using layer outputs and the output projection also localized every case in this set. These observations support the distinction between detection times but provide no measured advantage for the more complex checker.

## 8 Related work

**Reproducing target draws.** Speculative sampling and tree verification exploit cheap proposals while preserving the target distribution under their respective assumptions (Leviathan et al., 2023; Miao et al., 2024). Drafter-invariant coupling explicitly addresses sample identity (Daliri et al., 2024). DICE exploits known verification randomness to improve draft allocation (Zeng & Zanette, 2026). SamePath combines position-keyed verification, accepted-path state updates and fixed arithmetic schedules across hardware (Wang et al., 2026). Our coupling test illustrates the failure of a particular within-mode audit to establish cross-mode identity. Our distinct question about the draft is whether the actual candidate set and progress can be recovered even *after* target agreement is verified.

**Numerical state and verification.** Batch-invariant kernels control arithmetic across input shapes (He & Thinking Machines Lab, 2025). Vosti specifies deterministic logits across scheduling and paged-cache operations and verifies components of its implementation (Qin et al., 2026). LLM-42 already recognizes that matching tokens may coexist with different cached state and replaces cache entries during verification (Gond et al., 2026). Our substitutions measure the effect of retaining only the changed column and expose a limitation of partial replacement after dependent columns have been written. Related work examines reference-preserving execution in quantized decoders (Li, 2026) and position and mask errors in ragged speculative batches (Zhang et al., 2025). We deliberately hold indexing and masking fixed in the one-step studies. The interventions isolate effects possible even with those mechanisms functioning as intended.

## 9 Limitations and conclusion

Our serving comparisons reuse a small set of prompts. The controlled studies use small dense models, short continuations and deliberately chosen arithmetic changes. They establish failure modes within a stack. On a second hardware stack, we used an independent evaluator to test four small models on math, code and dialogue prompts. For the one-step feed-forward intervention, most first token mismatches were again delayed in windows of up to 64 positions (Appendix E). None of these studies establishes the incidence of these failures on a production scheduler, their transfer to multi-GPU execution, or an effect on long-form answer quality. The experiments were conducted in stages, with later controls informed by earlier findings. The bootstrap intervals describe variation across the sampled prompts, without correction for exploratory comparisons. The different stacks support different parts of the argument, so their sample counts cannot be pooled.

The practical lesson is to validate what the next computation will read. Matching samples across batch layouts leaves the choice of coupling unresolved. Matching the current token and its selected score leaves the next step’s cache unresolved. Even matching target outputs and final cache digests leaves the speculative work schedule unresolved. Each gap has a concrete witness in the paired records.

**Use of AI tools.** AI assistants were used during this project. Claude contributed to the design and review of the generalization study in Appendix E, and GPT (Codex) contributed to implementation, execution and the drafting of that appendix; AI assistance was also used for language editing. All reported numbers were recomputed from retained records. AI tools are not authors; the author reviewed the final text and takes full responsibility for its content.

**Competing interests.** The author declares no competing interests.

**Funding.** This research received no external funding.

**Data and code availability.** Derived numerical records and a standard-library Python checker are provided as supplementary material; the full reproduction archive and analysis scripts are available from the author on request.

## References

- Loubna Ben Allal, Anton Lozhkov, Elie Bakouch, et al. SmolLM2: When Smol goes big – data-centric training of a small language model. *arXiv preprint arXiv:2502.02737*, 2025.

- Mark Chen, Jerry Tworek, Heewoo Jun, et al. Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*, 2021.

- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

- Majid Daliri, Christopher Musco, and Ananda Theertha Suresh. Coupling without communication and drafter-invariant speculative decoding. *arXiv preprint arXiv:2408.07978*, 2024.

- Raja Gond, Aditya K. Kamath, Ramachandran Ramjee, and Ashish Panwar. LLM-42: Enabling determinism in LLM inference with verified speculation. *arXiv preprint arXiv:2601.17768*, 2026.

- Horace He and Thinking Machines Lab. Defeating nondeterminism in LLM inference. Thinking Machines Lab Blog, https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/, 2025.

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 2023.

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In *Proceedings of the 40th International Conference on Machine Learning (ICML)*, 2023.

- Chengzhan Li. Recovering parallelism under fixed numerical references in quantized LLM decoders. *arXiv preprint arXiv:2610.03228*, 2026.

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. *arXiv preprint arXiv:2503.01840*, 2025.

- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. SpecInfer: Accelerating generative large language model serving with tree-based speculative inference and verification. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, 2024.

- Jianxing Qin, Alexander Du, Danfeng Zhang, Matthew Lentz, and Danyang Zhuo. Vosti: Specifying, implementing, and verifying deterministic LLM inference. *arXiv preprint arXiv:2609.38981*, 2026.

- John K. Salmon, Mark A. Moraes, Ron O. Dror, and David E. Shaw. Parallel random numbers: As easy as 1, 2, 3. In *Proceedings of 2011 International Conference for High Performance Computing, Networking, Storage and Analysis (SC)*, 2011.

- Yifei Wang, Jianxing Qin, Hancheng Ye, Qinsi Wang, Tingjun Chen, Hai Helen Li, Danyang Zhuo, and Yiran Chen. SamePath: Full-stack deterministic LLM inference across GPU generations and vendors. *arXiv preprint arXiv:2612.11575*, 2026.

- An Yang, Baosong Yang, Beichen Zhang, et al. Qwen2.5 technical report. *arXiv preprint arXiv:2412.15115*, 2024.

- An Yang, Anfeng Li, Baosong Yang, et al. Qwen3 technical report. *arXiv preprint arXiv:2505.09388*, 2025.

- Guanning Zeng and Andrea Zanette. Speculative decoding is less speculative than you think. *arXiv preprint arXiv:2611.27891*, 2026.

- Ranran Haoran Zhang, Soumik Dey, Ashirbad Mishra, Hansi Wu, Binbin Li, and Rui Zhang. Correctness forensics for batch speculative decoding: Diagnosing the ragged tensor problem. *arXiv preprint arXiv:2510.22876*, 2025.

- Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, et al. Judging LLM-as-a-judge with MT-Bench and chatbot arena. In *Advances in Neural Information Processing Systems*, volume 36, 2023.

## A Serving comparisons and evidence limits

**Scoring and paired counts.** The serving test prompted the model to give a numeric answer after a four-hash delimiter. The archived scorer looked for a number after that delimiter, then a boxed number, then the last number in the answer. Formatting and truncation can affect this metric. It is used only to illustrate agreement on the same questions. Let $A$ and $B$ count correct answers for batch sizes 1 and 32, respectively, and $F$ count questions whose correctness changed. The numbers lost and gained are $(F + A - B)/2$ and $(F - A + B)/2$. The percentages in the archive identify unique integer totals for 64 questions. We cannot identify the affected questions from the totals.

Table 7: Paired batch comparisons on 64 questions per row, each relative to its own batch-one result. Native runs have batch invariance off. Plugin runs enable both batch invariance and the matrix multiplication plugin. This contrast does not isolate the plugin’s effect.

| Mode | $T$ | Sequences changed | Answers changed | $A$ | $B$ | Lost | Gained |
|---|---|---|---|---|---|---|---|
| Native AR | 0 | 49 | 28 | 14 | 11 | 5 | 2 |
| Native EAGLE-3 | 0 | 48 | 34 | 12 | 11 | 4 | 3 |
| Plugin EAGLE-3 | 0 | 0 | 0 | 12 | 12 | 0 | 0 |
| Native EAGLE-3 | 0.6 | 51 | 40 | 9 | 8 | 5 | 4 |
| Plugin EAGLE-3 | 0.6 | 0 | 0 | 6 | 6 | 0 | 0 |

**Sampling and coverage.** The stochastic runs in Table 7 use top-$p = 0.95$ and seed $42 + i$ for zero-based question index $i$. These are separate from the A800 cross-mode comparison. The latter uses a 64-token budget with EOS stopping disabled. Each batch slot $i$ uses prompt index $i \bmod 8$ and seed $1234 + (i \bmod 8)$. We compare the three repetitions with single-request reference runs. The patched test uses the full target distribution. The configured numbers of target layers were 28 and 36 for the 1.7B and 8B targets. The engine comparison checked the effective committed length and corresponding prefixes of the per-layer K and V digest lists, excluding draft cache. It did not independently assert the completeness of every list or require one returned score per emitted token. The counts in Table 2 reflect those exact checks. We exclude a separate scheduling test whose 8B setting requested only 28 layers.

## B Reconstructing the controlled studies

**Setup.** The small-model studies ran on a single 8 GB RTX 4060 Laptop GPU with PyTorch 2.14.0+cu130, Triton 3.8.0 and Transformers 5.25.1. The cache interventions used BF16 weights, four logical streams per batch and position-indexed random draws using a counter-based generator (Salmon et al., 2011). We selected math questions of 111–419 characters from GSM8K training indices starting at 1,000, excluding question text found in earlier development inputs. We shuffled the eligible indices with seed 617906 and used the first 64 for the single intervention and the next 32 for recovery. We used the model chat template with thinking disabled and a step-by-step instruction for the math inputs. In the first intervention study the tokenized prompt lengths ranged from 55 to 120 on Qwen3 and 75 to 140 on SmolLM2. The operator follow-up included prompts up to 768 tokens. Technical and source excerpts came from a common project. They offer variation in input format with limited source diversity.

For prompt index $i$ and zero-based stream $j$ within that prompt, study 1 used identifier $u = 14100000 + 32i + j$ and seed $913007 + 37u$. Study 2 used $u = 15400000 + 32i + j$ and seed $748117 + 37u$. Arithmetic comparisons use the same draw at the same logical position. We compare the bytes of each new K/V array, the logits and the FP32 score for the reference token. The latter is the selected token of both paths whenever their current tokens agree. The stored records preserve comparison flags, token sequences and logical identifiers. The large activation tensors were not retained.

**First mismatch under a forced prefix.** Given a reference continuation, feed its tokens into the candidate computation while letting the candidate maintain its own cache. At each position compare the candidate draw to the corresponding reference token. Until the first unequal draw, the forced and free candidate runs have consumed the same tokens. Determinism of the candidate transition and the position key makes their states identical by induction, provided the forced evaluator reproduces the arithmetic of free decoding. The first mismatch therefore coincides. No inference about later free tokens follows after that point.

We checked the relevant counterfactuals against free continuation. In the first study the score-only, cache-only and joint branches have free paths. In the operator follow-up the joint and cache-only paths have free paths. The delayed repair analysis uses the first four keys of each prompt for a free-continuation cross-check and a forced-prefix comparison for all keys. We report repair outcomes only on paths with matching tokens through step 9 and an active next position. In the supplement, repair outcomes for those keys can be reproduced by comparing the saved draws to the reference up to the first difference. Copying all five columns restores all the modified cache state in this experiment.

**Uncertainty.** We resample 64 prompt indices with replacement 5,000 times, retaining the keys and paired outcomes for each selected prompt. For Figure 1 we recompute the ratio of delayed to total first mismatches in each resample. For Table 5 we divide the number introduced minus the number removed by the number of eligible paths in each resample. We report the empirical 2.5th and 97.5th percentiles. The four witnesses and the nested-repair pattern were selected after inspecting outcomes. We make no significance claim for either.

**Draft replay.** The separate tree experiment uses a fixed token budget, four streams per prompt and a position-dependent sampler at temperature 1. For each proposed tree, start at its root. Compare the next reference token to the children of the current node. Count one emitted token. If a child matches, move to it and repeat until the first miss, a leaf emission or budget exhaustion. At a miss, the target emission still counts. For the three non-AR actions the ordered parent arrays, including the root with parent −1, are $(-1, 0, 1)$, $(-1, 0, 0)$ and $(-1, 0, 0, 1, 2, 3, 4)$. The supplementary checker recomputes advances from these arrays and the saved candidates. Both batched and controlled records include the online tree and its offline counterpart. Each is checked against the same target suffix at the recorded position.

## C A restricted check for suffix recovery

**Assumptions.** We assume a trusted prefill, correct cache addressing, fixed weights and sampling, and unchanged operators except attention and the output head. A decoder layer produces its K/V from the layer input before attention. All effects on the next layer pass through the layer output. We retain the inputs needed for local recomputation. The output window can be withdrawn. A service that has already exposed a token to a user cannot undo that observation by repairing a cache.

**Procedure.** At each position, replay reference attention on the recorded inputs. When a difference survives the residual and subsequent layer computation, inspect the first differing layer output. From its corrected value, recompute the next layer’s value projection, including its input normalization. A difference in V establishes a changed cache column. Equality of V leaves open a difference in K or the final logits. In this case, or if the changed layer is the last one, replay the position in full and compare the new K/V and logits. Also check the output head against its input. Take the earliest position with a confirmed change and regenerate from that position under the reference rule.

To see why the first confirmed change is sufficient, assume the previous visible state matches the reference. The current input then matches. Before any differing layer output, the layer inputs and the K/V derived from them agree. An attention discrepancy that disappears by the end of its layer cannot affect higher layers under the stated assumptions. The first corrected layer output can therefore be used to witness a change in the next layer’s V. A full position replay resolves cases without that witness. Induction justifies this argument only up to the earliest confirmed difference. Later local flags may depend on an already different prefix.

Table 8: Controlled recovery study. Visible means at least one difference in KV or logits. Later means that a token first differed strictly after the first numerical change. Located includes correct reports of no change.

| Model | Paired runs | Visible | Token changed | Later | Located | Restored |
|---|---|---|---|---|---|---|
| Qwen3 | 1,280 | 974 | 44 | 28 | 1,280 | 1,280 |
| SmolLM2 | 1,280 | 928 | 81 | 66 | 1,280 | 1,280 |

**Protocol and cost.** We used 32 additional GSM8K training prompts disjoint from the initial 64. Each 16-step window had a clean condition, two attention block changes four steps apart, a single native scaled dot-product attention call, a split output projection, and a mixture with the output change between the two attention changes. The first intervention was in steps 1–8, shared across groups of four streams and hidden from the checker. These five conditions reuse each key. The reference trajectory was available to the evaluator for scoring. No window ended early. The recorded logits and auxiliary tensors alone amount to 649,984 bytes per step per request for Qwen3 and 345,984 for SmolLM2. These counts exclude the base cache, workspace and recomputation. The study tests localization under specified changes and does not show that checking is faster than recomputing the window.

## D Additional checks on replay

The following checks address a methodological question raised by the intervention results. If evaluation on a forced prefix can itself change arithmetic, what evidence supports its use for finding a first mismatch? We summarize separate runs of the local implementations in Table 9. These checks have different units and include reused inputs. They are supporting implementation checks and do not enlarge the intervention cohorts.

Table 9: Additional recorded agreements. Counts refer to the unit in the second column. A shared execution check compares the same input and cache configuration in two layouts.

| Comparison | Unit | Count | Quantity checked |
|---|---|---|---|
| Serial vs. causal pass | Qwen3 trajectory | 768 | Resampled tokens and valid final KV digests |
| Online vs. replay | Visited round | 707 | Proposal and advance across nine requests and 1,234 emissions |
| Quantized prefixes | Paired trajectory | 1,920 | First differing token or no difference in the observed suffix |
| Two-model extension | Paired trajectory | 2,688 | Same first-mismatch test, including 384 with 4,095–4,096 input tokens |
| Shared vs. separate | State and position | 25,344 | Full logit vector and new K/V bytes at each checked position |

The 768 reference streams cover 192 prompts with four keys each, drawn from math problems, arithmetic exercises and Python expressions. The separate nine-request check included an irregular seven-node tree with parent array $(-1, 0, 0, 1, 1, 2, 3)$. Its comparisons concern that implementation and schedule. They do not negate the mismatches in Table 6.

The first quantization check compared 6- and 8-bit prompt-cache perturbations with free generation over 768 streams each, then checked two additional assignments over 192 streams each. These perturbations intentionally change the stored values. The two-model extension used 1,152 comparisons per model in the main setting and 192 per model with longer inputs. The latter check covers a short suffix of at most 16 decisions after the intervention. The shared execution check processed a reference plus 32 cache configurations together. Separate runs checked the same inputs for each configuration. Its 25,344 comparisons come from small subsets with multiple states and positions per stream. None of these counts represents independent requests to a production service.

**Availability and use.** The supplementary material contains derived numerical records and a standard-library Python checker. It supports recomputation of the local counts, timing of first mismatches, paired repair differences and prompt intervals from retained records. The engine summaries support arithmetic checks only. The release omits raw prompt text, model weights and full activation tensors. It is an analysis artifact for the reported runs. Repeating inference requires the original execution environment and model implementations. In a deployment, prompts, token traces and cached state may contain sensitive information. We recommend restricted access to traces and keeping only the fields needed for the comparison.

## E Generalization beyond the original stack

Does the delay in Section 4 depend on the original evaluator or the prompts? We repeated the one-step feed-forward intervention on a second machine. Each comparison uses a reference computed on the same backend as the intervention.

**Plan and amendments.** Before seeing results from this extension, we specified the hypotheses and decision rules in advance in a dated internal protocol; this document is an internal record and carries no external registration. The main grid used MPS/BF16. The two secondary grids used CPU/BF16 (A) and MPS/FP32 (B). The v1 pilot used two prompts per domain per model on MPS/BF16. A separate one-prompt check on MPS/FP32 found no KV change at the intervention. Before the main runs, R1 specified two structural checks. Each split had to run and first-layer KV had to stay fixed. We kept paths with no KV change. R1 distinguished nonzero witness scores from rounded zeros. After R1 we ran full pilots on one Qwen3-0.6B math prompt, first on CPU/BF16 and then on MPS/FP32. We then ran the main grid, B and A. We reran the pilot prompts and counted only the grid runs. After seeing all three grids, we added exploratory grid C and descriptive comparisons in R2. R2 clarified that only the shortest window determines whether delayed mismatches predominate. No threshold changed.

**Independent implementation.** On an Apple M1 Pro we wrote the forward pass and KV cache in PyTorch 2.14.1 without reusing Triton or CUDA code. We used Transformers 5.25.1 to load weights, tokenize prompts and apply chat templates. Our anchors were Qwen3-0.6B and SmolLM2-360M-Instruct. We added Qwen2.5-0.5B-Instruct and Qwen3-1.7B (Yang et al., 2025; Ben Allal et al., 2025; Yang et al., 2024). We sampled 32 prompts each from GSM8K test, HumanEval and the first turns of MT-Bench (Cobbe et al., 2021; Chen et al., 2021; Zheng et al., 2023). We disabled thinking for Qwen3. The main grid used 16 logical keys per prompt. All branches used Gumbel-max with shared position-keyed CPU draws at $T = 1$.

At $s = 5$ we split each feed-forward down-projection into two equal input blocks and summed the two rounded products. We ran the four continuations in Eq. (2), a reference rerun, a single-block control and a separate output-head split. The rerun and single-block control matched the reference tokens, logits and KV byte for byte. A separate-process repeat matched all 16 paths of one Qwen3-0.6B math batch. Across evaluator revisions, path records and branch digests agreed on 12 pilot batches from the two anchors.

We counted 12, 32 or 64 positions including the intervention, through the first reference EOS if earlier. Of 6,144 paths, 11 ended before the intervention. We resampled whole prompts 5,000 times and took the central 95% of the resulting ratios of totals, omitting draws with zero denominator. Within a model we pooled domains for description only, treating each domain–prompt pair as a cluster.

Table 10: MPS in BF16 over 12 positions. $n$ counts paths active at the intervention. KV changed on all $n$. The delayed share and its 95% prompt interval are percentages. $K$ counts cache-only mismatches and $O$ counts $D \cap K$. Head counts immediate output-only mismatches. $W$ gives all witnesses followed by those with a nonzero score.

| Model | Task | $n$ | Now | Later | $J$ | Later/$J$ [interval] | $K$ | $O$ | Head | $W$ |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | Math | 512 | 4 | 41 | 45 | 91.1 [80.0, 100.0] | 41 | 0 | 4 | 0/0 |
| | Code | 512 | 8 | 40 | 48 | 83.3 [71.7, 94.6] | 40 | 0 | 3 | 0/0 |
| | Chat | 512 | 5 | 43 | 48 | 89.6 [78.7, 98.0] | 43 | 0 | 1 | 1/1 |
| SmolLM2-360M | Math | 512 | 11 | 70 | 81 | 86.4 [78.4, 94.5] | 72 | 2 | 8 | 0/0 |
| | Code | 512 | 3 | 41 | 44 | 93.2 [84.2, 100.0] | 41 | 0 | 1 | 1/1 |
| | Chat | 502 | 6 | 74 | 80 | 92.5 [86.1, 98.2] | 75 | 1 | 5 | 0/0 |
| Qwen2.5-0.5B | Math | 512 | 5 | 38 | 43 | 88.4 [78.3, 97.4] | 39 | 1 | 3 | 1/1 |
| | Code | 512 | 1 | 39 | 40 | 97.5 [91.9, 100.0] | 39 | 0 | 3 | 0/0 |
| | Chat | 511 | 8 | 42 | 50 | 84.0 [73.8, 93.8] | 43 | 1 | 2 | 0/0 |
| Qwen3-1.7B | Math | 512 | 1 | 31 | 32 | 96.9 [89.7, 100.0] | 31 | 0 | 1 | 6/6 |
| | Code | 512 | 0 | 59 | 59 | 100.0 [100.0, 100.0] | 59 | 0 | 0 | 45/10 |
| | Chat | 512 | 8 | 44 | 52 | 84.6 [71.7, 96.3] | 46 | 2 | 4 | 12/3 |

**Cache changes and delayed mismatches (H1–H2).** All 12 cells exceeded the 99% KV threshold (Table 10). At 12 positions, $J$ ranged from 32 to 81, above the minimum of 10. The delayed share ranged from 83.3% to 100.0%. Every point estimate exceeded 50%. For Qwen3-1.7B on code, no prompt contributed an immediate mismatch. Resampling these prompts cannot produce one.

**Attribution and negative control (H3–H4).** Equation (3) held in every window for all 6,133 eligible paths. On $D^c$, joint and cache-only tokens agreed throughout, as did scores-only and reference tokens. These sequence checks also held on the full records before EOS masking. Splitting only the output projection sometimes changed the current token and never produced a delayed first mismatch.

**Observation time (H5).** Across the model-specific pools, $J/n$ ranged from 8.7% to 13.4% at 12 positions and from 32.3% to 47.4% at 64 positions (Figure 3). A longer window can only add delayed first mismatches. Thus a rising delayed share need not imply a rising hazard (Figure 4). At each offset the risk set includes only paths still active and previously matched.

**Equal-score witnesses (H6).** We required identical current tokens and bitwise equal selected FP32 log-probabilities followed by a mismatch. On Qwen3-1.7B code prompts, 45 of 512 paths met this condition within 12 positions. Only 10 had a nonzero score. Across domains, Qwen3-1.7B yielded 19 such cases. Each other model yielded 1. Even a nonzero score can be close to zero. For an example farther from saturation, consider math stream 16100618 on Qwen3-1.7B. The common score, rounded for display, was −0.165948 (0xbe29ee5a). KV differed in 27 layers. The first unequal token occurred 8 steps later. We selected this example for the largest absolute nonzero witness score in the main grid at this window.

**Backend and precision.** Grid A ran the first 16 math prompts for Qwen3-0.6B on the CPU in BF16 (Table 11). The delayed shares were 100.0% on CPU and 91.7% on MPS. The difference was 8.3 percentage points, with a paired prompt interval of [0.0, 22.2]. The CPU sample contained no immediate mismatches, so every defined bootstrap share for it was identical.

For each prompt and key, we compared the CPU and MPS references over all 69 sampled tokens, including any after EOS. We sampled the first token $y_0$ from the logits after prefill. We excluded the prompt tokens. The first 5 tokens preceded the intervention. The remaining 64 formed the full window. Only 122 of 256 pairs matched throughout. Of the 134 pairs that differed, 26 first diverged before the intervention. Matching prompts and keys does not ensure a common reference path. Similar aggregate counts do not imply identical token sequences. Batch-invariant kernels control arithmetic across input shapes (He & Thinking Machines Lab, 2025). These pairs had identical batch shapes and differed only in backend, a variation that shape invariance alone does not address.

Figure 3: First token mismatch under the joint change on MPS in BF16, pooling the three domains within each model. Each bar counts paths at one offset. Offset zero (rust) is the intervention. Of $n$ paths active then, $J$ diverged by the end of the window or the first reference EOS, inclusive.

Figure 4: Delayed share among divergent paths on MPS in BF16. Points pool the three domains within each model. Bars show descriptive 95% bootstrap intervals, resampling whole prompts identified by domain and question. The windows are nested. Extending a window can add delayed first mismatches only.

In grid B both anchors ran on MPS in FP32. For each model, the feed-forward split changed KV on 0 of 512 math paths. The entire logit vector at the intervention also matched in every case. This backend absorbed this particular perturbation at this precision. Splitting the output head separately changed logits on every path without changing the sampled token.

We added grid C after seeing B. This exploratory CPU run used FP32 on the same prompts and keys as A. KV changed on 256 of 256 paths and logits changed on 256. No joint token mismatch appeared within 64 positions. FP32 alone therefore does not explain the byte agreement on MPS. These runs do not identify a kernel reduction order.

Table 11: Qwen3-0.6B at 12 positions with the same math prompts and keys across grids. A dash denotes an undefined share when $J = 0$. $W$ follows Table 10. The last column extends observation to 64 positions. Grid C was added after inspecting B and is exploratory.

| Grid | Device | Format | $n$ | KV | Now | Later | $J$ | Later/$J$ (%) | $W$ | $J$64 |
|---|---|---|---|---|---|---|---|---|---|---|
| Main | MPS | BF16 | 256 | 256 | 2 | 22 | 24 | 91.7 | 0/0 | 117 |
| A | CPU | BF16 | 256 | 256 | 0 | 20 | 20 | 100.0 | 0/0 | 110 |
| B | MPS | FP32 | 256 | 0 | 0 | 0 | 0 | — | 0/0 | 0 |
| C | CPU | FP32 | 256 | 256 | 0 | 0 | 0 | — | 0/0 | 0 |

**Comparison with the original study.** Table 12 places the two mathematics studies side by side. Both anchors showed a delayed majority in each study. The evaluator, backend, prompt split, batch layout and random mapping changed together. The comparison cannot isolate a hardware effect.

Table 12: Mathematics at 12 positions. The original study used GSM8K training prompts. The new study used test prompts. Shares, prompt intervals and delayed fractions of all active paths are percentages.

| Model | Stack | $n$ | Now | Later | $J$ | Later/$J$ [interval] | Later/$n$ |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | RTX 4060 | 1,024 | 8 | 72 | 80 | 90.0 [83.6, 95.8] | 7.0 |
| | MPS | 512 | 4 | 41 | 45 | 91.1 [80.0, 100.0] | 8.0 |
| SmolLM2-360M | RTX 4060 | 1,024 | 8 | 91 | 99 | 91.9 [85.9, 97.2] | 8.9 |
| | MPS | 512 | 11 | 70 | 81 | 86.4 [78.4, 94.5] | 13.7 |

**Scope.** The extension used one machine and small dense models. The main intervention changed one operator family at one step. We did not adjust the intervals for multiple comparisons. The frequency of these events in production and their effect on answer quality remain open.

**Use of AI tools.** See Section 9 in the main text.
