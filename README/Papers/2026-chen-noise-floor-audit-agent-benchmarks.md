# Noise Floor Audit for Agent Benchmarks

> **Paper metadata**
>
> - **Authors:** Yihang Chen, Pin Qian, Su Wang, Chong Peng, Huan Xu, Xiyang Wu, Yiqi Sun
> - **Published:** 2026-08-23
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2608.22331v1`
> - **Source URL:** https://arxiv.org/abs/2608.22331v1
> - **Edition:** arxiv:2608.22331v1
> - **Ingest source:** `README/Papers/pdfs/2026-chen-noise-floor-audit-agent-benchmarks.pdf`
> - **PDF SHA-256:** `9ab81596aaa8c5928804f54646c0b884124fd8d84ef04a777a780651a406252a`
> - **HTML SHA-256:** `01bcb2fe493edcb0ae81dcfb264b0d5e705e534158d6ad081ba743864ade1cb9`
> - **Evidence Digest:** `0483932aa1790d02d67b57010f993eed22be8f115683c22e70361520e2eba1da`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

We audit measurement variability for 3 native tool-calling endpoints across 2 providers on the official BFCL `multiple` and `parallel` categories, using matched AST grading. At temperature 0, reruns are nearly deterministic across Groq endpoints and a thinking-enabled Gemini setting: ever-flip fractions are 0.7%, 2.0%, and 2.7%, with mean run correlations of 0.997, 0.966, and 0.961. Semantics-preserving prompt perturbations create the larger floor on all endpoints, with median perturbation paired SDs 11x to 58x larger than rerun paired SDs. The failure character also shifts: malformed-output failures account for 30%, 7%, and <1% of task failures, so marginal accuracy hides not only stability but also failure mode.

## 1 Introduction

Function-calling benchmarks are increasingly used to compare endpoint quality, reason about deployment readiness, and motivate follow-up research. Their headline scores often appear as single numbers, but a tool-calling run is a compound object: an endpoint emits a structured call, the harness parses provider-specific tool payloads, a grader maps that call to a task outcome, and the reported score aggregates over a finite matched instance set. Reruns at frozen decoding are often treated as a source of measurement noise. This audit measures how large that rerun noise actually is, whether larger variance instead lives in semantics-preserving prompt perturbations, and whether the same marginal score can hide qualitatively different failure modes.

This paper is a noise floor audit rather than a new benchmark. We focus on the official Berkeley Function Calling Leaderboard categories used in the frozen study set, where native tool calling, schema adherence, argument formatting, and AST grading define the measurement pipeline. The completed audit covers 3 endpoints across 2 providers, including a thinking-enabled Gemini setting with mean thinking-token use of 189 tokens per retained main-arm call. The goal is to make uncertainty visible at the level at which benchmark claims are usually made.

Our contributions are:

- •

We find that reruns at frozen decoding are nearly deterministic across the 3 endpoints: ever-flip fractions are 0.7%, 2.0%, and 2.7%, with mean run correlations of 0.997, 0.966, and 0.961.

- •

We show that semantics-preserving prompt perturbations create a much larger floor on all endpoints: median perturbation paired SDs are 11x to 58x larger than rerun paired SDs, a pattern visible only under matched paired analysis.

- •

We find that endpoint capability does not consistently predict measurement stability: across the two Groq sizes, rerun stability and perturbation stability rank the endpoints in opposite orders, and the cross-provider, thinking-enabled Gemini point confounds provider and thinking configuration rather than extending a clean scale axis.

- •

We add a failure taxonomy showing that malformed-output failures account for 30%, 7%, and <1% of task failures. The character of failure shifts from structural failures toward well-formed-but-wrong calls, a distinction hidden by marginal accuracy.

## 2 Related Work

##### Evaluation variance and error bars.

Large language model evaluations have made broad capability comparisons easier to communicate, but they also amplify the need to report uncertainty around aggregate scores. Dror et al. give NLP-specific guidance for selecting statistical significance tests, while Dodge et al. show that reporting only the final test-set score can hide instability caused by development choices (5; 4). Miller gives a direct proposal for adding uncertainty estimates to language-model evaluations, including paired comparisons and evaluation planning (20). Our audit adds a narrower empirical target: estimate rerun and prompt-perturbation variability for repeated tool-calling evaluations under a fixed harness. Recent benchmark-audit work makes related measurement concerns explicit in other settings: configuration choices alone can reverse pairwise alignment-benchmark rankings, and paired-MDE planning can make detectable-effect assumptions explicit before running quantization benchmarks (17; 35). Standardization work likewise shows that prompt formatting, in-context examples, probability normalization, task formulation, and benchmark signal-to-noise can materially affect reproducible model comparisons (11; 13). We study a different measurement object, but use the same basic premise that benchmark claims should expose the uncertainty induced by the evaluation design. Cross-domain evaluation audits make related bounded points: observation-window sufficiency in churn prediction can depend on cohort, target, and feature design, while predictive-uncertainty work separates epistemic and aleatoric components rather than collapsing uncertainty into one scalar (12; 7). NFA’s components are different: measurement-layer rerun variation and prompt-surface variation in a fixed native tool-calling harness.

##### Reproducibility.

Reproducible language-model evaluation depends on endpoint versioning, decoding controls, retry policy, parser behavior, grader implementation, and raw-output retention. Biderman et al. document recurring sources of irreproducibility in language-model evaluation and motivate more explicit harness conventions (1). Our audit adopts that reproducibility framing but focuses on a single question: how much score movement remains after the suite, prompt template, grader, and matched instances are held fixed?

##### Prompt sensitivity and surface-form robustness.

Prompt robustness work has shown that semantic equivalence does not imply behavioral invariance. Formatting-only changes can move few-shot task accuracy by large amounts, and multi-prompt evaluation studies show that paraphrased instruction templates can change both absolute scores and relative model rankings (24; 21). Other work measures robustness to prompt perturbations that preserve semantic integrity or defines sensitivity and consistency metrics over prompt rephrasings (34; 6). Prompt Privilege studies a related user-facing problem: expert-style prompts can receive better answers than lower-literacy formulations of the same intent (14). This noise floor audit (NFA) studies a different measurement object: matched native tool-calling benchmark outcomes under declared semantics-preserving prompt perturbations, where the goal is to estimate benchmark measurement sensitivity rather than optimize prompting, measure adversarial robustness, or quantify user-access inequity.

##### Failure-mode analysis.

Several evaluation lines argue that scalar accuracy can obscure the character of model failures. AgentBoard reports fine-grained progress and multifaceted agent analyses rather than only final success rates (19). Adjacent audits make a similar point outside tool calling: trace-level bias-acknowledgment diagnostics separate responses with the same final-answer score, regime-stratified forecasting evaluation exposes transition failures hidden by aggregate metrics, and generated-video evaluation shows that binary fake/real labels can be easier than fine-grained trace identification, grounding, and explanation (26; 27; 8). For tool-use systems, T-Eval decomposes tool utilization into subprocesses such as instruction following, planning, retrieval, understanding, and review, while ToolScan characterizes tool-use error patterns including incorrect function names, argument names, argument values, argument types, and invalid formats (2; 15). Recent work on agent execution provenance makes the same final-answer limitation explicit for longer-horizon agents, arguing that trace and evidence records are needed to explain which tools, memory items, observations, or intermediate steps shaped an outcome and where failures originated (29). Outside LLM agents, chain-aware microservice tracing similarly shows that locally normal events can form structurally anomalous execution paths, a cross-domain analogy for local-validity versus global-failure diagnostics across execution traces and outputs (31). These analyses make error type part of the evaluation object, not only a post-hoc anecdote. For tool-using systems, that distinction is especially useful because a failed task can arise before semantic grading, at the native-call interface itself, or after a well-formed call has been produced. Our taxonomy is narrower: it stays within native BFCL tool calls and separates structural malformed-output failures from well-formed but wrong tool-use failures.

##### Agent benchmarking and per-run consistency.

Agent benchmarks add tool calls, intermediate traces, and environment interaction to ordinary input-output evaluation. Repository-level code-agent work gives adjacent examples: PerfAgent argues that passing tests is not enough for optimization agents and uses profiler- and verifier-guided feedback to refine beyond the first passing patch, while Lessons Learned reports category-specific code-optimization strengths and learning from successful and failed agent attempts (3; 18). Tau-bench explicitly reports pass^_k_-style consistency across repeated trials, which makes per-task reliability visible rather than reducing every task to one run (32). That consistency view asks how often an agent succeeds at least once or repeatedly over multiple trials. Our audit instead estimates score-scale movement under frozen reruns and matched prompt perturbations. Function-calling leaderboards build on the tool-use evaluation setting introduced by Gorilla and operationalized in BFCL (22; 10). Broader tool-use benchmarks such as ToolLLM/ToolBench evaluate API planning, retrieval, invocation, and generalization over large tool collections (23). Adjacent Text-to-SQL work similarly frames modern database interfaces as autonomous and interactive LLM pipelines involving iterative refinement and multi-agent collaboration (25). That work studies task architectures and database-agent capabilities, whereas our audit studies measurement variability in a fixed native tool-calling benchmark harness.

## 3 Experimental Setup

##### Suite and study set.

The audit uses the official Berkeley Function Calling Leaderboard (BFCL) distribution (9). We restrict the study to the AST-graded `multiple` and `parallel` categories. The frozen study set contains 150 matched instances split across 2 categories, and the sorted instance-id list is hash-frozen before any reported run. Any unrecoverable unit is handled by dropping the whole instance across all run indices so paired comparisons remain matched. All reported endpoint-arm cells retain 150 matched instances; the exclusion table contains 0 excluded instances and 0 unrecoverable units.

##### Interface and scoring.

All endpoints are called through their native tool or function-calling interface. Each BFCL instance supplies the official user request and official tool schema; an empty schema is a harness error before any provider call. The score is AST exactness against the official `ground_truth`: the predicted function-name multiset must match, and each expected argument must match one of the allowed ground-truth values. Parse failures, malformed provider tool payloads, version-drift aborts, and truncations are recorded separately and count as incorrect unless the analysis explicitly excludes an unrecoverable instance under the paired-design policy.

##### Endpoints.

The reported endpoints are `llama-3.1-8b-instant`, `llama-3.3-70b-versatile`, and `gemini-3.5-flash`. Gemini calls pin `thinkingLevel` to `low`; retained main-arm Gemini calls average 189 thinking tokens. For every call, the raw row records the configured model identifier, the served model identity returned by the provider, and provider metadata. The version-drift guard aborts an experiment if the served model identity changes for a configured endpoint. Groq `system_fingerprint` is recorded as a covariate rather than an abort trigger.

##### Arms.

The main arm evaluates each endpoint on all 150 frozen instances with $N=10$ reruns at temperature 0. The perturbation arm uses the same 150 frozen instances, $N=5$ reruns, and 4 named semantics-preserving prompt variants for each endpoint. The perturbations are designed to preserve the requested tool-call semantics while changing prompt surface form.

##### Perturbation definitions.

Table 1 lists the perturbation variants. Each variant changes only the user-message surface form; the BFCL tool schema, target function set, and ground-truth call are held fixed.

Table 1: Prompt perturbations used in the perturbation arm.

| Variant                   | Surface change                                                                                   | Why semantics are preserved                                        |
| ------------------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| `compact_user_request`    | Collapse user-message whitespace while preserving token order.                                   | The requested operation and arguments are unchanged.               |
| `tool_instruction_prefix` | Prefix the user message with a generic instruction to use provided tools when needed.            | The prefix does not add, remove, or alter any requested operation. |
| `request_label_wrap`      | Wrap the original request in neutral request-boundary labels.                                    | The wrapped request text is unchanged.                             |
| `call_only_suffix`        | Append a generic instruction to answer through the function-calling interface rather than prose. | BFCL scoring already evaluates the requested tool call.            |

##### Reported uncertainty.

We report both marginal SD across runs and paired-difference SD on matched instances. The marginal quantity summarizes the dispersion of aggregate scores across reruns. The paired quantity first computes matched score differences on the same instances and then reports the standard deviation of those paired differences. This is the relevant quantity for a reported difference $A-B$: when aggregate measurements are nearly independent, the difference follows the standard independent-measurement approximation. The observed paired-to-$\sqrt{2}$-marginal ratios under that approximation are 0.95, 0.91, and 1.00. These ratios are close to unity, indicating that reruns are nearly independent at each endpoint, so the paired quantity is approximately $\sqrt{2}$ times the marginal SD.

##### Design isolation.

The paired quantity is also the right target for any reported leaderboard gap $A-B$, because the uncertainty of a difference is the uncertainty of matched score changes rather than the variability of either endpoint in isolation; the observed paired-to-$\sqrt{2}$-marginal ratios above verify that the usual independent-measurement approximation is adequate for these reruns. Freezing the instance set removes instance-mix variance from the reported comparisons: each endpoint, rerun, and perturbation is evaluated on the same 150 instances, so the residual movement being estimated is rerun or prompt-perturbation movement on fixed cases. This matters because BFCL categories are heterogeneous: changing which instances appear in a slice can move an aggregate score even when the endpoint behavior on every fixed instance is unchanged. The design therefore separates finite-sample composition from repeated-measurement variability, and it makes the perturbation arm a within-instance robustness test rather than a comparison between different prompt subsets. Finally, temperature 0 is a conservative measurement target for deployed tool use: any deployment that samples at temperature above 0 introduces an additional randomness source, so its total run-to-run variability should not be assumed to be smaller than the floor measured here. The reported floor should therefore be read as the residual left after the obvious sampling knob has been set to its most deterministic value, not as a guarantee for ordinary production settings.

##### Data flow.

Raw per-call outputs and explicit parse-failure rows are retained for auditability.

## 4 Results

##### Rerun near-determinism.

At temperature 0, all 3 endpoints are close to deterministic on the frozen BFCL subset. The mean pairwise run correlations are 0.997 for `llama-3.1-8b-instant`, 0.966 for `llama-3.3-70b-versatile`, and 0.961 for `gemini-3.5-flash`. The corresponding ever-flip fractions are 0.7%, 2.0%, and 2.7%. On the reported score scale, rerun paired-difference SD is 0.28pp, 0.91pp, and 1.1pp.

Table 2: Rerun determinism on the frozen BFCL subset.

| Endpoint | Corr.    | Always C | Always W | Flip inst. | Flip frac. | Marg. SD   | Paired SD  |
| -------- | -------- | -------- | -------- | ---------- | ---------- | ---------- | ---------- |
| Gemini   | 0.961286 | 118      | 28       | 4          | 0.0266667  | 0.00798146 | 0.0112954  |
| Groq 8B  | 0.996744 | 107      | 42       | 1          | 0.00666667 | 0.00210819 | 0.00282684 |
| Groq 70B | 0.966475 | 121      | 26       | 3          | 0.02       | 0.00706233 | 0.00911825 |

##### Perturbation is the larger floor.

The perturbation arm changes prompt surface form while preserving the requested tool-call semantics. Across 4 variants, marginal accuracy is nearly constant: 71-73% for `llama-3.1-8b-instant`, 82% for `llama-3.3-70b-versatile`, and 80-82% for `gemini-3.5-flash`. The paired perturbation SDs are much larger, spanning 9.6pp to 19pp, 5.2pp to 13pp, and 16pp to 21pp. This pattern means the perturbations mostly reshuffle which matched instances pass, rather than moving the endpoint mean by a large amount. The median perturbation paired SD is about 58x the rerun paired SD for `llama-3.1-8b-instant`, about 11x for `llama-3.3-70b-versatile`, and about 16x for `gemini-3.5-flash`.

Table 3: Pairwise prompt-perturbation matrix on matched instances.

| Endpoint | Left    | Right  | Left acc. | Right acc. | Matched | Paired SD |
| -------- | ------- | ------ | --------- | ---------- | ------- | --------- |
| Gemini   | compact | prefix | 0.806667  | 0.814667   | 750     | 0.163212  |
| Gemini   | compact | wrap   | 0.806667  | 0.817333   | 750     | 0.206421  |
| Gemini   | compact | suffix | 0.806667  | 0.797333   | 750     | 0.196548  |
| Gemini   | prefix  | wrap   | 0.814667  | 0.817333   | 750     | 0.163387  |
| Gemini   | prefix  | suffix | 0.814667  | 0.797333   | 750     | 0.174375  |
| Gemini   | wrap    | suffix | 0.817333  | 0.797333   | 750     | 0.208945  |
| Groq 8B  | compact | prefix | 0.714667  | 0.733333   | 750     | 0.144958  |
| Groq 8B  | compact | wrap   | 0.714667  | 0.726667   | 750     | 0.158817  |
| Groq 8B  | compact | suffix | 0.714667  | 0.721333   | 750     | 0.0964432 |
| Groq 8B  | prefix  | wrap   | 0.733333  | 0.726667   | 750     | 0.182574  |
| Groq 8B  | prefix  | suffix | 0.733333  | 0.721333   | 750     | 0.167013  |
| Groq 8B  | wrap    | suffix | 0.726667  | 0.721333   | 750     | 0.186238  |
| Groq 70B | compact | prefix | 0.817333  | 0.818667   | 750     | 0.131737  |
| Groq 70B | compact | wrap   | 0.817333  | 0.818667   | 750     | 0.109609  |
| Groq 70B | compact | suffix | 0.817333  | 0.818667   | 750     | 0.109609  |
| Groq 70B | prefix  | wrap   | 0.818667  | 0.818667   | 750     | 0.0895024 |
| Groq 70B | prefix  | suffix | 0.818667  | 0.818667   | 750     | 0.0730784 |
| Groq 70B | wrap    | suffix | 0.818667  | 0.818667   | 750     | 0.0516742 |

Figure 1: Rerun paired SD versus median perturbation paired SD for each endpoint.

##### Bootstrap sample-size curve.

The bootstrap curve recomputes rerun paired SD over 25 to 150 matched instances with 200 resamples per endpoint. The estimates remain small throughout the curve, with endpoint-specific means at the full matched size of 0.26pp, 1.1pp, and 1.3pp. The full curve table is in Appendix A; it shows why very small matched subsets should not be used to estimate this floor: the bootstrap intervals widen substantially at the low-instance end, so a rerun-SD estimate is more trustworthy only once enough matched instances are included to stabilize the resampling curve. The practical implication is that a small pilot can reveal whether rerun noise exists, but it should not be treated as a precise endpoint-ranking instrument until the matched sample is large enough for the bootstrap intervals to settle.

##### Endpoint fingerprint variance.

System fingerprints do not explain away the rerun floor in this audit. When fingerprints vary, within-fingerprint and across-fingerprint paired SDs remain on the same order (reported at the per-pair instance level; see the Table A.2 caption); Gemini reports 1 distinct fingerprint in these logs. The full fingerprint table is in Appendix A; it supports a negative conclusion: backend routing, as proxied by the recorded system fingerprint, is not the dominant explanation for the observed rerun floor in this harness. The same-order within/across pattern is important because a routing explanation would predict most paired variation to appear across fingerprint changes, rather than persisting inside fingerprint-matched comparisons.

##### Capability does not predict stability here.

The larger Groq endpoint is noisier under frozen reruns than the smaller Groq endpoint: 0.91pp versus 0.28pp paired SD. Gemini is close to the larger Groq endpoint on rerun floor, with 1.1pp paired SD, while having a different provider and thinking-enabled configuration. Under prompt perturbations, the direction across the Groq pair reverses: the median perturbation paired SD is 10pp for `llama-3.3-70b-versatile` and 16pp for `llama-3.1-8b-instant`; Gemini is 19pp. Within these endpoints and this suite, endpoint capability therefore does not consistently predict either rerun stability or perturbation stability, and the two stability metrics rank the Groq pair in opposite orders.

##### Failure character shifts across endpoints.

The taxonomy is defined at the native tool-call boundary. `wrong_function` means the predicted function-name multiset differs from the expected function-name multiset. `wrong_arguments` means the function names are right but required arguments are missing, mistyped, or have values outside the accepted ground-truth set. `malformed_output` means the provider output or tool-call payload is structurally unparseable, missing, truncated, or degenerate before ordinary argument grading. `other` is the residual class for well-formed task failures not covered above, chiefly wrong call counts. As an illustrative malformed-output case, a Gemini retry produced an over-long mixed-script token-soup argument, redacted here as `arg: "<mixed-script"[...]`; the provider rejected it before it could be graded as an ordinary wrong argument, and the retained taxonomy table records such cases as `truncated_or_abnormal_finish`. Malformed-output failures account for 30% of task failures on `llama-3.1-8b-instant`, 7% on `llama-3.3-70b-versatile`, and <1% on `gemini-3.5-flash`. The weaker endpoint therefore has a visibly larger structural-failure share, while the stronger Groq endpoint and the thinking-enabled Gemini endpoint fail mostly with well-formed but wrong arguments or wrong call counts. Marginal accuracy hides this change in failure character.

Table 4: Main-arm task-failure taxonomy on deduplicated retained rows. Counts are over the 150 x 10 main-arm reruns per endpoint; ’deduplicated’ removes duplicate raw retry rows.

| Endpoint | Wrong fn. | Wrong args | Malformed | Other | Malformed share |
| -------- | --------- | ---------- | --------- | ----- | --------------- |
| Gemini   | 0         | 263        | 2         | 36    | <1%             |
| Groq 8B  | 10        | 270        | 130       | 19    | 30%             |
| Groq 70B | 0         | 247        | 20        | 10    | 7%              |

## 5 Discussion

##### Practical implication.

For these endpoints on the frozen BFCL subset, extra reruns at the frozen decoding setting buy little precision relative to their cost. The observed rerun floor is small: paired SDs are 0.28pp, 0.91pp, and 1.1pp, and ever-flip fractions remain 0.7%, 2.0%, and 2.7%. The uncertainty that remains visible in this audit is instead prompt-template robustness: median perturbation paired SDs are 16pp, 10pp, and 19pp.

##### Operational implication.

At temperature 0 on native tool calling, repeated runs buy almost no extra information after the first small rerun check, so evaluation compute is better spent on matched prompt perturbations, grader audits, or broader instance coverage. Because the observed perturbation multiples are about 58x, about 11x, and about 16x the rerun floor, leaderboard gaps should report prompt sensitivity alongside any rerun error bar. The failure taxonomy adds a second operational warning: marginal accuracy alone hides structural fragility in weaker endpoints, where malformed-output failures remain a larger share of task failures than on the stronger Groq endpoint or the thinking-enabled Gemini setting. For benchmark maintainers, this suggests a reporting contract: publish the frozen instance list, the prompt-template family, paired perturbation SDs, and a small failure-character table with each headline score. For model users, the same contract turns a leaderboard gap into a deployment question: if a gap is smaller than the prompt-perturbation floor, prompt wording and call-surface robustness are more actionable than another batch of identical reruns. For model developers, the failure taxonomy changes what should be debugged: malformed calls point to interface reliability and decoding constraints, whereas well-formed but wrong arguments point to semantic tool-use behavior. Complementary agent-reliability work uses transactional belief commits, dependency-guided rollback repair, provenance-aware shared memory, or embodied recovery-augmented task graphs to diagnose or contain failures during longer-horizon execution (16; 33; 28; 30). NFA instead operates at the benchmark measurement layer, using retained native outputs to separate rerun noise, prompt-surface sensitivity, and tool-call failure character.

##### Methodological implication.

Marginal accuracy alone hides distinct layers of measurement behavior. It hides rerun stability: the endpoint means can look like ordinary benchmark scores even when only a small set of instances ever changes outcome. It hides the perturbation floor: per-variant accuracy ranges are narrow, but matched perturbation paired SDs are much larger than rerun paired SDs. It also hides failure character: malformed-output shares move from 30% to 7% to <1%, while many remaining task failures are well-formed calls with wrong arguments or wrong call counts. For score differences reported on this suite, the paired perturbation matrix and failure taxonomy are therefore more informative than a single marginal accuracy.

##### Open question.

The relationship between capability and stability is not consistent in this measurement. `llama-3.3-70b-versatile` has the larger rerun paired SD than `llama-3.1-8b-instant`, but the smaller median perturbation paired SD. Gemini adds a cross-provider, thinking-enabled point rather than a clean scale comparison. This audit does not explain the reversal; it only establishes that, for these endpoints and this suite, apparent endpoint capability is not the same thing as uniformly lower measurement variability.

## 6 Limitations

##### Scope limits.

This is a scope audit for a specific harness snapshot, not a stable public leaderboard. The benchmark scope is 1 suite: BFCL native tool calling on the AST-graded `multiple` and `parallel` categories, with no executable BFCL categories, irrelevance categories, retrieval tasks, or multi-turn agent trajectories. The result should therefore not be generalized to agents whose errors emerge through environment state, tool side effects, retrieval quality, or long-horizon planning. The completed results cover 3 endpoints from 2 providers; this supports a cross-provider scope statement, but it is still too small to estimate provider-level variance. The endpoint identifiers are also time-bound API products rather than immutable model artifacts. The version-drift guard protects this audit from within-study served-version changes, but it cannot make future provider deployments reproduce the same floor. The reported main and perturbation arms primarily use temperature 0; a temperature-0.7 arm exists outside the completed results reported here, so the paper should not be read as a temperature-sensitivity study. Gemini differs from the Groq endpoints on provider and thinking configuration simultaneously, and its main-arm calls average 189 thinking tokens, so this design cannot separate provider effects from the thinking-enabled setting. The graders are programmatic AST matchers: they make the audit repeatable, but they do not execute calls and can miss semantically correct calls outside the accepted normalization rules or over-credit calls that match the expected structure for superficial reasons. The failure taxonomy inherits that grader boundary: it classifies failures in the retained native-call outputs, not latent reasoning errors that would require human adjudication or executable task replay. The taxonomy is also interface-specific. A malformed native tool payload, a missing provider tool call, and a wrong but parseable argument are operationally different for an application, but this audit does not claim that the same categories would transfer unchanged to JSON-only prompting, constrained decoding, or agent frameworks with repair loops. Finally, the perturbation set is non-archival: the 4 named variants expose prompt-template fragility in this setup, but they do not span every reasonable prompt rewrite, system-message policy, tool-instruction convention, or application wrapper. The perturbation results should therefore be read as a lower-level robustness audit over a declared prompt family, not as an estimate over the population of all possible prompts.

##### Statistical and causal limits.

All estimates are conditional on the frozen study set and the endpoint behavior observed during this audit. The matched design deliberately removes instance-mix variance from the main claims, but that also means the reported rerun and perturbation floors are not estimates of variability over every BFCL item, every future BFCL release, or every deployment prompt distribution. The bootstrap curve in the appendix is a planning diagnostic for matched-set size; it is not a claim that the selected tasks are an independent sample from a stable population of tool-use problems. The analysis is likewise descriptive rather than causal. It can show that rerun noise is small, prompt perturbations are larger, and failure character differs across endpoints, but it cannot identify which training choices, routing policies, decoding constraints, or provider-side validators caused those patterns. Finally, the audit treats the provider endpoint as the measurement object. That is appropriate for leaderboard users who call hosted APIs, but it leaves out questions that require model weights, decoder internals, log probabilities, controlled seeds, or ablations of the serving stack.

## References

- Biderman et al. (2024) S. Biderman, H. Schoelkopf, L. Sutawika, L. Gao, J. Tow, B. Abbasi, A. F. Aji, P. S. Ammanamanchi, S. Black, J. Clive, A. DiPofi, J. Etxaniz, B. Fattori, J. Z. Forde, C. Foster, J. Hsu, M. Jaiswal, W. Y. Lee, H. Li, C. Lovering, N. Muennighoff, E. Pavlick, J. Phang, A. Skowron, S. Tan, X. Tang, K. A. Wang, G. I. Winata, F. Yvon, and A. Zou Lessons from the trenches on reproducible evaluation of language models. arXiv preprint arXiv:2405.14782. External Links:
- Chen et al. (2024) Z. Chen, W. Du, W. Zhang, K. Liu, J. Liu, M. Zheng, J. Zhuo, S. Zhang, D. Lin, K. Chen, and F. Zhao T-eval: evaluating the tool utilization capability of large language models step by step. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics, pp. 9510–9529. External Links:
- Deng et al. (2026) R. Deng, Y. Liu, B. Lipka, Y. Ma, X. Chen, T. Kaler, and J. Ganhotra PerfAgent: profiler-guided iterative refinement for repository-level code optimization. arXiv preprint arXiv:2607.19653. External Links:
- Dodge et al. (2019) J. Dodge, S. Gururangan, D. Card, R. Schwartz, and N. A. Smith Show your work: improved reporting of experimental results. In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing, pp. 2185–2194. External Links:
- Dror et al. (2018) R. Dror, G. Baumer, S. Shlomov, and R. Reichart The hitchhiker’s guide to testing statistical significance in natural language processing. In Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics, pp. 1383–1392. External Links:
- Errica et al. (2025) F. Errica, D. Sanvito, G. Siracusano, and R. Bifulco What did I do wrong? quantifying LLMs’ sensitivity and consistency to prompt engineering. In Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies, pp. 1543–1558. External Links:
- Fu et al. (2026) R. Fu, C. Meng, J. Liu, D. Zhao, Y. Liu, Y. Meng, X. Ma, W. Wu, Y. Zeng, S. Cao, and S. Fong SphUnc: hyperspherical uncertainty decomposition and causal identification via information geometry. External Links:
- Fu et al. (2025) X. Fu, S. Liu, Y. Xu, P. Lu, G. Hu, T. Yang, T. Anantasagar, C. Shen, Y. Mao, Y. Liu, K. Shah, C. U. Lee, Y. Choi, J. Zou, D. Roth, and C. Callison-Burch Learning human-perceived fakeness in AI-generated videos via multimodal LLMs. arXiv preprint arXiv:2509.22646. External Links:
- Gorilla LLM (UC Berkeley) (2026a) Gorilla LLM (UC Berkeley) Berkeley function calling leaderboard dataset. Note: `https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda`Accessed 2026-07-24
- Gorilla LLM (UC Berkeley) (2026b) Gorilla LLM (UC Berkeley) Berkeley function-calling leaderboard. Note: `https://gorilla.cs.berkeley.edu/leaderboard`Accessed 2026-07-24
- Gu et al. (2025) Y. Gu, O. Tafjord, B. Kuehl, D. Haddad, J. Dodge, and H. Hajishirzi OLMES: a standard for language model evaluations. In Findings of the Association for Computational Linguistics: NAACL 2025, pp. 5020–5048. External Links:
- Han et al. (2026) X. Han, Y. Xiao, C. Wu, and T. Zhang How early is early enough? design-dependent observation-window sufficiency in subscription churn prediction. External Links:
- Heineman et al. (2025) D. Heineman, V. Hofmann, I. Magnusson, Y. Gu, N. A. Smith, H. Hajishirzi, K. Lo, and J. Dodge Signal and noise: a framework for reducing uncertainty in language model evaluation. In Advances in Neural Information Processing Systems, Vol. 38. External Links:
- Jin et al. (2026) L. Jin, L. Hu, B. Shen, H. Cai, and Y. Xin Same question, different answer? measuring and mitigating prompt privilege for equitable AI access. arXiv preprint arXiv:2608.08942. External Links:
- Kokane et al. (2025) S. Kokane, M. Zhu, T. Awalgaonkar, J. Zhang, T. Hoang, A. Prabhakar, Z. Liu, T. Lan, L. Yang, J. Tan, R. Murthy, W. Yao, Z. Liu, J. C. Niebles, H. Wang, S. Heinecke, C. Xiong, and S. Savarese ToolScan: a benchmark for characterizing errors in tool-use LLMs. External Links:
- Li et al. (2026a) X. Li, Y. Wang, H. Lu, Z. Chen, M. Li, P. Song, M. Zheng, and T. Cai MemTX: transactional belief commit for stateful agent memory. arXiv preprint arXiv:2607.23929. External Links:
- Li et al. (2026b) Y. Li, Z. Fan, and Z. Zhuang SafetyRepro: configuration-conditional rank instability on alignment benchmarks. External Links:
- Liu et al. (2025) Y. Liu, R. Deng, T. Kaler, X. Chen, C. E. Leiserson, Y. Ma, and J. Chen Lessons learned: a multi-agent framework for code LLMs to learn and improve. arXiv preprint arXiv:2505.23946. Note: NeurIPS 2025 External Links:
- Ma et al. (2024) C. Ma, J. Zhang, Z. Zhu, C. Yang, Y. Yang, Y. Jin, Z. Lan, L. Kong, and J. He AgentBoard: an analytical evaluation board of multi-turn LLM agents. In Advances in Neural Information Processing Systems, Vol. 37.
- Miller (2024) E. Miller Adding error bars to evals: a statistical approach to language model evaluations. arXiv preprint arXiv:2411.00640. External Links:
- Mizrahi et al. (2024) M. Mizrahi, G. Kaplan, D. Malkin, R. Dror, D. Shahaf, and G. Stanovsky State of what art? a call for multi-prompt LLM evaluation. Transactions of the Association for Computational Linguistics 12, pp. 933–949. External Links:
- Patil et al. (2024) S. G. Patil, T. Zhang, X. Wang, and J. E. Gonzalez Gorilla: large language model connected with massive APIs. In Advances in Neural Information Processing Systems, Vol. 37. External Links:
- Qin et al. (2023) Y. Qin, S. Liang, Y. Ye, K. Zhu, L. Yan, Y. Lu, Y. Lin, X. Cong, X. Tang, B. Qian, S. Zhao, L. Hong, R. Tian, R. Xie, J. Zhou, M. Gerstein, D. Li, Z. Liu, and M. Sun ToolLLM: facilitating large language models to master 16000+ real-world APIs. arXiv preprint arXiv:2307.16789. External Links:
- Sclar et al. (2024) M. Sclar, Y. Choi, Y. Tsvetkov, and A. Suhr Quantifying language models’ sensitivity to spurious features in prompt design or: how I learned to start worrying about prompt formatting. In International Conference on Learning Representations, External Links:
- Su et al. (2027) Y. Su, H. Zhu, Y. Tian, C. Zhao, Z. Peng, Y. Liu, L. Zhang, L. Fan, and B. Li Agentic-SQL taxonomy: the research of autonomous and interactive text-to-SQL with LLMs. In Advanced Intelligent Computing Technology and Applications, D. Huang, K. Li, and A. Hussain (Eds.), Lecture Notes in Computer Science, Vol. 16655, Singapore, pp. 323–334. Note: Proceedings of ICIC 2026 External Links:
- Sun et al. (2026) X. Sun, W. Gao, Y. Wang, L. Kong, Y. Li, Z. Fan, Z. Zhuang, W. Dong, Z. Zheng, H. Paranjape, A. Mandal, and J. R. Zhang Beyond accuracy: measuring bias acknowledgment in chain-of-thought reasoning for responsible AI evaluation. Note: ICML 2026 Workshop on Trustworthy AI for Good External Links:
- Wang et al. (2026a) Y. Wang, X. Sun, L. Kong, W. Gao, Y. Li, Z. Fan, and Z. Zhuang Do time series foundation model benchmarks hide regime-dependent failures? evidence from traffic speed forecasting. Note: Accepted at the Workshop on Forecasting as a New Frontier of Intelligence, ICML 2026 External Links:
- Wang et al. (2026b) Y. Wang, Z. Yan, J. Zhang, Z. Wu, M. Zheng, Z. Sun, Y. Zhu, and T. Cai MAP-graph: provenance-aware shared memory for multi-agent workflows. arXiv preprint arXiv:2608.10509. External Links:
- Wang et al. (2026c) Y. Wang, J. Zhang, Z. Wu, T. Cai, Z. Liu, Q. Sun, Z. Sun, M. Dong, M. Zheng, X. Yin, and Y. Zhu From agent traces to trust: a survey of evidence tracing and execution provenance in LLM agents. arXiv preprint arXiv:2606.04990. External Links:
- Xu et al. (2026a) S. Xu, R. Jin, H. Zhou, B. Yue, G. Qiao, Y. Tai, Y. Deng, K. Jia, and G. Liu From reaction to anticipation: proactive failure recovery through agentic task graph for robotic manipulation. arXiv preprint arXiv:2605.11951. Note: Accepted to RSS 2026 External Links:
- Xu et al. (2026b) Y. Xu, Z. Hong, Z. Yang, X. Li, and Y. Ma Chain-aware encoding for microservice trace anomaly detection. External Links:
- Yao et al. (2024) S. Yao, N. Shinn, P. Razavi, and K. Narasimhan $\tau$-bench: a benchmark for tool-agent-user interaction in real-world domains. arXiv preprint arXiv:2406.12045. External Links:
- Yu et al. (2026) C. Yu, Y. Wang, J. Zhang, Y. Duan, M. Zheng, Z. Wu, K. Shi, and T. Cai From faulty memories to corrected actions: dependency-guided rollback repair for memory-augmented agents. arXiv preprint arXiv:2608.10502. External Links:
- Zhu et al. (2024) K. Zhu, J. Wang, J. Zhou, Z. Wang, H. Chen, Y. Wang, L. Yang, W. Ye, Y. Zhang, N. Z. Gong, and X. Xie PromptRobust: towards evaluating the robustness of large language models on adversarial prompts. External Links:
- Zhuang et al. (2026) Z. Zhuang, Y. Li, and Z. Fan Pre-registering the detectable effect: a paired-MDE budget for 4-bit quantization benchmarks, with a pilot audit. External Links:

## Appendix A Diagnostic Tables

Table A.1: Bootstrap rerun paired-SD curve by matched-instance count. These are bootstrap resampling means and can differ from the plug-in rerun paired-SD point estimates in Table 2 (0.28pp, 0.91pp, 1.1pp), because the bootstrap mean of a nonlinear statistic such as the SD need not equal the plug-in value.

| Endpoint | n   | Mean SD | 95% interval |
| -------- | --- | ------- | ------------ |
| Gemini   | 25  | 1.8pp   | 0pp–6pp      |
| Gemini   | 50  | 1.6pp   | 0pp–4.2pp    |
| Gemini   | 75  | 1.4pp   | 0pp–3.4pp    |
| Gemini   | 100 | 1.4pp   | 0pp–2.9pp    |
| Gemini   | 150 | 1.3pp   | 0.4pp–2.6pp  |
| Groq 8B  | 25  | 0.33pp  | 0pp–1.7pp    |
| Groq 8B  | 50  | 0.33pp  | 0pp–1.7pp    |
| Groq 8B  | 75  | 0.36pp  | 0pp–1.7pp    |
| Groq 8B  | 100 | 0.29pp  | 0pp–0.85pp   |
| Groq 8B  | 150 | 0.26pp  | 0pp–0.85pp   |
| Groq 70B | 25  | 1.4pp   | 0pp–5.9pp    |
| Groq 70B | 50  | 1.2pp   | 0pp–4.1pp    |
| Groq 70B | 75  | 1.2pp   | 0pp–3.2pp    |
| Groq 70B | 100 | 1.1pp   | 0pp–3pp      |
| Groq 70B | 150 | 1.1pp   | 0pp–2.4pp    |

Table A.2: Within- and across-fingerprint rerun paired differences. The SD columns report per-pair, instance-level paired-difference SDs across matched rerun pairs; these are at a different aggregation level from the aggregate-score paired SDs in Table 2 and are not directly comparable in magnitude.

| Endpoint | FPs | Within pairs | Within SD | Across pairs | Across SD |
| -------- | --- | ------------ | --------- | ------------ | --------- |
| Gemini   | 1   | 6750         | 11pp      | N/A          | N/A       |
| Groq 8B  | 11  | 1887         | 5.1pp     | 4863         | 2.9pp     |
| Groq 70B | 8   | 1407         | 11pp      | 5343         | 9.8pp     |
