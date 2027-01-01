# Callo: Serving Cache-Miss Requests with Speculative Decoding on Invalidated KV under Prefill-Decode Disaggregation

> **Paper metadata**
>
> - **Authors:** Jianjun Ou, Matthew Lentz
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-13
> - **Identifier:** arXiv:2611.18459v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.18459v1)
> - **Ingest source:** `README/Papers/pdfs/callo-serving-cache-miss-requests-with-speculative-decoding-on-invalidated-kv-under-prefill-decode.pdf` ([PDF](https://arxiv.org/pdf/2611.18459v1))
> - **Source SHA-256:** `731b4d88ef7a03618fdf97dcc7f71b0586c486d4441b54fb23c1470025180571`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Aborted but Not Forgotten: KV-Cache Retention Breaks Rollback Consistency in Language Agents](./aborted-but-not-forgotten-kv-cache-retention-breaks-rollback-consistency-in-language.md) — Distinguish invalidating a prefix from reusing it only as draft evidence.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)

---

# Callo: Serving Cache-Miss Requests with Speculative Decoding on Invalidated KV under Prefill-Decode Disaggregation

Jianjun Ou
Matthew Lentz
Duke University
Duke University
jianjun.ou@duke.edu
mlentz@cs.duke.edu

## Abstract

Agent sessions may involve frequent context edits, which effectively invalidate cached KV state and force requests to wait for re-prefill before decoding. We present CALLO, a disaggregated serving system that leverages invalidated KV for speculative drafts to reduce this latency, while verifying drafts against the exact KV after prefill before committing tokens. CALLO makes effective use of decode resources by scheduling speculations during periods of underutilization and preempting speculations when drafts are likely to not be accepted. We evaluated CALLO on a two-GPU testbed using SWE-agent sessions across three model families, observing all-request speedups of 1.05–1.19× over vLLM at moderate load. We demonstrate that these gains are also realized at scale through cluster-level simulations driven by real-world traces.

## 1 Introduction

Agents frequently work in long sessions (Zhu et al., 2026) that send many requests to the model, where each request includes prior session context as input. For example, coding agents read files, edit code, and run tests within a single session. Across 4,764 real-world Claude Code sessions (Baumann et al., 2026), the median per-session average context length is about 62k tokens per request, and the median session length is 38 requests. As each session progresses, agents will frequently edit this context for various reasons, including: 1) to prevent accuracy degradation (Liu et al., 2024; Hong et al., 2025), 2) to remove errors made previously during the session (Laban et al., 2026; Sinha et al., 2026), 3) to reduce cost by masking or summarizing old context (Yang et al., 2024; Lindenbauer et al., 2025; Nguyen et al., 2026), and 4) as part of memory agent architectures (Packer et al., 2023). Serving such long sessions at scale requires infrastructure tailored to the characteristics of LLM inference. Modern serving systems often rely on prefill-decode (P/D) disaggregation, which is supported by major engines such as vLLM and SGLang.

Unfortunately, such context edits can introduce significant performance and monetary costs because they eliminate much of the benefit from prefix caching. In the absence of edits, the serving engine could maintain the KV cache of the session context, requiring prefilling only for the newly appended tokens (Kwon et al., 2023; Zheng et al., 2024; Gao et al., 2024). Editing earlier context breaks this by invalidating the KV cache for the suffix, forcing the suffix to be prefilled again prior to generation (i.e., the _miss penalty_). For some classes of edits, such as those that mask or summarize old context, this can lead to invalidation of most (if not all) of the KV cache. Each miss delays the agent's next action, and repeated misses accumulate into longer task completion times. In this paper, we focus on the problem of the performance cost as a result of the miss penalty while ensuring lossless output quality.

Addressing the miss penalty is challenging because of the critical path for finishing prefill before starting decoding. P/D disaggregation can help by shifting all prefill work to other GPUs; however, this only protects performance observed by _other_ sessions that are batched with the session that encountered the cache miss and does not help the affected session. Selective recompute, which works well in RAG scenarios with short LLM output, cannot work well in long session agentic workflow (Jiang et al., 2026; Pandey et al., 2026). Compacted KV captures the basic information of the context but leads to quality loss in the output (Li et al., 2025b).

We propose CALLO[^1], a system that reduces the miss penalty in a lossless manner through selective speculative execution. Our key insight is that the miss penalty is a wait on the decode instance, and that instance already holds the request's invalidated KV, which is close enough to the exact KV to draft from. CALLO breaks up the critical path by allowing speculative decoding to proceed with the target model but on the (repositioned) invalidated KV cache while prefilling takes place for the invalidated suffix. CALLO streams the updates from prefilling and modifies the KV cache for decoding in-place as the drafting proceeds. Once the complete KV cache arrives, CALLO verifies the draft tokens and commits the accepted prefix before resuming (standard) decoding. CALLO manages decode resources by scheduling speculations during periods of underutilization while preempting speculations when tokens are likely to not be accepted. This allows CALLO to significantly reduce the miss penalty while gracefully degrading to non-speculation performance under saturated load at the decode instances.

We make the following contributions:

1. We establish invalidated KV as a high-quality draft source and characterize the error and recovery patterns that guide CALLO's design.
2. We design CALLO, including several techniques to improve performance for single speculations (e.g., decoding while prefill streams KV cache updates) as well as across speculations (e.g., determining when to yield a speculation based on its cumulative acceptance probability).
3. We implement CALLO on disaggregated vLLM with live cross-instance KV transfer, without changing vLLM's source or kernels. We evaluate CALLO on SWE-agent workloads across three model families. CALLO achieves 1.06–1.24× miss-request speedups over vLLM at moderate load on our small, real-world testbed. Our cluster-scale simulations demonstrate its benefits extend across varying P:D allocations.

[^1]: CALLO is Italian and Spanish for callus. In biology, callus is provisional tissue that seals a plant wound or bridges a bone fracture, letting the part keep working as it heals before regular tissue replaces it.

_Figure 1._ One edited request. (a) vLLM, like other conventional systems supporting P/D, waits on the D-instance for the exact KV. (b) CALLO drafts on invalidated KV meanwhile, then verifies.

## 2 Background

### 2.1 Context Edits and Prefix Caching

Prefix caches reuse KV only for an exactly matching prefix (Kwon et al., 2023; Zheng et al., 2024). An edit changes later tokens' preceding context or positions, so their cached KV no longer matches the new prompt even when their token IDs are unchanged (Yang et al., 2026; Ji, 2025). This _edit-induced cache miss_ requires computing the suffix again, a _re-prefill_, to obtain _exact KV_. Later requests of the session build on the edited prompt, so the suffix's old KV will not match them either (SWE-agent Team, 2026). The edit has effectively invalidated this KV, which we call the _invalidated KV_, and it remains cached until discarded when its memory is needed.

Removing redundant content cuts input tokens by 40–60% without reducing solve rates (Xiao et al., 2026), yet the cost of re-prefill discourages agent systems from doing so (Ji, 2025; SWE-agent Team, 2026; Goose contributors, 2026). Today's append-only defaults thus reflect what prefix caching makes affordable, not what agents need.

### 2.2 Prefill/Decode Disaggregation

Long prefill steps can delay ongoing decoding when both phases share GPUs (Zhong et al., 2024). Their resource demands also differ: prefill is compute-intensive, while decoding is memory-bandwidth-intensive (Patel et al., 2024). Prefill/decode (P/D) disaggregation places the phases on separate GPUs to avoid this interference and allow independent resource allocation and hardware selection. A _prefill instance_ (P-instance) computes and transfers KV to a _decode instance_ (D-instance), which generates the response. While the P-instance re-prefills an edited request, the D-instance can continue serving other requests.

### 2.3 Speculative Decoding

In speculative decoding (Leviathan et al., 2023; Chen et al., 2023), a drafter proposes tokens and the target model verifies them in one forward pass. Greedy verification accepts the longest prefix matching the target's argmax, then adds a correction token at the first mismatch or a bonus token if all drafts match. This _fixed-tie greedy_ rule preserves the target's choice, and when target logits tie, the lowest token ID wins. An _any-max greedy_ variant also accepts any draft tied exactly for the maximum target logit. Under sampling, probabilistic acceptance and correction preserve the target distribution. In either case, drafts may use approximate state. Draft quality affects acceptance, while verification preserves the chosen decoding rule.

## 3 Motivation

### 3.1 Cache Miss as Opportunity for Speculation

An edit-induced miss puts exact re-prefill on the request's critical path, even when the previous request's KV is still cached on the D-instance. We quantify this opportunity on SWE-bench Verified sessions recorded under edit policies from prior work, rather than cache-constrained append-only defaults (§5.1). Our main workload follows SWE-agent's published configuration: it retains the last five tool outputs in full and replaces older ones with placeholders (Yang et al., 2024), but we also evaluate retaining ten (Lindenbauer et al., 2025).

We present the results in Table 1. On Llama-3.3-70B, 79% of requests in the main workload result in edit-induced misses. A miss prefills 3.1k tokens at the median.

_Figure 2._ Drafts made on invalidated KV (Llama-3.3-70B-Instruct FP8, SWE-agent L5, 32-token window, offline). (a) Miss steps whose first _k_ drafts are all accepted (240 steps), against drafts on the exact KV and n-gram drafts. (b) Agreement by the draft's top-1 minus top-2 logit gap (1,400 steps); below, the share of positions in each bin. (c) Accepted drafts when a share _f_ of the invalidated KV's position–layer cells is replaced by exact KV before drafting: CALLO's delivery order and two reference orders (240 steps; bands: 95% confidence intervals).

_Table 1._ Workloads recorded on SWE-bench Verified and replayed in the evaluation (§5.1). L_n keeps the last n observations in full. For each miss request, Prefill counts tokens computed by P-instances, and Reusable counts those whose invalidated KV remains on D-instances.

| Workload | Prompt mean | Reply mean | Miss rate | Prefill p50/p90 | Reusable p50/p90 |
|---|---|---|---|---|---|
| Llama L5 | 13.5k | 117 | 79% | 3.1k/8.9k | 2.5k/7.4k |
| Llama L10 | 15.3k | 121 | 58% | 8.3k/18.3k | 7.6k/16.8k |
| Gemma L5 | 15.4k | 199 | 74% | 5.2k/8.3k | 4.2k/7.2k |
| Gemma L10 | 17.5k | 189 | 53% | 10.9k/15.5k | 9.8k/14.5k |
| Mistral L5 | 18.1k | 173 | 87% | 4.7k/14.1k | 3.9k/13.4k |
| Mistral L10 | 19.7k | 224 | 73% | 8.4k/15.9k | 7.8k/15.3k |

Directly decoding on approximate KV can change outputs, and early deviations can propagate across an agent session (Yao et al., 2026; Laban et al., 2026). CALLO therefore commits tokens only on exact KV. Drafting, however, need not wait. While the P-instance recomputes the exact KV, the D-instance can use its spare capacity (§2.2) to draft with the target model on the invalidated KV. Each accepted draft token removes a decode step from the request's critical path.

### 3.2 Invalidated KV as Speculative State

The same dependence on earlier tokens that invalidates the KV after an edit also keeps it close to the exact KV. A retained token is unchanged, and re-rotation adjusts its keys to their new positions. An edit invalidates its KV by changing the context it attends to, most of which remains unchanged (Appendix B.2). At the output the difference is small. In our offline replay (Appendix B.1), we feed the model on invalidated KV the tokens that exact decoding generates. The predicted next token matches that on the exact KV at 98.3% of positions, and the next-token distribution is within 0.01 total variation of the exact one at 80%. Invalidated KV is thus not noise: invalid as committed state, yet close enough to serve as speculative state. Nor is it an approximation in the usual sense. Unlike compressed, quantized or sparsified KV, which approximates the current context (Tiwari et al., 2025; Sadhukhan et al., 2025; Sun et al., 2024), invalidated KV misses only the edit. Its error therefore has a structure: where it enters, which tokens it flips, and how it heals as the exact KV arrives. The rest of this section measures this structure, and CALLO's design rests on it (Table 2).

_Table 2._ Properties of invalidated KV measured in §3.2, and the design choices of CALLO they motivate.

| Property of invalidated KV | Design choice |
|---|---|
| Close to the exact KV | Inherit and reposition (§4.2) |
| Near-exact acceptance (Fig. 2a) | Target-model drafting (§4.1) |
| Errors at near-ties (Fig. 2b) | Cumulative early stop (§4.5) |
| Heals layer by layer (Fig. 2c) | Layer-wise streaming (§4.3) |
| Mixing never hurts (Fig. 2c) | Lock-free drafting (§4.3) |

Drafts made on invalidated KV survive exact verification almost as often as tokens decoded directly on the exact KV. We replay miss requests of our main workload offline and draft 32 tokens on invalidated KV re-positioned as in §4.2. The whole window is accepted in 65% of miss requests under fixed-tie greedy verification and 70% under any-max greedy verification. Tokens decoded on the exact KV reach 80% and 86%, a ceiling below 100% because single-token decoding and the multi-token verification pass differ numerically at near-ties. Prompt-lookup n-grams (Saxena, 2023), which copy continuations of matching prompt sequences, need no KV but reach only 12% (Figure 2a). The target model only reaches 10% when drafting on the valid prefix and newly added tokens, with the retained suffix left out. Drafts on invalidated KV thus need both the target model and the context that invalidated KV holds. Appendix B.3 gives the same measurements for the other two models.

Drafts fail where the model itself hesitates (Figure 2b). Where the draft's top-1 logit exceeds its top-2 by at least one, the exact model agrees at 97–100% of positions; where the gap is below 0.5, at only 65%. These near-ties account for 2.4% of draft positions but 60% of first mismatches. Gaps below one account for 5% of positions and 85% of first mismatches. Invalidated KV changes token choices mainly at near-ties, and the model is rarely confident in drafts that later fail verification. Where a draft will fail is therefore foreseeable while it is being made, in its own logit gap.

Drafting need not wait for all of the exact KV and can use each part as the P-instance streams it in (Figure 2c). A mixture of invalidated and exact KV is a nonstandard state, yet at no share does it accept significantly fewer drafts than the invalidated KV alone, and some mixtures accept significantly more. What the exact KV adds depends on the order in which it arrives. When whole layers turn exact first, acceptance stays flat while the first layers arrive and then rises. Once half of the layers are exact, drafting accepts significantly more drafts than on invalidated KV and as many as on the exact KV. The same shares delivered position by position, as fine-grained chunked prefill completes them, give no significant gain over invalidated KV and stay below the exact KV. CALLO follows a third order, pushing each 8k-token prefill chunk layer by layer in order to keep vLLM unchanged. Its acceptance closely tracks the first-layers reference. The state built from invalidated KV thus heals in place as exact KV arrives. Layer-wise delivery makes better intermediate states available for drafting.

_Figure 3._ Architecture of CALLO and the life of a miss request. (a) Numbers give the order of events in this example: (1) the P-instance starts the re-prefill while the D-instance starts staging, (2) the D-instance registers the request's blocks with the P-instance, (3) the P-instance's connector starts writing each finished layer into them, (4) the D-instance starts drafting, (5) the P-instance signals completion, and (6) the D-instance starts verification. (b) The D-instance's batch with a limit of four requests, of which SR1 and SR2 speculate: when R3 arrives, SR2 yields its slot but keeps its drafts for verification.

## 4 Design

### 4.1 Overview

CALLO breaks the serial prefill–decode critical path of an edit-induced cache miss by overlapping exact re-prefill with speculative decoding, where the invalidated KV serves as a good source for drafts (Figure 1).

Our design follows three principles:

1. _Lossless:_ CALLO uses invalidated KV for proposals, but only commits based on the exact KV.
2. _Harness Agnostic:_ CALLO finds every edit itself and does not require modifying the harness.
3. _Prioritize Exact:_ CALLO never allows speculation to block decoding on exact KV and terminates speculations early when they degrade (i.e., unlikely to verify subsequent tokens).

Figure 3a shows CALLO's components and the phases of one miss request. When the CALLO scheduler on the D-instance decides to admit the speculation for a request, it first _stages_ the request, building its _provisional KV_ by repositioning invalidated KV and computing KV for new tokens (§4.2). The D-instance then _drafts_ with the target model on provisional KV while CALLO's connector on the P-instance writes each layer's exact KV into place as soon as it is computed (§4.3). The P-instance's completion event starts _verification_, which commits the accepted drafts before ordinary decoding resumes (§4.4). Speculating requests share the D-instance's batch with ordinary requests and yield to them (Figure 3b, §4.5); requests that cannot speculate follow the ordinary path.

### 4.2 Building the Provisional KV

The invalidated KV comes from the previous request of the same session. When that request finishes, its KV stays in the decode instance's prefix cache, like that of any finished request, until its memory is needed. CALLO builds its provisional state by inheriting the KV of retained tokens from this cache and repositioning it for the edited prompt.

The prefix up to the edit is reused exactly, through the engine's ordinary prefix cache. The suffix is more challenging: even when the tokens are unchanged, the edit can shift their positions making the cached KV no longer line up with the new prompt. CALLO therefore aligns the previous request's tokens, including those of its reply, with the new prompt. It finds runs of identical tokens and keeps them in order, so that each position of the new prompt either maps to a position of the previous request or is new. It then copies the KV of the mapped positions into the request's blocks at their new positions, re-rotating each key with a fused Triton kernel. Once the copy completes, the decode instance releases its temporary references to the source blocks, allowing ordinary prefix-cache eviction when no other references remain. The copy is the only part of staging that runs outside a D-instance batch.

At this point, the remaining positions have no counterpart in the previous request. They are the spans that the edit introduced in the middle of the context and the _tail_, the newly appended messages at its end. The decode instance computes them as the request's own prefill chunks in its ordinary batch, alongside other requests' decode rows, and keeps them apart from the blocks that the prefill instance writes, so that the prefill instance can write the request's blocks without any lock (§4.3). Each chunk holds at most _Cs_ = 112 tokens of one span, so a long span or several separate spans take several steps instead of stalling the batch. The last chunk ends with the prompt's last token, whose output is the first draft. On the main workload (§5.1), staging computes a median of 424 tokens per speculating miss request, almost all from the newly appended turn. Since staging delays every request in the D-instance batch, CALLO applies a policy to determine when to admit speculations based on the number of staging tokens and the active requests in the batch (see §4.5).

Hybrid models need no new mechanism. Gemma-4-31B interleaves full-attention layers with sliding-window layers that read only the previous 1,024 positions, and vLLM keeps a sliding-window layer's KV only for that last window. CALLO stages each of vLLM's KV cache groups on its own, as in a dense model, without changing vLLM's hybrid KV cache manager or its kernels.

### 4.3 Overlapping Drafting with Exact Re-prefill

CALLO does not change the computation of the re-prefill, but it does push the KV to the D-instance at a finer granularity. As in vLLM's push mode, the D-instance tells the P-instance where the request's blocks are in a _registration_. After each attention layer, the prefill instance records a CUDA event and hands the layer's blocks to a writer thread, which issues the push once the event has completed and the registration has arrived. The prefill instance can hence recompute the suffix while the decode instance is still staging. A final push carries the completion notification and is issued only after every layer's push has completed. If CALLO admits the speculation, it will keep drafting until this notification arrives. All of the operations, prior to verification, are asynchronous: the P-instance forward pass does not block waiting on the D-instance registration, and D-instance drafting does not block waiting on the P-instance to start prefill.

There are two key aspects to our design that help reduce the end-to-end latency. First, streaming each layer's KV as it is produced spreads transfers over prefill, reducing bursts at the end (especially when requests share a link). Second, layer-major KV updates also support higher draft acceptance than position-major updates (Table 2). Ideally, this means delivering one layer's exact KV for the entire suffix before moving to the next layer. To preserve vLLM's chunked prefill, CALLO instead streams layer by layer within each chunk. On our GPUs, vLLM's default chunk holds up to 8,192 tokens, and 88% of re-prefills fit in one, so most miss requests still receive their exact KV in pure layer order.

The D-instance drafting will read the KV blocks while the prefill instance writes into them, without any lock or synchronization. While drafting overlaps with the P-instance's writes, the two instances write to separate blocks. The decode instance sends the registration only after repositioning the retained KV, so incoming exact KV always overwrites the provisional copy in-place. It keeps the prompt KV it computes during staging in _scratch blocks_, separate from the blocks that receive the prefill instance's writes (Appendix C.4). Staging and drafting read these scratch blocks together with the shared context that the prefill instance refreshes in place. The draft will write past the end of the prompt, but this is not an issue because the P-instance will never write to those locations. D-instance reads may interleave with P-instance writes, since a draft may read a row before, after or while its exact version lands. This race affects only which tokens are proposed; however, our mixed-state experiments in §3.2 show no significant loss in draft acceptance relative to invalidated KV alone, and higher acceptance once half of the layers are exact. At verification, the D-instance switches to the request's own blocks and frees the scratch blocks. They take a small share of the KV pool (§5.3) and are capped (Appendix D).

### 4.4 Verification

Verification begins only after the completion notification (§4.3) confirms that the request's entire prompt KV is exact and available in the D-instance memory. If the D-instance did not admit the speculation for a request, or if the exact KV arrives before the first draft, there is nothing to verify; however, in other cases, there are one or more draft tokens produced that need to be verified. In the request's next scheduled step, the decode instance runs one forward pass over the last prompt token and all _k_ drafts, as a (_k_+1)-token chunk in its ordinary batch. The verification pass reads the exact KV and recomputes the drafts' own KV. Its logits therefore depend only on exact KV, regardless of how the drafts were generated (principle 1). The verifier accepts draft tokens up to the first rejection and discards the remaining tokens. It commits the accepted prefix together with a correction token, or a bonus token if all drafts are accepted (§2.3). The accepted prefix retains the KV recomputed during verification, so no further repair is needed. CALLO verifies with fixed-tie greedy decoding by default, which maintains lossless behavior, but also supports any-max greedy verification, which accepts any co-maximum of the logits, as well as speculative sampling (Leviathan et al., 2023; Chen et al., 2023).

### 4.5 Decode-Side Policy

CALLO uses spare decode capacity to advance requests while their exact KV is being computed and transferred. Relaxing the prefill–decode dependency gives the scheduler more work to choose from, but offers less benefit when ordinary requests already keep the decode instance busy. The policy therefore gives ordinary requests priority and backs off as they compete for capacity (principle 3). Three rules implement this policy.

_Admission:_ A miss request needs a free slot that no ready request needs. The required cached KV must include at least 256 reusable tokens of invalidated KV, and the request's staging tokens _s_, multiplied by the number _B_ of requests in the batch including itself, must stay within a budget _K_, which bounds the delay that staging adds to every request in the batch. We only decide whether to admit a speculation immediately when a request arrives and will not queue speculations.

_Early Stop:_ For greedy decoding, CALLO estimates the probability that all drafts so far survive verification as the product of per-draft agreement probabilities, calibrated offline from each model's logit gaps (Table 2). We call this the _cumulative acceptance probability_. CALLO stops drafting when it falls below _θ_ = 0.3, but this is a configurable parameter.

_Yielding:_ When ready requests need more slots than are free, drafting requests give theirs up, those with the lowest cumulative acceptance probability first. They keep their KV and drafts for verification, as SR2 does in Figure 3b.

Our default uses the same thresholds across serving configurations, with a confidence mapping calibrated per model. Appendix D details parameter choices and extensions using richer model or workload information.

### 4.6 Serving Integration

CALLO loads through vLLM's scheduler and KV-connector extension points (the orange components in Figure 3a), without changing its source or existing kernels. Staging, drafting and verification use vLLM's existing batched execution path. KV written during speculation is kept out of the prefix cache to prevent other requests from reusing unverified state. If speculation is abandoned or preempted, the request returns to ordinary service while retaining blocks that the P-instance may still write. Appendix C details the integration and block lifetimes.

## 5 Evaluation

We evaluate how CALLO's latency gains vary with load and available decode capacity, and separate the contributions of speculation and its transfer path. We also measure memory use and interference with ordinary requests, and test the system at cluster scale.

### 5.1 Experimental Setup

**Hardware and models.** One P-instance and one D-instance each run on an NVIDIA H200 NVL (141 GB), connected by NVLink. The instances run vLLM 0.29 (Kwon et al., 2023), transferring KV through NIXL. We evaluate Llama-3.3-70B-Instruct (Meta, 2024) in FP8, and Gemma-4-31B (Gemma Team, Google DeepMind, 2026) and Mistral-Small-3.2-24B (Mistral AI, 2025) in bf16. Unless stated otherwise, results use Llama-3.3-70B on SWE-agent L5.

**Workloads.** We use SWE-agent 1.1 (Yang et al., 2024) with the published configuration: it retains the last five tool outputs in full (replacing older ones with placeholders), but we also evaluate retaining ten (Lindenbauer et al., 2025). For each model and setting, we record prompts, replies and tool times on the same 100 SWE-bench Verified (Jimenez et al., 2024) issues at temperature 0. We held out 20 issues to calibrate early stopping. We evaluate only the remaining eligible sessions (Appendix A). Sessions arrive at a fixed rate on a seeded schedule shared by all systems. Each system replays the recorded prompts and generates the recorded number of reply tokens. Each session waits for its reply and the recorded tool time before issuing the next request. We measure only sessions that arrive after a warm-up, and further sessions keep arriving until these finish, so every measured request runs at the target load (Appendix A.2).

**Systems.** The baseline is unmodified vLLM with native NIXL push, using the same version as CALLO. Its native connector sends a request's KV only after its prefill finishes. CALLO includes its complete transfer and speculation paths and uses fixed-tie greedy verification. Its default policy uses _θ_ = 0.3, at least 256 reusable tokens of invalidated KV, and a scratch cap of 10% of the D-instance's KV pool. The staging budget _K_ is 4,096 token-requests (§4.5). We also evaluate CALLO-Stream, which keeps CALLO's transfer path but disables speculation, to separate the two contributions.

_Table 3._ Mean request-latency ratios (vLLM/CALLO) for miss requests and all requests. D-instance batch limit: 16. Ratios use requests completed by both systems.

| Workload | Light (12%) Miss | Light (12%) All | Moderate (52%) Miss | Moderate (52%) All | Full (100%) Miss | Full (100%) All |
|---|---|---|---|---|---|---|
| Llama L5 | 1.13 | 1.10 | 1.19 | 1.14 | 1.32 | 1.27 |
| Llama L10 | 1.24 | 1.17 | 1.24 | 1.19 | 1.21 | 1.17 |
| Gemma L5 | 1.07 | 1.05 | 1.06 | 1.05 | 1.10 | 1.09 |
| Gemma L10 | 1.11 | 1.07 | 1.11 | 1.08 | 1.12 | 1.10 |
| Mistral L5 | 1.15 | 1.14 | 1.16 | 1.14 | 1.16 | 1.15 |
| Mistral L10 | 1.21 | 1.15 | 1.19 | 1.14 | 1.15 | 1.13 |

**Metrics.** We report the ratio of vLLM's mean request latency to CALLO's on the same requests, separately for all requests and misses. We obtain 95% confidence intervals by resampling the measured sessions. A request's baseline miss penalty is the wait from arrival until exact KV lands on the D-instance. Its _folded share_ is the net reduction in request latency divided by this penalty, accounting for staging and verification.

**Load.** Near capacity, the system keeps pace with arrivals, but suffers from queueing latency and has little headroom. We estimate capacity by sweeping vLLM's session arrival rate (Appendix E.3). Load levels come from a week of Azure's coding traffic (Stojkovic et al., 2025). We take its 99th-percentile request rate across 10-minute windows as the provisioning peak. The 25th and 75th percentiles are approximately 12% and 52% of this peak. We therefore evaluate each configuration at _light load_ (12% of capacity), _moderate load_ (52%) and _full load_ (100%).

### 5.2 End-to-end serving

Across the evaluated models and context-management settings, CALLO reduces mean request latency at both light and moderate load (Table 3). On the main configuration, all requests are 1.10× and 1.14× as fast as with vLLM, respectively. How these gains change as load rises depends on which instance becomes the bottleneck.

Figure 4 sweeps the arrival rate on the main workload with D-instance batch limits of 16, 6, 4 and 2. Reducing the batch limit brings decode contention at lower arrival rates. With a limit of 16, the all-request speedup over vLLM rises from 1.10× at light load to 1.27× at full load. The P-instance becomes the bottleneck while the D-instance still has free slots, and speculation remains effective as longer waits for the P-instance leave the D-instance more time to draft. High overall load can therefore coexist with spare decode capacity. Limits of 6 and 4 follow the same curve, since their D-instance fills only near capacity. With a limit of two, the D-instance runs full about half the time at its measured capacity of 0.02 sessions/s, and the speedup stays around 1.10–1.12×.

_Figure 4._ All-request speedup (vLLM/CALLO) across D-instance batch limits. Lower panels show baseline time with requests queued at the P-instance and with the D-instance full while requests wait. Error bars: 95% CIs. Hollow markers: either run left measured requests unissued or unfinished.

_Figure 5._ Contributions of streaming and speculation to all-request speedup. Dashed: measured CALLO-Stream. Both curves use requests completed by all three systems. CIs and hollow markers follow Figure 4.

Speculation alone would not produce these trends. Since CALLO backs off as the D-instance fills (§4.5), its gain should hold with a limit of 16 and shrink with a limit of two. The speedup instead grows with a limit of 16 and holds with a limit of two, because CALLO's transfer path saves more as the P-instance becomes busier.

Figure 5 confirms this split. Relative to CALLO-Stream, speculation reduces mean all-request latency by 8% at light load and 10% at full load with a D-instance batch limit of 16. Its contribution narrows as decode resources become contended, as the policy intends. With a limit of two, speculation reduces latency by 3% at capacity, and the transfer path accounts for most of the gain. Past capacity (hollow markers), queues keep growing, so these ratios are not steady-state gains (Appendix E.4).

_Figure 6._ Mean latency breakdown for 624 miss requests that speculate under CALLO at moderate load. Whiskers: 95% CIs. Grey ends at exact-KV arrival, estimated for vLLM. Hatched: accepted drafts, in equivalent baseline decode time.

Figure 6 shows how CALLO shortens the critical path of speculating miss requests at moderate load. Under vLLM, these requests wait 1.7 s for exact KV and then spend 2.9 s decoding. With CALLO, exact KV arrives 0.4 s sooner, and the time remaining after its arrival falls by another 0.4 s. Accepted drafts advance the reply during the wait, leaving less decoding after exact KV is ready. Together, the savings shorten the request by 0.8 s on average, folding 47% of its miss penalty.

The context-management setting also changes the opportunity per miss. Across all three models, retaining ten observations produces fewer misses but longer suffixes to prefill (Table 1). On Llama-3.3-70B, the miss rate falls from 79% to 58%, while the median prefill per miss grows from 3.1k to 8.3k tokens. At moderate load, the miss-request gain rises from 1.19× to 1.24×, and the all-request gain from 1.14× to 1.19× (Table 3). A lower miss rate can thus coexist with a larger end-to-end gain when each miss exposes more work to overlap.

### 5.3 Memory

CALLO stays within vLLM's GPU memory budget by setting aside 0.75 GiB on the D-instance for runtime buffers. This reduces the D-instance's KV pool by 1.5% on the main configuration. Across the evaluated runs, recorded allocator reservations beyond the startup footprint use at most 0.29 GiB of this headroom.

Invalidated KV stays in the prefix cache and needs no extra reservation (Table 7).

At moderate load on the main configuration, scratch blocks occupy 0.24% of the D-instance's KV pool on average and 2.71% at peak. Requests that make progress while waiting also finish and release their KV sooner. Overall, mean KV pool occupancy is 24.6% under CALLO, compared with 27.2% under vLLM. Peak occupancy is similar, at 75.4% and 75.1%, respectively.

### 5.4 Cluster-scale simulation

To examine how CALLO behaves beyond a single P/D pair, we simulate a 96-GPU cluster serving Llama-3.3-70B on SWE-agent L5. We evaluate P:D ratios of 1:2, 1:1, 2:1 and 3:1 with a cache-aware router that preserves session affinity while balancing load. For each P:D allocation, we sweep the arrival rate, taking vLLM's capacity as 100% load. Engine-step times are fitted to testbed measurements, and draft acceptance is modeled from recorded speculations. Appendix F describes the model and its calibration against the testbed.

_Figure 7._ Miss-request speedup over CALLO-Stream across P:D allocations in a 96-GPU cluster. Load is relative to each allocation's vLLM capacity. Below: share of Azure's week at or below each load; the dashed light (12%) and moderate (52%) loads are its 25th and 75th percentiles.

Figure 7 compares CALLO with CALLO-Stream to isolate speculation's contribution. At light load, all four P:D allocations achieve similar miss-request speedups of 1.110–1.131×. As load rises, configurations with fewer D-instances have less room for speculation, widening the speedup range to 1.025–1.128× at moderate load. At 2:1, the gain persists up to capacity. At 3:1, the ratio returns to 0.99–1.00 beyond about 85% of capacity.

The Azure trace spends most of the week at or below moderate load (lower panel), where all four allocations benefit from speculation. Weighting the load-sweep results by the week's traffic gives miss-request speedups of 1.130×, 1.095×, 1.044× and 1.027× for P:D ratios of 1:2, 1:1, 2:1 and 3:1, respectively.

### 5.5 Correctness and Overheads

We validate correctness in instrumented fixed-tie greedy runs, separate from the timed experiments. We compare fingerprints of the prompt KV read during verification with those of its exact sources. We check acceptance decisions and committed tokens against the target model's argmax from the same verification pass. Outputs may differ across runs because batch composition can affect numerical results. We also check the state after rollback. Across 1,928 verification events and 44,792 committed tokens, we find no KV-fingerprint mismatches and no acceptance, output, or rollback-state violations.

Staging, drafting and verification share the D-instance's batches with ordinary decoding. We compare requests that do not speculate under CALLO with the same requests under CALLO-Stream. On the main configuration, their mean time from the P-instance's response to reply completion is about 2% longer at low load and 6% longer near capacity. The end-to-end gains in §5.2 include this cost.

_Table 4._ Single-request ablations on Llama-3.3-70B and SWE-agent L5. Folded: net share of miss penalty hidden. Speedup: ratio of mean miss-request latencies (vLLM/variant). Accepted: mean accepted drafts per miss request, including zeros.

| Variant | Folded | Speedup | Accepted |
|---|---|---|---|
| CALLO (fixed-tie greedy) | 49% | 1.15 | 22.6 |
| CALLO-Stream | 4.5% | 1.01 | – |
| any-max greedy verification | 54% | 1.17 | 24.4 |
| speculative sampling, _T_=0.8 | 45% | 1.14 | 21.4 |
| n-gram drafts | 18% | 1.05 | 7.5 |

## 6 Ablation Study

On the testbed, we run one request at a time with both instances initially idle. To isolate the mechanism, these runs disable admission thresholds and confidence early stopping. Staging is unchunked, and the candidate window is capped at 111 tokens. We then use the cluster simulator to study streaming and decode-side policy under resource contention. Additional results and more detailed analyses appear in Appendices D and F.

### 6.1 Speculation Gains

We first measure how much useful decoding can overlap the wait for exact KV. With fixed-tie greedy verification, CALLO hides 49% of the estimated miss penalty and achieves a 1.15× miss-request speedup over vLLM. CALLO-Stream gives a 1.01× speedup.

Of all drafted tokens, 75% survive verification, and 69% of miss requests accept their entire generated draft window. In 97% of these fully accepted windows, drafting ends when the exact KV arrives.

### 6.2 Verification Rules

Any-max greedy verification accepts any draft whose target logit exactly equals the maximum. It commits 24.4 drafts per miss request and hides 54% of the miss penalty.

For speculative sampling, both draft and target distributions use _T_ = 0.8 and top-_k_ = 64. We use the same greedy vLLM reference and fixed reply lengths as the other variants. CALLO commits 21.4 drafts per miss request and achieves a 1.14× speedup over vLLM.

### 6.3 Draft Source

We replace invalidated KV-based drafting with prompt-lookup n-grams to test whether a cheaper draft source can deliver similar gains. Prompt lookup forms a single draft window while waiting for exact KV, avoiding GPU staging and drafting. Both variants use fixed-tie greedy verification.

Prompt lookup yields 7.5 accepted drafts per miss request, hiding 18% of the miss penalty and achieves a 1.05× speedup.

### 6.4 Transfer Path

Layer-wise delivery spreads each request's KV transfer over prefill, reducing bursts when requests share a link. Replacing it with asynchronous burst transfer has little effect in the 1:1 cluster. In the 3:1 cluster, three prefill instances share each decode instance's link. With speculation disabled to isolate transfer costs, layer-wise delivery raises miss-request speedup from 1.094× to 1.115× at 90% load. Both variants handle completion promptly.

Most of the transfer-path gain over vLLM comes from handling completion without waiting for the P-instance's running step to end.

### 6.5 Decode-Side Policy

Admission balances speculation opportunities against interference on the D-instance. In the simulated 1:1 cluster, removing the staging budget barely changes miss-request speedup but eliminates the gain over vLLM for non-speculating requests at 90% load. Early stopping consistently lowers the fraction of drafts discarded at verification in every tested P:D allocation and load. The default _θ_ = 0.3 reduces discarded drafts by 30% while retaining 97% of accepted drafts, compared with disabling early stopping. This benefit also holds at _θ_ = 0.1 and 0.5, without precise threshold tuning. Under a fair per-request compute budget, early stopping improves compute efficiency and creates room for richer drafting policies, discussed in Appendix D.4.

## 7 Discussion

CALLO illustrates a broader use of invalidated caches. A small change to the prefix, positions or model weights can invalidate a cache without destroying its value as speculative state. Beyond the context edits studied here, the same approach applies when a harness rewrites a memory block (Packer et al., 2023) or refreshes a document in place. Whether a cache computed before an adapter switch also drafts well remains open.

CALLO's saving follows the wait for re-prefill. Its relative gain depends on how much of a request that wait is. When requests generate very long outputs, as under extended reasoning, decoding dominates and the saving is only a small fraction of the request. Latency-sensitive tasks sit at the other end. They keep reasoning short so that each reply arrives quickly, which makes the re-prefill wait a large part of the latency that remains, and the relative gain rises with it. CALLO is best suited to this type of task.

CALLO drafts only during the wait; once ordinary decoding resumes, conventional speculative drafters (Leviathan et al., 2023; Li et al., 2024a) can take over. Within the wait, Figure 2c shows that progressively refreshed KV can support better drafts. During online drafting, later updates cannot revise drafts already generated. Our refresh controls show no measurable acceptance gain on L5 or L10, while in-place updates avoid the frozen L5 control's extra 1.1 GiB of KV space (Appendix B.4). Richer policies could exploit the improving state through delayed drafting or draft trees (Cai et al., 2024; Li et al., 2024b). Delayed drafting trades a shorter window for better KV.

CALLO uses spare compute on the D-instance, where ordinary decoding is bandwidth-bound. Prefilling the whole suffix on the D-instance offers another way to use this compute while avoiding the remote wait (NVIDIA, 2026a; Li et al., 2026; He et al., 2026). A natural placement policy combines the two approaches. When a suffix is short enough to prefill without substantially delaying ordinary decoding, the D-instance handles it locally without speculation. Longer suffixes go to the P-instance, while CALLO drafts on the D-instance during the wait.

CALLO requires session affinity, the previous request's KV still in cache, and spare decode capacity. Otherwise, the request takes the non-speculating path. Its gain does not rely on code predictability: 96% of the draft positions in Figure 2b lie in the agent's natural-language reasoning, before its command. Drafts fail where the model hesitates (§3.2), so its gain depends on the model's confidence in its output.

## 8 Related Work

Prefix caching (Kwon et al., 2023; Zheng et al., 2024; Gao et al., 2024; Qin et al., 2025) reuses KV only up to the first edit. Approximate reuse goes beyond it through prompt modules (Gim et al., 2024), cached chunks with selective recomputation (Yao et al., 2025; Hu et al., 2025), or positional re-embedding after truncation (Gao et al., 2024). Closest to our setting, Leyline re-rotates the suffix after an agent's span edit (Ma et al., 2026), while PatchKV and budgeted repair first recompute edit-local positions (Yang et al., 2026; Mao et al., 2026). These methods decode on approximate KV, so outputs can change. CALLO also re-positions invalidated KV, but uses it only to propose tokens and commits only what exact KV confirms. Cache-aware harnesses preserve reuse by postponing or batching edits (Xu et al., 2026; Nguyen et al., 2026). CALLO complements them by lowering the cost of each edit.

Disaggregated serving (Zhong et al., 2024; Patel et al., 2024; Qin et al., 2025) and chunked prefill (Agrawal et al., 2024b) protect decodes from long prefills. Agent-aware serving retains KV across tool calls (Abhyankar et al., 2024; Li et al., 2025a; Pan et al., 2025). An edited request still waits for exact KV. Mooncake and Splitwise shorten this wait through layer-wise streaming. CALLO turns it into drafting, and the retention policies above can help keep its draft state resident.

Most speculative drafters need exact prompt KV or their own prefill before drafting (Leviathan et al., 2023; Cai et al., 2024; Li et al., 2024a). Other methods use the target model to draft on sparse, compressed or quantized KV to reduce decoding traffic (Sun et al., 2024; Sadhukhan et al., 2025; Tiwari et al., 2025; Zhao et al., 2026), or overlap drafting with loading or transfer (Yao et al., 2026; Han et al., 2026). CALLO drafts on KV already cached for a previous context, rather than a lossy copy of the current one.

StaleSpec (Anonymous, 2026) is concurrent work that shares the same idea of leveraging (re-aligned) invalidated KV while verifying with the exact KV. CALLO goes beyond this work in several different ways. First, we observe that streaming the KV to the D-instance as prefill takes place is helpful from both a latency and draft acceptance perspective. Second, we focus on when to schedule and yield speculations based on varying load to support deployment in real-world P/D disaggregated systems, including identifying draft hesitation as a strong indicator for yielding.

## 9 Conclusion

In this paper, we addressed the problem of reducing the latency penalty observed in existing systems when agents choose to edit contexts such that traditional prefix caching is no longer sufficient. CALLO leverages invalidated KV state to speculate on a draft, which it verifies after the exact KV arrives. We identify multiple opportunities to improve this speculation, including streaming of KV updates in-place as drafting continues. Additionally, CALLO addresses how to effectively schedule and yield speculations as session (and request) load varies over time, including using the cumulative acceptance probability to identify when later draft tokens are unlikely to verify. Our experiments, both on a small testbed and cluster-level simulation, demonstrate the effectiveness of CALLO at reducing the latency penalty.

## Acknowledgments

We used AI assistants and coding agents (ChatGPT, Codex and Claude Code) to help implement CALLO and its simulator, run experiments, search related work, and polish and edit parts of the text.

## References

- R. Abhyankar, Z. He, V. Srivatsa, H. Zhang, and Y. Zhang. InferCept: Efficient intercept support for augmented large language model inference. In _International Conference on Machine Learning (ICML)_, 2024.
- A. Agrawal, N. Kedia, J. Mohan, A. Panwar, N. Kwatra, B. S. Gulavani, R. Ramjee, and A. Tumanov. Vidur: A large-scale simulation framework for LLM inference. In _Conference on Machine Learning and Systems (MLSys)_, 2024a.
- A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani, A. Tumanov, and R. Ramjee. Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve. In _Symposium on Operating Systems Design and Implementation (OSDI)_, 2024b.
- Anonymous. Speculating on the past: Lossless reuse of stale KV caches via self-speculative verification. Under review at ICLR 2027, https://openreview.net/forum?id=96mkAG7gh1, 2026.
- J. Baumann, V. Padmakumar, X. Li, J. Yang, D. Yang, and S. Koyejo. SWE-chat: Coding agent interactions from real users in the wild. arXiv preprint arXiv:2604.20779; dataset at https://huggingface.co/datasets/SALT-NLP/SWE-chat, 2026.
- T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, and T. Dao. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In _International Conference on Machine Learning (ICML)_, 2024.
- C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper. Accelerating large language model decoding with speculative sampling. arXiv preprint arXiv:2302.01318, 2023.
- J. Cho, H. Choi, G. Heo, and J. Park. LLMServingSim 2.0: A unified simulator for heterogeneous and disaggregated LLM serving infrastructure. arXiv preprint arXiv:2602.23036, 2026.
- Y. Feng, X. Tan, Y. Deng, Y. Jiang, Y. Zhu, and H. Xu. Frontier: Towards comprehensive and accurate LLM inference simulation. arXiv preprint arXiv:2605.21312, 2026.
- B. Gao, Z. He, P. Sharma, Q. Kang, D. Jevdjic, J. Deng, X. Yang, Z. Yu, and P. Zuo. Cost-efficient large language model serving for multi-turn conversations with CachedAttention. In _USENIX Annual Technical Conference (ATC)_, 2024.
- Gemma Team, Google DeepMind. Gemma 4. Model card, https://huggingface.co/google/gemma-4-31B-it, 2026. Accessed October 2026.
- I. Gim, G. Chen, S.-s. Lee, N. Sarda, A. Khandelwal, and L. Zhong. Prompt cache: Modular attention reuse for low-latency inference. In _Conference on Machine Learning and Systems (MLSys)_, 2024.
- Goose contributors. Cache-safe request assembly: Append-only turn context and declared cache semantics. Goose pull request #11022, https://github.com/block/goose/pull/11022, 2026. Merged August 2026.
- W. Han, G. M. Yeung, M. Barletta, W. Toner, A. Hoste, and A. Barker. Lynx: Progressive speculative quantization for accelerating KV transfer in long-context inference. arXiv preprint arXiv:2607.01831, 2026.
- W. He, Y. Jiang, P. Zhao, Q. Xu, E. Yoneki, B. Cui, and F. Fu. Efficient multi-round LLM inference over disaggregated serving. In _International Conference on Machine Learning (ICML)_, 2026.
- K. Hong, A. Troynikov, and J. Huber. Context rot: How increasing input tokens impacts LLM performance. Chroma technical report, https://www.trychroma.com/research/context-rot, 2025.
- J. Hu, W. Huang, W. Wang, H. Wang, T. Hu, Q. Zhang, H. Feng, X. Chen, Y. Shan, and T. Xie. EPIC: Efficient position-independent caching for serving large language models. In _International Conference on Machine Learning (ICML)_, 2025.
- Y. Ji. Context engineering for AI agents: Lessons from building Manus. Manus blog, https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus, 2025.
- Y. Jiang, Y. Huang, L. Cheng, C. Deng, X. Sun, and L. Mai. ContextPilot: Fast long-context inference via context reuse. In _Conference on Machine Learning and Systems (MLSys)_, 2026.
- C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, and K. Narasimhan. SWE-bench: Can language models resolve real-world GitHub issues? In _International Conference on Learning Representations (ICLR)_, 2024.
- W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica. Efficient memory management for large language model serving with PagedAttention. In _ACM Symposium on Operating Systems Principles (SOSP)_, 2023.
- P. Laban, H. Hayashi, Y. Zhou, and J. Neville. LLMs get lost in multi-turn conversation. In _International Conference on Learning Representations (ICLR)_, 2026.
- Y. Leviathan, M. Kalman, and Y. Matias. Fast inference from transformers via speculative decoding. In _International Conference on Machine Learning (ICML)_, 2023.
- H. Li, R. He, Q. Mang, Q. Zhang, H. Mao, X. Chen, H. Zhou, H. Zhang, A. Cheung, J. E. Gonzalez, and I. Stoica. Continuum: Efficient and robust multi-turn LLM agent scheduling with KV cache time-to-live. arXiv preprint arXiv:2511.02230, 2025a.
- Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. In _International Conference on Machine Learning (ICML)_, 2024a.
- Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. In _Empirical Methods in Natural Language Processing (EMNLP)_, 2024b.
- Y. Li, H. Jiang, Q. Wu, X. Luo, S. Ahn, C. Zhang, A. H. Abdi, D. Li, J. Gao, Y. Yang, and L. Qiu. SCBench: A KV cache-centric analysis of long-context methods. In _International Conference on Learning Representations (ICLR)_, 2025b.
- Z. Li, J. Liu, Z. Xu, Y. Zhang, T. Rabbani, and C. Zhang. Not all prefills are equal: PPD disaggregation for multi-turn LLM serving. In _International Conference on Machine Learning (ICML)_, 2026.
- T. Lindenbauer, I. Slinko, L. Felder, E. Bogomolov, and Y. Zharov. The complexity trap: Simple observation masking is as efficient as LLM summarization for agent context management. In _NeurIPS Workshop on Deep Learning for Code (DL4C)_, 2025.
- N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, and P. Liang. Lost in the middle: How language models use long contexts. _Transactions of the Association for Computational Linguistics_, 12:157–173, 2024.
- B. Ma, J. Eitzinger, H. Koestler, and G. Wellein. Leyline: KV-cache edit directives for efficient agentic reasoning. In _COLM Workshop on Efficient Reasoning_, 2026.
- M. Mao, W. Mackey, and X. Lin. Contiguity, not importance: Budgeted repair of stale KV caches after document edits. arXiv preprint arXiv:2609.17983, 2026.
- Meta. Llama-3.3-70B-Instruct. Model card, https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct, 2024. Accessed October 2026.
- Mistral AI. Mistral-Small-3.2-24B-Instruct-2506. Model card, https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506, 2025. Accessed October 2026.
- K. L. Morgan and D. B. Rubin. Rerandomization to improve covariate balance in experiments. _The Annals of Statistics_, 40(2):1263–1282, 2012.
- S. Nadampalli and N. Lucchesi. Push-based KV transfer to improve TTFT and TPOT for disaggregated inference in vLLM. vLLM Blog, https://vllm.ai/blog/2026-10-14-nixl-push-connector, 2026. October 14, 2026.
- T. Nguyen, E. Cho, B. Chen, and T. Dettmers. CliffCompaction: Cost-efficient compaction for long-horizon coding agents. arXiv preprint arXiv:2609.26779, 2026.
- NVIDIA. Conditional disaggregation. NVIDIA Dynamo documentation, https://docs.nvidia.com/dynamo/dev/advanced-customizations/conditional-disaggregation, 2026a. Experimental feature; accessed October 2026.
- NVIDIA. Routing concepts. NVIDIA Dynamo documentation, https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/router/routing-concepts, 2026b. Accessed October 2026.
- C. Packer, S. Wooders, K. Lin, V. Fang, S. G. Patil, I. Stoica, and J. E. Gonzalez. MemGPT: Towards LLMs as operating systems. arXiv preprint arXiv:2310.08560, 2023.
- Z. Pan, A. D. Patel, Y. Shen, Z. Hu, Y. Guan, W.-L. Li, L. Qin, Y. Wang, and Y. Ding. KVFlow: Efficient prefix caching for accelerating LLM-based multi-agent workflows. In _Conference on Neural Information Processing Systems (NeurIPS)_, 2025.
- N. P. Pandey, J. Kong, L. Hu, Q. Zhao, Y. Zhao, O. Gungor, H. Zhang, and T. Rosing. AgentKVShift: Efficient KV cache reuse for agentic memory systems. arXiv preprint arXiv:2607.21604, 2026.
- P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki, and R. Bianchini. Splitwise: Efficient generative LLM inference using phase splitting. In _ACM/IEEE International Symposium on Computer Architecture (ISCA)_, 2024.
- K. Qian, Y. Xi, J. Cao, J. Gao, Y. Xu, Y. Guan, B. Fu, X. Shi, F. Zhu, R. Miao, C. Wang, P. Wang, P. Zhang, X. Zeng, E. Ruan, Z. Yao, E. Zhai, and D. Cai. Alibaba HPN: A data center network for large language model training. In _SIGCOMM Conference on Data Communication_, 2024.
- R. Qin, Z. Li, W. He, J. Cui, F. Ren, M. Zhang, Y. Wu, W. Zheng, and X. Xu. Mooncake: Trading more storage for less computation — a KVCache-centric architecture for serving LLM chatbot. In _USENIX Conference on File and Storage Technologies (FAST)_, 2025.
- R. Sadhukhan, J. Chen, Z. Chen, V. Tiwari, R. Lai, J. Shi, I. E.-H. Yen, A. May, T. Chen, and B. Chen. MagicDec: Breaking the latency-throughput tradeoff for long context generation with speculative decoding. In _International Conference on Learning Representations (ICLR)_, 2025.
- A. Saxena. Prompt lookup decoding. https://github.com/apoorvumang/prompt-lookup-decoding, 2023. November 2023.
- A. Sinha, A. Arun, S. Goel, S. Staab, and J. Geiping. The illusion of diminishing returns: Measuring long horizon execution in LLMs. In _International Conference on Learning Representations (ICLR)_, 2026.
- J. Stojkovic, C. Zhang, Í. Goiri, J. Torrellas, and E. Choukse. DynamoLLM: Designing LLM inference clusters for performance and energy efficiency. In _IEEE International Symposium on High-Performance Computer Architecture (HPCA)_, 2025.
- H. Sun, Z. Chen, X. Yang, Y. Tian, and B. Chen. TriForce: Lossless acceleration of long sequence generation with hierarchical speculative decoding. In _Conference on Language Modeling (COLM)_, 2024.
- SWE-agent Team. SWE-agent: history processors. Source code and documentation, https://github.com/SWE-agent/SWE-agent, sweagent/agent/history_processors.py, 2026. Accessed October 2026.
- R. Tiwari, H. Xi, A. Tomar, C. R. C. Hooper, S. Kim, M. Horton, M. Najibi, M. W. Mahoney, K. Keutzer, and A. Gholami. QuantSpec: Self-speculative decoding with hierarchical quantized KV cache. In _International Conference on Machine Learning (ICML)_, 2025.
- Y.-A. Xiao, P. Gao, C. Peng, and Y. Xiong. Reducing cost of LLM agents with trajectory reduction. In _ACM International Conference on the Foundations of Software Engineering (FSE)_, 2026.
- B. Xu, Z. Xue, D. Chen, C. Fu, C. Wu, C. Huang, C. Jiang, J. Fang, X. Deng, Y. Chen, Y. Yao, X. Wang, J. Shang, G. Yu, and N. Zhang. TokenPilot: Cache-efficient context management for LLM agents. In _Findings of the Association for Computational Linguistics: EMNLP_, 2026.
- G. Yang, R. Guo, S. He, S. Chen, Y. Hu, and K. Li. PatchKV: Efficient KV cache recovery for dynamically edited LLM contexts. arXiv preprint arXiv:2609.26219, 2026.
- J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. Narasimhan, and O. Press. SWE-agent: Agent-computer interfaces enable automated software engineering. In _Conference on Neural Information Processing Systems (NeurIPS)_, 2024.
- J. Yao, H. Li, Y. Liu, S. Ray, Y. Cheng, Q. Zhang, K. Du, S. Lu, and J. Jiang. CacheBlend: Fast large language model serving for RAG with cached knowledge fusion. In _European Conference on Computer Systems (EuroSys)_, 2025.
- J. Yao, S. Shen, K. Du, S. Feng, D. Seo, R. Zhang, Y. Huang, Y. Liu, S. Lu, and J. Jiang. VeriCache: Turning lossy KV cache into lossless LLM inference. arXiv preprint arXiv:2605.17613, 2026.
- Y. Zhao, J. Tang, K. Zhu, Z. Ye, C.-C. Chang, C. Lin, J. Park, G. Xiao, M. S. Abdelfattah, M. Gao, B. Kasikci, S. Han, and I. Stoica. Accelerating large-scale reasoning model inference with sparse self-speculative decoding. In _Conference on Machine Learning and Systems (MLSys)_, 2026.
- L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng. SGLang: Efficient execution of structured language model programs. In _Conference on Neural Information Processing Systems (NeurIPS)_, 2024.
- Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In _Symposium on Operating Systems Design and Implementation (OSDI)_, 2024.
- K. Zhu, M. Jacob, C. Ma, Y. Pan, S. Wang, A. Krishnamurthy, and B. Kasikci. TraceLab: Characterizing coding agent workloads for LLM serving. arXiv preprint arXiv:2606.30560, 2026.

## A Workloads and Replay

### A.1 Recording and Selection

We record SWE-agent 1.1 with its bundled thought–action configuration, which its maintainers describe as similar to that of the SWE-agent paper, keeping the last five observations in full (L5) or the last ten (L10). Each model runs at temperature 0 on the same 100 SWE-bench Verified issues, drawn with a fixed seed. A session ends once it exceeds 100 requests, a cap of ours; SWE-agent's paper limits the cost per instance instead. Twenty issues are held out to fit the agreement tables of the early stop (Appendix D.1), and only sessions on the other 80 are replayed. Requests beyond the context length or whose reply hit the 4,096-token cap are left out, as are sessions that end after their first request. With Llama-3.3-70B on SWE-agent L5, this leaves 95 sessions, 77 of them on the replayed issues (2,224 requests); the other evaluation sets hold 74 sessions (Llama L10) and 80 each (Gemma and Mistral).

### A.2 Replay Protocol

Each run replays one workload at a fixed session arrival rate _λ_. Sessions arrive open-loop on a seeded schedule, and within a session each request waits for the previous reply and the recorded tool time. Prompts are the recorded token sequences, and each reply is generated to its recorded length; drafting does not see this length, so it never cuts a draft window short. A run first fills the system with unmeasured sessions for 400 s. About 600 _λ_ measured sessions (at least 12) then arrive and run to completion while unmeasured ones keep arriving, and the run ends at most 900 s after the last measured arrival. The measured sessions are a prefix of an order that we rerandomize (Morgan and Rubin, 2012) so that its prefixes match the workload within 5% on six request statistics, among them the re-prefill per miss request, the reply length and the share of miss requests; all systems replay the same schedule and orders. A cell of Table 3 has 12–33 measured sessions and 274–1,095 measured requests. We report the ratio of mean latencies over the requests that both systems complete, paired by request, with 95% confidence intervals from 1,000 bootstrap resamples of sessions. The main configuration at moderate load was run twice, and we pool the two runs.

Because prompts are the recorded ones, each contains the recorded reply rather than the reply that the D-instance generated, which leaves CALLO somewhat less reusable invalidated KV than live serving would.

### A.3 Sessions at the Request Limit

Nine of the 95 sessions reach the request limit. They hold 35% of the requests and 42% of the misses, and three of them loop, repeating a few actions until the limit. We keep all of them: they are the model's behavior under a published configuration, and removing sessions after the fact by how loop-like they look would select the sample. Without the nine, a miss re-prefills 3.0k tokens at the median and 8.3k at the 90th percentile, against 3.2k and 11.2k over all 95.

The looping sessions affect only the offline measurements (Table 5): none is among the measured sessions of SWE-agent L5's cells in Table 3 or of the single-request ablations, and without them the whole window of Figure 2a is accepted in 63.4% of miss requests instead of 65%. The online results thus gain nothing from these sessions, and the offline ones gain little.

_Table 5._ Offline acceptance on invalidated KV by session group (the 1,400 miss requests of Figure 2b, fixed-tie greedy, 32-token window). Figure 2a's 65% whole-window share comes from a different sample of 240 requests (Appendix B.1).

| Sessions | Requests | Accepted (of 32) | Whole window |
|---|---|---|---|
| 3 looping at the limit | 183 | 30.2 | 81% |
| 6 others at the limit | 392 | 25.5 | 64% |
| 86 below the limit | 825 | 24.2 | 58% |
| All | 1,400 | 25.4 | 62.5% |
| All but the 3 looping | 1,217 | 24.6 | 59.7% |

## B Invalidated KV: Additional Measurements

### B.1 Offline Study

The offline measurements of §3.2 replay miss requests of the SWE-agent L5 recordings outside the serving system. For each request, the previous request's KV is computed, aligned with the new prompt as the online system plans it and re-rotated, and the model drafts greedily for 32 positions; each draft is compared with the exact model's argmax. Figure 2a and c use 240 requests and Figure 2b 1,400, both from one seeded random order of the recording's miss requests; the teacher-forced agreement comes from the 400 of these requests that record the full next-token distributions. The n-gram drafts use prompt lookup with the longest matching suffix, from four tokens down to two (Saxena, 2023). A draft position counts as the agent's reasoning (§7) if it precedes the reply's first code fence, where SWE-agent's command begins; 96% of Figure 2b's draft positions do.

### B.2 Per-Layer Difference

An edit reaches a retained token's KV only through attention (§3.2), so re-rotated invalidated KV is exact in layer 0 up to rounding and departs from the exact KV only as deeper layers attend to the edited context. Figure 8 measures the relative _L_2 difference _∥X − X_∗_∥/∥X_∗_∥_ at each retained position and layer of the 240 miss requests of Figure 2 (240,461 positions), against a numerical reference: the same prompt computed at shifted positions, with its keys re-rotated back.

In layer 0, re-rotated invalidated KV matches the numerical reference. The median difference first exceeds twice the reference at layer 14 for keys and layer 12 for values; in the deep layers, it stays at about twice the reference, and the 90th percentile at three to four times. Re-rotated invalidated KV thus stays close to the exact KV in every layer, it's a close substitute to draft from.

_Figure 8._ Per-token relative KV difference on the 240 miss requests of Figure 2: median and 90th percentile for keys (a) and values (b), with the numerical reference ("floor") from the same prompt computed at shifted positions. Layer 0's values are identical and omitted from the logarithmic plot.

### B.3 Acceptance on Other Models

_Figure 9._ Figure 2a and b for Gemma-4-31B (a, b) and Mistral-Small-3.2-24B (c, d): 100 miss requests of each model's own SWE-agent L5 recording, 32-token window, offline. In (b) and (d), the two smallest logit-gap bins hold 46–68 positions each.

Figure 9 repeats Figure 2a and b for the other two models on 100 miss requests of each model's own SWE-agent L5 recording. Mistral-Small-3.2-24B accepts its whole window on invalidated KV in 70% of miss requests (75% under any-max greedy verification), with 27.0 drafts accepted on average against 30.9 on the exact KV. Gemma-4-31B accepts its whole window in only 32% (37%), with 17.2 drafts against 29.1 on the exact KV. Gemma's gap comes mainly from its chat template, which opens each reply with four thought tokens but renders earlier replies without them, so the invalidated KV of the previous reply was computed after tokens that the next prompt does not contain; drafting on KV computed for the reply as the next prompt renders it accepts 23.0 drafts instead of 17.2. Online at moderate load, 67% of Gemma's drafted tokens are accepted (80% on Llama-3.3-70B), and its longer replies keep more requests on the D-instance, so the staging budget lets only 62% of its miss requests speculate (86% on the main workload). Together, these explain why Gemma gains least in Table 3.

### B.4 Refreshing KV While Drafting

Figure 2c measures drafting from fixed mixtures of invalidated and exact KV. To test updates during drafting, we compare CALLO with a control that drafts from a frozen copy while exact KV arrives, in the single-request setup of §6. On 392 L5 miss requests, CALLO accepts 22.6 drafts per request and the control 22.5, both at a 1.155× miss-request speedup. On 999 L10 miss requests with a cap of 256 drafts, refreshing adds 0.39 accepted drafts per request (95% CI _−_0.83 to 1.63). The gain from refreshing is thus not significant and within the noise of these measurements, while in-place updates avoid the frozen copy, which needs about 1.1 GiB more KV space. We still report the offline gain of Figure 2c: it guided the design, and drafting policies that use the improving state could realize it online (§7).

## C Implementation Details

### C.1 Engine Integration

CALLO is a Python package loaded through vLLM's scheduler and KV-connector extension points. Its decode-side scheduler subclasses vLLM's asynchronous scheduler and applies the policy of §4.5 before vLLM's batch scheduling, and the connectors on both instances subclass vLLM's NIXL push connector. A proxy submits each request to the P-instance and the D-instance concurrently and forwards the session identifier that the client attaches, which the D-instance uses to find the previous request of the same session; a request without one never speculates. Runtime wrappers let the runner's sampler score verification chunks and keep unverified KV out of the prefix cache.

### C.2 Staging, Remap and Verification

The remap copies the KV of retained positions from the previous request's cached blocks into the request's blocks at their new positions. vLLM's attention backends store each layer's cache as blocks of rows, one row per position and KV head holding its key and value. A fused Triton kernel moves these rows. Since rotary embeddings compose, moving a key from position _p_ to _p_′ needs only the extra rotation by ∆= _p_′ _− p_. Values are copied unchanged, and rows before the edit (∆= 0) come out bit for bit. The kernel runs on its own CUDA stream; only after it has finished does the D-instance release the P-instance's registration and the temporary references to the source blocks. All three evaluated models keep bf16 KV caches, which the kernel requires; the FP8 checkpoint of Llama-3.3-70B quantizes weights and activations only. Rotary variants that change only the frequencies, such as linear scaling, would need only their inverse frequencies. Layer 0 of the re-rotated invalidated KV (Appendix B.2) and the KV that the D-instance computes for an edited span directly after the exact prefix are exact up to rounding, but CALLO treats both as provisional, since the P-instance recomputes them anyway as part of the suffix that verification needs.

After the remap, the D-instance computes the positions with no counterpart in the previous request without new execution code: for each span, CALLO sets the request's bookkeeping so that vLLM sees the tokens before the span as computed and the prompt as ending at the span's end, and vLLM then runs the span as an ordinary chunked prefill in its batch. Spans run in position order, the newly appended turn last, whose final step yields the first draft.

When the exact KV has landed, CALLO truncates the request to its prompt and its _k_ drafts, sets its computed-token count to _n −_ 1 for an _n_-token prompt, and re-adds it, so that vLLM schedules the last prompt token and the drafts as one (_k_+1)-token chunk in the ordinary batch, with the request's own block tables. The draft cap keeps this chunk within one _Cs_-token chunk, and a wrapper around the runner's sampler scores its rows. Under fixed-tie greedy verification, a draft is accepted if it equals its row's argmax and every earlier draft was accepted; under any-max greedy verification, if its logit equals its row's maximum. For speculative sampling, the wrapper applies the standard rule (Leviathan et al., 2023): it accepts draft _xi_ with probability min(1, _p_(_xi_)/_q_(_xi_)), where _q_ is the draft distribution recorded while drafting and _p_ the target's, both after vLLM's temperature, top-_k_ and top-_p_ processing, and it draws a rejection's correction from the normalized residual max(0, _p − q_). Speculative sampling covers requests with a temperature above zero and a top-_k_ of at most 64. On a rejection, CALLO rewrites the outputs to the accepted drafts and the correction and recomputes the block hashes from the first rewritten position, so that no rejected draft reaches the prefix cache. Staging and verification thus run on vLLM's own chunked-prefill path: CALLO only edits each request's token bookkeeping and re-queues it, and vLLM's scheduler and kernels do the work unchanged.

### C.3 Layer-wise Streaming

The P-instance's connector records, for each prefill step, the blocks that each request's chunk completes. After each attention layer, it queues the layer's completed blocks for the writer thread of §4.3, which writes them with vLLM's own descriptors and no notification. When the request finishes, the connector issues vLLM's own final push, restricted to the blocks that no layer has written (normally only the prompt's last, partly filled block) and only after every layer write has completed, so that its completion notification still means that all of the request's KV is in place. If the D-instance's registration reaches the P-instance only after the prefill has finished, the P-instance pushes the request in one piece, as vLLM does. A sliding-window group streams only the blocks of its last window.

The implementation supports, and requires, tensor parallelism of one and the same block size on both instances, the configuration of our experiments; other requests are pushed in one piece, as in vLLM. Neither is a requirement of the design. Under tensor parallelism, each prefill rank would stream its heads' layers to the decode rank that holds the same heads, as vLLM's push already pairs ranks, and re-rotation acts on each head separately; different block sizes change only the addresses of each layer's write.

### C.4 Scratch Block Management

Scratch blocks isolate the D-instance's prompt-row writes from the P-instance's transfers. For each KV cache group, the D-instance substitutes scratch blocks in its staging and drafting block table for every block that intersects a prompt span it computes, including the last prompt block, whose unused rows hold the first drafts; the P-instance keeps writing the original registered blocks. Scratch blocks come from the ordinary KV pool, are never published to the prefix cache and follow the limits of Appendix D.1. At verification, the request re-enters the batch with its original block tables, so nothing is copied back, and its scratch blocks are freed once no outstanding D-instance step uses them.

### C.5 Hybrid Attention Models

Gemma-4-31B interleaves sliding-window layers, which attend only to the previous 1,024 positions, with full-attention layers, five to one. vLLM's hybrid KV cache manager keeps them in separate KV cache groups and frees a sliding-window layer's blocks once they fall out of every running request's window. CALLO plans, remaps and isolates each group on its own.

The plan starts from the positions the D-instance must compute. Walking back from the tail, an edited span within one window of a span that the D-instance already computes is _near_: sliding-window layers read it while the D-instance computes, so the D-instance computes it too. Any other edited span is _far_: no sliding-window layer reads it during staging or drafting, so the D-instance skips it, and the full-attention layers read the previous request's KV at its positions unchanged (∆= 0). A request whose far span lies past the previous request's rows does not speculate. The full-attention group then needs every retained row, while a sliding-window group needs only the window of rows before each span that the D-instance computes.

vLLM keeps a finished request's sliding-window KV cached only at checkpoints; the D-instance runs with a checkpoint every 32 tokens in every system of our Gemma experiments, so that the previous request's last window stays cached. If no more than 32 rows at the far edge of a window are no longer cached, CALLO fills them with zeros, which affects only the drafts; otherwise the request does not speculate. While a request speculates, CALLO caps sliding-window eviction at the prompt's last token, so that blocks the P-instance may still write or the D-instance may read stay allocated.

These rules cost Gemma little. At moderate load, 11 of the 639 miss requests that the D-instance considered for speculation (1.7%) did not speculate because a window row they needed had already been freed. Its staging finished in 0.16 s at the median, against 0.29 s on Llama-3.3-70B in the main-table runs, since its speculations staged 40% fewer tokens at the median.

### C.6 Asynchronous Execution and Safe Fallback

Under asynchronous scheduling, the next step is already scheduled when a step's output arrives. CALLO therefore records the role of each managed request's work in every step (a span, a draft or verification) and interprets outputs by that record, so a decision takes effect at the next step that can still be scheduled. The D-instance's connector reports a completed transfer at the end of the step that received it, and only if that step reports no KV-load error; a request with drafts then enters verification one step before vLLM's own update would promote it.

A speculation whose registration is still withheld 10 s after admission returns to the ordinary path, well within the 30 s for which the P-instance keeps a finished prefill's KV.

When vLLM preempts a speculating request under memory pressure, CALLO drops the drafts and returns the request to vLLM's remote-KV wait path, retaining the registered blocks until the P-instance's writes finish. Abandoned speculations use the same fallback. If the request is aborted while the P-instance may still write, its registered blocks remain allocated until the transfer completes. Scratch blocks are reclaimed after their D-side users finish.

## D Decode-Side Policy

### D.1 Rules and Defaults

A miss request speculates only if it passes every admission check when it reaches the D-instance; otherwise it takes the ordinary path at once and never queues for speculation. It needs a free decode batch slot that no ready request is waiting for, and every block of the previous request that staging needs must still be cached (Appendix C.5 covers sliding windows). At least 256 tokens of invalidated KV must be reusable beyond the exact prefix that the D-instance has cached. The _s_ tokens that the D-instance must compute during staging and the number _B_ of running requests, the request included, must satisfy _sB ≤ K_, with _K_ = 4,096. Scratch blocks in use must stay within 10% of the D-instance's KV pool and leave at least 5% of the pool free, and the verifier must support the request's decoding parameters (Appendix C.2). A request whose exact KV arrives before its first draft takes the ordinary path.

A drafting request adds one decode row per step to the ordinary batch. Drafting ends when the exact KV arrives, at a stop token, at the draft cap, or by the early stop. The draft cap keeps the last prompt token and all drafts within one verification chunk of _Cs_ tokens, so a request drafts at most _Cs −_ 1 tokens (111 at the main configuration). For greedy decoding, the early stop maps each draft's top-1 minus top-2 logit gap to an agreement probability _g_, multiplies these into the cumulative acceptance probability, and stops drafting when it falls below _θ_ = 0.3. Speculative sampling drafts until the exact KV arrives, a stop token or the cap.

Table 6 lists each model's agreement table, which maps seven logit-gap bins to agreement probabilities. We fit each table offline on 150 miss requests from the 20 held-out issues (Appendix A.1). Each request drafts greedily for 32 positions on its invalidated KV, and each draft is compared with the exact model's argmax. A bin's value is its agreement rate over the positions reached without an earlier mismatch, so each _g_ is conditional on all earlier drafts having been accepted, and their product estimates the cumulative acceptance probability.

_Table 6._ Agreement tables of the early stop: agreement probability _g_ by the draft's top-1 minus top-2 logit gap, fitted per model on the held-out issues.

| Logit gap | <.25 | .25–.5 | .5–1 | 1–2 | 2–4 | 4–8 | ≥8 |
|---|---|---|---|---|---|---|---|
| Llama-3.3-70B | 0.63 | 0.69 | 0.89 | 0.97 | 1.00 | 1.00 | 1.00 |
| Mistral-Small-3.2 | 0.70 | 0.92 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |
| Gemma-4-31B | 0.57 | 0.78 | 0.86 | 0.95 | 1.00 | 1.00 | 1.00 |

When ready requests need more slots than are free, CALLO first releases the slots held by requests that have stopped drafting and are waiting for their exact KV; if more are needed, drafting requests yield in increasing order of their cumulative acceptance probability. A request yields only after its staging has finished, and it does not resume drafting. It keeps its blocks and drafts, and once its exact KV has landed, its verification is scheduled like an ordinary request whose KV has arrived.

The defaults follow from the D-instance's step structure. _Cs_ is 128 minus the D-instance's batch limit (112 at the main configuration's 16), so that one staging chunk and a decode row from every other request fit in one 128-row tile of the FP8 matrix multiplication; above 128 tokens, a step switches to a slower configuration (the _G_(_n_) term of Equation 2). Against unchunked staging at moderate load, these chunks start drafting later (308 against 233 ms at the median) but avoid most steps above 128 tokens (103 against 528), and unchunked staging raises miss-request latency by 1.1% (95% CI 0.2–3.2%). The 256-token minimum excludes requests whose reusable context or re-prefill is too short to repay the fixed cost of staging and verification. The budget _K_ = 4,096 lets a request stage up to 4,096 tokens on an idle D-instance and 256 beside 15 other requests, close to the break-even budget of Appendix D.2. The scratch limits exist because vLLM cannot reclaim scratch blocks by preempting their requests, and _θ_ = 0.3 balances discarded against accepted drafts (Appendix D.3). Every configuration of Table 3 uses these defaults; only the agreement table differs by model.

Admission is immediate: a queue for speculation would mostly admit work after waiting for capacity on a busy D-instance, exactly where the policy aims to speculate less, while the P-instance keeps shortening the window left to repay staging. The checks respond only to the D-instance's slots and staging burden, not to the arrival rate or the P-instance's load, since a busy P-instance can still leave the D-instance with spare capacity and a long wait to fill.

Table 7 counts the admission decisions on the miss requests of the main configuration. At a batch limit of 16, only the budget, the reuse minimum and eviction of the previous request's KV refuse requests up to capacity; no request is refused for want of a slot or scratch space. The reuse minimum excludes 0.2% of the miss requests, and the budget refuses more as the D-instance's batch fills, 14% at moderate load and 31% at full load. The slot rules act only when the D-instance is tight: at a batch limit of 2 and its capacity of 0.02 sessions/s, 155 miss requests are refused for want of a slot, against 342 that speculate.

_Table 7._ Admission of miss requests on the main configuration (D-instance batch limit 16) by load, over every miss request of the run that reaches admission, measured or not; past capacity: 0.045 sessions/s; moderate load pools two arrival schedules. Spec.: miss requests that speculate; Evicted: a block of the previous request that staging needs was no longer cached; Cut: share of speculations cut short within three drafts because the exact KV arrived.

| Load | Misses | Spec. | Refused: Budget | Refused: Evicted | Refused: Scratch | Refused: Slot | Cut |
|---|---|---|---|---|---|---|---|
| Light | 280 | 274 | 6 | 0 | 0 | 0 | 1.8% |
| Moderate | 1,247 | 1,070 | 173 | 4 | 0 | 0 | 4.3% |
| Full | 1,103 | 755 | 344 | 4 | 0 | 0 | 4.0% |
| Past cap. | 1,271 | 652 | 402 | 54 | 163 | 0 | 3.5% |

### D.2 Deriving the Staging Budget

The rule _sB ≤ K_ follows from the D-instance's step-time model (Equation 2). Let a miss request _c_ arrive while _B −_ 1 other requests run, stage _s_ tokens, draft _k_ tokens and have _A_ of them accepted. Assume that the other requests stay in the batch, that _c_'s exact KV lands at the same time with or without speculation, and that steps carrying staging stay within 128 tokens. Staging then lengthens the steps that carry it by _aps_ in total, each discarded draft adds a row that costs _δ_ = _ar_ + _acℓc_ (with _ℓc_ the context of _c_ in thousands of tokens), and each accepted draft spares _c_ one decode step of _τ_ after its exact KV lands. Admitting _c_ lowers the sum of the latencies of _c_ and the other requests when

$$
(B-1)\Bigl(a_p s + (k-A)\delta\Bigr) \le A\tau. \tag{1}
$$

The right side does not depend on _B_, so the staging that a request can afford falls in inverse proportion to the batch. Neglecting the discarded drafts, which the early stop limits, and counting _c_ in _B_ gives _sB ≤ K_c_∗ = _Aτ_/_a_p_, the form of CALLO's rule.

On the main configuration at moderate load, a speculating miss request drafts 26.7 tokens and accepts 21.0, vLLM decodes these requests at _τ_ = 26.3 ms per output token (the requests of Figure 6), and _a_p_ = 0.148 ms per token (Appendix F.2), so _K_c_∗ ≈ 3,700. Keeping the discarded drafts, with _δ_ = 1.8–2.5 ms, the measured lengthening of steps that carry only drafting rows, lowers it to 2.3–3.5k for _B_ between 4 and 16. _K_c_∗ cannot be computed at admission, so CALLO uses the constant _K_ = 4,096, slightly above these values, which errs toward admitting requests. An error in _K_ costs little: in the runs of Table 8, doubling _K_ changes the all-request speedup by at most 0.004 and halving it by at most 0.018.

### D.3 Parameter Sensitivity

We vary the stopping threshold _θ_ and the staging budget _K_ separately in the simulated 1:1 cluster at moderate and 90% load, with three arrival schedules per setting and every other control fixed (Table 8). The no-budget control removes only the _sB ≤ K_ check; it keeps slot availability, KV availability and the other admission checks.

_Table 8._ Parameter sweeps in the simulated 1:1 cluster (96 GPUs, three arrival schedules per setting). Values are latency speedups over vLLM. Others denotes non-speculating requests.

| Setting | Moderate load Miss | Moderate load Others | 90% load Miss | 90% load Others |
|---|---|---|---|---|
| _θ_ = 0.1 | 1.162 | 1.024 | 1.193 | 1.071 |
| _θ_ = 0.3 | 1.161 | 1.026 | 1.194 | 1.076 |
| _θ_ = 0.5 | 1.155 | 1.024 | 1.195 | 1.083 |
| No early stop | 1.164 | 1.027 | 1.194 | 1.074 |
| _K_ = 2,048 | 1.134 | 1.048 | 1.182 | 1.091 |
| _K_ = 4,096 | 1.161 | 1.026 | 1.194 | 1.076 |
| _K_ = 8,192 | 1.169 | 1.008 | 1.198 | 1.037 |
| No budget | 1.166 | 1.005 | 1.189 | 1.000 |

The budget trades miss-request gain against the latency of requests that do not speculate. At 90% load, raising _K_ from 2,048 to 8,192 lifts miss-request speedup from 1.182× to 1.198× but lowers that of non-speculating requests from 1.091× to 1.037×. Removing the budget leaves these requests no gain, and at 2:1 and 3:1 makes them slower than under vLLM at moderate load (0.88–0.92×). The default sits between these extremes.

The threshold changes how much draft work is discarded, not the latency. Across _θ_ ∈ {0.1, 0.3, 0.5} and without early stopping, miss-request speedup varies by less than 1% at either load, and non-speculating requests are almost unaffected. Against disabling the early stop, the default discards 23–35% fewer drafts in each P:D allocation and load, 30% pooled, while keeping 97% of the accepted drafts (Table 9). A lower threshold, _θ_ = 0.1, rarely stops drafting and cuts discarded drafts by only 3%; a higher one, _θ_ = 0.5, cuts them by 58% but keeps only 90% of the accepted drafts.

_Table 9._ Confidence early stopping in 96-GPU clusters, against disabling it. Top: the default _θ_ = 0.3 per allocation and load; accepted/spec. gives mean accepted drafts per speculation (default / disabled). Bottom: pooled over the eight settings.

| P:D | Load | Discarded reduced by | Total accepted retained | Accepted/spec. default / disabled |
|---|---|---|---|---|
| 1:2 | Moderate | 35.4% | 98.1% | 22.3 / 22.5 |
| | 90% | 34.1% | 96.7% | 26.0 / 26.7 |
| 1:1 | Moderate | 30.3% | 99.1% | 19.7 / 19.8 |
| | 90% | 28.5% | 96.2% | 22.7 / 23.2 |
| 2:1 | Moderate | 29.3% | 94.5% | 16.0 / 16.3 |
| | 90% | 24.1% | 98.0% | 18.2 / 18.5 |
| 3:1 | Moderate | 23.3% | 98.8% | 13.8 / 13.8 |
| | 90% | 22.8% | 98.0% | 13.1 / 13.2 |
| Pooled, _θ_ = 0.1 | | 2.6% | 99.9% | |
| Pooled, _θ_ = 0.3 | | 30.1% | 97.1% | |
| Pooled, _θ_ = 0.5 | | 57.9% | 89.9% | |

### D.4 Alternative Policies

Admission, early stopping and yielding are separate decisions from constructing provisional KV and verifying drafts, and more informed rules could use the same KV and verification mechanisms. Our default uses locally available signals and fixed thresholds to keep deployment simple.

These estimates govern how much to speculate, while exact verification still determines which tokens are committed.

Early stopping also frees decode compute for richer drafting. Each draft occupies a row in a step of the D-instance's batch, so a per-request budget of draft rows bounds the compute that speculation takes from co-running requests. Under such a budget, the rows that the early stop saves, 30% of the discarded drafts at the default (Appendix D.3), could fund delayed drafting, which waits for more exact KV before drafting, or draft trees, which branch where the model hesitates (§7). The headroom for such policies is bounded: if every draft were accepted, a speculating miss request at moderate load would finish only 0.15 s sooner (Appendix E.2).

§7 suggests combining CALLO with prefilling short suffixes on the D-instance (NVIDIA, 2026a). The staging budget already makes this decision for the part of a request that the D-instance computes while it stages: the D-instance computes _s_ tokens only while _sB ≤ K_. A combined policy applies the same test to the whole re-prefill. A request whose re-prefill of _r_ tokens satisfies _rB ≤ K_ is prefilled entirely on the D-instance, skipping the P-instance's queue and the transfer, while longer re-prefills go to the P-instance and speculate as now. On the main workload, 59.5% of miss requests re-prefill at most 4,096 tokens and would stay on an idle D-instance, but only 5.4% beside three other requests and 0.1% beside 15. The two approaches cover different requests. Local prefill removes the P-instance from short re-prefills, whereas a long re-prefill on the D-instance would slow every co-running request for many steps: by the D-instance's cost model (Equation 2), re-prefilling the median 3.1k tokens adds about 0.46 s to the steps that the whole batch waits through. CALLO serves these long re-prefills, keeping their recomputation on the P-instance and drafting during the wait. Appendix F.6 evaluates this rule and Dynamo's fixed threshold together with CALLO in simulated clusters.

## E Evaluation Setup

### E.1 Baseline and Transfer Path

Our baseline uses vLLM's NIXL connector in push mode, in which the P-instance writes a request's KV into blocks that the D-instance has registered, rather than the default pull mode, in which the D-instance reads it once the prefill has finished. vLLM's developers report that push mode is faster under load (Nadampalli and Lucchesi, 2026), and CALLO is built on it, so the comparison isolates CALLO's changes. All systems share the engine configuration and the proxy: the P-instance schedules up to four requests and 8,192 tokens per step, and the D-instance has a batch limit of 16 unless stated otherwise. Apart from speculation, CALLO's transfer path differs only in the P-instance's connector (Appendix C.3), chiefly in that it pushes each layer's KV as soon as it has been computed and its writer notices the final write's completion at once, where vLLM checks once per P-instance step. At moderate load, pushing the KV after the prefill and noticing the completion take vLLM 0.39 s on average and CALLO under 1 ms.

### E.2 Measuring the Gain

A miss request's penalty under vLLM is the time from its arrival until its exact KV lands on the D-instance, and its folded share is the net reduction in request latency divided by this penalty, so it accounts for staging, verification and interference. Since vLLM does not record when each request's KV lands under load, Figure 6 estimates the landing as the P-instance's response time plus the P-instance's mean push-and-notice time (Appendix E.1), and the P-instance's queueing time as the mean over all requests. Of the 0.81 s that a speculating miss request saves at moderate load, 0.39 s comes from the transfer path and 0.42 s from accepted drafts; if every draft were accepted, the request would finish only 0.15 s sooner, so CALLO realizes about 85% of this ideal saving. Of the speculating miss requests, 73% accept their whole window and 3% accept no draft.

The single-request ablations of §6 replay the first 18 measured sessions of the main workload one request at a time (392 miss requests). A vLLM run that cuts every reply to its first token gives each miss request's wait for the exact KV, from which we subtract one decode step: the penalty is 1.04 s on average. Folded share and speedup are ratios of sums over these requests, with 95% session-bootstrap confidence intervals: CALLO hides 49% [42%, 54%] of the penalty at a 1.155× [1.138, 1.181] speedup, and n-gram drafts 18% [10%, 27%].

### E.3 Capacity Estimation

Capacity is a common load reference for comparing systems (§5.1), estimated from vLLM's runs alone for each model, workload and D-instance batch limit. Let _m_ be the median request latency at low load. We split each run's requests, measured and background, into 100-second windows by completion time. A window fails if every completed request in it takes more than 10 _m_, and the highest tested rate before the first failure gives an initial estimate. Since a fast request can let a window pass while requests accumulate, we also check for unfinished measured sessions, requests left unissued at the deadline, and growth in the P-instance's queue over the arrival window. These checks lower one main-table estimate, Mistral L10's, from 0.040 to 0.035 sessions/s, since both runs at 0.040 pass the window test but leave 45–52 requests unissued. With D-instance batch limits of 6, 4 and 2, the capacities are at least 0.04, 0.035 and 0.02 sessions/s, the last two set by these checks. On the main configuration, every measured session finishes at 0.040 sessions/s, while at 0.045 four of 27 do not (Appendix E.4).

The window test is robust to its parameters. On the same baseline runs, failing a window when at least half of its requests exceed 10 _m_ (in windows with at least five completions) leaves all six main-table estimates unchanged, and tightening the bound to 5 _m_ lowers only Llama L10's and Mistral L10's, by 0.005 sessions/s, the latter to the adopted 0.035. Targets over a whole run, which require 90% of its completed requests to meet the bound, are less suited. At 10 _m_ they admit 0.045 sessions/s for Gemma L10 and Mistral L5, where requests are left unissued, and at 5 _m_ they mostly reflect the workload's own latency spread, since even at light load only 92% of Gemma L5's completed requests finish within 5 _m_. We therefore pair the window test with the completion and queue checks.

Load levels come from a week of Azure's coding traffic (Stojkovic et al., 2025) (1,008 ten-minute windows). Relative to the 99th-percentile window, its 25th and 75th percentiles are 0.120 and 0.518, which give light (12%) and moderate (52%) load as fractions of each configuration's capacity; full load is the capacity itself. On the main configuration, the three loads are 0.005, 0.021 and 0.04 sessions/s.

### E.4 Past Capacity

Figure 10 extends Figure 4 past the main configuration's capacity of 0.04 sessions/s. At 0.045 sessions/s, sessions pile up under vLLM: by the end of the run, vLLM has left 90 of the 754 measured requests unissued and 4 of the 27 measured sessions unfinished, against 3 requests and one session under CALLO. Under vLLM, the P-instance queues 71% of the time there, and the D-instance does not run full: it waits for room in its KV pool (56% of the time), not for a batch slot. At 0.05 sessions/s, both systems are overloaded.

_Figure 10._ The main configuration (D-instance batch limit 16) up to and past its capacity of 0.04 sessions/s. Top: vLLM/CALLO mean request latency (bars: 95% confidence intervals). Bottom: share of time under vLLM that the P-instance has a waiting request and that the D-instance waits for room in its KV pool. Hollow and shaded: past capacity, where the run left measured requests unissued or unfinished.

Past capacity, vLLM's backlog feeds itself through the P-instance's prefix cache (Table 10). While the measured sessions arrive, the two systems keep similar numbers of sessions in flight and the P-instance's prefix-cache hit rate is 71–72% under both. Afterwards, vLLM's measured sessions finish later, so more sessions compete for the P-instance's cache (29 in flight at the peak, against 12 under CALLO); the P-instance's hit rate falls to 17%, against 49% under CALLO, and the P-instance recomputes more. Since vLLM's queue keeps growing, the ratio of the two systems' request latencies depends on where the run is cut, so we report this point as a stability result rather than a gain.

_Table 10._ The P-instance at 0.045 sessions/s, one step past the main configuration's capacity, against vLLM at capacity (0.04), one run each, from the end of the warm-up to the end of the run. Sessions in flight, measured or not: at the end of the arrival window _→_ peak afterwards.

| | 0.045 sessions/s vLLM | 0.045 sessions/s CALLO | 0.04 vLLM |
|---|---|---|---|
| P-instance cache hit rate | 47.7% | 60.4% | 70.6% |
| P-instance tokens computed | 7.64M | 7.11M | 5.20M |
| Sessions in flight | 13_→_29 | 11_→_12 | 11_→_11 |
| Measured sessions finished | 23 of 27 | 26 of 27 | 24 of 24 |
| Measured requests unissued | 90 | 3 | 0 |

## F Cluster Simulation

### F.1 Simulator

Existing simulators have succeeded in modeling disaggregated serving and prefix caching (Agrawal et al., 2024a; Cho et al., 2026; Feng et al., 2026), but they cannot easily support modeling the speculation during a miss or the decode-side policy in our system, and they replay prompts that only grow at their end. We therefore build our own, with the usual practice in LLM serving simulators (Agrawal et al., 2024a; Zhong et al., 2024; Patel et al., 2024): cost models fitted to measurements on the target GPU give the time of each engine step, and an event-driven model of the serving stack's schedulers drives them. A run is deterministic given its configuration and seeds.

P-instances and D-instances follow vLLM 0.29. Prefill instances run its synchronous scheduler with chunked prefill and hold a request's blocks until its KV has been sent. Decode instances run its asynchronous scheduler, admit a request whose KV is remote only while a batch slot and KV room are free, and put such requests and CALLO's re-entering requests first in the waiting queue. Each instance manages its KV as vLLM does, with a pool of 16-token blocks, a prefix cache over them and LRU eviction of cached blocks. Block hashes are salted per session (the usual default for isolating sessions), so that an edit in the middle of a prompt misses exactly where it does on the testbed, and a finished request's prompt and reply stay in the D-instance's prefix cache as evictable blocks. vLLM sends a request's KV in one write after its prefill and notices the completion when the P-instance's running step ends; CALLO sends one write per layer, and its writer thread notices the completion. CALLO's decode-side policy (admission, staging, drafting, early stop, yield and verification) is ported rule by rule, and its invalidated KV mapping, constants and agreement tables are imported from the system unchanged. Speculation admission checks that the required donor blocks remain cached, scratch use counts against the 10% cap and is released at verification, and the D-instance's pool under CALLO is smaller by its fixed reserve (§5.3). Fewer than 1% of miss requests find the previous request's KV gone on arrival, but at 2:1 and 3:1 up to 12% and 13% lose it while waiting on the D-instance.

The simulator replays recorded replies and speculation outcomes. A record with _a_ of _k_ drafts accepted gives min(_k_sim, _a_) accepted drafts when _a < k_; a fully accepted record is extended with longer records of the same request and then with rejection probabilities estimated from pooled records (Kaplan–Meier). A request with no recorded speculation borrows a record from one of the five requests closest in invalidated-KV length, and the logit gaps of the early stop are replayed from the same records. Step times come from cost models of vLLM 0.29 serving Llama-3.3-70B on one H200 per instance. A decode step schedules _r_ requests and _n_ tokens in total, of which _np_ are computed by local prefill and _nv_ by verification, and request _j_ reads _ℓj_ thousand tokens of context. Its time in milliseconds is

$$
t_D = a_0 + a_r r + a_c \sum_j \ell_j + a_p n_p + a_v n_v + a_t G(n), \tag{2}
$$

where

$$
G(n) = \begin{cases} 0, & n \le 128, \\ \lceil n/256 \rceil, & n > 128. \end{cases}
$$

The linear terms approximate step times over the batch compositions in our experiments, and _G_(_n_) models the jump above 128 scheduled tokens, where vLLM's FP8 matrix multiplication switches to 256-row groups, and the group boundaries after it. A prefill step computes a chunk of _ci_ tokens for request _i_ after _xi_ tokens of context, _n_ = ∑_i _ci_ in total, and takes

$$
t_P = b_0 + b_t G(n) + 10^{-6} \sum_i \Bigl(b_x c_i x_i + b_c c_i^2 / 2\Bigr) \tag{3}
$$

milliseconds, where the two attention terms count token pairs with the preceding context and within the chunk, _bx_ and _bc_ are in milliseconds per million token pairs, and _b_0 = _a_0.

Each instance has its own 400 Gb/s RDMA interface (Qian et al., 2024), which it divides equally among its active transfers. A transfer runs at the smaller of its shares at the P-instance and the D-instance, and a non-blocking switch confines contention to these interfaces. Transfer volume counts the blocks missing on the D-instance, at 327,680 bytes per token for Llama-3.3-70B, and HTTP, API-server, registration and polling overheads of a few milliseconds follow testbed measurements. Appendix F.5 evaluates 200 and 100 Gb/s interfaces and the P-instance and the D-instance connected by NVLink on one node.

A router selects the P-instance and the D-instance independently for each request. By default, a cache-aware policy inspired by SGLang's router (Zheng et al., 2024) returns a request to its session's previous instance of each type if that instance has at most four more running and waiting requests than the least-loaded one, and otherwise, as for new sessions, sends it to the least-loaded instance. This favors cache reuse on both P-instances and D-instances; a request proceeds without speculation if its D-instance lacks reusable invalidated KV. vLLM and CALLO use the same router, and Appendix F.5 compares it with routing by KV cost, as in Dynamo, and by load alone.

For each configuration, we estimate vLLM's capacity with a per-instance version of the testbed's window test (Appendix E.3). At each P-instance and D-instance, a 100-second window fails if it holds at least ten requests and all exceed ten times vLLM's low-load median latency, and we take the highest tested rate that passes and at which vLLM finishes every measured session on all three arrival schedules. This capacity is the load reference for all variants, including the 12% and 52% points. Weekly speedups (§5.4) place the 99th-percentile window of Azure's week (Stojkovic et al., 2025) at capacity and aggregate the sweep at each window's load, weighted by the window's request count and vLLM latency.

### F.2 Calibration and Validation

We fit the decode model, Equation (2), on 491,769 busy steps at a D-instance batch limit of 16. In milliseconds, with context in thousands of tokens, the fitted coefficients are _a_0 = 22.45, _ar_ = 0.111, _ac_ = 0.108, _ap_ = 0.148, _av_ = 0.092 and _at_ = 12.3. Per-step relative error is 1.2% at the median and 4.2% at the 90th percentile. Steps that carry staging or verification rows, the ones CALLO adds, have a median error of 5.4%, against 1.1% for decode-only steps.

The P-instance does not log individual steps, so we fit its model, Equation (3), to the prefill times of 615 isolated low-load requests, minimizing relative error. With _b_0 = _a_0 = 22.45, the fit gives _bt_ = 30.8, _bx_ = 5.16 and _bc_ = 13.7, with a relative error of 1.9% at the median and 7.6% at the 90th percentile. The same requests' transfer times give an effective NVLink bandwidth of 69.2 GB/s, which the testbed validation and the NVLink point of Appendix F.5 use.

We validate end-to-end behavior by simulating every testbed run (one P-instance, one D-instance) up to 0.04 sessions/s with its own arguments, 32 load points over D-instance batch limits of 16, 2, 4 and 6, three times each. The runs at batch limits of 2, 4 and 6 are held out from the fit, and each simulated run draws accepted drafts only from the other runs' recorded speculations. Table 11 and Figure 11 compare simulation and testbed. Up to each configuration's capacity, the simulator reproduces vLLM's per-request latency within 2.2–3.2% at batch limits of 16, 2 and 4, and within 5.7% at 6, whose largest error is at the highest rate (0.04 sessions/s). The simulated gain lies inside the testbed's 95% confidence interval at 26 of the 32 points, with a median error of at most 0.004 at every batch limit. Past the main configuration's capacity, at 0.045 and 0.05 sessions/s (Figure 10), the simulator gives vLLM a mean request latency of 12.4 s and 20.9 s, against 13.5 s and 20.4 s on the testbed.

### F.3 Speculation and the Transfer Path under Load

Comparing CALLO with CALLO-Stream across the four P:D ratios separates speculation from the transfer path. At light load, the transfer path alone gives 1.01–1.02× speedup, so speculation provides most of the gain. The transfer path's contribution grows with load, mostly from noticing completion immediately (§6.4).

Layer-wise writing helps where transfers contend. With speculation disabled and timely completion notification in both variants, it raises miss-request speedup at 90% load from 1.103× to 1.111× at 1:1 and from 1.094× to 1.115× at 3:1, where three prefill instances share each decode instance's link. With interfaces fast enough that transfers never contend, burst and layer-wise writing give 1.113× and 1.109× at 1:1, and 1.097× and 1.094× at 3:1. With speculation enabled, burst transfer changes the 1:1 cluster little: miss requests gain 1.159× instead of 1.161× at moderate load and 1.190× instead of 1.194× at 90% load.

_Figure 11._ Mean request latency against the session arrival rate on the testbed's configuration (one P-instance, one D-instance), measured and simulated, for vLLM and CALLO at each D-instance batch limit (hollow: testbed points past the configuration's capacity).

_Table 11._ Simulator against the testbed, by D-instance batch limit. vLLM latency: largest per-request error over the load points up to capacity; gain inside the testbed's 95% CI: out of all load points with a testbed CI; gain error: median over the points up to capacity; speculating requests and accepted drafts: error in their counts, pooled over the points up to capacity.

| D-instance batch limit | 16 | 2 | 4 | 6 |
|---|---|---|---|---|
| vLLM latency error | 2.2% | 2.2% | 3.2% | 5.7% |
| Gain inside testbed CI | 7/8 | 6/8 | 6/8 | 7/8 |
| Gain error | +0.004 | _−_0.001 | +0.003 | +0.004 |
| Speculating requests | _−_1.1% | +0.0% | +0.5% | +0.4% |
| Accepted drafts | _−_3.9% | _−_4.0% | _−_1.6% | _−_4.4% |

Where P-instances are the bottleneck, speculation adds to the transfer path's gain up to capacity. Where D-instances are the bottleneck, CALLO falls slightly below CALLO-Stream near capacity. Figure 7 gives CALLO-Stream the same 0.75 GiB reserve as CALLO, so that it isolates speculation. At 3:1 capacity, CALLO's miss-request speedup over vLLM is 1.11×, against 1.12× for CALLO-Stream with the reserve and 1.14× without it, so the reserve accounts for more than half of the gap to the unreserved CALLO-Stream.

### F.4 Speedup by Utilization

Figure 12 interpolates nine P:D ratios over P-instance utilization and the D-instance's KV occupancy; its dashed lines follow the four allocations of Figure 7 as their load grows. Miss-request speedups range from 1.04× to 1.43×, generally increasing with P-instance utilization and decreasing with the D-instance's KV occupancy. The sweeps reach P-instance utilization of 94% and D-instance occupancy of 95%.

_Figure 12._ Miss-request speedup over P-instance utilization and the D-instance's KV occupancy ("D utilization" on the axis), interpolated from nine P:D ratios. Dashed lines follow the four allocations of Figure 7.

### F.5 Deployment Sensitivity

We vary routing, bandwidth and cluster size around the default configuration (1:1, 96 GPUs, 400 Gb/s interfaces), using three arrival schedules per point and each configuration's own measured capacity.

Routing determines whether CALLO finds reusable invalidated KV. Routers that preserve session affinity, including returning to the previous instance and cache-aware routing (Zheng et al., 2024), find the previous request's KV for 93–100% of miss requests. Their weekly miss-request speedups are 1.17–1.19×. Dynamo's KV-cost router (NVIDIA, 2026b) finds that KV for 42% of miss requests, with another 31% finding an older request's KV. It gives 1.12× weekly speedup and 1.06× at moderate load. Least-loaded routing finds the previous KV for 4% of miss requests, giving 1.06× weekly speedup and 1.09× at 90% load. This routing also reduces vLLM's prefix-cache reuse.

Bandwidth and cluster size have smaller effects. Weekly miss-request speedup ranges from 1.18× to 1.20× across NVLink and 100–400 Gb/s interfaces. It stays at 1.17–1.19× as the cluster grows from 8 to 192 GPUs at the same relative load.

### F.6 Combining with Other Techniques

CALLO changes only what the D-instance does while a miss request waits for its exact KV, so it can be combined with techniques that change where or when that KV is computed. We combine it with two of them in the 96-GPU clusters of §5.4: prefilling short requests on the D-instance, as in Dynamo's conditional disaggregation (NVIDIA, 2026a), and retaining a session's KV between its requests (Li et al., 2025a). Loads are fractions of vLLM's capacity in each allocation, with three arrival schedules per point, and vLLM alone is the reference.

Dynamo can prefill a request on its decode instance instead of sending it to P: by default, if the request's input beyond the prefix that the D-instance has cached is under 2,048 tokens and under 0.7 of its prompt. Such a request is prefilled on the D-instance in 112-token chunks, never reaches the P-instance and does not speculate. We also try CALLO's staging budget as the rule (Appendix D.4): a request is prefilled on the D-instance if its uncached input _r_ satisfies _rB ≤ K_, where _B_ counts the D-instance's running requests and the request. Table 12 gives the speedups.

Up to 52% load, Dynamo's rule keeps 28–29% of miss requests and 80–81% of the other requests on the D-instance. Without CALLO, it helps only where P-instances are the bottleneck and loaded, and where D-instances are the bottleneck it slows requests down, to 0.50× at 3:1 and 90% load; CALLO alone is faster at every point. Combined with CALLO, the fixed rule adds to the gain where P-instances are the bottleneck and loaded (1.32× at 1:2 and 90% load, against 1.26× for CALLO alone) but costs CALLO elsewhere, since short miss requests prefilled on the D-instance no longer speculate and the D-bound allocations inherit the overload.

_Table 12._ CALLO combined with prefilling short requests on the D-instance in 96-GPU clusters: all-request speedup over vLLM, mean of three arrival schedules. CD: Dynamo's default rule; budget: _rB ≤ K_. Miss-request speedups differ from these by at most 0.04.† D-instances are overloaded, and not every session finishes.

| P:D | Load | vLLM+CD | CALLO | CALLO+CD | CALLO+budget |
|---|---|---|---|---|---|
| 1:2 | 12% | 1.00 | 1.11 | 1.10 | 1.05 |
| | 52% | 1.03 | 1.16 | 1.17 | 1.15 |
| | 90% | 1.14 | 1.26 | 1.32 | 1.31 |
| 1:1 | 12% | 1.00 | 1.12 | 1.09 | 1.05 |
| | 52% | 1.02 | 1.13 | 1.11 | 1.12 |
| | 90% | 1.08 | 1.18 | 1.19 | 1.21 |
| 2:1 | 12% | 0.99 | 1.11 | 1.08 | 1.04 |
| | 52% | 0.97 | 1.08 | 1.03 | 1.08 |
| | 90% | 0.76 | 1.12 | 0.83 | 1.10 |
| 3:1 | 12% | 0.98 | 1.09 | 1.06 | 1.03 |
| | 52% | 0.95 | 1.06 | 0.98 | 1.05 |
| | 90% | 0.50† | 1.09 | 0.52† | 0.96 |

CALLO's budget as the rule scales with the D-instance's batch, so it keeps more requests on P-instances as D-instances fill. At 90% load, it gives the highest speedups of all arms at 1:2 and 1:1, and stays close to CALLO alone at 2:1 but not at 3:1 (0.96× against 1.09×). At light load, it keeps up to 58% of miss requests on the D-instance, which then do not speculate, and gains only 1.03–1.05×. Prefilling short requests on the D-instance thus complements CALLO where P-instances are the bottleneck, provided the rule accounts for the D-instance's load.

Agent-aware serving systems keep a session's KV cached between its requests. Continuum (Li et al., 2025a) retains a finished request's KV for a time-to-live derived from the expected tool time and the cost of recomputing that KV. We simulate a simpler form with a fixed time-to-live of 30 or 120 s, during which the D-instance retains a request's prompt and reply and the P-instance its prompt, unless the session's next request is allocated there first. Retained KV never blocks an allocation, since an instance without free blocks releases its oldest retentions first. We run the D-bound allocations, 2:1 and 3:1, at 52% and 90% load.

At 52% load, almost no miss request loses its session's KV (0.3–0.4% under CALLO), and retention changes the speedups by at most 0.01. At 90% load, CALLO refuses 11.8% of miss requests because the previous request's KV has been evicted. Retention lowers this only to 8.7–9.1%, since retained KV gives way whenever the D-instance needs the memory. The two gains then compose: at 2:1, retention alone gives 1.02–1.03×, CALLO alone 1.12× and both together 1.14×; at 3:1, 1.01×, 1.09× and 1.10×.
