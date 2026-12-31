# Hybrid GPU inference: prefix reuse, packed prefill and exact speculative decoding on Apple Silicon and GB10

2026-12-31

**Provenance:** Borg create-guide run `312c56e2-29e2-427b-8a5d-c032ab53b9de` on `m2-studio` (engine run `a1f16533-9c05-4416-9c5d-500c79790be4`), seeded with `--seed-scope draft` from `82ba0928-6f54-40e1-ad39-852cd5d2e073`. Verified report SHA-256 `20b6f2fd4f515a87e12aa7806a82368707f4a540dd25b06a988850be730dcef2`; verification record (`passed: true`, 7 repairs) SHA-256 `73d7c7b96ec423a3f70f4fb30b21891e5928507abe484f09c5ab09f90a443e1f`. The CLI fetch refused the seal (`attempt.timing.mode` is `replay` for a seeded run while the client accepts only `live`); the artifact was transferred directly from the runner and checked against the attempt's sealed digests. This guide is external research; local measurements stay in the linked notes.

## Related Documentation

- **[Plan 001 — Faster inference per prompt and per weight read](../../Plans/001-inference-throughput-and-latency-plan.md)**: the implementation plan this research guide informs.
- **[Paper index](../../Papers/README.md)**: the 299 local full-text papers discovered for the same questions.
- **[Prefix cache debugging notes](../../Notes/prefix-cache.md)**: local hybrid prefix-cache findings for the engine in Plan 001.
- **[Research brief](../.briefs/hybrid-inference-serving-r2-create-guide-brief.md)**: scope, questions and provenance of this run.

## Executive summary

**Prefix reuse (o1)**

- **A hybrid prefix hit is valid only up to the last exact recurrent checkpoint.** Recurrent state is updated in place and cannot be rolled back to a shorter prefix [[1]](https://arxiv.org/abs/2411.19379) [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/). Extra cached attention KV does not extend the hit [[3]](https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints).
- **Each engine enforces this differently.**
  - In vLLM align mode, each request keeps only the Mamba checkpoint at the last block boundary before its prompt ends [[4]](https://github.com/vllm-project/vllm/issues/45238).
  - In connector-less deployments, such as a plain single-node `vllm serve`, a Mamba miss vetoes the attention match. Divergent per-group hits exist only behind `connector.supports_divergent_local_hybrid_hits` [[4]](https://github.com/vllm-project/vllm/issues/45238).
  - These vLLM blocks are large: 528 tokens for Qwen3.5-4B, and up to 2096 for 122B/397B [[4]](https://github.com/vllm-project/vllm/issues/45238).
  - llama.cpp's open checkpoint PR restores only at the exact saved position [[5]](https://github.com/ggml-org/llama.cpp/pull/25592).
- **Healthy TTFT and cached-token counts do not prove a correct restore.** A rejected mlx-lm fix showed both while resetting recurrent state to empty [[6]](https://github.com/ml-explore/mlx-lm/pull/1254).

**Numerics versus leaks**

- **Classify a divergence before you fix it.** In one SGLang case on a Qwen3.5-style GDN hybrid, a radix-cache hit flipped the temperature-0 first token 3 times out of 3. The GDN chunk rule across the split was bit-identical; the cause was 1–2 bf16 ulp in the prefixed-extend attention path [[7]](https://github.com/sgl-project/sglang/issues/46259).
- **These were reported cases of state carried into later requests or turns:**
  - a reused slot's GDN state, reported with the fused Gated Delta Net op on HIP. It survived both context-checkpoint restore and a full re-process from position 0 [[8]](https://github.com/ggml-org/llama.cpp/issues/29092). §8.1 gives the control and the attribution.
  - unseen draft tokens left behind after a stop inside a draft, which changed one follow-up request [[9]](https://github.com/ggml-org/llama.cpp/pull/32771).
  - a drafter hidden row that survived `seq_rm` on Metal. Logprobs first diverged at token 204, so a first-token check would miss it [[10]](https://github.com/ggml-org/llama.cpp/issues/34210).
- **Capacity settings and verify numerics can change greedy outputs without any state leak, so a divergence alone does not show a leak.**
  - In one study on a GDN hybrid (Qwen3.8-27B BF16, one RTX PRO 6000 Blackwell SM120 card, temperature 0, vLLM nightly), changing `--max-num-seqs` from 1 to 32 without speculation changed token ids on 21 of 24 prompts. Turning speculation on changed 15 of 24 [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode).
  - In a llama.cpp case, the multi-row verify pass reversed a 0.48-logit near-tie [[12]](https://github.com/ggml-org/llama.cpp/issues/31472).
  - Confirm with the controls in §8.2.

**Packing and concurrency (o2)**

- **On Apple Silicon, concurrency mostly bought latency, not throughput.**
  - On an M5 Ultra with llama.cpp Metal, per-user TTFT grew roughly linearly with concurrency. From 8 to 16 users, total throughput rose only 5–10% while every answer took about twice as long [[13]](https://bohemiansilicon.com/blog/mac-studio-m5-ultra-concurrent-users-llm-benchmark/).
  - The article attributes the flattening to MoE expert union [[13]](https://bohemiansilicon.com/blog/mac-studio-m5-ultra-concurrent-users-llm-benchmark/).
  - With mlx-serve on an M5 Ultra, aggregate decode stayed roughly flat at 1, 2 and 4 requests [[14]](https://bohemiansilicon.com/benchmarks/bohemian-silicon-llm-benchmarks.csv).
- **On GB10 (vLLM 0.23.0, Qwen3.6-35B-A3B NVFP4), aggregate throughput rose sublinearly while per-stream decode fell steeply.** Per-stream decode went from 88.2 tok/s at concurrency 1 to 39.7 at concurrency 8 [[15]](https://github.com/yuyuyUuuuuuuuuuuu/dgx-spark-gb10-vllm-qwen3.6-benchmarks/blob/main/reports/MTP_BENCHMARK_FULL.md).
- **Worked example (derived).** The local recipe implies about a 1.12× aggregate ingestion gain at concurrency 16. This figure bounds serial-ingestion overlap; it does not measure packing.
- **Instrument problems can manufacture a packing story.** On 2× GB10, a "decode share during prefill" figure was corrected from 7.1% to 1.7%. The original instrument counted SSE chunks as tokens and had no real prefill window [[16]](https://forums.developer.nvidia.com/t/agent-serving-on-2x-dgx-spark-with-deepseek-v4-flash-0731-kv-cache-scheduling-and-uma-findings/378890).

**Apple verify rows (o3)**

- **Extra verify rows are not free, and their cost depends on which kernel path runs.**
  - With MLX 0.32.0 on an M4 Pro, a 4-bit 4096×24576 layer cost 1.47× the single-row cost at m=4 and 2.69× at m=8 [[17]](https://github.com/ml-explore/mlx/issues/3839).
  - On an M5 Pro (Qwen3-8B-4bit, MLX 0.32.4, batch 1, greedy), target verification time jumped from 23.7 ms at 5 rows (a single run) to 32.5 ms at 6 rows (median of three runs) [[18]](https://github.com/vllm-project/vllm-metal/issues/1507).
  - In the same report, quantized linear layers and their norms accounted for 33.6 ms of the 39.6 ms increase from 1 to 12 rows [[18]](https://github.com/vllm-project/vllm-metal/issues/1507).
  - Few-row MMA kernels lifted M3 Ultra B=8 throughput from 38.6 to 119.7 t/s [[19]](https://github.com/ggml-org/llama.cpp/pull/29869).
- **In llama.cpp, 2–8 verify rows do not use the NAX tensor path even on M5-class GPUs** [[19]](https://github.com/ggml-org/llama.cpp/pull/29869) [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035).
- **Row thresholds do not transfer between chips.** A cap of 32 rows sped up a base M5 but made a base M1 17–21% slower [[22]](https://github.com/ggml-org/llama.cpp/pull/34845).
- **Some Apple measurements found speculation net-negative.**
  - No method improved end-to-end throughput for single-request MLX on M2 Pro or M3 Ultra with a dense Qwen3-4B [[23]](https://arxiv.org/pdf/2610.31479).
  - On an M4 Pro, MTP at n=8 ran almost 2× slower than the best setting [[24]](https://github.com/ggml-org/llama.cpp/issues/25250).
- **Worked example (derived from the local base-M4 Qwen4 recipe).** An 8-row verify plus commit costs 3.11 target steps. Speculation therefore needs more than 3.11 emitted tokens per cycle before any drafting cost.

**Exact sampling (o4)**

- **These three properties fail separately:** distribution losslessness, seed reproducibility and bit-exact greedy output.
  - Verifiers have skipped the target's filters [[25]](https://github.com/vllm-project/vllm/pull/10198) [[26]](https://github.com/vllm-project/vllm/issues/42744) [[27]](https://github.com/vllm-project/vllm/pull/67061).
  - Seeded noise has depended on batchmates' filters [[28]](https://github.com/sgl-project/sglang/pull/35697), and filtered seeded draws on batch size [[29]](https://github.com/vllm-project/vllm/issues/70917).
  - Greedy outputs have flipped because of verify-row reduction order [[30]](https://github.com/ml-explore/mlx-lm/issues/1470).
- **These practices preserve correctness:**
  - pass target logits through the full non-speculative pipeline before the accept test [[27]](https://github.com/vllm-project/vllm/pull/67061).
  - key noise by seed, position and token, so batch position never enters [[29]](https://github.com/vllm-project/vllm/issues/70917). Alternatively, use a counter-based RNG indexed by logical output position [[31]](https://arxiv.org/pdf/2603.15854).
  - use row-exact verify kernels [[30]](https://github.com/ml-explore/mlx-lm/issues/1470) [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode).
- **On GB10, sampling, filtering and rejection together cost about 2.5% per emitted token.** This upper bound is derived from sampled versus greedy throughput [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
- **Screening has different effects on the two heads.**
  - Screening the draft head with a matching q stays lossless [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
  - A screened target head keeps greedy output exact but perturbs top-k sampling [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).

**Profiling (o5)**

- **One study found no direct GPU memory-traffic telemetry on GB10.** It tested driver 580.159.03, CUDA 13.0 and Nsight Compute 2025.3.1.0 [[33]](https://arxiv.org/html/2611.29915).
  - A field report maps DGX Spark to the GB20B identity, whose newer Nsight Compute known-issue entries imply that C2C counters exist [[34]](https://github.com/nvdriver/nvdriver/blob/master/docs/FIELD-REPORT-gb20b-dgx-spark.md).
  - This discrepancy is unresolved.
- **One group's validated recipe measures GB10 traffic with L2 counters.** It multiplies `lookup_miss` read sectors plus write sectors by 32 B, sampled with CUPTI PM [[33]](https://arxiv.org/html/2611.29915).
  - The recipe matched streaming transfers to within 0.28% [[33]](https://arxiv.org/html/2611.29915).
  - A GB10 tool author calls these counts an upper bound for L2-resident working sets [[35]](https://github.com/tmc/lib/blob/nvidia/v0.1.4/nvidia/x/obs/cudaprof/limiter/diagnose.go).
- **Bytes divided by time is an estimate, not a counter.** For the local GB10 Qwen3.5-9B NVFP4 recipe, the estimated 4,264 MB/step at 40.85 steps/s works out to about 174.2 GB/s, or about 74.6% of the 233.5 GB/s streaming reference. This is my own arithmetic on the brief's figures; it is not a DRAM counter reading.
- **Read Apple counters as a limiter/utilization pair, then check occupancy.**
  - A limiter includes stall time; utilization excludes it [[36]](https://developer.apple.com/tutorials/data/documentation/xcode/reducing-shader-bottlenecks.json).
  - A limiter much higher than utilization at the last-level cache signals thrashing or main-memory back-pressure [[37]](https://developer.apple.com/videos/play/tech-talks/111374/).
  - Apple's bandwidth counter can exceed DRAM throughput because of the SLC [[38]](https://developer.apple.com/videos/play/wwdc2020/10603/).
  - Metal 4 counter heaps expose only timestamps [[39]](https://developer.apple.com/tutorials/data/documentation/metal/mtl4counterheaptype.json).

**Judging proposals (o6)**

- **Higher acceptance did not translate one-for-one into speed** [[40]](https://arxiv.org/html/2609.23900v3).
  - LumoTree's replay win inverted in live SWE-bench serving on GB10 [[40]](https://arxiv.org/html/2609.23900v3).
  - A 37% higher acceptance counter gave only 7.7% more tokens per second [[40]](https://arxiv.org/html/2609.23900v3).
  - Trees from 3 to 30 draft nodes raised acceptance only from 3.23 to 3.45 at depth 3 [[41]](https://arxiv.org/html/2608.20961v2).
- **On GDN hybrids, trees often lost to chains at an equal budget.**
  - In TreeStack's runs on 80 GB NVIDIA GPUs, width-matched trees lost to equal-budget chains in most cells [[42]](https://arxiv.org/html/2612.44947v1). This hardware is indirect evidence for GB10 and Apple.
  - Reallocating the budget with LexTopK won 17 of 18 equal-budget comparisons, but the gains depended on the regime [[42]](https://arxiv.org/html/2612.44947v1).

**Gaps the evidence does not close**

- No measurement isolates the rejection or filter kernel on GB10. The GB10 figures are phase budgets or throughput deltas [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
- No finding isolates routed-expert union in Apple verify rows.

## 1. State ownership model (decide what each request owns)

Before choosing a prefix, packing or speculation policy, decide which state each request owns, which state it may borrow, and which state no request may carry into another. The categories below are this guide's own framing. The cited findings support the rule attached to each row.

| State | Update pattern | Can it be shortened? | Who owns it | Rule |
|---|---|---|---|---|
| Attention KV (global) | Append-only, one row per position | Yes, by dropping trailing rows (framing) | Shared prefix blocks plus a private suffix | Can be shared read-only up to the hit length (framing) |
| Recurrent (gated delta / SSM) state | Overwritten in place each token | No; only an exact-position checkpoint is valid [[1]](https://arxiv.org/abs/2411.19379) | Private per request, or per draft token | A hit requires a checkpoint at exactly the resume position [[4]](https://github.com/vllm-project/vllm/issues/45238) [[1]](https://arxiv.org/abs/2411.19379) |
| Short-conv window | Rolling window over recent inputs (framing) | Only from a saved window at that position (inference) | Private per request | Restore it together with the recurrent checkpoint at the same position (inference) |
| Drafter state (e.g. the last target hidden row) | Overwritten with the last row of each batch | Not cleared by `seq_rm` in at least one engine [[10]](https://github.com/ggml-org/llama.cpp/issues/34210) | Must be private per request when output must repeat | Reset it at each request boundary when seeded output must repeat (inference from [[10]](https://github.com/ggml-org/llama.cpp/issues/34210)) |
| Batch composition (rows sharing a verify block or decode batch) | Changes per step | Not applicable | The scheduler | Not state, but capacity settings alone can change greedy output [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode) |

Three distinctions recur throughout this guide:
- **Tree depth vs physical rows.** A tree of depth *d* may need many more than *d* verify rows. Each node needs its own recurrent state, derived from its parent [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/).
- **Device sharing vs shared model state.** In this guide's framing, requests on the same GPU share weights, while mutable recurrent, conv and drafter state stays with each request.
- **Batch effects vs state leaks.** A reproducibility failure may come from batch composition rather than leaked state.

### Recurrent state allows only exact-position hits

Marconi states that in-place recurrent updates "preclude rolling back cache entries for partial sequence overlaps" and allow only exact-match hits [[1]](https://arxiv.org/abs/2411.19379).

The vLLM v1 hybrid coordinator shows what goes wrong when only the attention side is honoured. PR #47491 let attention hits survive a Mamba miss. It was closed because `has_initial_states` derives from the scalar `num_computed_tokens`. The resume point would therefore have had no valid recurrent state [[4]](https://github.com/vllm-project/vllm/issues/45238).

Inference: an engine whose resume point is a single scalar cannot express "attention valid to *N*, recurrence valid to *M* < *N*."

**Failure a first-token check would miss.** A resume with stale or zeroed recurrent state may still produce a plausible first token (inference).

**Discriminating experiment.** Compare full logits at several later positions between two runs: a cache-hit run and a run with the cache disabled. Use the same tokens and the same batch shape in both.

### Speculative state: per token, per node

SGLang's speculative decoding for SSM hybrids gives each draft token a private Mamba cache slot with its own SSM state. On acceptance, it promotes the last accepted slot to become the new main state [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/). For EAGLE trees with top-k > 1, it computes each node's state from its parent using parent indices precomputed before verification [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/).

The ownership consequences are as follows (inference):
- Rejected slots are discarded, not rolled back.
- The state size of a tree scales with node count, not depth.
- A wrong parent index silently pairs a node with a sibling's state.

### Drafter state that crosses requests

**llama.cpp draft-mtp (build 13077, Metal, M3 Pro 36 GB, Qwen4-35B-A3B IQ3_XXS with embedded MTP head; temperature 1.0, top_p 0.95, top_k 20, seed 42, `cache_prompt` false).** `pending_h` holds the last target hidden row. It survives across requests because the server clears both contexts with `seq_rm` but not this vector [[10]](https://github.com/ggml-org/llama.cpp/issues/34210).

For an identical seeded request, the report gives [[10]](https://github.com/ggml-org/llama.cpp/issues/34210):
- Warm server: draft_n 1113, accepted 652, with logprobs diverging at token 204.
- Zeroing those bytes and restoring the slot reproduced the cold result.

The reporter notes that quality is unaffected, "but drafts, acceptance and the final sample change" [[10]](https://github.com/ggml-org/llama.cpp/issues/34210).

Inference: because output changed even though the target verified every draft, a check that only confirms the target accepted valid tokens would probably not detect this.

**Discriminating experiment.**
1. Send the same greedy or seeded request to a freshly started server.
2. Serve an unrelated request on the same server, so it is warm.
3. Send the original request again.
4. Diff the token IDs and logprobs of the cold and warm runs.

### Batch composition that looks like a leak

Batch shape alone can change output with no leaked state. §3.4 gives the measurements, and §8.1 gives the matching triage rows.

**Discriminating experiment.**
- Hold batch width and verify-block composition fixed, then rerun.
- If the divergence disappears, the cause is row-count numerics.
- If it persists after a cold restart with the same composition, suspect state ownership (inference).

**Evidence limits.** The drafter-leak evidence here comes from one llama.cpp issue, #34210, reported on one device, model and build, and unfixed when read [[10]](https://github.com/ggml-org/llama.cpp/issues/34210). The evidence here does not show whether other engines or builds have been checked for the same leak. None of these findings measures short-conv window ownership directly.

## 2. Prefix identification, retention, invalidation, restore (o1)

This section is external evidence; [prefix cache debugging notes](../../Notes/prefix-cache.md) record the local Metal and CUDA counterpart in Plan 001.

### 2.1 The invariant every engine converges on

- **Documentation.** SSM states are updated in place, so a request's state cannot be rolled back to represent one of its prefixes [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/).
- **Consequence.** A hybrid prefix hit is valid only up to the last position where an exact recurrent checkpoint was saved, however much attention KV is cached beyond it. SGLang says this directly: a late fork with no matching checkpoint resumes from the nearest earlier checkpoint "even if more KV is cached" [[3]](https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints).
- **Ownership rule.** Attention KV for a shared prefix can be shared read-only (inference). A recurrent state matched from the cache must be copied out before the request changes it. SGLang's MambaRadixCache copies the matched Mamba state out of the radix tree on a hit and forks a checkpoint on insert [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/).

### 2.2 Engine mechanisms

| Engine | Identify | Retain | Invalidate / evict | Restore |
|---|---|---|---|---|
| vLLM (align mode) | Mamba state lives only on the Mamba block grid; hits resume only at a block boundary [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) | Per request, only the checkpoint at the last block boundary before the prompt ends [[4]](https://github.com/vllm-project/vllm/issues/45238) | Every group must hit; a Mamba miss vetoes the attention match in connector-less single-node serving [[4]](https://github.com/vllm-project/vllm/issues/45238) | From the block-boundary checkpoint [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) |
| SGLang MambaRadixCache | Best radix node whose Mamba value is non-null and whose key is a prefix of the input [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/) | Level 2: branch points, last tracked prompt state, last valid state at finish; default soft cap 2 per path [[3]](https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints) | Two LRU lists; KV is evicted leaf-to-root, Mamba states from any node [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/) | Copy of the matched state [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/) |
| llama.cpp server (PR #25592, open) | Checkpoint metadata records validity at save time [[5]](https://github.com/ggml-org/llama.cpp/pull/25592) | Per-slot context checkpoints [[5]](https://github.com/ggml-org/llama.cpp/pull/25592) | A mid-history edit falls back to the last valid checkpoint [[5]](https://github.com/ggml-org/llama.cpp/pull/25592) | Only at the exact saved position (pos_min = pos_max) [[5]](https://github.com/ggml-org/llama.cpp/pull/25592) |
| mlx-lm server (PR #911) | Cache-prefix match | A request ending in a user message is saved as a checkpoint; checkpoints outrank normal caches [[44]](https://github.com/ml-explore/mlx-lm/pull/911) | Prefixes of trimmable caches are removed on insert, not extracted on fetch [[44]](https://github.com/ml-explore/mlx-lm/pull/911) | From the checkpoint [[44]](https://github.com/ml-explore/mlx-lm/pull/911) |

**vLLM details**

- **Hit geometry (measured report).** Reuse is lost when floor((prompt_len−1)/block_size)·block_size exceeds the shared-prefix length [[4]](https://github.com/vllm-project/vllm/issues/45238).
- **Block size scales with state.** The aligned block is 528 tokens for Qwen3.5-4B bf16/TP1 and up to 2096 for 122B/397B [[4]](https://github.com/vllm-project/vllm/issues/45238).
- **The 0% case was fixed.** The author later said the original report overstated current main; Marconi admission (#37898) fixed the 0% case [[4]](https://github.com/vllm-project/vllm/issues/45238).
- **Re-measurement.** vLLM main 4d2a68d64, Qwen3.5-4B AWQ 4-bit, block 528, concurrency 1, 32 prompts in 8 groups [[4]](https://github.com/vllm-project/vllm/issues/45238):
  - prefix 1600 / suffix 600: 54.0% token hits, 245.95 ms mean TTFT;
  - prefix 1500 / suffix 700: 25.5% hits, 300.25 ms.
- **Worked example (derived from [[4]](https://github.com/vllm-project/vllm/issues/45238); the per-request split is inference).**
  - Both prompts are 2,200 tokens, so queries total 32 × 2,200 = 70,400 tokens, which matches the report.
  - The last 528-boundary inside a 1,600-token prefix is 3 × 528 = 1,584. 38,016 / 1,584 = 24 requests hitting.
  - For a 1,500-token prefix the boundary is 2 × 528 = 1,056. 17,952 / 1,056 = 17 requests hitting.
  - Grid alignment alone recomputes 16 shared tokens in the first case (1,600 − 1,584) and 444 in the second (1,500 − 1,056).
- **Junction checkpoint (documentation).**
  - `--enable-mamba-shared-prefix-checkpoint` also checkpoints at the shared-prefix junction [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).
  - It is off by default and needs `--prefix-match-unit` smaller than the Mamba block [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).
  - The match unit must match the block size of any group that needs block-aligned lookups, such as sliding-window attention [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).
- **Multi-round reuse (documentation).** Reuse works only while earlier messages stay token-identical and new content is appended [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).
- **Metrics.** Hit rate is Δ`vllm:prefix_cache_hits` / Δ`vllm:prefix_cache_queries`, both counted in tokens [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).
  - On `/v1/chat/completions` and `/v1/completions`, per-request `usage.prompt_tokens_details.cached_tokens` needs `--enable-prompt-tokens-details` [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).

**SGLang details**

- **Default policy.** The docs fetched on Dec 30 2026 describe level 2 as the default checkpoint level [[3]](https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints). The B300 measurements below were made under an earlier level-2 default, and the docs say that behaviour is now selected with `--hybrid-cache-checkpoint-policy decode` [[3]](https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints). The evidence does not say whether today's default level 2 reproduces the measured behaviour. To reproduce the B300 numbers, set `--hybrid-cache-checkpoint-policy decode` explicitly rather than relying on the default.
- **Hybrid SWA plus linear layers.** Models with both sliding-window and linear-attention layers checkpoint every prefill chunk at level 2 [[3]](https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints).
- **Reasoning tokens.** A chat template can drop reasoning tokens from the next prompt. The prompt checkpoint is then usable if it lies inside the shared tokens [[3]](https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints).
- **Retention cost (measured, B300; the docs call these examples, not guarantees).** Qwen3.8-27B multi-turn with HiCache [[3]](https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints):
  - continuation hit rate was 0.993 at both levels 3 and 2;
  - level 3 wrote 304 states to host (66.7 GB);
  - level 2 wrote 87 states (33.4 GB).

**llama.cpp details**

- **Why the PR is needed.** An earlier PR (#24797) was rejected because it could reuse recurrent state at positions where it was never valid [[5]](https://github.com/ggml-org/llama.cpp/pull/25592).
- **Rollback fast-path removed.** Gated DeltaNet rollback snapshots are valid only for tokens decoded in the last ubatch. A position-only restore could therefore land on a stale snapshot plane [[5]](https://github.com/ggml-org/llama.cpp/pull/25592).
- **Author test** (Qwen3.6-35B-A3B Q4_K_M, Vulkan, RDNA3.5 APU) [[5]](https://github.com/ggml-org/llama.cpp/pull/25592):
  - resending an identical 22.8k-token request went from about 96 s of prefill to a 4-token cache hit;
  - at temperature 0, restored output was byte-identical to a fresh full prefill.
- **Checkpoint sizes** (RTX 3090, KV q8_0, user report) [[5]](https://github.com/ggml-org/llama.cpp/pull/25592):
  - Qwen3.6-27B: 149.626 MiB at about 18.3k tokens;
  - Qwen3.8-27B IQ4_NL: 230.431 MiB at 38.6k tokens;
  - restore took 0.1–0.3 s against 40.8 s of full prefill.
- **Derived memory budget.** The log shows "checkpoint 2 of 32", so a full slot holds 32 × 230.431 MiB ≈ 7,374 MiB ≈ 7.2 GiB. Inference: on unified-memory devices this competes with KV for the same memory.

### 2.3 Sliding windows

- **Two retention strategies in llama.cpp (documentation, PR #15293).**
  - SWA checkpoints store only the sliding-window cells, so their size is proportional to the window [[45]](https://github.com/ggml-org/llama.cpp/pull/15293).
  - `--swa-full` needs no checkpoints and can branch from any past position, but it uses much more SWA memory [[45]](https://github.com/ggml-org/llama.cpp/pull/15293).
  - **Caveat: save/restore can still be incomplete under `--swa-full`.** Between #23981 and #34469, the RAM prompt-cache save path left out SWA cells outside the last window, but loading treated the saved state as complete [[46]](https://github.com/ggml-org/llama.cpp/issues/36076). Inference: this does not contradict the PR #15293 description of the full-size SWA memory [[45]](https://github.com/ggml-org/llama.cpp/pull/15293), because the reported fault lies in the RAM prompt-cache save and load path [[46]](https://github.com/ggml-org/llama.cpp/issues/36076). The evidence does not directly test the full-size cache in isolation.
  - Measured on llama.cpp build 13368 (Metal, Apple M4, gemma-3-270m-it F16, temperature 0): restoring after another chat had reused the slot changed 5 of 8 greedy replies compared with a cold run, with first-token logprob shifts up to 1.744 [[46]](https://github.com/ggml-org/llama.cpp/issues/36076).
  - #34469 fixed it, with 0 of 8 changed on Linux. #34469's own description claimed only slow re-processing with unchanged output [[46]](https://github.com/ggml-org/llama.cpp/issues/36076).
- **vLLM hybrid-SWA collapse (issue #48435; Gemma-4-31B with 10 full-attention and 50 sliding-window(1024) layers; vLLM v0.24.0/v0.25.0; one RTX 5090).**
  - In a multi-session round-robin workload, cross-request reuse fell to exactly zero for every request once the combined working set passed about 34–38k tokens [[47]](https://github.com/vllm-project/vllm/issues/48435).
  - Reuse was total-or-nothing, not partial [[47]](https://github.com/vllm-project/vllm/issues/48435).
  - A single 64k-token seat re-fired immediately got a 1.3 s warm TTFT with a 99.96% hit [[47]](https://github.com/vllm-project/vllm/issues/48435). Two 19.3k seats took 7.3 s, the same as cold, with zero reuse [[47]](https://github.com/vllm-project/vllm/issues/48435).
  - The reporter later corrected the threshold to about 33% of the real pool, not the ~25% in the original issue body. The advertised pool had been inflated by per-group block accounting [[47]](https://github.com/vllm-project/vllm/issues/48435).
- **The root cause is disputed.**
  - The reporter blames four interacting behaviours [[47]](https://github.com/vllm-project/vllm/issues/48435):
    - SWA hits need a contiguous run of cached tail blocks;
    - SWA groups hash only sparse tail blocks;
    - out-of-window blocks are freed eagerly;
    - the free queue evicts tail-of-chain blocks first.
  - A contributor's CPU harness found that reversing the eager-free order moved the pressure point by only about 5 blocks [[47]](https://github.com/vllm-project/vllm/issues/48435).
  - A later commenter placed the collapse in `SlidingWindowManager.find_longest_cache_hit()`, whose right-to-left scan resets its contiguous count to 0 when it reaches an evicted block [[47]](https://github.com/vllm-project/vllm/issues/48435).
  - The two explanations deal with different layers, so they are not mutually exclusive [[47]](https://github.com/vllm-project/vllm/issues/48435).
- **Eviction order across groups (vLLM PR #63851, merged 19 Dec 2026).**
  - Blocks used to be freed one KV-cache group at a time, so under memory pressure every full-attention block could be evicted before any sliding-window block [[48]](https://github.com/vllm-project/vllm/pull/63851).
  - The fix orders frees by descending token end position. Its evidence is CPU unit tests only [[48]](https://github.com/vllm-project/vllm/pull/63851).
- **SWA pinning (PR #40676).** It was closed unmerged as a duplicate of #43447 [[49]](https://github.com/vllm-project/vllm/pull/40676). Its author-reported H200 result was 403 → 1992 ms TTFT on main when going from 15 to 30 prefixes, against about 440 ms with pinning [[49]](https://github.com/vllm-project/vllm/pull/40676).

### 2.4 Retention policy and idle turns

- **Retention interval (vLLM).**
  - #43447 added opt-in selective retention for SWA groups, first shipped in v0.23.0 [[47]](https://github.com/vllm-project/vllm/issues/48435).
  - #52216, on main but not in v0.28.0, turned it into `--prefix-cache-retention-interval` with a default of 0 [[47]](https://github.com/vllm-project/vllm/issues/48435).
  - With interval 0, the #48435 collapse was gone by the second warm round for every tested shape that fits in the pool [[47]](https://github.com/vllm-project/vllm/issues/48435).
- **Re-test numbers posted in #48435.**
  - With the setting unset: zero hits on every multi-seat shape, for example 0 of 127,651 queried tokens on 2 × 21.3k [[47]](https://github.com/vllm-project/vllm/issues/48435).
  - Interval 16384: partial hits of exactly 16,384 tokens [[47]](https://github.com/vllm-project/vllm/issues/48435).
  - A shape that over-subscribed the pool by 132% stayed cold under every setting [[47]](https://github.com/vllm-project/vllm/issues/48435).
- **Conflict for hybrid GDN/Mamba models with EAGLE-style drafting.**
  - #55760 was merged to `releases/v0.29.0`, not to main [[50]](https://github.com/vllm-project/vllm/pull/55760).
  - On that branch, an unset interval resolves to dense for hybrid models with EAGLE [[50]](https://github.com/vllm-project/vllm/pull/55760). The stated reason: sparse 0 plus EAGLE's tail-block drop means the Mamba group never hits [[50]](https://github.com/vllm-project/vllm/pull/55760).
  - Issue #58303 reports that the dense default also collapses to 0% under interleaved long conversations. Dense keeps a recurrent checkpoint for every block, those checkpoints fill the shared pool, and attention chains get evicted [[51]](https://github.com/vllm-project/vllm/issues/58303).
  - Its measurement: one RTX 5090 D, a hybrid GDN model, two ~135K conversations in strict alternation [[51]](https://github.com/vllm-project/vllm/issues/58303).
    - Dense: 0% cached tokens and a 55–65 s re-prefill [[51]](https://github.com/vllm-project/vllm/issues/58303).
    - Interval 13056: 97.0% (3.4 s) and 99.4% (1.4 s) [[51]](https://github.com/vllm-project/vllm/issues/58303).
  - The author also reports opposite defaults on main (unset → 0) and on the release branch (unset → dense) [[51]](https://github.com/vllm-project/vllm/issues/58303).
  - How the reports differ: on Gemma-4 with sliding-window plus full attention, interval 0 removed the #48435 collapse [[47]](https://github.com/vllm-project/vllm/issues/48435). For a hybrid GDN model with a DFlash2 drafter, #58303 reports that interval 0 is the setting that never hits, and it proposes a sparse interval that is a multiple of the scheduler block size as the middle setting [[51]](https://github.com/vllm-project/vllm/issues/58303).
- **Retention can decide whether a DFlash prefix child hits (vLLM #57032, fork on the v0.13.0 line, CMP 170HX).**
  - Annotating the draft group correctly left the counters unchanged [[52]](https://github.com/vllm-project/vllm/issues/57032).
  - `--prefix-cache-retention-interval 832` cut a 51.8k prefix child's TTFT from 35.15 s to 5.83 s [[52]](https://github.com/vllm-project/vllm/issues/57032).
  - Adding `--max-num-batched-tokens 1664` cut it further to 1.47 s [[52]](https://github.com/vllm-project/vllm/issues/57032).

### 2.5 Prefix caching with speculative decoding

- **vLLM 0.27.1 with EAGLE-family MTP** (out-of-tree platform plugin, Qwen3.6-27B, block 896) [[4]](https://github.com/vllm-project/vllm/issues/45238):
  - identical 2,528-token prompts hit 0, 0, 896, 896 tokens;
  - adding `--prefix-match-unit 128` made hits permanently 0;
  - with MTP off and the same unit, hits were 2,432 tokens and time fell from 40.7 s to 2.6 s.
- **Mechanism (reporter).** The checkpoint at the EAGLE-adjusted boundary is materialized but registers no Mamba key [[4]](https://github.com/vllm-project/vllm/issues/45238).
- **Second report (vLLM 0.26.1rc1, MTP k=3)** [[4]](https://github.com/vllm-project/vllm/issues/45238):
  - turn 2 missed and turn 3 hit (80K prompt: 161.10 s, 174.99 s, 5.00 s);
  - the reporter links the 3-sighting pattern to Marconi admission checkpointing only prefixes that are already common;
  - `--prefix-match-unit 400` roughly halved hit TTFT (40K: 5.56 s to 2.79 s).
- **Later upstream changes.**
  - #54163 (merged 23 Oct 2026) stops DFlash/DSpark from taking the EAGLE trailing-block drop. That drop had made the next turn's hit converge to zero [[53]](https://github.com/vllm-project/vllm/pull/54163).
  - #61589 (merged 26 Oct 2026) removes the drop for EAGLE, EAGLE3 and MTP. It folds the successor token into the block hash instead, and applies only when no KV connector is configured [[54]](https://github.com/vllm-project/vllm/pull/61589).
  - This evidence does not settle whether the two reports' patterns above still reproduce after these merges.
- **Conflict over DFlash fixes.**
  - One finding found no merged upstream change for the all-sliding DFlash drafter path, because #50457 and #54319 were closed unmerged [[55]](https://github.com/vllm-project/vllm-ascend/issues/24699) [[56]](https://github.com/vllm-project/vllm/pull/54319) [[57]](https://github.com/vllm-project/vllm/issues/54661).
  - #54163 is a merged fix on the DFlash hit-loss path. It works by a different mechanism: it removes DFlash/DSpark from the EAGLE trailing-block drop, so the hit is no longer cut to zero [[53]](https://github.com/vllm-project/vllm/pull/54163).
- **vLLM ReplaySSM (documentation, GB300, indirect for GB10).**
  - It verifies the whole draft window from the checkpoint plus cached input rows, instead of storing a state per draft token [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).
  - On one GB300, Qwen3.5-122B-A10B-NVFP4 decodes 1.1–1.3× faster at 64–512 concurrent requests, and Qwen3.8-Flash-Next-NVFP4 1.1–1.2× faster at 256–512. With a single request, both are 3–7% slower [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).
  - Its default 16-token buffer adds 16–19% to each request's SSM state [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).

### 2.6 Numerics or wrong state?

A difference between cache-on and cache-off runs does not prove a state bug. In the case below the bits change while the GDN state handoff is shown to be identical [[7]](https://github.com/sgl-project/sglang/issues/46259).

- **Prefixed-extend attention (SGLang with FlashInfer, Qwen3.5-style GDN hybrid).**
  - A 1,344-token radix hit flipped the temperature-0 first token 3/3 [[7]](https://github.com/sgl-project/sglang/issues/46259).
  - Chunking the same prompt 1,344 + 61 with the cache off flipped it the same way [[7]](https://github.com/sgl-project/sglang/issues/46259).
  - The GDN chunk rule across the split was bit-identical, while attention differed by 1–2 bf16 ulp [[7]](https://github.com/sgl-project/sglang/issues/46259).
  - In a separate check, Triton with `--enable-deterministic-inference` gave 0/12 flips with the radix cache active [[7]](https://github.com/sgl-project/sglang/issues/46259).
- **Conflict with §2.2.** The llama.cpp Vulkan result was byte-identical [[5]](https://github.com/ggml-org/llama.cpp/pull/25592); the SGLang FlashInfer result flipped [[7]](https://github.com/sgl-project/sglang/issues/46259). Inference: they need not contradict each other, since the SGLang flip traced to the attention prefill split rather than to the GDN state [[7]](https://github.com/sgl-project/sglang/issues/46259). The evidence here does not settle which backend and prefill-split conditions give byte identity.

### 2.7 State leaks a first-token check misses

- **Slot GDN leak (Ollama-bundled llama-server, HIP, Strix Halo).**
  - A reused slot emitted the previous request's document text verbatim at temperature 0 [[8]](https://github.com/ggml-org/llama.cpp/issues/29092).
  - The leak survived both checkpoint restore and a full re-process from position 0 [[8]](https://github.com/ggml-org/llama.cpp/issues/29092).
- **Stop inside an accepted draft (llama.cpp PR #32771).**
  - Draft tokens the user never saw stay in the slot cache [[9]](https://github.com/ggml-org/llama.cpp/pull/32771).
  - On Qwen3.5-4B MTP this happened for about half of stop words and 3 of 10 chat endings [[9]](https://github.com/ggml-org/llama.cpp/pull/32771).
  - One follow-up request differed from the same request with prompt caching off [[9]](https://github.com/ggml-org/llama.cpp/pull/32771).
  - Recurrent models allow only one partial rollback before the next decode [[9]](https://github.com/ggml-org/llama.cpp/pull/32771).
- **Warm drafter hidden row.** The llama.cpp `pending_h` row survives `seq_rm` between requests and changes seeded drafts, acceptance and samples [[10]](https://github.com/ggml-org/llama.cpp/issues/34210). See §1, "Drafter state that crosses requests", for the measurements and the zero-and-restore control.
- **Incomplete SWA save under `--swa-full` (llama.cpp, between #23981 and #34469).** Restoring a RAM prompt cache after another chat had reused the slot silently changed greedy output, because out-of-window SWA cells were never saved [[46]](https://github.com/ggml-org/llama.cpp/issues/36076). §2.3 gives the measurements.

### 2.8 Discriminating experiments for this section

| Do this | It separates |
|---|---|
| Compare a radix hit against the same prompt chunked at the hit length with the cache off [[7]](https://github.com/sgl-project/sglang/issues/46259) | Prefill-split numerics from a cache-state error |
| Use disjoint-vocabulary documents across sequential requests on one slot [[8]](https://github.com/ggml-org/llama.cpp/issues/29092) | A cross-request recurrent leak, detectable by inspection |
| Use each output word as a stop string and compare cache state with and without a draft [[9]](https://github.com/ggml-org/llama.cpp/pull/32771) | Stale draft tokens left in the cache |
| Send identical seeded requests to a cold server and a warm server [[10]](https://github.com/ggml-org/llama.cpp/issues/34210) | Drafter state carried across requests |
| With `--swa-full`, restore a RAM prompt cache after another chat has reused the slot, and compare greedy replies and first-token logprobs with a cold run [[46]](https://github.com/ggml-org/llama.cpp/issues/36076) | A prompt-cache save/restore path that drops out-of-window SWA cells |
| Compare Δhits/Δqueries and per-request `cached_tokens` against the expected block boundary [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) [[4]](https://github.com/vllm-project/vllm/issues/45238) | Grid misalignment from a true miss |
| Alternate two long conversations and sweep the retention interval (dense, 0, block multiple) while reading `cached_tokens` [[51]](https://github.com/vllm-project/vllm/issues/58303) | Capacity-driven eviction from a lookup bug |

**Avoid these.**

- Trusting a cached-token count or a TTFT drop as proof that recurrent state was restored [[6]](https://github.com/ml-explore/mlx-lm/pull/1254).
- Restoring recurrent state at any position other than the exact save point [[5]](https://github.com/ggml-org/llama.cpp/pull/25592).
- Treating a single temperature-0 byte-identity result as backend-independent [[7]](https://github.com/sgl-project/sglang/issues/46259).

**Open questions the evidence does not settle.**

- Whether llama.cpp PR #25592 is merged.
- Any Metal or GB10 measurement of hybrid checkpoint restore time.

## 3. Forking a common prefix and packing unequal suffixes (o2)

This section covers two ways to reuse work across concurrent requests. One reads a shared prefix once for many suffixes. The other packs unequal prompts into one forward pass.

### 3.1 Shared-prefix attention decomposition (datacenter, indirect)

**Mechanism.**

- **Hydragen.** It computes prefix attention once by batching queries across sequences [[58]](https://arxiv.org/html/2402.05099v2). It recombines with suffix attention through a stored log-sum-exp, which is the FlashAttention blocked-softmax rescaling [[58]](https://arxiv.org/html/2402.05099v2).
- **FlashInfer Cascade.** It runs a multi-query (prefill/append) kernel over the shared prefix and a batch decode kernel over the unique suffixes [[59]](https://flashinfer.ai/2024/02/02/cascade-inference.html). It merges the two (value, log-sum-exp) states with an operator that is associative and commutative, so merge order does not change the result [[59]](https://flashinfer.ai/2024/02/02/cascade-inference.html).
- **DeFT.** It groups each prefix node's KV with all queries that share it, so each KV node is loaded once [[60]](https://arxiv.org/html/2404.00242v4). It splits the flattened tree KV to balance load [[60]](https://arxiv.org/html/2404.00242v4). The extra IO from reloading queries per group is negligible because decode queries are short relative to the KV they share [[60]](https://arxiv.org/html/2404.00242v4).
- **CoDec.** It partitions work with a global view of the whole prefix tree rather than node by node [[61]](https://arxiv.org/html/2505.17694v2).

*Inference:* these descriptions cover attention KV and softmax state only. They give no mechanism for short-convolution, recurrent/SSM state, RoPE positions or output rows. On a Gated DeltaNet hybrid, these methods can therefore only reduce the attention-layer share of a step. The recurrent layers have no shared-prefix read to batch, and each fork needs its own state row (§3.2).

**Measured results (all attention-only, all datacenter GPUs):**

| Method | Result | Conditions |
|---|---|---|
| Hydragen | Going from 1K to 16K prefix tokens costs under 15% throughput; baselines lose over 90% | Large batch; baselines re-read the shared prefix per sequence; CodeLlama-13b; 8×A100-40GB [[58]](https://arxiv.org/html/2402.05099v2) |
| Hydragen | Similar A100 and H100 speedups, attributed to a flash-attn baseline not optimized for Hopper; largest gains on L40S | Microbenchmarks [[58]](https://arxiv.org/html/2402.05099v2) |
| DeFT | 1.33× decode speedup (1.70× attention) for few-shot; up to 2.23× decode (3.59× attention) for speculative-decoding trees | A100 80GB, Llama3-8B; decode latency excludes prefill and framework overhead [[60]](https://arxiv.org/html/2404.00242v4) |
| CoDec | Average 1.9× (up to 3.6×) attention speedup vs FlashDecoding; 3.8× TPOT vs vLLM | Decode stage only; TPOT excludes TTFT [[61]](https://arxiv.org/html/2505.17694v2) |
| CoDec | Lower attention latency than FlashInfer multilevel cascade at every shared ratio | Fixed total context [[61]](https://arxiv.org/html/2505.17694v2) |
| CoDec | Tree workloads: 38.0 → 3.5 ms (unbalanced) and 578 → 22.2 ms (balanced) | Up to 200k context; attention latency [[61]](https://arxiv.org/html/2505.17694v2) |
| PAT | Up to 21.5× over FlashAttention and 11.7× over FlashInfer; average latency reduction 67.8% and 52.1% | A100 80GB, synthetic decode batches; kernel latency, not serving latency [[62]](https://arxiv.org/html/2511.22333v3) |

**Limits of this evidence:**

- Hydragen's "no attention" upper bound still performs the Q/K/V/O projections [[58]](https://arxiv.org/html/2402.05099v2).
- *Inference:* the prefix gain therefore applies only to the attention-score and KV-read share of a step.

### 3.2 Isolating convolution, recurrence and positions in a varlen pack

**vLLM causal_conv1d varlen path.** It packs unequal sequences into one 2D token tensor [[63]](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/mamba/ops/causal_conv1d/). Three inputs isolate each sequence [[63]](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/mamba/ops/causal_conv1d/):

- `query_start_loc` gives each sequence's token range. For example, lengths `[5,1,1,1]` give `[0,5,6,7,8]`.
- `cache_indices` selects the sequence's own `conv_state` slot.
- A per-sequence `has_initial_state` flag decides whether the stored state seeds the convolution.

The signature also takes `pad_slot_id` and `null_block_id` parameters [[63]](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/mamba/ops/causal_conv1d/).

**Origin of the vLLM design.** vLLM PR #8533, merged in September 2024, added this scheme to the Mamba kernels [[64]](https://github.com/vllm-project/vllm/pull/8533). It uses a cumulative `cu_seq_len` that marks each sequence's start and end, plus `cache_indices` [[64]](https://github.com/vllm-project/vllm/pull/8533).

**Forking recurrent state.** SGLang's MambaRadixCache copies the matched Mamba state out of the radix tree on a hit, and forks a checkpoint on insert [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/). vLLM align mode copies the cached state into the request's own slot before the forward pass [[65]](https://github.com/vllm-project/vllm/pull/56196). *Inference:* a fork therefore costs one state copy per child, not zero.

**Not covered by the evidence.** None of these findings describes how attention positions (RoPE) or output rows are isolated in a pack.

**Ownership summary (inference from the mechanisms above):**

| Component | Owner in the pack | What isolates it |
|---|---|---|
| Attention KV | Per request, or shared read-only prefix | Block tables or positions per sequence |
| Short-conv window | Per request | `cache_indices` + `has_initial_state` [[63]](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/mamba/ops/causal_conv1d/) |
| GDN/SSM state | Per request | State slot index (`cache_indices`) [[64]](https://github.com/vllm-project/vllm/pull/8533) |
| Projections and experts | Shared weights | Nothing to isolate, but numerics depend on row count (§3.4) |

### 3.3 Contamination bugs a first-token check misses

**Cross-sequence NaN in packed SSD kernels.**

- In mamba_ssm's Triton SSD kernels, packed varlen batching lets one sequence's non-finite `x` or `B` reach another sequence's output and final state [[66]](https://github.com/state-spaces/mamba/issues/1082).
- The cause is masking by multiplication: `0*inf` and `0*nan` are `nan` [[66]](https://github.com/state-spaces/mamba/issues/1082).
- A lone, unbatched sequence is unaffected [[66]](https://github.com/state-spaces/mamba/issues/1082).
- The reporter says SGLang's adapted copy had the same bug [[66]](https://github.com/state-spaces/mamba/issues/1082).
- The reporter says vLLM's copy is not affected because it splits chunks exactly at sequence boundaries [[66]](https://github.com/state-spaces/mamba/issues/1082).
- *Discriminating experiment:* inject `inf` into one sequence of a pack and check the other sequence's final state.

**Conv state written into the shared prefix block (vLLM).**

- The trigger was a prefill chunk shorter than `width-1` tokens under `mamba_cache_mode="all"` [[65]](https://github.com/vllm-project/vllm/pull/56196).
- That chunk stored its new conv state into the shared prefix block [[65]](https://github.com/vllm-project/vllm/pull/56196).
- It never wrote its own block [[65]](https://github.com/vllm-project/vllm/pull/56196).
- Every later request reusing that prefix then read this sequence's state [[65]](https://github.com/vllm-project/vllm/pull/56196).
- The PR was closed as superseded: vLLM removed `mode="all"`, and Mamba prefix caching now uses align mode only [[65]](https://github.com/vllm-project/vllm/pull/56196).
- Align mode copies the cached state into the request's own slot before the forward pass [[65]](https://github.com/vllm-project/vllm/pull/56196).
- *Inference:* the wrong state is read by later requests that reuse the prefix [[65]](https://github.com/vllm-project/vllm/pull/56196). A check limited to the triggering request's own first token would therefore not see it.

### 3.4 Row-count and split numerics in packed batches

- On a base M5, rows of MLX `quantized_matmul` start to differ from the same row computed alone at M=2 in fp16. The reported cause is that the kernel dispatched for a given M sets the reduction order [[67]](https://github.com/ml-explore/mlx/issues/4819).
- On a GDN hybrid (Qwen3.8-27B BF16, SM120, temperature 0, vLLM nightly), changing `--max-num-seqs` from 1 to 32 with no speculation changed token ids on 21 of 24 prompts [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode).
- In SGLang with FlashInfer on a Qwen3.5-style GDN hybrid, chunking a prompt 1,344 + 61 with the cache off flipped the temperature-0 first token. The cause was 1–2 bf16 ulp in the prefixed-extend attention path; the GDN chunk rule across the split was bit-identical [[7]](https://github.com/sgl-project/sglang/issues/46259).

*Consequence:* "packed ≠ solo" output is not by itself evidence of a leak. Distinguish the two with the §3.3 experiments.

### 3.5 GB10 measurements

**Concurrency (vLLM 0.23.0, Qwen3.6-35B-A3B NVFP4, one DGX Spark, MTP num=1, code workload, 512 output tokens).**

- Per-stream decode was 88.2 tok/s at concurrency 1, 53.3 at 4 and 39.7 at 8 [[15]](https://github.com/yuyuyUuuuuuuuuuuu/dgx-spark-gb10-vllm-qwen3.6-benchmarks/blob/main/reports/MTP_BENCHMARK_FULL.md).
- Server-wide aggregate output throughput was 206.8 tok/s at concurrency 4 and 307.5 at 8 [[15]](https://github.com/yuyuyUuuuuuuuuuuu/dgx-spark-gb10-vllm-qwen3.6-benchmarks/blob/main/reports/MTP_BENCHMARK_FULL.md).
- The benchmark reports the per-stream figure as 1000/median TPOT, with prefill excluded [[15]](https://github.com/yuyuyUuuuuuuuuuuu/dgx-spark-gb10-vllm-qwen3.6-benchmarks/blob/main/reports/MTP_BENCHMARK_FULL.md).

**Worked example: local recipe (derived, not a claim about other engines).**

- Inputs: 105 ms at c=1; 1.49–1.51 s at c=16; ~170-token prompts; serial ingestion; no drafter.
- A fully serial sum would be 16 × 105 ms = 1,680 ms.
- Observed 1.49–1.51 s is 0.89–0.90 of that sum.
- Aggregate ingestion is ≈ 16 × 170 tokens / 1.50 s ≈ 1,813 tok/s.
- Single-stream ingestion is ≈ 170 tokens / 0.105 s ≈ 1,619 tok/s.
- The ratio is about 1.12×.
- *Inference:* the 105 ms figure may include non-prefill time. These ratios bound the gain from serial-ingestion overlap; they do not measure packing.

### 3.6 MoE expert union in packed prefill and verification

**Prefill batches (indirect, RTX 3060 with offloaded experts).**

- An instrumented llama.cpp router on Qwen3.6-35B-A3B Q4_K_M found the union of experts across a pp2048 prefill batch was "essentially all of them (256/256 … on nearly every layer)" [[68]](https://github.com/ggml-org/llama.cpp/issues/25859).
- The same report says that at decode-size batches only a handful of experts are selected per token [[68]](https://github.com/ggml-org/llama.cpp/issues/25859).
- A second reporter (Qwen3-30B-A3B Q4_K_M, one gfx900 card, fixed `-p 2048`) measured ~77 t/s prefill at `-ub 512` against ~156 t/s at `-ub 4096`, confirmed by interleaved ABAB runs [[68]](https://github.com/ggml-org/llama.cpp/issues/25859).

**Verify batches (indirect, Strix Halo unified memory, llama-server, Qwen3.8-Flash-Next UD-Q4_K_XL).**

- The author names the expert union of MoE verify batches (np × (1 + n_max) rows) as a per-step cost that scales with batch, not sequence length [[69]](https://github.com/routhjim/llama.cpp-lab/blob/main/docs/flash-next-concurrency.md).
- At np ≥ 2, each extra MTP depth position widened the verify batch by 4 rows and lost 5–9% per slot [[69]](https://github.com/routhjim/llama.cpp-lab/blob/main/docs/flash-next-concurrency.md).
- Crossing a 16-column matvec limit (verify batch > 16) cost a further ~10% [[69]](https://github.com/routhjim/llama.cpp-lab/blob/main/docs/flash-next-concurrency.md).

**GB10 (NemoChonk-Nano-95B-A7B, modified vLLM).**

- In decode batches of up to 64 tokens, each token may skip up to two of its ten routed experts: the lowest-weighted ones that no other token in the batch uses [[70]](https://github.com/konnosena/nemochonk-gb10-engine).
- The author calls this an approximation; `MOE_PRUNE=0` restores exact top-10 routing [[70]](https://github.com/konnosena/nemochonk-gb10-engine).
- The engine also caps draft length by batch size: 2 tokens at one running request, 1 for 2–12, none from 13 up [[70]](https://github.com/konnosena/nemochonk-gb10-engine).

*Inference:* expert union rewards packing many prompt rows, because a prefill batch already touches nearly every expert. At 2–8 verify rows, each extra row can activate new experts without amortizing them.

### 3.7 Apple Silicon

**Concurrency raises per-request latency; aggregate throughput gains differ by runtime.**

- **mlx-serve, DeepSeek V4.1 Flash, M5 Ultra.** Slowest-request TTFT went 1.65 → 4.7 → 10.74 s at 1/2/4 requests [[14]](https://bohemiansilicon.com/benchmarks/bohemian-silicon-llm-benchmarks.csv).
- Aggregate decode stayed ~114–125 tok/s on that run [[14]](https://bohemiansilicon.com/benchmarks/bohemian-silicon-llm-benchmarks.csv).
- **llama.cpp build 12816 Metal, three MoE models.** p95 TTFT grew with users for all three. For example, Nemotron 3.5 Super went from 1.1 s at 1 user to 17.2 s at 16 [[13]](https://bohemiansilicon.com/blog/mac-studio-m5-ultra-concurrent-users-llm-benchmark/).
- On the same M5 Ultra (one run per level, server restarted per level, ~1,150-token unique prompts, 256 generated tokens), total throughput from 1 to 16 users rose 2.4× for GPT-OSS 120B, 2.3× for GLM-5.3-Flash and 1.9× for Nemotron 3.5 Super [[13]](https://bohemiansilicon.com/blog/mac-studio-m5-ultra-concurrent-users-llm-benchmark/).
- Per-user decode in that run fell from 142.5 to 21.8 tok/s for GPT-OSS 120B, from 56.9 to 6.4 for Nemotron 3.5 Super and from 41.9 to 5.7 for GLM-5.3-Flash [[13]](https://bohemiansilicon.com/blog/mac-studio-m5-ultra-concurrent-users-llm-benchmark/).
- The article says new requests must process their prompt while others are generating, so the wait grows with load [[13]](https://bohemiansilicon.com/blog/mac-studio-m5-ultra-concurrent-users-llm-benchmark/).
- The article attributes the flattening of total throughput to expert union [[13]](https://bohemiansilicon.com/blog/mac-studio-m5-ultra-concurrent-users-llm-benchmark/).

### 3.8 Separating packing gains from early delivery and decode stalls

**Instrument correction on 2×GB10.**

- A "decode share during prefill" figure was corrected from 7.1% to a 1.7% median at an 8192 chunk budget [[16]](https://forums.developer.nvidia.com/t/agent-serving-on-2x-dgx-spark-with-deepseek-v4-flash-0731-kv-cache-scheduling-and-uma-findings/378890).
- The original counted SSE chunks as tokens (2.50 tokens per chunk under speculation) [[16]](https://forums.developer.nvidia.com/t/agent-serving-on-2x-dgx-spark-with-deepseek-v4-flash-0731-kv-cache-scheduling-and-uma-findings/378890).
- It also mixed undisturbed stream output into the prefill window [[16]](https://forums.developer.nvidia.com/t/agent-serving-on-2x-dgx-spark-with-deepseek-v4-flash-0731-kv-cache-scheduling-and-uma-findings/378890).
- The 2048 profile cost 7.7% prefill throughput and cut the p95 output-chunk gap from 6.10 to 1.64 s [[16]](https://forums.developer.nvidia.com/t/agent-serving-on-2x-dgx-spark-with-deepseek-v4-flash-0731-kv-cache-scheduling-and-uma-findings/378890).

**Measurement rules (practitioner heuristics drawn from the sources above):**

| Do this | Avoid this |
|---|---|
| Report slowest-request TTFT with per-request and aggregate decode, as the mlx-serve M5 Ultra series does [[14]](https://bohemiansilicon.com/benchmarks/bohemian-silicon-llm-benchmarks.csv) | Reading aggregate decode alone: in that series it stayed roughly flat at 1–4 requests while slowest-request TTFT rose 6.5× [[14]](https://bohemiansilicon.com/benchmarks/bohemian-silicon-llm-benchmarks.csv) |
| Count tokens from streamed token_ids and cross-check them against usage.completion_tokens. Let each ongoing stream run undisturbed for 25 s before the long prefill is submitted, and use that run as its own baseline. The corrected 2×GB10 measurement does both [[16]](https://forums.developer.nvidia.com/t/agent-serving-on-2x-dgx-spark-with-deepseek-v4-flash-0731-kv-cache-scheduling-and-uma-findings/378890) | Counting SSE chunks as tokens, mixing output from before submission and after prefill into the prefill window, or using a cold reference that includes TTFT. The original 2×GB10 measurement had these faults and reported 7.1% where the corrected median is 1.7% at the 8192 budget [[16]](https://forums.developer.nvidia.com/t/agent-serving-on-2x-dgx-spark-with-deepseek-v4-flash-0731-kv-cache-scheduling-and-uma-findings/378890) |

## 4. Apple Silicon verify-row economics (o3)

On Apple GPUs, the cost of two to eight verify rows seems to depend mainly on which quantized-matmul kernel the runtime picks. That choice varied with quantization type, chip and runtime version [[17]](https://github.com/ml-explore/mlx/issues/3839) [[19]](https://github.com/ggml-org/llama.cpp/pull/29869) [[22]](https://github.com/ggml-org/llama.cpp/pull/34845) [[71]](https://github.com/ggml-org/llama.cpp/pull/32825). This reading is inference from the measurements below. In one ANE-split verifier, wider verify passes were cheap in the FFN and expensive in the DeltaNet mixers [[72]](https://huggingface.co/blog/anemll/tree-speculative-decoding-apple-m6). That result is indirect evidence for GPU-only Metal. Some Apple setups found speculation slower than plain decoding end to end [[23]](https://arxiv.org/pdf/2610.31479) [[19]](https://github.com/ggml-org/llama.cpp/pull/29869).

### 4.1 Quantized matmul: where extra rows stop being free

**MLX (`mx.quantized_matmul`, affine 4-bit, group size 64)**

- **MLX 0.32.0, M4 Pro (pre-NAX), bf16 activations.** Small-M cost still grew with M.
  - On a 4096×24576 gate+up shape, cost relative to m=1 was 1.03× at m=2, 1.47× at m=4, 2.07× at m=6 and 2.69× at m=8 [[17]](https://github.com/ml-explore/mlx/issues/3839).
  - The same shape in 0.31.2 cost 1.89× at m=4 and 3.44× at m=8 [[17]](https://github.com/ml-explore/mlx/issues/3839). Derived from these figures: 0.32.0 (qmv_wide) cuts the excess over m=1 from 0.89 to 0.47 at m=4, about 47% recovered, and from 2.44 to 1.69 at m=8, about 31% recovered.
  - A 4096×6144 shape was non-monotonic: 1.48× at m=3, 1.14× at m=4 and 1.73× at m=8 [[17]](https://github.com/ml-explore/mlx/issues/3839).
  - The reporter's prototype multi-row qmv staged R rows in registers. It was correct but slower, because register pressure reduced occupancy [[17]](https://github.com/ml-explore/mlx/issues/3839).
  - A separate attempt processed M rows in one threadgroup to share weight loads. It was also slower than stock, because serializing threadgroups that otherwise run in parallel lost more than it gained [[17]](https://github.com/ml-explore/mlx/issues/3839) [[73]](https://github.com/ml-explore/mlx/issues/3553).
  - This growth curve comes from a single report on one M4 Pro, so treat it as one measurement.
- **M4 Pro, fp16 activations (May 2026 MLX).** Large asymmetric MLP shapes show a step at M=3. The measurements [[73]](https://github.com/ml-explore/mlx/issues/3553):
  - 5120→13824: 1.28× at M=3 relative to M=1.
  - 13824→5120: 1.37× at M=3.
  - Square 5120→5120: 0.89×.
- **Whole-model Qwen3.6-27B 4-bit, same report (forward pass after a 512-token prefill).** The forward took 68.0 ms at M=1, 69.3 ms at M=2, 93.8 ms at M=3 and 179.3 ms at M=6 [[73]](https://github.com/ml-explore/mlx/issues/3553). From M=3 the cost grows by about 28 ms per extra row [[73]](https://github.com/ml-explore/mlx/issues/3553).
- **Other pre-NAX generations.**
  - **M3 Max (0.32.0.dev).** The ramp is smooth rather than a cliff: M=3/M=1 is 1.21× for the 5120→13824 MLP up shape [[73]](https://github.com/ml-explore/mlx/issues/3553).
  - **M3 Max, mxfp4.** At group size 32, mxfp4 scales worse than affine 4-bit at M=3 (1.26× vs 1.20× for MLP up) [[73]](https://github.com/ml-explore/mlx/issues/3553).
  - **M1 Pro (0.31.2).** The M=3 step is there too, with p50 M=3/M=1 at 1.32×–1.69× on 5120→5120 across group sizes and bit widths [[73]](https://github.com/ml-explore/mlx/issues/3553).
- **M3 Pro, Qwen3.8-27B Q4_K_M (single-developer repo, versions not pinned).** In MLX, full-pass time is flat for 1–4 tokens, then rises to 1.2× at 5 tokens, 1.5× at 6 and 1.9× at 8 [[74]](https://github.com/ishaanzee/specdec).
  - The stated cause: MLX splits 2–12 rows into tiles of at most 5, and each tile re-reads and re-dequantizes all the weights [[74]](https://github.com/ishaanzee/specdec).
  - A dequantize-once 8×8-tile kernel cut 5–8-token passes to 129–131 ms, from 145–219 ms [[74]](https://github.com/ishaanzee/specdec).
- **MLX 0.32.4, M5 Pro, Qwen3-8B-4bit.** Cost did not rise smoothly. Target verification jumped from 23.7 ms at 5 rows to 32.5 ms at 6 rows [[18]](https://github.com/vllm-project/vllm-metal/issues/1507).
  - The same 5→6 jump appeared without speculation, in vllm-metal (26.9 → 34.0 ms) and in plain mlx_lm (23.8 → 30.8 ms) [[18]](https://github.com/vllm-project/vllm-metal/issues/1507).
  - Quantized linears and their norms accounted for 33.6 ms of the 39.6 ms increase from 1 to 12 rows [[18]](https://github.com/vllm-project/vllm-metal/issues/1507).
  - On a synthetic layer stack, 4-bit weights went from 16.8 to 62.8 ms by 12 rows. Dense BF16 stayed at 55–59 ms from 1 to 32 rows [[18]](https://github.com/vllm-project/vllm-metal/issues/1507).
  - *Inference:* the evidence does not settle whether this M5 Pro jump has the same tiling cause as the M3 Pro report, because no source connects the two.

**MLX on NAX GPUs (M5 family)**

- **M5 Pro.** For M=1–4 the author says qmv is the better path. The qmv/qmm crossover on 4096-class shapes is at about M=6–8 [[75]](https://github.com/ml-explore/mlx/issues/4720).
- **M5 Max, 30B-decoder-shaped 4-bit stack.** Whole-step cost relative to M=1 is 1.0–1.2× through M=4 [[76]](https://github.com/ml-explore/mlx/issues/4198). On these shapes qmv/qmv_wide covers M≤12 [[76]](https://github.com/ml-explore/mlx/issues/4198).
- **M5 Max, 70B dense llama-arch, 4-bit, warm 400-token KV.** Whole-model forward cost relative to M=1 is 1.11× at M=3, 1.42× at M=5 and 2.20× at M=8 [[77]](https://github.com/ml-explore/mlx/pull/3791).
- **Where M=8 sits.**
  - At K=5120, N=13824 the qmv batch limit is 13, so M=8 runs on qmv rather than qmm [[78]](https://github.com/ml-explore/mlx/pull/4171).
  - A 32-row `qmm_t_nax` block therefore left M=8 flat (0.97–1.01×) while speeding up M=14–32 by 1.32–1.60× [[78]](https://github.com/ml-explore/mlx/pull/4171).
  - A split-K NAX route plus a 16-row schedule (PR #4682) makes NAX qmm competitive from M=8 up. Its M=8 control on 4096×14336 kept qmv_wide and showed no gain (1.003×), and dispatch is unchanged for M<8 [[79]](https://github.com/ml-explore/mlx/pull/4682).
  - *Inference:* on the M5 Max shapes measured here (K=5120 × N=13824, 4096×14336, and the 30B-decoder stack), 2–8 verify rows run on qmv-family kernels, not on NAX [[78]](https://github.com/ml-explore/mlx/pull/4171) [[79]](https://github.com/ml-explore/mlx/pull/4682) [[76]](https://github.com/ml-explore/mlx/issues/4198). This does not hold for every shape and chip. On M5 Pro 4096-class shapes the author puts the qmv/qmm crossover at about M=6–8 [[75]](https://github.com/ml-explore/mlx/issues/4720), so qmm may be the faster path at 6–8 rows on some shapes. The evidence does not say which kernel the default dispatch picks there.
- **Vocab projection (q4), M5 Max, MLX 0.32.0.** Per-token verify cost has three regimes [[77]](https://github.com/ml-explore/mlx/pull/3791):
  - About 807 µs per token at B=1.
  - A flat plateau of about 196 µs per token at B=5–14.
  - A further drop at B=16.

**llama.cpp Metal**

- **`kernel_mul_mv_ext` (2 ≤ ne11 ≤ 8, Q4_0/Q8_0 etc.).** This kernel re-reads the full activation columns once per weight row, so its cost grows linearly with rows.
  - On Q8_0 4096×14336 it took 53.1 µs at n=1, 108.8 µs at n=2 and 403.9 µs at n=8 [[80]](https://github.com/ggml-org/llama.cpp/pull/29110).
  - On an M3 Ultra, raising the draft depth from 1 to 2 made decode slower: 34.2 → 32.5 t/s on Qwen3.8-27B Q8_0 [[80]](https://github.com/ggml-org/llama.cpp/pull/29110).
  - These kernel timings and the end-to-end regression come from a single PR author on one M3 Ultra.
- **M4 Pro (b9859), q4_0 4096×14336.** The default dispatch gives no weight-read amortization: per-token cost stays about flat from bs=1 to bs=8 [[24]](https://github.com/ggml-org/llama.cpp/issues/25250).
  - Measured: 137.6 µs at bs=1 and 1022.8 µs at bs=8 (7.43×) [[24]](https://github.com/ggml-org/llama.cpp/issues/25250).
  - End to end, Gemma-4-26B-A4B with MTP at n=8 ran at 39 tok/s, against 74 tok/s for the best setting [[24]](https://github.com/ggml-org/llama.cpp/issues/25250).
- **M3 Pro, Qwen3.8-27B Q4_K_M.** A full pass took 149, 207, 298, 416 and 573 ms for 1, 3, 4, 5 and 8 tokens [[74]](https://github.com/ishaanzee/specdec).
- **Multi-column mat-vec (PR #29110, closed as superseded), M3 Ultra, Qwen3.8-27B Q8_0.** Model-level ms/step went from 199.5 to 123.7 at B=8 [[80]](https://github.com/ggml-org/llama.cpp/pull/29110).
- **Few-row MMA kernels (PR #29869, merged), M3 Ultra, Qwen3.8-27B.**
  - `llama-batched-bench` TG throughput went from 38.6 to 119.7 t/s at B=8 [[19]](https://github.com/ggml-org/llama.cpp/pull/29869).
  - With a DFlash2 Q8_0 drafter, code at T=0 went from 30.2 t/s, which was slower than serial 32.1 t/s, to 110.0 t/s [[19]](https://github.com/ggml-org/llama.cpp/pull/29869).
  - Prose at T=0 went from 16.8 to 62.6 t/s [[19]](https://github.com/ggml-org/llama.cpp/pull/29869).
- **Per-type thresholds.** The row thresholds were derived on an M3 Ultra [[19]](https://github.com/ggml-org/llama.cpp/pull/29869):

  | Type | Rows at or above which MMA runs |
  |---|---|
  | F32 | 6 |
  | F16, Q4_K, Q5_0, Q5_1 | 3 |
  | Other types | 2 |

  Below the threshold the mat-vec kernels run [[19]](https://github.com/ggml-org/llama.cpp/pull/29869).
- **The 2-row case.** Once the MMA kernels cover ne11 3..16, the small-batch mat-vec kernels are reachable only at exactly 2 rows [[71]](https://github.com/ggml-org/llama.cpp/pull/32825).
  - At 2 rows they are 17–59% slower than the generic mat-vec on both an M2 Ultra and an M5 Max [[71]](https://github.com/ggml-org/llama.cpp/pull/32825).
  - On an M5 Pro, `mul_mv_ext` was 16–30% slower than the plain mat-vec at 2 rows for NVFP4. It won only at 490 MB matrices [[71]](https://github.com/ggml-org/llama.cpp/pull/32825).

**Pre-NAX vs NAX routing in llama.cpp**

| Chip | Measured result | Consequence |
|---|---|---|
| M1–M4 (no tensor API) | Few-row MMA kernels serve 2..16 rows above per-type thresholds [[19]](https://github.com/ggml-org/llama.cpp/pull/29869) | Thresholds are M3 Ultra-derived [[19]](https://github.com/ggml-org/llama.cpp/pull/29869) |
| M5-class (tensor API) | The `has_tensor` gate was dropped, so the same few-row MMA kernels also run on M5 [[19]](https://github.com/ggml-org/llama.cpp/pull/29869) | 2–8 verify rows do not use the NAX tensor path [[19]](https://github.com/ggml-org/llama.cpp/pull/29869) |
| M5 Max | By default N ≤ 16 stays on `mul_mv_mma`, and the tensor path, entered only above that, falls off a cliff [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035) | Open PR #35281 adds a Q4_K 4×16 tensor kernel for N 9..64 (M ≥ 4096 required at N ≤ 16), with +16.0% at pp12 and +15.9% at pp16. Open PR #36035 is gated at N > 16 and does not touch 2–8 rows [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035) |
| Base M5 (10-core) | MMA kernels beat `mul_mm_tensor` up to 32 rows; a cap of 32 gives +9.7% to +21.3% at pp17–32 across Q4_K_M, Q8_0 and Q4_0 [[22]](https://github.com/ggml-org/llama.cpp/pull/34845) | The same cap of 32 makes a base M1 17–21% slower, so the table is keyed by device [[22]](https://github.com/ggml-org/llama.cpp/pull/34845) |
| M5 Pro | Tensor-path NRB=128 tile pads columns at 17–32 rows; narrower tiles cut per-op time 33–53% there [[81]](https://github.com/ggml-org/llama.cpp/pull/34868) | The penalty starts exactly at n=17 [[81]](https://github.com/ggml-org/llama.cpp/pull/34868) |

- **Conflict over the 17–32 band.** The base-M5 result extends the MMA cap to 32 [[22]](https://github.com/ggml-org/llama.cpp/pull/34845). PR #35281 on the M5 Max instead keeps that band on the tensor path, using a new Q4_K kernel [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035).
  - On the base M5, the MMA kernels beat the stock `mul_mm_tensor` up to 32 rows [[22]](https://github.com/ggml-org/llama.cpp/pull/34845). On the M5 Max, PR #35281's dedicated Q4_K tensor kernel beats `mul_mv_mma` at pp12 and pp16 on projections with M ≥ 4096 [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035).
  - For 17–32 rows the two results name opposite winners. They come from different devices (base M5 vs M5 Max), cover different quantization types (all types vs Q4_K only) and use different mechanisms (a wider MMA cap vs a new tensor kernel), so they are not directly comparable [[22]](https://github.com/ggml-org/llama.cpp/pull/34845) [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035).
  - Both are llama-bench prefill results at ubatch = pp, not decode verify steps [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035).
- **Outlier.** A self-published study claims that Metal verifies k+1 tokens in about the same time as one. Its acceptance and throughput figures do not reconcile, and the direct per-step timings above contradict it, so treat it as unreliable [[82]](https://atomgradient.github.io/apple-silicon-llm-inference/paper.pdf).

**Discriminating experiment.** Sweep rows from 1 to 16 with no speculation, at op level and step level.

- If a step jump between two row counts also appears without speculation and sits in the quantized linears, the drafter is not the cause [[18]](https://github.com/vllm-project/vllm-metal/issues/1507).
- A jump at a tile boundary suggests the weights are re-read once per tile [[74]](https://github.com/ishaanzee/specdec). A large rise at 2 rows suggests the small-batch mat-vec path [[71]](https://github.com/ggml-org/llama.cpp/pull/32825).
- Repeat the sweep after a runtime bump before changing the drafter. The same shape cost 3.44× at m=8 in MLX 0.31.2 and 2.69× in 0.32.0 [[17]](https://github.com/ml-explore/mlx/issues/3839).
- Check outputs on the alternate path as well as speed. Row-count-dependent kernel choice in llama.cpp on M5 changed perplexity only at the fp32-reordering level [[22]](https://github.com/ggml-org/llama.cpp/pull/34845). MLX rows differ from the solo-computed row from M=2 [[67]](https://github.com/ml-explore/mlx/issues/4819). (The numerics risks of path switches belong to §5.)

### 4.2 Attention length: when shared KV reads matter

- **Attention was not the cause of the M5 Pro row-cost jump.** The jump was in the quantized linear layers, not in attention, and disabling GQA decode did not change the curve [[18]](https://github.com/vllm-project/vllm-metal/issues/1507).
- **Context-length dependence appeared in one split ANE+GPU verifier (ANEMLL Forge M6, Qwen3.8-27B, INT8 KV).** This is indirect evidence for GPU-only Metal [[72]](https://huggingface.co/blog/anemll/tree-speculative-decoding-apple-m6).
  - Relative to an 8-row chain, 16 rows cost +8.9% at 8K context, +18% at 32K and +28% at 64K [[72]](https://huggingface.co/blog/anemll/tree-speculative-decoding-apple-m6).
- **Gap in the evidence.** The evidence here contains no GPU-only Metal measurement of how shared KV reads across verify rows scale with attention length.
- **Inference.** On a GDN hybrid only the full-attention layers carry this cost, so any attention-length effect should be diluted end to end. No hybrid-specific Apple measurement of this is in the evidence.

### 4.3 Recurrent and short-conv layers

- **ANEMLL Forge M6 split ANE+GPU target, Qwen3.8-27B with INT8 KV, measured relative to an 8-row chain [[72]](https://huggingface.co/blog/anemll/tree-speculative-decoding-apple-m6).** *Inference:* the target is split across the Neural Engine and the GPU, so these figures are only indirect evidence for GPU-only Metal.
  - FFN cost was nearly free: +2% at 16 rows and +4% at 32 rows [[72]](https://huggingface.co/blog/anemll/tree-speculative-decoding-apple-m6).
  - Three DeltaNet mixers added +27% at 16 rows and +130% at 32 rows [[72]](https://huggingface.co/blog/anemll/tree-speculative-decoding-apple-m6).
  - At 32K, the measured group cost rose 5.0% from row 14 to row 15, then 0.1% from row 15 to row 16 [[72]](https://huggingface.co/blog/anemll/tree-speculative-decoding-apple-m6).
- **Gap in the evidence.** No GPU-only Metal measurement of gated-delta or short-conv verify-row cost is in the evidence.
- **Ownership caution (inference).** Do not credit GDN layers with free rows on the strength of the FFN result. Time the recurrent mixers separately at each row count.

### 4.4 Expert union

- No finding here measures verify-row cost against routed-expert union on Apple GPUs.
- An M5 Ultra llama.cpp concurrency article attributes the flattening of total throughput to MoE expert union [[13]](https://bohemiansilicon.com/blog/mac-studio-m5-ultra-concurrent-users-llm-benchmark/). That is a concurrent-request result, not a verify-row measurement.
- Indirect evidence comes from Strix Halo (unified memory, Vulkan, not Apple) [[69]](https://github.com/routhjim/llama.cpp-lab/blob/main/docs/flash-next-concurrency.md):
  - The author names the expert union of MoE verify batches as a per-step cost that scales with batch size.
  - Widening the verify batch by 4 rows per extra MTP depth lost 5–9% per slot.
- A positive MoE data point exists on Apple. On an M5 Max with Qwen3.6-35B-A3B 4-bit and 3 MTP drafts, a row-exact verify ran 2.02× faster than mlx-lm end to end [[30]](https://github.com/ml-explore/mlx-lm/issues/1470). *Inference:* none of the figures reported with it separates expert-union cost from the rest of the verify cost.
- Treat the expert-union effect on Apple verify rows as unmeasured in this evidence.

### 4.5 Commit, drafting and fixed overhead

- **Commit.** No finding here isolates commit cost on Apple GPUs. The only commit figure is the local recipe's 1.41 ms (§4.7).
- **Drafting can outweigh acceptance.** The MacPaw M3 Ultra result in §4.6 shows high acceptance with a large throughput loss.
- **Row-exact verify.** On an M5 Max, row-exact verify cost 7.3% per verify step [[30]](https://github.com/ml-explore/mlx-lm/issues/1470).

### 4.6 Negative and concurrency-dependent results

| Setting | Result |
|---|---|
| MacPaw study, 4-bit Qwen3-4B, single-request MLX | On an M3 Ultra, DFlash cut decode from 156.7 to 60.0 tok/s and DDTree reached 61.4 tok/s, despite accepting 2.57 and 3.45 draft tokens [[23]](https://arxiv.org/pdf/2610.31479). No method improved end-to-end throughput on M2 Pro or M3 Ultra [[23]](https://arxiv.org/pdf/2610.31479). |
| M4 Pro, llama.cpp, Gemma-4-26B-A4B, MTP | n=8 ran at 39 tok/s vs 74 tok/s for the best setting [[24]](https://github.com/ggml-org/llama.cpp/issues/25250). |
| M3 Ultra, llama.cpp master before few-row MMA | DFlash2 speculation on code at T=0 ran at 30.2 tok/s vs 32.1 tok/s serial [[19]](https://github.com/ggml-org/llama.cpp/pull/29869). |
| M5 Max, MLX, Qwen3.6-35B-A3B 4-bit, 3 MTP drafts | 2.02× over mlx-lm with identical tokens under row-exact verify [[30]](https://github.com/ml-explore/mlx-lm/issues/1470). |

### 4.7 Worked example (derived from the local recipe, not a published measurement)

Base M4, Qwen4: one target step took 24.86 ms, an 8-row verify took 75.99 ms and commit took 1.41 ms. Drafting time per cycle, *D*, is excluded.

- **Cost per row.** The 8-row verify costs 75.99 / 24.86 = **3.06 target steps**.
  - Each of the 7 extra rows adds (75.99 − 24.86) / 7 = **7.30 ms**, which is about 29% of a step.
  - Rows are therefore partly, but far from fully, shared.
- **Break-even.** Speculation pays only if tokens emitted per cycle τ satisfies τ > (75.99 + 1.41 + *D*) / 24.86 ms = (77.40 + *D*) / 24.86.
  - At *D* = 0 this requires **τ > 3.11 tokens per cycle**.
  - Illustration with an assumed *D* = 5 ms per cycle: τ > 3.31.
- **Achieved cost.** Cost per emitted token is (77.40 + *D*) / τ ms. At τ = 4 and *D* = 0 it is 19.35 ms, against 24.86 ms for ordinary decode.
- **What to test next (inference).** The 3.06× ratio sits between "flat" and "linear". Before tuning the drafter, run the row sweep from §4.1 to see whether one layer class or a kernel-path threshold accounts for the slope.

## 5. Exact sampling, filtering and rejection (o4)

This section separates three properties that are often merged under the word "lossless". Each one fails in its own way, and each needs its own test. The three-way split is this guide's framing. Each failure listed in the table has its own source.

| Property | What it guarantees | What has broken it in the evidence |
|---|---|---|
| Distribution-lossless | The emitted token follows the target's filtered distribution (framing) | The verifier compared against an unfiltered target distribution [[25]](https://github.com/vllm-project/vllm/pull/10198) [[26]](https://github.com/vllm-project/vllm/issues/42744) [[27]](https://github.com/vllm-project/vllm/pull/67061) |
| Seed-reproducible | The same seed gives the same tokens with speculation on or off, and with any batchmates | Verify rows draw from the shared key stream [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py); noise depends on batchmates' filters [[28]](https://github.com/sgl-project/sglang/pull/35697); filtered seeded draws depend on batch size [[29]](https://github.com/vllm-project/vllm/issues/70917) |
| Bit-exact greedy | Speculative greedy equals sequential greedy | Batched-versus-sequential reduction order [[30]](https://github.com/ml-explore/mlx-lm/issues/1470); the multi-row verify pass flipping a near-tie [[12]](https://github.com/ggml-org/llama.cpp/issues/31472) |

### 5.1 Lossless is not seed-reproducible

- Stock mlx-lm speculation samples num_draft_tokens + 1 verify rows per step from the shared MLX key stream. The draft model's own sampling draws from the same stream. This replaces one draw per emitted token [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py).
  - Inference: at a fixed seed, the stream position therefore depends on whether speculation runs and on how many drafts it proposes.
- mlx-lm PR #990 (open) draws its acceptance coin as `mx.random.uniform()` from the global MLX key stream, "consistent with mx.random.seed()" [[84]](https://github.com/ml-explore/mlx-lm/pull/990).
  - Inference: tying the coin to the seed does not stop it from consuming extra draws from the stream that ordinary decode uses.
- None of the evidence here measures a coupled verifier, meaning one whose emitted token does not depend on the draft.

### 5.2 The verifier must use the filtered target distribution

**State ownership.** The filtered and penalized target distribution belongs to the request's sampling parameters.

**Failure a first-token check misses.** In vLLM Model Runner V1, only the bonus token went through the regular sampler, so only the bonus token honoured min_p and logit_bias. Verified target tokens skipped them [[26]](https://github.com/vllm-project/vllm/issues/42744) [[27]](https://github.com/vllm-project/vllm/pull/67061).

**Evidence of the failure:**

- **vLLM v0 (PR #10198).** Drafts were filtered by top_p, while target probabilities used temperature 1.0 and top_p 1.0 [[25]](https://github.com/vllm-project/vllm/pull/10198).
  - The PR author applied the same sampling parameters to both distributions [[25]](https://github.com/vllm-project/vllm/pull/10198).
  - At K=1, acceptance rose from 65.1% to 81.9% after the fix [[25]](https://github.com/vllm-project/vllm/pull/10198).
  - The PR's before-fix table has the columns K, acceptance rate and system efficiency. Its rows are K=1: 65.1 / 82.5, K=2: 63.3 / 68.3 and K=3: 62.4 / 57.4. So 82.5, 68.3 and 57.4 are system-efficiency figures [[25]](https://github.com/vllm-project/vllm/pull/10198).
  - The PR's after-fix table gives acceptance rates of 80.5 at K=2 and 80.2 at K=3, with system efficiency of 82.3 and 75.4 [[25]](https://github.com/vllm-project/vllm/pull/10198).
  - The setting was llama3-70B with a llama3-8B draft on 4×A100, at T=0.6, top_p=0.9 and batch 1. It is a single configuration run by the PR author [[25]](https://github.com/vllm-project/vllm/pull/10198).
- **vLLM Model Runner V1.** min_p and logit_bias were silently not applied to verified target tokens. Only the bonus token honoured them [[26]](https://github.com/vllm-project/vllm/issues/42744) [[27]](https://github.com/vllm-project/vllm/pull/67061).
  - A request validator returned HTTP 400 for these parameters, which hid the gap [[26]](https://github.com/vllm-project/vllm/issues/42744) [[27]](https://github.com/vllm-project/vllm/pull/67061).
- **vLLM Model Runner V2.** Before `rejection_sample`, the target logits pass through the same pipeline as non-speculative sampling: "logit bias, penalties, bad words, temperature, min_p, then top-k/top-p" [[27]](https://github.com/vllm-project/vllm/pull/67061).
  - PR #67061 removed the validator on main on 13 Nov 2026 [[27]](https://github.com/vllm-project/vllm/pull/67061).
  - The PR warns that releases still shipping V1 (v0.33.x and earlier, or `VLLM_USE_V2_MODEL_RUNNER=0`) silently drop both parameters [[27]](https://github.com/vllm-project/vllm/pull/67061).
- **The V1 and V2 accounts do not contradict each other.** They describe different model runners, separated by PR #63373, which removed V1 [[27]](https://github.com/vllm-project/vllm/pull/67061) [[85]](https://github.com/vllm-project/vllm/pull/42802).
- **End-to-end check on V2.** This ran on one A100, so it is indirect evidence for unified memory [[27]](https://github.com/vllm-project/vllm/pull/67061).
  - With min_p=0.3 at T=1, 0/3072 tokens fell below the threshold under ngram, EAGLE3 and spec-off [[27]](https://github.com/vllm-project/vllm/pull/67061).
  - The same requests without min_p put 474–891 of 1,536 tokens below the threshold [[27]](https://github.com/vllm-project/vllm/pull/67061).
  - Skipping `apply_min_p` in the sampler made the test fail, with 68 tokens below the threshold [[27]](https://github.com/vllm-project/vllm/pull/67061).
- **GB10.** On a single GB10 running Qwen3-Coder-Next NVFP4 with vLLM 0.20.0, spec-on without min_p gave a "high malformed rate (repetition)" on a 10-prompt probe [[85]](https://github.com/vllm-project/vllm/pull/42802) [[26]](https://github.com/vllm-project/vllm/issues/42744).
  - With the patch, spec-on gave 0 malformed responses [[85]](https://github.com/vllm-project/vllm/pull/42802) [[26]](https://github.com/vllm-project/vllm/issues/42744).
  - Long-prompt throughput went from 34 tok/s (spec off) to 105 tok/s (spec on with the patch) [[85]](https://github.com/vllm-project/vllm/pull/42802) [[26]](https://github.com/vllm-project/vllm/issues/42744).
  - A 2×GB10 DeepSeek-V4-Flash report is labelled as correctness evidence only, not a controlled performance claim [[85]](https://github.com/vllm-project/vllm/pull/42802) [[26]](https://github.com/vllm-project/vllm/issues/42744).
- **MLX.** Stock mlx-lm speculation accepts a draft only if it equals the target sample [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py).
  - The full sampler, including top_k, top_p and min_p, runs on every verify row [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py).
  - So filtering is consistent between the target and the accepted set. RNG consumption is the remaining problem (§5.3) [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py).
- **mlx-lm PR #990 (open).** It computes the accept probability from the "filtered+scaled distribution so it matches the distribution the token was drawn from" [[84]](https://github.com/ml-explore/mlx-lm/pull/990).
  - It replaces the `sampler=` callable with explicit parameters so that the accept rule can see them [[84]](https://github.com/ml-explore/mlx-lm/pull/990).
  - Its residual sample over the 151K Qwen3.5 vocabulary costs 580 µs per call on Apple Silicon [[84]](https://github.com/ml-explore/mlx-lm/pull/990).

**Discriminating experiment.** Send min_p and logit_bias requests in the same batches as otherwise identical requests that lack them. Count the emitted tokens that fall below the min_p threshold. PR #67061's end-to-end check took this form [[27]](https://github.com/vllm-project/vllm/pull/67061). Inference: the same count can be extended to penalty requests.

### 5.3 Seeds and RNG streams

**State ownership.** The RNG position must belong to the request and to the absolute output position. It must not belong to the batch, the draft length or the uncached suffix.

**How engines consume randomness:**

| Engine / path | How randomness is consumed | Consequence |
|---|---|---|
| vLLM MRV2 | Gumbel noise is a function of (seed, position, token) via Murmur3 [[29]](https://github.com/vllm-project/vllm/issues/70917) | Batch position never enters [[29]](https://github.com/vllm-project/vllm/issues/70917) |
| FlashSampling | Counter-based RNG (e.g. Philox) indexed by logical output position (b, i); uniforms mapped into the open interval (0, 1) [[31]](https://arxiv.org/pdf/2603.15854) | Draws are a pure function of key and counter [[31]](https://arxiv.org/pdf/2603.15854) |
| mlx-lm stock spec | Samples num_draft + 1 verify rows per step from the shared MLX key stream; the draft also draws from it [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py) | Not one draw per emitted token [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py) |

**Bugs and fixes:**

- **MRV2 filtered draws remain batch-dependent.** The Triton top-p path changes algorithm above 64 rows [[29]](https://github.com/vllm-project/vllm/issues/70917).
  - Masks differ from batch 1 in 6/256 rows at batch 16–64, and in 190–250/256 rows at batch 65–256 [[29]](https://github.com/vllm-project/vllm/issues/70917).
  - At batch 200, 1/100 seeded requests flipped even in global batch-invariant mode. The fix is PR #62370, still open [[29]](https://github.com/vllm-project/vllm/issues/70917).
- **SGLang noise convention (PR #35697, open).** Seeded noise hashed token ids on the simple path but ranks on the filtered path [[28]](https://github.com/sgl-project/sglang/pull/35697).
  - The filter decision is a batch-level `any()`, so one greedy or top-k batchmate moved every row into rank space [[28]](https://github.com/sgl-project/sglang/pull/35697).
  - The author notes that tests with homogeneous batch sizes cannot catch this, and that mixed sampling parameters are required [[28]](https://github.com/sgl-project/sglang/pull/35697).
  - The author states that the MLX backend already enforces vocab-id noise [[28]](https://github.com/sgl-project/sglang/pull/35697).
  - The fix changes seeded+filter outputs relative to earlier versions. Replays of old seeded+filter rollouts will not bit-match [[28]](https://github.com/sgl-project/sglang/pull/35697).

**Discriminating experiment.**
1. Run a seeded request alone.
2. Run it again in a batch with mixed sampling parameters that includes one greedy (temperature 0, i.e. top_k=1) batchmate [[28]](https://github.com/sgl-project/sglang/pull/35697). Compare the token ids. Inference: a changed id shows that the draw depends on batchmates.
3. For filtered seeded requests, test batch sizes on both sides of 64 rows, because the Triton top-p path switches algorithm above 64 rows [[29]](https://github.com/vllm-project/vllm/issues/70917). Choosing these sizes is inference.

### 5.4 Tie rules and precision

- **Qrita.** It keeps the first occurrence of duplicate logits, matching a stable sort-based top-k/top-p [[86]](https://arxiv.org/html/2602.01518v4).
  - On vLLM's sampler tests, it matched the PyTorch sort-based reference 100%, including identical logits, near-identical logits and −inf masks [[86]](https://arxiv.org/html/2602.01518v4).
  - It names Radix Top-k/Top-p and RadiK as inefficient or non-deterministic with duplicates [[86]](https://arxiv.org/html/2602.01518v4).
  - It warns that its results may differ from PyTorch's default sort, which is unstable [[86]](https://arxiv.org/html/2602.01518v4).
  - It also notes that softmax before and after sorting can differ because of floating-point non-associativity [[86]](https://arxiv.org/html/2602.01518v4).
- **FlashSampling.** It computes GEMM accumulation, perturbed scores and Gumbel noise in FP32, even when inputs are FP16 or BF16 [[31]](https://arxiv.org/pdf/2603.15854).
  - It maps uniforms into the open interval (0, 1) to avoid infinities in the Gumbel transform [[31]](https://arxiv.org/pdf/2603.15854).

### 5.5 Greedy divergence comes from verify numerics, not the accept rule

**What a first-token check misses.** Divergence appears tens of tokens in, at a near-tie, even with 100% acceptance.

- **MLX (comment on mlx-lm issue #1470, M5 Max).** A commenter compared greedy speculative answers from MTP drafting with plain sequential decoding [[30]](https://github.com/ml-explore/mlx-lm/issues/1470).
  - Multi-row verify kernels changed 48/100 greedy answers [[30]](https://github.com/ml-explore/mlx-lm/issues/1470).
  - Computing every verify row with the one-row `qmv_fast` arithmetic changed 0/100, at 7.3% extra per verify step [[30]](https://github.com/ml-explore/mlx-lm/issues/1470).
  - The cause is a bf16 exact tie flipped by batched-versus-sequential reduction order [[30]](https://github.com/ml-explore/mlx-lm/issues/1470).
- **llama.cpp #31472.** The issue reports the divergence on Qwen3.5-class MoE/GDN targets and describes it as backend-independent [[12]](https://github.com/ggml-org/llama.cpp/issues/31472).
  - Inference: Apple Silicon and GB10 are not among the reported setups, so this is indirect evidence for unified memory.
  - At 184/184 accepted drafts with zero rejects, output still differed [[12]](https://github.com/ggml-org/llama.cpp/issues/31472).
  - The first flip was a 0.48-logit near-tie that the multi-row verify pass reversed [[12]](https://github.com/ggml-org/llama.cpp/issues/31472).
  - Autoregressive runs stayed token-identical to each other across ubatch shapes [[12]](https://github.com/ggml-org/llama.cpp/issues/31472).
- **SGLang on a GDN hybrid.** The patches target Qwen3.8-27B on SGLang on an SM120 card [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode). Inference: SM120 is not GB10 (sm_121), so this is indirect evidence for GB10.
  - Two verify changes applied together gave bit-exact ids and logprobs on 24/24 prompts [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode).
  - One of them runs the GDN recurrence through the decode kernel, which rounds beta to bf16 where the old verify kernel kept it in fp32 [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode).
  - Exactness held with forced rejects and with 8 requests in flight [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode).

### 5.6 Non-exact acceptance and exactness conditions

- **Matching verification (stock mlx-lm).** A draft token is kept only if it equals the target sample. The function has no residual resampling path [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py).
- **Probabilistic acceptance (mlx-lm PR #990, open).** The rule is exact match at temp == 0 and min(1, p_target/p_draft) at temp > 0. On rejection it resamples from max(0, p_target − p_draft)/Z [[84]](https://github.com/ml-explore/mlx-lm/pull/990).
  - The PR shares the XTC boolean draw across the draft and verify steps, so both apply the same mask [[84]](https://github.com/ml-explore/mlx-lm/pull/990).

### 5.7 Costs: dense versus screened support

The FlashSampling kernels below were measured on one H200 [[31]](https://arxiv.org/pdf/2603.15854) and on B200 GPUs [[31]](https://arxiv.org/pdf/2603.15854). Neither is a GB10 or an Apple GPU, so this guide treats them as indirect evidence for GB10 and Apple Silicon (inference from the named hardware).

- **Mechanism.** FlashSampling fuses sampling into the LM-head matmul epilogue and never materializes logits in HBM. Its exactness rests on argmax decomposing over vocabulary partitions [[87]](https://arxiv.org/abs/2603.15854).
- **Fused top-k then top-p (H200).** The test used V=151,936, D=4,096, top-k=20, top-p=0.95. The path covers k ≤ 28; top-p alone and min-p take the standard path [[31]](https://arxiv.org/pdf/2603.15854).
  - Kernel latency was 24.7–36.0% below FlashInfer FI1 and 41.5–52.7% below vLLM's default path [[31]](https://arxiv.org/pdf/2603.15854).
  - The output had the same top-k set and the same top-p support as a reference computed from full logits [[31]](https://arxiv.org/pdf/2603.15854).
  - At B ≤ 64, truncation added 8.0–11.7% to the temperature-only kernel, against 12.5–21.4% added to FI1 [[31]](https://arxiv.org/pdf/2603.15854).
- **B200.** FlashSampling was fastest in every TP and batch cell except B=256, TP=1, where FlashInfer FI2 was marginally faster (669.7 vs 676.8 µs) [[31]](https://arxiv.org/pdf/2603.15854).
- The evidence cited here does not establish an end-to-end effect, because these are kernel-latency measurements only.

**Discriminating experiment (inference).** Report verify-step time and end-to-end throughput alongside kernel latency. A kernel gain alone does not show a serving gain.

### 5.8 Screened heads on unified memory

- **Screening the draft head can stay lossless.** It does so when the rejection sampler uses the same restricted q [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
  - On GB10, an INT2 coarse pass over a 65k draft vocabulary is followed by exact NVFP4 rescoring of the top 64, which defines q as those 64 tokens [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
  - The 65k draft vocabulary alone saves about 2.5 ms per step [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
  - 3.0–3.3% of the target's prose tokens can then never be drafted [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
- **Screening the target head is different.** On GB10, an INT2 coarse pass with exact rescoring of the top 512 keeps argmax agreement at 1.000 and saves about 1.6 ms per step [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
  - In 1,200–1,500 audited decode rows, one row kept a top-20 logit as a coarse estimate [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
  - That row's top-k-20 sampling distribution is "very slightly off" [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
  - So greedy output stays exact while sampled output is perturbed, with or without speculation [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).

### 5.9 Measured sampling cost on unified memory

| Device | Measurement | Source |
|---|---|---|
| GB10, Qwen3.8-Flash-Next FP4, vLLM 2-draft MTP | The 38.8 ms step budget lists no separate filter or rejection line; ~2 ms falls outside the three graphs, mostly the 1.1 ms LM head [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark) | Phase attribution only |
| Same GB10 setup | Sampled (T=1.0, top-p 0.95, top-k 20) 53.4–54.4 tok/s versus greedy 55.0–55.6 tok/s [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark) | Sampling, filtering and rejection combined |
| M3-class laptop, MPS + llama.cpp Metal, K=4 | Rejection arithmetic in CPU float32: 0.88 ms per token, 2.2% of 40.0 ms [[88]](https://arxiv.org/html/2607.17283) | Whole sampling step |
| Apple Silicon, mlx-lm PR #990 | Residual sample over the 151K Qwen3.5 vocabulary: 580 µs per call [[84]](https://github.com/ml-explore/mlx-lm/pull/990) | Rejection resample only |

**Worked example (derived, not measured).**

1. Greedy midpoint: 55.3 tok/s gives 1000 / 55.3 ≈ 18.08 ms per emitted token [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
2. Sampled midpoint: 53.9 tok/s gives ≈ 18.55 ms per emitted token [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
3. The gap is about 0.47 ms per emitted token, or about 2.5%.

The gap covers sampling, filtering and rejection combined, not the rejection step alone [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark). It does not isolate the rejection kernel.

### 5.10 Distributional tests are not enough

- The Apple-silicon study gated sampled correctness with a pooled χ² test [[88]](https://arxiv.org/html/2607.17283).
  - It used 100 prompts × 100 tokens at T=1.0 with seeds 1234+i, giving p=0.976 [[88]](https://arxiv.org/html/2607.17283).
  - It added a 5-prompt greedy leg, which matched exactly [[88]](https://arxiv.org/html/2607.17283).
- That evidence supports seeded draws statistically. It does not test per-request RNG-stream replay [[88]](https://arxiv.org/html/2607.17283).
- Some defects above break per-request identity, for example batchmate-dependent noise [[28]](https://github.com/sgl-project/sglang/pull/35697).
- Inference: a pooled frequency test compares token counts, not per-request sequences, so it may not catch these defects.

### 5.11 Do this / avoid this

| Do this | Avoid this |
|---|---|
| Pass target logits through the full non-speculative pipeline (bias, penalties, temperature, min_p, top-k/top-p) before the accept test [[27]](https://github.com/vllm-project/vllm/pull/67061) | Comparing a filtered draft q against an unfiltered target p [[25]](https://github.com/vllm-project/vllm/pull/10198) |
| Key noise so that the batch slot never enters. vLLM MRV2 keys on (seed, position, token) [[29]](https://github.com/vllm-project/vllm/issues/70917); FlashSampling indexes a counter-based RNG by logical output position [[31]](https://arxiv.org/pdf/2603.15854) | Verify rows drawing from a shared key stream, so draws do not map one-to-one onto emitted tokens [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py) |
| Use one noise space for filtered and unfiltered rows [[28]](https://github.com/sgl-project/sglang/pull/35697) | Rank-space noise chosen by a batch-level `any()` [[28]](https://github.com/sgl-project/sglang/pull/35697) |
| Generate Gumbel noise and perturbed scores in FP32 [[31]](https://arxiv.org/pdf/2603.15854) | Uniform variates that can reach 0 or 1, which give infinities in the Gumbel transform [[31]](https://arxiv.org/pdf/2603.15854) |
| Screen the draft head with a matching q [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark) | Assuming a screened target head is sampling-exact because argmax agrees [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark) |
| Validate with mixed-parameter batches and forced rejects [[28]](https://github.com/sgl-project/sglang/pull/35697) [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode) | Relying on homogeneous batches or a pooled χ² alone [[28]](https://github.com/sgl-project/sglang/pull/35697) [[88]](https://arxiv.org/html/2607.17283) |

### 5.12 Limits of the evidence

- No measurement isolates the rejection or filter kernel on GB10. The GB10 figures are phase budgets or throughput deltas [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
- FlashSampling's kernel costs come from H200 and B200, not unified-memory devices [[31]](https://arxiv.org/pdf/2603.15854).
- None of the evidence here covers a coupled verifier or a seeded-verify implementation on Metal.
- Apple sampling costs come from single-stream settings [[88]](https://arxiv.org/html/2607.17283) or a per-call residual microbenchmark [[84]](https://github.com/ml-explore/mlx-lm/pull/990).
- The bit-exact GDN-hybrid result compares greedy speculative output with no-speculation output [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode). None of the evidence here shows bit-exact sampled output on a GDN hybrid.
- This evidence does not settle exactness under sampling on GDN hybrids.

## 6. Profiling useful bytes vs device traffic and stall attribution (o5)

On GB10, the live traffic signals reported are L2 sector counters collected through CUPTI PM sampling [[33]](https://arxiv.org/html/2611.29915). On Apple GPUs, the documented counters measure time and percentage of peak, not DRAM bytes [[37]](https://developer.apple.com/videos/play/tech-talks/111374/). Apple's bandwidth counter can overstate DRAM throughput because of the System Level Cache [[38]](https://developer.apple.com/videos/play/wwdc2020/10603/).

### 6.1 GB10: what can be counted

**Scope of the evidence.** Recheck the missing-telemetry results below on newer tool versions. An open question on that point is described below.

**Missing telemetry.**
- On SoC parts, Nsight Compute DRAM metrics (`dram__bytes_read.sum`, `dram__bytes_write.sum`) return n/a. NVIDIA's shipped section files disable them on SM versions that map to mobile chips [[89]](https://forums.developer.nvidia.com/t/dram-bytes-read-sum-is-n-a/326176).
- That answer does not name GB10 [[89]](https://forums.developer.nvidia.com/t/dram-bytes-read-sum-is-n-a/326176).
- A GB10 profiling tool's source states that a coherent SoC such as GB10 has "no dram__ unit" [[35]](https://github.com/tmc/lib/blob/nvidia/v0.1.4/nvidia/x/obs/cudaprof/limiter/diagnose.go).
- On GB10, the tested software gave these results [[33]](https://arxiv.org/html/2611.29915):
  - DCGM profiling fails to load.
  - NVML lists the C2C links but has no traffic query.
  - The Nsight Compute C2C/NVLink section collects no metrics and reports 0 links.
  - Nsight Systems GPU metrics report activity % only.
  - `nvidia_cspmu` finds no C2C counter units because the firmware lacks APMT.

**Open question over C2C counters.**
- The study's results record what the tested software exposed: DCGM, NVML, Nsight Compute, Nsight Systems and the Linux C2C counter driver [[33]](https://arxiv.org/html/2611.29915).
- Inference: a tool that collects nothing does not prove the chip has no C2C counters.
- A December 2026 driver field report labels the hardware "NVIDIA DGX Spark (P4242), GB10 SoC (GB20B, PCI 10de:2e12 rev a1, subsystem 10de:0000 ...)" [[34]](https://github.com/nvdriver/nvdriver/blob/master/docs/FIELD-REPORT-gb20b-dgx-spark.md).
- The finding reads that identity as mapping Nsight Compute's GB20B/C known-issue entries onto DGX Spark, in place of the GB10B/Dual-Thor entries. The GB20B label comes from a cold-boot driver bring-up report, not from a query of Nsight Compute's chip name [[34]](https://github.com/nvdriver/nvdriver/blob/master/docs/FIELD-REPORT-gb20b-dgx-spark.md).
- The Nsight Compute known-issue text for GB20B/C is not part of this evidence. So the evidence does not show whether those entries describe C2C counters on DGX Spark.
- This evidence does not show that a newer Nsight Compute build actually collects C2C byte counters on GB10. That question remains open.

**Live traffic counters (CUPTI PM sampling).** Five L2 sector counters are usable [[33]](https://arxiv.org/html/2611.29915):

| Counter | Counts |
|---|---|
| `lts__t_sectors_srcunit_ce` | copy-engine traffic |
| `lts__t_sectors_srcunit_tex_op_read_lookup_miss_realtime` | kernel reads |
| `lts__t_sectors_srcunit_tex_op_write_realtime` | kernel writes |
| `lts__t_sectors_op_read_lookup_miss_realtime` + `lts__t_sectors_op_write_realtime` | totals over all sources |

Rules for using them:
- Sum each counter over all L2 slices [[33]](https://arxiv.org/html/2611.29915).
- The three source counters are subsets of the totals. Never add them to the totals [[33]](https://arxiv.org/html/2611.29915).
- Use the `_realtime` variants listed above [[33]](https://arxiv.org/html/2611.29915).

**Why `lookup_miss` matters.** This is the distinction between useful bytes and device traffic on GB10.
- `lts__t_sectors_op_read` includes L2 hits, so it overstates traffic whenever data is reused [[33]](https://arxiv.org/html/2611.29915).
- The `lookup_miss` variant counts only reads that leave the GPU [[33]](https://arxiv.org/html/2611.29915).
- Validation: rereading a 16 MiB L2-resident buffer gave read misses of 0.0012 of bytes read [[33]](https://arxiv.org/html/2611.29915).
- The aperture counters (`lts__t_sectors_aperture_device`, `lts__t_sectors_aperture_sysmem`) would split GPU-buffer traffic from CPU-buffer traffic. Nsight Compute can only read them by replay, and PM sampling rejects them [[33]](https://arxiv.org/html/2611.29915).
- Nsight Compute's DRAM and sysmem counters were rejected for live measurement because they are replay-only and miss driver copies [[33]](https://arxiv.org/html/2611.29915).
- Read every 10 ms from a separate process, the five counters matched known streaming-transfer volumes within 0.28% (Acer GN100) and 0.005% (DGX Spark) [[33]](https://arxiv.org/html/2611.29915).
- They also measured decode traffic per token close to model size: Qwen3 4B 7.49 GiB expected vs 7.52 GiB measured [[33]](https://arxiv.org/html/2611.29915).

**Conflict over the L2-miss proxy.**
- The GB10 tool author calls 32 B × missed sectors an upper bound, not an exact byte count [[35]](https://github.com/tmc/lib/blob/nvidia/v0.1.4/nvidia/x/obs/cudaprof/limiter/diagnose.go).
- The reason given: "on GB10 a working set that fits in L2 still misses at more than the measured memory bandwidth, so some misses are served without reaching memory" [[35]](https://github.com/tmc/lib/blob/nvidia/v0.1.4/nvidia/x/obs/cudaprof/limiter/diagnose.go).
- The paper's validation covered streaming transfers and model-sized decode traffic [[33]](https://arxiv.org/html/2611.29915). It does not show the proxy is exact for cache-resident working sets.
- No source reconciles the two positions. Inference: treat the proxy as close for streaming kernels and as a possible over-count when the working set fits in L2.

**Bandwidth references.**
- NVIDIA specifies GB10 memory as 128 GB LPDDR5x at 273 GB/s [[90]](https://docs.nvidia.com/dgx/dgx-spark/hardware.html).
- That is whole-SoC bandwidth shared by CPU and GPU, not dedicated GPU memory [[90]](https://docs.nvidia.com/dgx/dgx-spark/hardware.html).
- Counter-measured Mistral 7B decode under vLLM read 13.47 GiB per token and moved 226 GB/s of reads plus writes at 15.5 tokens/s, about 83% of the spec [[33]](https://arxiv.org/html/2611.29915).

### 6.2 Nsight Compute reading rules

| Rule | Why |
|---|---|
| Distrust DRAM numbers for small launches | Display, copy, video encode and video decode engines share L2, DRAM, PCIe and NVLINK. The SM's own DRAM traffic cannot be isolated [[91]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html). |

This evidence includes no supported Nsight Compute guidance on stall-reason interpretation, pipe-metric names on sm_121, or sector-efficiency thresholds. Those rules are not established here.

### 6.3 Apple counters: definitions and triage

**Limiter vs utilization.**
- A utilization counter reports the time a subsystem spends doing work, excluding stall time. A limiter counter includes stall time [[36]](https://developer.apple.com/tutorials/data/documentation/xcode/reducing-shader-bottlenecks.json).
- Work is the number of items a hardware block processes, such as arithmetic instructions in the ALU or address translation requests in the MMU [[37]](https://developer.apple.com/videos/play/tech-talks/111374/).
- Stall is the number of times an available item is held off by a downstream block. An example is a memory request stalled by the cache while it waits for the next cache level or device memory [[37]](https://developer.apple.com/videos/play/tech-talks/111374/).
- Utilization is work in the sample period as a percentage of the block's peak rate. Limiter is computed the same way but includes both work and stalls [[37]](https://developer.apple.com/videos/play/tech-talks/111374/).

**Bandwidth and cache.**
- The "Memory Bandwidth" counter measures transfers between system memory and the GPU. Because of the SLC, observed bursts can exceed actual DRAM throughput [[38]](https://developer.apple.com/videos/play/wwdc2020/10603/).
- The closest Apple construct to separating DRAM traffic from cache hits pairs LLC utilization with the LLC limiter [[37]](https://developer.apple.com/videos/play/tech-talks/111374/).
- An LLC limiter much higher than LLC utilization indicates cache thrashing or main-memory back-pressure. The MMU pair indicates TLB misses the same way [[37]](https://developer.apple.com/videos/play/tech-talks/111374/).
- These are time and percentage-of-peak metrics, not DRAM byte counters [[37]](https://developer.apple.com/videos/play/tech-talks/111374/).

**Occupancy.**
- Apple documents separate compute, vertex and fragment occupancy counters. Each measures the percentage of total thread capacity in use, and each shader has a maximum theoretical occupancy [[92]](https://developer.apple.com/tutorials/data/documentation/xcode/finding-your-metal-apps-gpu-occupancy.json).
- Low occupancy may come from dispatching very small compute grids [[92]](https://developer.apple.com/tutorials/data/documentation/xcode/finding-your-metal-apps-gpu-occupancy.json).
- On family 9 GPUs, registers, threadgroup memory and tile stack are allocated dynamically out of L1, which is backed by the LLC and device memory [[37]](https://developer.apple.com/videos/play/tech-talks/111374/) [[36]](https://developer.apple.com/tutorials/data/documentation/xcode/reducing-shader-bottlenecks.json).
- When on-chip storage runs out, the GPU spills to the next cache levels and the occupancy manager lowers its target [[37]](https://developer.apple.com/videos/play/tech-talks/111374/) [[36]](https://developer.apple.com/tutorials/data/documentation/xcode/reducing-shader-bottlenecks.json).
- Xcode 15 added family 9 counters [[37]](https://developer.apple.com/videos/play/tech-talks/111374/):
  - Shader Launch Limited
  - Occupancy Manager Target
  - L1 eviction rate
  - L1 residency
  - L1 load/store bandwidth by memory type
  - LLC and MMU utilization/limiter
- Apple's family 9 triage order checks, in turn [[37]](https://developer.apple.com/videos/play/tech-talks/111374/):
  1. shader launch limiter
  2. threadgroup memory per dispatch
  3. occupancy manager target
  4. L1 eviction rate
  5. L1 residency and bandwidth
  6. LLC and MMU limiters
- On M5/A19 (family 10), Xcode 26.4 adds these counters [[93]](https://developer.apple.com/videos/play/tech-talks/111431/):
  - occupancy target
  - "occupancy target influence" counters for register pressure, L1 pressure, memory-hierarchy stalls and texture decompression
  - L1 bandwidth and residency
  - per-shader register and stack-spill statistics
- Apple's documented order on M5/A19 [[93]](https://developer.apple.com/videos/play/tech-talks/111431/):
  1. low occupancy
  2. occupancy target
  3. influence track
  4. L1 bandwidth and residency. High stack bandwidth with high residency indicates spills.
  5. shader cost graph

**Register spills.** Apple documents spills as compiler and shader statistics (spilled bytes, per-thread register allocation), not as a hardware counter [[94]](https://developer.apple.com/videos/play/tech-talks/10580/).

**Separating matmul-unit work from ALU unpack.**
- On M5/A19, Instruments' Metal System Trace with the performance limiters counter set exposes a neural accelerator utilization counter [[95]](https://developer.apple.com/videos/play/tech-talks/111432/).
- In Apple's demo it read 0% for a SIMD-group-matrix matmul, because "this compute work is happening on the ALU" [[95]](https://developer.apple.com/videos/play/tech-talks/111432/).
- The debugger also breaks down register usage, divergence and instruction types executed [[95]](https://developer.apple.com/videos/play/tech-talks/111432/).
- Inference: this is the documented Apple signal for telling matmul-pipe use apart from ALU dequant/unpack work on NAX GPUs. No pre-NAX equivalent is in the evidence.

**What Apple does not separate.**
- Performance heat maps (A17 Pro / M3 or later) fold execution time and latency hiding into a single cost, rather than reporting memory-stall and instruction-stall reasons separately [[96]](https://apple-docs.everest.mt/docs/xcode/analyzing-apple-gpu-performance-using-performance-heatmaps-a17-m3/).
- Heat maps are available for compute dispatches but not for compute command encoders or compute pipeline states [[96]](https://apple-docs.everest.mt/docs/xcode/analyzing-apple-gpu-performance-using-performance-heatmaps-a17-m3/).

**Collecting counters.**
- In Instruments, counter collection is off by default. Enable it per recording by choosing "Performance Limiters" from the Counter Set menu, which collects both limiter and utilization data [[97]](https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-the-performance-of-your-metal-app.json) [[98]](https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics.json).
- The Xcode Metal debugger reports counters per command and per encoder, with median, max and total aggregates across passes [[99]](https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-draw-command-and-compute-dispatch-performance-with-gpu-counters.json).

### 6.4 Low-bit kernel case studies

This evidence contains no supported counter-level case study of low-bit Metal or Blackwell kernels. So it does not settle how much of a kernel's stall time comes from unpacking or scaling instructions as opposed to activation quantization, reductions, cache effects or occupancy. Inference: the counters most likely to bear on that split are the limiter/utilization pairs, occupancy-influence counters and neural accelerator utilization in §6.3, and the L2 `lookup_miss` counters in §6.1. No source shows them used for this attribution.

### 6.5 Programmatic Apple counters and their limits

- The Metal API exposes three common counter sets: timestamp, stageUtilization and statistic. A GPU may support a set but implement only some of its counters, so availability must be queried at runtime [[100]](https://developer.apple.com/tutorials/data/documentation/metal/mtlcommoncounterset.json) [[101]](https://developer.apple.com/tutorials/data/documentation/metal/confirming-which-counters-and-counter-sets-a-gpu-supports.json).
- The common counter names form a fixed list of 15. The only compute-relevant entries are `computeKernelInvocations` and the cycle counters such as `totalCycles` [[102]](https://developer.apple.com/tutorials/data/documentation/metal/mtlcommoncounter.json).
- There is no named common counter for bandwidth, occupancy, ALU utilization, limiter or stall, cache hits or register spills [[102]](https://developer.apple.com/tutorials/data/documentation/metal/mtlcommoncounter.json).
- Apple GPUs sample at stage boundaries. Per-dispatch sampling is available only if the device reports `atDispatchBoundary` through `supportsCounterSampling` [[103]](https://developer.apple.com/tutorials/data/documentation/metal/sampling-gpu-data-into-counter-sample-buffers.json).
- Sampling is opt-in per pass. You attach a counter sample buffer to the pass descriptor's `sampleBufferAttachments`, and the raw contents must be resolved before the app can read them [[103]](https://developer.apple.com/tutorials/data/documentation/metal/sampling-gpu-data-into-counter-sample-buffers.json).
- The runtime workflow must confirm that the chosen set actually contains timestamps, because some devices may not support them [[104]](https://developer.apple.com/videos/play/tech-talks/10001/).
- Metal 4's `MTL4CounterHeapType` enumerates only `invalid` and `timestamp`. As documented, an app can request only GPU timestamps into an `MTL4CounterHeap` [[39]](https://developer.apple.com/tutorials/data/documentation/metal/mtl4counterheaptype.json).
- Apple's Metal Performance Primitives guide (v1, 2026-03-16) states: "Performance tuning with benchmarks provides the best possible performance because it accounts for all machine-specific factors." Its performance guidance is qualitative and benchmark-driven [[105]](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf).
- Inference: in-app instrumentation can time phases, but limiter, occupancy and bandwidth attribution needs an Instruments or Xcode capture.

### 6.6 Worked example (derived from the local recipe; not a counter)

Workload: GB10, Qwen3.5-9B GGUF NVFP4, decode at 40.85 tok/s, with an estimated 4,264 MB moved per step.

| Quantity | Value |
|---|---|
| Effective bytes/s | Derived from the brief's recipe figures: 4,264 MB/step × 40.85 steps/s = 174,184 MB/s ≈ **174.2 GB/s** |
| vs 233.5 GB/s streaming reference | Derived from the brief's recipe figures: 174.2 / 233.5 = **74.6%** |
| vs 273 GB/s spec [[90]](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) | 174.2 / 273 = **63.8%** |

How to read these numbers:
- The 4,264 MB is an estimate of the bytes the model should touch. It is not measured traffic, and GB10 has no `dram__` unit to check it against [[35]](https://github.com/tmc/lib/blob/nvidia/v0.1.4/nvidia/x/obs/cudaprof/limiter/diagnose.go).
- Calling 74.6% "bandwidth efficiency" assumes no L2 reuse, no extra spill or re-read traffic, and no time spent outside streaming kernels.
- The discriminating measurement is `lts__t_sectors_op_read_lookup_miss_realtime` plus `lts__t_sectors_op_write_realtime`, × 32 bytes per step, from PM sampling [[33]](https://arxiv.org/html/2611.29915).
- Compare the measured bytes with the 4,264 MB estimate, and the per-step time with bytes ÷ bandwidth.
- If measured bytes are close to the estimate but time is high, the shortfall lies outside byte movement (inference).
- If measured bytes exceed the estimate, look for re-reads or copy-engine traffic. The copy engine is counted separately by `lts__t_sectors_srcunit_ce` and is already included in the totals [[33]](https://arxiv.org/html/2611.29915).
- Before reading an excess as extra device traffic, remember that the L2-miss proxy may over-count when the working set fits in L2 [[35]](https://github.com/tmc/lib/blob/nvidia/v0.1.4/nvidia/x/obs/cudaprof/limiter/diagnose.go).
- Inference: which of these cases applies is not settled by the available evidence.

| Do this | Avoid this |
|---|---|
| Count L2 `lookup_miss` sectors live on GB10 | Treating `lts__t_sectors_op_read` or bytes÷time as device traffic |
| Treat L2-miss bytes as an upper bound for L2-resident working sets [[35]](https://github.com/tmc/lib/blob/nvidia/v0.1.4/nvidia/x/obs/cudaprof/limiter/diagnose.go) | Treating the L2-miss proxy as an exact DRAM byte count |
| Read Apple limiter and utilization as a pair, then occupancy | Treating Apple's Memory Bandwidth counter as DRAM bytes [[38]](https://developer.apple.com/videos/play/wwdc2020/10603/) |
| Check neural accelerator utilization on M5-class GPUs before blaming matmul throughput [[95]](https://developer.apple.com/videos/play/tech-talks/111432/) | Expecting bandwidth or stall counters from Metal 4 counter heaps [[39]](https://developer.apple.com/tutorials/data/documentation/metal/mtl4counterheaptype.json) |

## 7. Judging proposals at a fixed verification budget (o6)

A proposal method earns its place only when it wins on wall-clock emitted tokens per second against a matched comparator. The comparator must share the runtime, hardware, model build, sampling policy, concurrency and verified tokens per step. The tables below give each result's conditions, so its scope stays visible.

### 7.1 What counts as evidence

| Evidence type | What it shows | What it cannot show |
|---|---|---|
| Fixed-request replay | Ranking on one recorded corpus | Live agent behaviour. Rankings can invert live [[40]](https://arxiv.org/html/2609.23900v3) |
| Acceptance length alone | Tokens per verify step | Speed. A 37% higher acceptance counter gave only 7.7% more tokens per second [[40]](https://arxiv.org/html/2609.23900v3) |

### 7.2 Tree versus chain: acceptance gains at large node cost

- At fixed depth 3, TreeWY's Table 2 shows acceptance length rising only from 3.23 for the (1,1,1) tree with 3 draft nodes to 3.45 for the (3,3,2) tree with 30 draft nodes [[41]](https://arxiv.org/html/2608.20961v2).
  - The storeall chain baseline was 3.24, and the treewy chain was 3.23 [[41]](https://arxiv.org/html/2608.20961v2).
  - Inference: none of these results come from GB10 or Apple hardware, so treat them as indirect for both.
  - The metric is vLLM serving acceptance length, which includes the bonus token and is bounded by 4 at depth 3 [[41]](https://arxiv.org/html/2608.20961v2).
- The TreeWY authors report trees as "enabled and correct, not as a speedup" [[41]](https://arxiv.org/html/2608.20961v2).
  - Their reason: the non-capturable tree verify kernel costs more than the extra acceptance returns [[41]](https://arxiv.org/html/2608.20961v2).
- In Twig's Qwen3.5-9B sweep, depth beyond 8 cut decode throughput for both Twig and SGLang-Tree [[106]](https://arxiv.org/html/2608.01651v2).
- At batch size 8, Twig's throughput peaked at a total node budget of 128 on A100 and 256 on GB10 [[106]](https://arxiv.org/html/2608.01651v2).
  - Inference: a node budget tuned on one platform should not be reused on another.
- AdaTree (Llama-3.1-8B + EAGLE, RTX Pro 6000 Blackwell; dense, indirect) found acceptance length invariant to batch size [[107]](https://arxiv.org/html/2611.38572v1).
  - The optimal tree size still shrank as batch grew, because verification turned compute-bound sooner [[107]](https://arxiv.org/html/2611.38572v1).
- AdaTree also separates the two cost axes [[107]](https://arxiv.org/html/2611.38572v1):
  - Tree size drives target verify time.
  - Tree depth drives drafter time.
  - The optimal depth was 5 on HumanEval and 4 on NQA [[107]](https://arxiv.org/html/2611.38572v1).
- On CNN, AdaTree's speedup was larger than on NQA despite lower acceptance (3.08 vs 3.22) [[107]](https://arxiv.org/html/2611.38572v1).

**Tree results on GDN hybrids (TreeStack, 80 GB NVIDIA GPUs, indirect for GB10 and Apple)**

- **Mechanism.** TreeStack keeps one shared auxiliary stack across recurrent layers and rebuilds the accepted state by replaying only the accepted path, rather than storing a state per node [[108]](https://arxiv.org/abs/2612.44947) [[42]](https://arxiv.org/html/2612.44947v1).
- **Memory and speed.** Per-request recurrent verification memory was 28×–70× lower than with width-matched per-node snapshots. Single-turn speedups reached 2.44× over that baseline [[108]](https://arxiv.org/abs/2612.44947) [[42]](https://arxiv.org/html/2612.44947v1).
- **Where trees lose.**
  - With DFlash, width-matched trees beat equal-budget 16-node Replay-Chains in none of the reported cells: 0/18 Kimi cells at W=16, 0/4 Kimi cells at W=8 and C=32, and 0/18 Nemotron-3 cells at each TP setting [[42]](https://arxiv.org/html/2612.44947v1).
  - With 4 MTP/EAGLE-3 steps on Qwen, 16-node trees matched or slightly beat 5-node chains in only 2/18 27B MTP long-context cells at C=1, and in 0/36 35B cells [[42]](https://arxiv.org/html/2612.44947v1).
- **Single request.** At C=1 and W=16 on Kimi-Linear-48B-A3B, decode averaged 2.86 accepted tokens per step against a break-even of 5.30 tok/step. In TreeStack's per-task table for that setting, the HumanEval ratio against AR was 0.556 [[42]](https://arxiv.org/html/2612.44947v1).
- **Budget reallocation.** LexTopK reallocates a shared node budget across requests and wins 17 of 18 equal-budget comparisons [[42]](https://arxiv.org/html/2612.44947v1).
- **Exactness.** At C=1, greedy BF16 output hashes matched Static-Tree in 38/38 cells [[42]](https://arxiv.org/html/2612.44947v1).
- **Apple.** For a dense 4B target in single-request MLX, DDTree and DFlash were net-negative end to end despite high acceptance (§4.6) [[23]](https://arxiv.org/pdf/2610.31479).

**Worked example (derived; the arithmetic is not in the source)**

- TreeStack reports a break-even of 5.30 accepted tokens per step and a measured average of 2.86 tok/step at C=1, W=16 on Kimi-Linear-48B-A3B [[42]](https://arxiv.org/html/2612.44947v1).
- Derived ratio: 2.86 / 5.30 ≈ 0.54 of break-even.
- Inference: at C=1, a wide tree's verify cost per step has to be repaid by about 5.3 tokens per step before it pays at all.

### 7.3 Replay versus live

**LumoTree (Qwen3.8-27B NVFP4, one GB10)**

- In the live run, the tree arm resolved 5/10 SWE-bench tasks at 26.12 tok/s [[40]](https://arxiv.org/html/2609.23900v3).
  - Native five-token MTP resolved 6/10 at 27.17 tok/s [[40]](https://arxiv.org/html/2609.23900v3).
  - This inverts the replay ranking [[40]](https://arxiv.org/html/2609.23900v3).
- The live trajectories differ: LumoTree emitted 258,889 output tokens against 134,643 for MTP-5 [[40]](https://arxiv.org/html/2609.23900v3).
  - The authors state that this does not isolate the verifier's effect [[40]](https://arxiv.org/html/2609.23900v3).
- On the 43-request replay, LumoTree's acceptance counter was 37% higher (4.35 vs 3.17 drafts per event) [[40]](https://arxiv.org/html/2609.23900v3).
  - Its pooled rate was only 7.7% higher (28.13 vs 26.12 tok/s) [[40]](https://arxiv.org/html/2609.23900v3).
- Cutting drafting from five passes to three lowered acceptance by about 11% and saved about 18 ms per cycle [[40]](https://arxiv.org/html/2609.23900v3).
  - The resulting 0.9% rate difference is within run-to-run variation [[40]](https://arxiv.org/html/2609.23900v3).
- In the deployed configuration, drafting took 49.84 ms of a 189.35 ms step [[40]](https://arxiv.org/html/2609.23900v3).

### 7.4 Block versus chain on GDN hybrids

| Source / conditions | Finding |
|---|---|
| Two AMD Radeon Pro VII (gfx906), Qwen3.8-27B Q4_0, single stream, greedy (indirect) | DFlash v2 (block 8) with the RS-ring reached τ = 6.17 and 1.76–1.91× end to end, against MTP depth-2 at τ ≈ 2 and 1.46× [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf) |
| Same hardware, two concurrent streams | DFlash v2 aggregate (41–51 tok/s) stayed below the MTP head's (53–61 tok/s) [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf) |
| Same hardware, 6.3k-token prefix, drafter sliding window disabled | Drafted decode fell below the non-speculative baseline (25.7 vs 29.4 tg), with acceptance at 46%. Restoring the window gave 32.7 tg and 57% [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf) |
| TreeStack, DFlash drafters on Kimi and Nemotron-3 (80 GB NVIDIA, indirect) | Equal-budget chains beat width-matched trees in every reported cell [[42]](https://arxiv.org/html/2612.44947v1) |

- The gfx906 author says CUDA-class GPUs reportedly scale block drafting well, so this multi-stream loss is specific to that hardware class [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf).
- The evidence does not settle which method wins on GB10 or Apple at a matched budget.

### 7.5 Supplied text and n-gram proposals

- **GB10 n-gram.** The 34 → 105 tok/s n-gram result depended on fixing min_p in the speculative path (§5.2) [[85]](https://github.com/vllm-project/vllm/pull/42802) [[26]](https://github.com/vllm-project/vllm/issues/42744).
  - Inference: that result compares speculation off with speculation on. It does not compare proposal methods at a matched verify budget.
- The evidence here contains no comparison of supplied-text or n-gram proposals against a chain drafter at a matched verify budget on a GDN hybrid.

### 7.6 Batch-size erosion

- SpecSearch measured vLLM DFlash on Qwen3-4B (RTX 5090; discrete GPU, indirect) [[110]](https://arxiv.org/html/2611.22296):
  - For 256-token outputs, it ran at 3.50× AR throughput at concurrency 2, 1.21× at 32 and 0.76× at 64.
  - For 2,048-token outputs, speculation stayed ahead beyond concurrency 128.
- SGLang's Qwen3-Next-80B-A3B MTP results at batch 1 on 2x H200 [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/):
  - 2-token window, topk 1: 257.20 tok/s, accept length 2.709.
  - 4-token window, topk 4, 8 draft tokens: 324.57 tok/s, accept length 4.231.
- Derived from [[2]](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/): acceptance rose about 56% while throughput rose about 26%.
- On GB10, one engine caps draft length by batch size: 2 tokens at one running request, 1 for 2–12, none from 13 up [[70]](https://github.com/konnosena/nemochonk-gb10-engine).

### 7.7 Hybrid rollback state (gfx906, indirect)

- The RS-ring keeps K+1 recurrent-state snapshots per sequence and per recurrent layer, written during the verify batch [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf).
  - An accepted rollback is a pointer move, valid only up to `rs_valid`. Requests that need more than K tokens of rollback fail loudly and fall back to non-speculative decoding [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf).
- One snapshot of the Qwen3.8-27B hybrid's recurrent state is about 150 MiB [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf).
  - So K=7 costs about 1.2 GiB per sequence and K=15 about 2.4 GiB [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf).
  - A four-slot default ran out of memory on a 16 GB card [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf).
- A trained drafter did not transfer between targets of identical hidden size, vocabulary and layer count. Acceptance dropped to 42–49% and throughput fell below baseline [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf).
- vLLM ReplaySSM avoids per-token states by replaying the draft window from a checkpoint (§2.5) [[43]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).

### 7.8 Do this / avoid this

| Do this | Avoid this |
|---|---|
| Report emitted tok/s together with accept length, per task and per concurrency [[40]](https://arxiv.org/html/2609.23900v3) [[110]](https://arxiv.org/html/2611.22296) | Ranking methods by accept length or acceptance rate alone [[40]](https://arxiv.org/html/2609.23900v3) |
| Compare trees against a chain at the same node budget [[42]](https://arxiv.org/html/2612.44947v1) | Crediting a tree with an acceptance gain that does not appear in throughput [[42]](https://arxiv.org/html/2612.44947v1) |
| Split each round into draft and verify milliseconds [[40]](https://arxiv.org/html/2609.23900v3) | Treating drafting-pass savings as wins without repeated runs [[40]](https://arxiv.org/html/2609.23900v3) |
| Re-run the winner live on a different workload and at a higher concurrency [[40]](https://arxiv.org/html/2609.23900v3) [[107]](https://arxiv.org/html/2611.38572v1) | Promoting replay rankings to live decisions [[40]](https://arxiv.org/html/2609.23900v3) |
| Hold the drafter window and rollback-ring depth fixed across arms [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf) | Assuming a drafter trained for one target transfers to a target of the same shape [[109]](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf) |
| Re-tune the node budget on each platform [[106]](https://arxiv.org/html/2608.01651v2) | Carrying A100 or B200 tree budgets over to GB10 [[106]](https://arxiv.org/html/2608.01651v2) |

## 8. Common failure modes and debugging workflows

The first decision is whether a divergence is **numerics** or **leaked state**. In the numerics case, a different kernel path, split position or batch width flips a near-tied token. In the leak case, another request's recurrent, convolution, draft or cache state is read. In the reported numerics cases, changing the verify kernels removed the divergence [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode) [[30]](https://github.com/ml-explore/mlx-lm/issues/1470). In the reported leak cases, the cause was a specific state path, such as a fused GDN op in one build [[8]](https://github.com/ggml-org/llama.cpp/issues/29092) or a drafter vector that `seq_rm` does not clear [[10]](https://github.com/ggml-org/llama.cpp/issues/34210). In some reported cases the first divergence came well after the first token: at ordinal 50 [[12]](https://github.com/ggml-org/llama.cpp/issues/31472) and at token 204 [[10]](https://github.com/ggml-org/llama.cpp/issues/34210).

### 8.1 Symptom → likely cause → discriminating experiment

| Symptom | Likely cause | Discriminating experiment | What the evidence shows |
|---|---|---|---|
| A temperature-0 radix-cache hit gives a different first token from a fresh prefill. | **Numerics.** The prefixed-extend attention path differs from full prefill by 1–2 bf16 ulp [[7]](https://github.com/sgl-project/sglang/issues/46259). | Chunk the same prompt at the hit length with the cache off, and compare it with the cache-hit run. | On a Qwen3.5-style GDN hybrid in SGLang with FlashInfer, the hit and the cache-off 1344+61 chunked run both flipped the first token 3/3. The GDN chunk rule across the split was bit-identical [[7]](https://github.com/sgl-project/sglang/issues/46259). |
| Greedy output changes when speculation is turned on. | **Numerics.** Verify-path kernels differ from decode kernels, so it is usually not the accept rule [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode) [[30]](https://github.com/ml-explore/mlx-lm/issues/1470). | Change `--max-num-seqs` from 1 to 32 with speculation off as a control. Then run a row-exact verify pass and forced-reject runs. | On Qwen3.8-27B BF16 (SM120), the capacity change moved 21/24 prompts while speculation moved 15/24 [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode). Two verify changes gave bit-exact ids and logprobs on 24/24 prompts, including with forced rejects and with 8 in flight [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode). On an M5 Max with MLX, a row-exact (`qmv_fast`) verify reduced changed answers from 48/100 to 0/100, at a cost of 7.3% per verify step [[30]](https://github.com/ml-explore/mlx-lm/issues/1470). |
| A reused slot emits an earlier request's text verbatim at temperature 0. | **True leak** of GDN recurrent state across requests [[8]](https://github.com/ggml-org/llama.cpp/issues/29092). | Send documents with disjoint vocabularies so any leak can be attributed by inspection. Disable the fused GDN op. A/B against a stock build. | The leak survived both checkpoint restore and `memory_seq_rm [0,end)` re-process [[8]](https://github.com/ggml-org/llama.cpp/issues/29092). Disabling the fused op removed it. Later A/B tests found stock llama.cpp builds clean and attributed the leak to Ollama's ggml-hip build [[8]](https://github.com/ggml-org/llama.cpp/issues/29092). |
| A follow-up request differs only when the prompt cache is on and generation stopped inside an accepted draft. | **True leak.** Unseen draft tokens remain in the slot cache [[9]](https://github.com/ggml-org/llama.cpp/pull/32771). | Stop-in-draft check: send identical requests with and without a draft, use each output word as a stop string, and compare cache states. | On master, 9 of 20 words produced different cache states [[9]](https://github.com/ggml-org/llama.cpp/pull/32771). On recurrent models a second partial trim aborts [[9]](https://github.com/ggml-org/llama.cpp/pull/32771). PR #32771 was closed unmerged [[9]](https://github.com/ggml-org/llama.cpp/pull/32771). |
| Identical seeded requests give different drafts, acceptance and samples on a warm server than on a cold one. | **True leak.** The drafter's `pending_h` hidden row survives `seq_rm` [[10]](https://github.com/ggml-org/llama.cpp/issues/34210). | Seeded cold vs warm server. Zero the `pending_h` bytes in a saved slot, restore it with `POST /slots/0?action=restore`, and resend. | See §1, "Drafter state that crosses requests", for the cold and warm measurements and the zero-and-restore result. |
| A seeded request samples a different token depending on its batchmates. | **Batch-composition coupling.** Noise is keyed by rank, not token id, once any row in the batch filters [[28]](https://github.com/sgl-project/sglang/pull/35697). | Put mixed sampling parameters in one batch, including one greedy or top-k row, and compare against the solo run. | Batch-size-homogeneous tests cannot catch this [[28]](https://github.com/sgl-project/sglang/pull/35697). The fix in open SGLang PR #35697 changes seeded+filter outputs relative to earlier versions [[28]](https://github.com/sgl-project/sglang/pull/35697). |
| Sequences that reuse a cached prefix read a wrong conv state. | **True leak.** A short prefill chunk wrote its conv state into the shared prefix block [[65]](https://github.com/vllm-project/vllm/pull/56196). | Force a chunk shorter than width−1 tokens, for example a 2-token budget remainder. Checksum the prefix block before and after. | Seen in vLLM `mamba_cache_mode="all"`. PR #56196 was closed as superseded [[65]](https://github.com/vllm-project/vllm/pull/56196). |
| One packed sequence returns non-finite output from finite inputs. | **Cross-sequence contamination** through `0*inf = nan` masking [[66]](https://github.com/state-spaces/mamba/issues/1082). | Inject `inf` into the x or B of one sequence, then check a neighbour. Repeat with each sequence unbatched. | A lone unbatched sequence is unaffected [[66]](https://github.com/state-spaces/mamba/issues/1082). Issue #1082 is still open [[66]](https://github.com/state-spaces/mamba/issues/1082). |

### 8.2 Triage workflow

1. **Classify by content first.** If a completion contains text that only another request supplied, treat it as a leak and go straight to the slot-reuse experiments [[8]](https://github.com/ggml-org/llama.cpp/issues/29092). Other leaks need not show foreign text. The drafter leak changed drafts, acceptance and samples [[10]](https://github.com/ggml-org/llama.cpp/issues/34210). The conv-state leak let later sequences read a conv state belonging to another sequence [[65]](https://github.com/vllm-project/vllm/pull/56196). Run the drafter and prefix-block experiments as well.
2. **Check the logit margin, but do not treat any single threshold as a rule.** One numerics flip was a bf16 exact tie [[30]](https://github.com/ml-explore/mlx-lm/issues/1470). Another was a 0.48-logit near-tie that the multi-row verify pass reversed [[12]](https://github.com/ggml-org/llama.cpp/issues/31472). *Inference:* a small margin at the first divergent token points toward numerics. A margin of 0.3–0.5 does not by itself indicate a state leak, so confirm with step 3.
3. **Hold one path variable fixed at a time:** prompt cache, split alignment, batch width or `--max-num-seqs`, and speculation with drafts verified empty. If a capacity change alone moves outputs, speculation is not the primary suspect [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode).
4. **Make the verifier row-exact before judging accept logic.** Then confirm with forced-reject runs and runs with several requests in flight [[30]](https://github.com/ml-explore/mlx-lm/issues/1470) [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode).
5. **Repeat runs on an unchanged configuration.** In the SM120 study, run-to-run differences in 25 of 1,200 request-runs came from a missing DeepGEMM pipeline fence, not from speculation [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode).
6. **Test isolation with heterogeneous batches** that mix sampling parameters, because batch-size-homogeneous tests cannot catch the rank-noise bug [[28]](https://github.com/sgl-project/sglang/pull/35697). Also force prefill chunks shorter than the conv width−1, the trigger for the conv-block bug [[65]](https://github.com/vllm-project/vllm/pull/56196).

Do / avoid:

| Do | Avoid |
|---|---|
| Compare cache states, not only outputs, after stop-in-draft [[9]](https://github.com/ggml-org/llama.cpp/pull/32771). | Concluding "no leak" from one correct first token. |
| Seed and compare a cold server against a warm server [[10]](https://github.com/ggml-org/llama.cpp/issues/34210). | Testing seeded sampling only on a freshly started process. |
| Run a capacity-setting control with speculation off [[11]](https://github.com/bill-h-lin/sglang-exact-spec-decode). | Attributing every greedy mismatch to the speculative accept rule. |

## 9. Profiling commands and verification steps

### 9.1 GB10 (`sm_121a`) memory traffic: which counters to use

§6.1 gives the GB10 counter rules: which totals to read, why the source counters must not be added to them, and which counters are unavailable. This subsection covers only the unit conversion.

**Worked unit conversion (derived, illustrative numbers):**

- 1.0 × 10⁹ read-miss sectors × 32 B/sector (the conversion used in §6.1) = 32 GB of kernel reads leaving L2.
- Over a 0.25 s window, that is 128 GB/s of L2-miss read traffic.
- This is still L2 miss traffic, not a DRAM counter. Section 6 compares it with bytes-per-step estimates.

### 9.2 Apple Metal counters and traces

**Counters are off by default.** Instruments does not collect GPU performance counters unless you enable them for each recording. Choose "Performance Limiters" from the Counter Set menu in the Recording Options popover. The recording then collects both limiter and utilization data [[97]](https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-the-performance-of-your-metal-app.json) [[98]](https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics.json).

- **Metal System Trace on M5/A19:** Apple's ML tech talk selects the performance limiters counter set at capture. It then pins the neural accelerator utilization counter with the track filter [[95]](https://developer.apple.com/videos/play/tech-talks/111432/).

**Runtime counter sampling.** §6.5 covers the programmatic API steps and their limits: sampling points, sample-buffer attachment and resolve, timestamp confirmation, the common counter list, and Metal 4 counter heaps.

Hardware-specific counters outside the common list are exposed only through the named counter sets and through Xcode/Instruments [[102]](https://developer.apple.com/tutorials/data/documentation/metal/mtlcommoncounter.json).

The evidence here does not settle how to use Metal debugger Serial mode, forced evaluation barriers in lazy runtimes, or `llama-batched-bench` versus server `predicted_ms` as verification steps.

### 9.3 Measuring streamed output under speculation

§3.8 gives the corrected "decode share during prefill" measurement on 2× DGX Spark, with the SSE-chunk counting error behind it. For the 2048 prefill chunk budget, the same correction moved the figure from 7.3% to a 5.0% median [[16]](https://forums.developer.nvidia.com/t/agent-serving-on-2x-dgx-spark-with-deepseek-v4-flash-0731-kv-cache-scheduling-and-uma-findings/378890).

| Do this | Avoid this |
|---|---|
| Restrict the window to the actual prefill interval [[16]](https://forums.developer.nvidia.com/t/agent-serving-on-2x-dgx-spark-with-deepseek-v4-flash-0731-kv-cache-scheduling-and-uma-findings/378890) | Treating SSE chunks as tokens [[16]](https://forums.developer.nvidia.com/t/agent-serving-on-2x-dgx-spark-with-deepseek-v4-flash-0731-kv-cache-scheduling-and-uma-findings/378890) |
| Use `lookup_miss` L2 read sectors for GB10 traffic [[33]](https://arxiv.org/html/2611.29915) | Using `lts__t_sectors_op_read` [[33]](https://arxiv.org/html/2611.29915), or adding source counters to totals [[33]](https://arxiv.org/html/2611.29915) |
| Select the Performance Limiters counter set before recording [[97]](https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-the-performance-of-your-metal-app.json) [[98]](https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics.json) | Expecting limiter, occupancy or bandwidth data from Metal 4 counter heaps [[39]](https://developer.apple.com/tutorials/data/documentation/metal/mtl4counterheaptype.json) |

### 9.4 Apple verify-row sweep commands

These command lines come from the measurements in §4.1. Each one is shown with the protocol its source used.

| Purpose | Command / protocol | Source conditions |
|---|---|---|
| Op-level llama.cpp Metal mat-mul timing by row count | `test-backend-ops perf -o MUL_MAT -b MTL0` (reports µs/run) | M3 Ultra, master at 4fea119de [[80]](https://github.com/ggml-org/llama.cpp/pull/29110); also used with `-b MTL0` on an M4 Pro, build b9859 [[24]](https://github.com/ggml-org/llama.cpp/issues/25250) |
| Row-band prefill timing in llama.cpp | `llama-bench -p 8,16,17,24,32,33,40,64 -n 0 -r 10`, 4 passes alternating build order, median of pass means | Base M5 [[22]](https://github.com/ggml-org/llama.cpp/pull/34845) |
| Row-band timing with flash attention, including tensor-path bands | `llama-bench -p 16,17,24,32,33,48,64,65,128,512 -n 128 -fa 1 -r 5`, 4 interleaved passes alternating build order | M5 Pro [[81]](https://github.com/ggml-org/llama.cpp/pull/34868) |
| Model-level step time per batch width in llama.cpp | `llama-batched-bench -npp 512 -ntg 32 -npl 1,2,3,4,8 -c 32768 -pps -kvu`, mean of two interleaved runs | M3 Ultra [[19]](https://github.com/ggml-org/llama.cpp/pull/29869) |
| MLX op-level timing | `mx.quantized_matmul`, median of 40 synced calls, cost relative to m=1 on the same shape | M4 Pro, mlx 0.32.0 [[17]](https://github.com/ml-explore/mlx/issues/3839) |

The `llama-bench -p` figures are prefill batched matmuls at ubatch = pp, not decode verify steps [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035).

Use these commands with the row-sweep procedure in §4.1 (the "Discriminating experiment" paragraph).

## 10. Speculative ideas (clearly separated from evidence)

Every item below is untested or only partly measured. None is a recommendation. Each names the gap, gives the evidence that exists, and suggests an experiment that could settle it. The proposed experiments are inference and have not been validated.

| Idea | Status | What exists | Experiment that would settle it (inference) |
|---|---|---|---|
| Sampler share of a GB10 decode step | Unmeasured | A GB10 step budget with no separate filter or rejection line [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark) | Bracket the sampler with forced-sync timestamps at C1 and C8 |
| Coupled-Gumbel verification on Metal | Untested | Position-keyed Gumbel noise exists [[31]](https://arxiv.org/pdf/2603.15854) [[29]](https://github.com/vllm-project/vllm/issues/70917). MLX's stock verifier keeps a draft only if it equals the target sample, but it draws its verify rows from a shared key stream [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py). No coupled-Gumbel verifier on Metal is measured in the evidence. | Seed-reproducibility test across row counts |
| NAX path for 2–8 verify rows | Not used by current kernels; never timed | llama.cpp keeps N ≤ 16 off the tensor path on M5 Max by default [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035); MMA beats `mul_mm_tensor` up to 32 rows on a base M5 [[22]](https://github.com/ggml-org/llama.cpp/pull/34845) | Per-row-count timing of a forced NAX quantized-matmul path at 2–8 rows against the current few-row kernels |
| Apple aggregate throughput under concurrency on GDN hybrids | Unmeasured | Flat aggregate decode for DeepSeek V4.1 Flash 1214 under mlx-serve on an M5 Ultra [[14]](https://bohemiansilicon.com/benchmarks/bohemian-silicon-llm-benchmarks.csv); ubatch-size prefill results only from non-Apple GPUs [[68]](https://github.com/ggml-org/llama.cpp/issues/25859) | ubatch-size sweep at fixed N on a GDN hybrid |

### Sampler share of a GB10 decode step

- The published GB10 step budget for a 2-draft MTP decode itemizes no separate top-k/top-p filtering or rejection-sampling step [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
- In that same GB10 table, sampling cost shows up only as a throughput delta. The sampled pipeline (T=1.0, top-p 0.95, top-k 20, standard rejection sampling) ran at 53.4–54.4 tok/s, against 55.0–55.6 tok/s greedy. That is about 2–3%, and it covers sampling, filtering and rejection combined (§5.9) [[32]](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark).
- *Inference:* any claim that the rejection or filter kernel alone is negligible in GB10 decode is currently an assumption. That share cannot be read off the available budget, because the budget does not contain it.

### Coupled-Gumbel verification on Metal

- The evidence describes position-keyed Gumbel noise. FlashSampling uses a counter-based RNG indexed by logical output position [[31]](https://arxiv.org/pdf/2603.15854). vLLM MRV2 keys noise on (seed, position, token) [[29]](https://github.com/vllm-project/vllm/issues/70917).
- MLX's stock speculative decoding uses exact-match verification. It samples the target with the full sampler on every verify row and keeps a draft token only if it equals that target sample [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py).
- That MLX path draws num_draft_tokens + 1 rows per step from the shared MLX key stream, and the draft model samples from the same stream. It does not use one draw per emitted token [[83]](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py).
- *Inference:* the open idea is to draw each target row with the same position-keyed Gumbel noise that non-speculative decoding would use, and accept a draft only where it matches. The evidence contains no measurement of such a verifier on Metal. Whether it would give seed-reproducible output under Metal's verify kernels and row-count numerics is untested.

### NAX path for 2–8 verify rows

- In llama.cpp on an M5 Max, N ≤ 16 stays on the non-NAX few-row MMA kernel `mul_mv_mma` by default. The tensor path is entered only above that, where it falls off a cliff [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035).
- Open PR #36035 gates its split-K change on N > 16, so it leaves N ≤ 16 alone [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035).
- Open PR #35281 adds a Q4_K tensor kernel for N 9..64 and requires M ≥ 4096 for N ≤ 16. It reports +16.0% at pp12 and +15.9% at pp16 [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035). It does not reach 2–8 rows [[20]](https://github.com/ggml-org/llama.cpp/pull/35281) [[21]](https://github.com/ggml-org/llama.cpp/pull/36035).
- On a base M5, the few-row MMA kernels beat `mul_mm_tensor` up to 32 rows [[22]](https://github.com/ggml-org/llama.cpp/pull/34845).
- In MLX, the PR #4682 M=8 control kept qmv_wide, and dispatch is unchanged for M < 8 [[79]](https://github.com/ml-explore/mlx/pull/4682).
- *Inference:* current kernels in both runtimes therefore serve 2–8 verify rows without NAX. The evidence contains no timing of a NAX path built for 2–8 rows, so whether one could beat the few-row kernels is untested.

### Apple aggregate throughput under concurrency on GDN hybrids

- On a Mac Studio M5 Ultra running mlx-serve v26.12.6 with DSpark on and `--max-concurrent 4`, aggregate decode stayed roughly flat at 124.8, 114.2 and 123.7 tok/s for 1, 2 and 4 requests [[14]](https://bohemiansilicon.com/benchmarks/bohemian-silicon-llm-benchmarks.csv).
- That run used DeepSeek V4.1 Flash 1214 in the MLX 256 GB (botdevhq) quantization, with 7,879-token prompts and 1,024 generated tokens per request [[14]](https://bohemiansilicon.com/benchmarks/bohemian-silicon-llm-benchmarks.csv).
- The evidence does not show whether that model is a GDN hybrid, so the run is not direct evidence for GDN hybrids.
- The M5 Ultra llama.cpp concurrency article measured three MoE models: Nemotron 3.5 Super VL 120B-A12B, GLM-5.3-Flash and GPT-OSS 120B [[13]](https://bohemiansilicon.com/blog/mac-studio-m5-ultra-concurrent-users-llm-benchmark/). It does not state whether simultaneous prompts were ubatched together or serially [[13]](https://bohemiansilicon.com/blog/mac-studio-m5-ultra-concurrent-users-llm-benchmark/).
- The ubatch-size MoE prefill results in the evidence all come from non-Apple GPUs [[111]](https://github.com/unslothai/llama.cpp/pull/321) [[68]](https://github.com/ggml-org/llama.cpp/issues/25859).
- On one AMD gfx900 card running Qwen3-30B-A3B Q4_K_M at a fixed `-p 2048`, `-ub 4096` gave about 156 t/s of prefill, against about 77 t/s at `-ub 512` (2.0x) [[68]](https://github.com/ggml-org/llama.cpp/issues/25859).
- *Inference:* the evidence measures neither how aggregate throughput scales under concurrency on Apple GDN hybrids nor its cause. A compute ceiling and the way ubatches are split are both candidate explanations.

## References

1. [\[2411.19379\] Marconi: Prefix Caching for the Era of Hybrid LLMs](https://arxiv.org/abs/2411.19379), read 2026-12-30
2. [Hybrid Models Meet SGLang: More than Full Attention - PyTorch](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/), read 2026-12-30
3. [Hybrid Model Prefix-Cache Checkpoints - SGLang Documentation](https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints), read 2026-12-30
4. [\[Bug\]: Hybrid-model prefix caching silently drops to 0% when the align-mode Mamba checkpoint lands in request-unique tokens · Issue #45238 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/issues/45238), read 2026-12-30
5. [server: fix checkpoint handling for hybrid/recurrent models (#24055) by krim404 · Pull Request #25592 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/pull/25592), read 2026-12-30
6. [Fix ArraysCache missing is_trimmable/trim for hybrid model prompt cache by EagerofLight · Pull Request #1254 · ml-explore/mlx-lm · GitHub](https://github.com/ml-explore/mlx-lm/pull/1254), read 2026-12-30
7. [\[Bug\] FlashInfer prefill is not split-invariant: radix-cache hit or chunked prefill flips greedy output on a Qwen3.5 hybrid GDN model · Issue #46259 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/issues/46259), read 2026-12-30
8. [HIP/ROCm — fused Gated Delta Net op carries recurrent state across requests on a reused server slot (qwen35 / qwen35moe); earlier prompts' text is emitted verbatim in later completions · Issue #29092 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/issues/29092), read 2026-12-30
9. [server : fix stale tokens in slot cache when generation stops inside an accepted draft by philippesic · Pull Request #32771 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/pull/32771), read 2026-12-30
10. [Eval bug: draft-mtp output depends on whether the server already served a request (pending_h not reset) · Issue #34210 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/issues/34210), read 2026-12-30
11. [GitHub - bill-h-lin/sglang-exact-spec-decode: Bit-exact speculative decoding for Qwen3.8-27B on SGLang (SM120): patches, measurements, and limits. · GitHub](https://github.com/bill-h-lin/sglang-exact-spec-decode), read 2026-12-31
12. [spec: draft-dflash/dspark breaks temp-0 output identity on qwen35moe targets, backend-independent (divergence at 100% acceptance) · Issue #31472 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/issues/31472), read 2026-12-31
13. [Mac Studio M5 Ultra LLM server: 1–16 concurrent users tested](https://bohemiansilicon.com/blog/mac-studio-m5-ultra-concurrent-users-llm-benchmark/), read 2026-12-31
14. [https://bohemiansilicon.com/benchmarks/bohemian-silicon-llm-benchmarks.csv](https://bohemiansilicon.com/benchmarks/bohemian-silicon-llm-benchmarks.csv), read 2026-12-31
15. [dgx-spark-gb10-vllm-qwen3.6-benchmarks/reports/MTP_BENCHMARK_FULL.md at main · yuyuyUuuuuuuuuuuu/dgx-spark-gb10-vllm-qwen3.6-benchmarks · GitHub](https://github.com/yuyuyUuuuuuuuuuuu/dgx-spark-gb10-vllm-qwen3.6-benchmarks/blob/main/reports/MTP_BENCHMARK_FULL.md), read 2026-12-31
16. [Agent Serving on 2× DGX Spark with DeepSeek V4 Flash 0731: KV-cache, scheduling, and UMA findings - DGX Spark / GB10 Projects - NVIDIA Developer Forums](https://forums.developer.nvidia.com/t/agent-serving-on-2x-dgx-spark-with-deepseek-v4-flash-0731-kv-cache-scheduling-and-uma-findings/378890), read 2026-12-31
17. [qmv_wide: residual small-m cost on larger shapes — m=4–8 still 1.5–2.7x of m=1 on M4 Pro · Issue #3839 · ml-explore/mlx · GitHub](https://github.com/ml-explore/mlx/issues/3839), read 2026-12-30
18. [\[Performance\]: DFlash speedup at batch size 1 but regression at batch size 4 on MLX · Issue #1507 · vllm-project/vllm-metal · GitHub](https://github.com/vllm-project/vllm-metal/issues/1507), read 2026-12-30
19. [metal : few-row MMA mat-mul and batched copies for speculative decoding by pratiknarola-t · Pull Request #29869 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/pull/29869), read 2026-12-30
20. [metal : add 4x16 narrow-B Q4_K tensor GEMM kernel for N=9..64 by lanius403 · Pull Request #35281 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/pull/35281), read 2026-12-31
21. [metal : add split-K for Metal 4 tensor_ops mul_mm on underfilled grids by ghosard · Pull Request #36035 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/pull/36035), read 2026-12-31
22. [metal : tune few-row MMA upper bounds for Apple M5 by suchir31 · Pull Request #34845 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/pull/34845), read 2026-12-31
23. [https://arxiv.org/pdf/2610.31479](https://arxiv.org/pdf/2610.31479), read 2026-12-31
24. [metal : small-batch mul_mat is compute-bound between the mv_ext and mm paths (bs 4..16), ~2x headroom; affects speculative decoding · Issue #25250 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/issues/25250), read 2026-12-30
25. [\[Bugfix\]\[SpecDecode\] apply sampling parameters to target probabilities for consistency in rejection sampling. by jeongin601 · Pull Request #10198 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/10198), read 2026-12-30
26. [\[Bug\]: rejection sampler skips argmax-invariant procs — patching the min_p/logit_bias 400 alone is insufficient · Issue #42744 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/issues/42744), read 2026-12-31
27. [\[Bugfix\]\[Spec Decode\] Allow min_p and logit_bias with speculative decoding by anhtra3889 · Pull Request #67061 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/67061), read 2026-12-31
28. [\[Bug\] Seeded sampling changes token when a batchmate enables top-k/top-p by guozhihao-224 · Pull Request #35697 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/35697), read 2026-12-31
29. [\[RFC\]: Per-request reproducible inference (`SamplingParams(reproducible=True)`) · Issue #70917 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/issues/70917), read 2026-12-30
30. [speculative_generate_step diverges from plain generation at temp=0 with num_draft_tokens=4 (dense model, no hybrid layers) · Issue #1470 · ml-explore/mlx-lm · GitHub](https://github.com/ml-explore/mlx-lm/issues/1470), read 2026-12-31
31. [https://arxiv.org/pdf/2603.15854](https://arxiv.org/pdf/2603.15854), read 2026-12-30
32. [GitHub - prestonlogan/qwen3.8-flash-next-fp4-local-spark: NVIDIA Qwen3.8-Flash-Next-FP4-Local on a single DGX Spark: vLLM decode plugin + recipe, ~51 tok/s prose (card recipe 36.7) · GitHub](https://github.com/prestonlogan/qwen3.8-flash-next-fp4-local-spark), read 2026-12-31
33. [Measuring GPU Memory Traffic on the NVIDIA GB10 Without C2C Telemetry](https://arxiv.org/html/2611.29915), read 2026-12-30
34. [nvdriver/docs/FIELD-REPORT-gb20b-dgx-spark.md at master · nvdriver/nvdriver · GitHub](https://github.com/nvdriver/nvdriver/blob/master/docs/FIELD-REPORT-gb20b-dgx-spark.md), read 2026-12-30
35. [lib/nvidia/x/obs/cudaprof/limiter/diagnose.go at nvidia/v0.1.4 · tmc/lib · GitHub](https://github.com/tmc/lib/blob/nvidia/v0.1.4/nvidia/x/obs/cudaprof/limiter/diagnose.go), read 2026-12-30
36. [https://developer.apple.com/tutorials/data/documentation/xcode/reducing-shader-bottlenecks.json](https://developer.apple.com/tutorials/data/documentation/xcode/reducing-shader-bottlenecks.json), read 2026-12-30
37. [Discover new Metal profiling tools for M3 and A17 Pro - Tech Talks - Videos - Apple Developer](https://developer.apple.com/videos/play/tech-talks/111374/), read 2026-12-30
38. [Optimize Metal apps and games with GPU counters - WWDC20 - Videos - Apple Developer](https://developer.apple.com/videos/play/wwdc2020/10603/), read 2026-12-30
39. [https://developer.apple.com/tutorials/data/documentation/metal/mtl4counterheaptype.json](https://developer.apple.com/tutorials/data/documentation/metal/mtl4counterheaptype.json), read 2026-12-31
40. [LumoTree: Path-Parallel Speculative Verification for Hybrid Language Models](https://arxiv.org/html/2609.23900v3), read 2026-12-30
41. [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](https://arxiv.org/html/2608.20961v2), read 2026-12-30
42. [TreeStack: Bounded-State Tree Verification for Language Models with Recurrent Layers](https://arxiv.org/html/2612.44947v1), read 2026-12-30
43. [Automatic Prefix Caching - vLLM](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/), read 2026-12-30
44. [Better caching in the server by angeloskath · Pull Request #911 · ml-explore/mlx-lm · GitHub](https://github.com/ml-explore/mlx-lm/pull/911), read 2026-12-30
45. [server : add SWA checkpoints by ggerganov · Pull Request #15293 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/pull/15293), read 2026-12-30
46. [Eval bug: --swa-full with RAM prompt cache silently changes output · Issue #36076 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/issues/36076), read 2026-12-31
47. [\[Bug/Perf\]: hybrid-SWA prefix caching collapses to zero for ALL requests in multi-session round-robin at ~25% pool occupancy (Gemma-4-31B; eager-freed SWA tails recycled tail-first) · Issue #48435 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/issues/48435), read 2026-12-30
48. [\[Bugfix\]\[Prefix Caching\] Keep hybrid evictions on a prefix every KV cache group can hit by ivanium · Pull Request #63851 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/63851), read 2026-12-31
49. [\[Core\]\[KV\] Retain prefix-cache across hybrid SWA+Full via `is_pinned` blocks by jhaotingc · Pull Request #40676 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/40676), read 2026-12-31
50. [\[Core\] Default prefix_cache_retention_interval to dense for Mamba + EAGLE by ZJY0516 · Pull Request #55760 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/55760), read 2026-12-31
51. [\[Bug/Perf\]: the dense default chosen for Mamba + EAGLE reverts to 0% prefix reuse under interleaved long conversations · Issue #58303 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/issues/58303), read 2026-12-31
52. [\[Spec Decode\]\[dflash\] Drafter KV group is never identified, so prefix-cache reuse is silently disabled for the Mamba groups · Issue #57032 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/issues/57032), read 2026-12-31
53. [\[Bugfix\]\[Spec Decode\] DFlash/DSpark no longer drop the last prefix-cache block (mamba align context recompute) by Ledgero · Pull Request #54163 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/54163), read 2026-12-31
54. [\[Core\]\[Spec Decode\] Lookahead block hashes for EAGLE prefix caching by ZJY0516 · Pull Request #61589 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/61589), read 2026-12-31
55. [\[Bug\]: DFlash2 (external drafter) + --enable-prefix-caching: draft-token acceptance collapses to exactly 0% on warm (prefix-cache-hit) requests with prompts >= ~3.5k tokens (v0.32.0rc1) · Issue #24699 · vllm-project/vllm-ascend · GitHub](https://github.com/vllm-project/vllm-ascend/issues/24699), read 2026-12-31
56. [\[Prefix Cache\] Support fine-grained SWA hits by RichApple123 · Pull Request #54319 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/54319), read 2026-12-31
57. [\[RFC\]: Per-KV-cache-group prefix-cache retention, with a hit-min exemption for hit-inert EAGLE sliding-window draft groups · Issue #54661 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/issues/54661), read 2026-12-31
58. [Hydragen: High-Throughput LLM Inference with Shared Prefixes](https://arxiv.org/html/2402.05099v2), read 2026-12-30
59. [Cascade Inference: Memory Bandwidth Efficient Shared Prefix Batch Decoding | FlashInfer](https://flashinfer.ai/2024/02/02/cascade-inference.html), read 2026-12-30
60. [DeFT: Decoding with Flash Tree-Attention for Efficient Tree-structured LLM Inference](https://arxiv.org/html/2404.00242v4), read 2026-12-30
61. [CoDec: Prefix-Shared Decoding Kernel for LLMs](https://arxiv.org/html/2505.17694v2), read 2026-12-30
62. [PAT: Accelerating LLM Decoding via Prefix-Aware Attention with Resource Efficient Multi-Tile Kernel](https://arxiv.org/html/2511.22333v3), read 2026-12-30
63. [causal_conv1d - vLLM](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/mamba/ops/causal_conv1d/), read 2026-12-30
64. [\[Kernel\]\[Model\] Varlen prefill + Prefill chunking support for mamba kernels and Jamba model by mzusman · Pull Request #8533 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/8533), read 2026-12-30
65. [\[Bugfix\]\[Kernel\] Mamba: store a short prefill chunk's conv state in its own block by yya007 · Pull Request #56196 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/56196), read 2026-12-30
66. [Varlen/packed batching: one sequence's non-finite x or B contaminates another sequence's output and final state · Issue #1082 · state-spaces/mamba · GitHub](https://github.com/state-spaces/mamba/issues/1082), read 2026-12-30
67. [Quantized matmul: opt-in mode where a batched row matches M=1 · Issue #4819 · ml-explore/mlx · GitHub](https://github.com/ml-explore/mlx/issues/4819), read 2026-12-30
68. [Offloaded-MoE prefill leaves the GPU idle waiting on serial expert H2D copies (single-GPU -ncmoe) · Issue #25859 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/issues/25859), read 2026-12-31
69. [llama.cpp-lab/docs/flash-next-concurrency.md at main · routhjim/llama.cpp-lab · GitHub](https://github.com/routhjim/llama.cpp-lab/blob/main/docs/flash-next-concurrency.md), read 2026-12-31
70. [GitHub - konnosena/nemochonk-gb10-engine: NemoChonk-Nano-95B-A7B multi-user serving optimizations for NVIDIA GB10 (DGX Spark) · GitHub](https://github.com/konnosena/nemochonk-gb10-engine), read 2026-12-31
71. [metal : add NVFP4 support by ggerganov · Pull Request #32825 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/pull/32825), read 2026-12-31
72. [Tree Speculative Decoding on a Split ANE + GPU Target: Qwen3.8-27B on Apple M6](https://huggingface.co/blog/anemll/tree-speculative-decoding-apple-m6), read 2026-12-30
73. [\[Performance\] `qmv` kernel: non-linear cost step at M=3 for large MLP shapes · Issue #3553 · ml-explore/mlx · GitHub](https://github.com/ml-explore/mlx/issues/3553), read 2026-12-31
74. [GitHub - ishaanzee/specdec: Speculative decoding for Qwen3.8-27B on Apple Silicon (MLX + llama.cpp) · GitHub](https://github.com/ishaanzee/specdec), read 2026-12-30
75. [\[BUG\] qmm_splitk is chosen over qmm_nax on M5 for N=4096 projections M=16-64 · Issue #4720 · ml-explore/mlx · GitHub](https://github.com/ml-explore/mlx/issues/4720), read 2026-12-31
76. [qmm_splitk's 512-threadgroup target routes M<=32 transposed qmm to the non-NAX split-K kernel on M5 (M=33 is 21% faster than M=32) · Issue #4198 · ml-explore/mlx · GitHub](https://github.com/ml-explore/mlx/issues/4198), read 2026-12-31
77. [Raise qmv batch limit for large matrices on M5-class GPUs by pierre427 · Pull Request #3791 · ml-explore/mlx · GitHub](https://github.com/ml-explore/mlx/pull/3791), read 2026-12-31
78. [Use a 32-row block in qmm_t_nax when one block covers all of M by dwijenpatel · Pull Request #4171 · ml-explore/mlx · GitHub](https://github.com/ml-explore/mlx/pull/4171), read 2026-12-31
79. [\[Metal\] Add staged affine_qmm_t_nax kernels with split-k by wyanzhao · Pull Request #4682 · ml-explore/mlx · GitHub](https://github.com/ml-explore/mlx/pull/4682), read 2026-12-30
80. [metal : multi-column mat-vec kernels for small batches (Q4_0/Q8_0, ne11 = 2..8) by hagudelom · Pull Request #29110 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/pull/29110), read 2026-12-30
81. [metal : select mul_mm_tensor NRB tile width via function constant by kaimorales · Pull Request #34868 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/pull/34868), read 2026-12-31
82. [https://atomgradient.github.io/apple-silicon-llm-inference/paper.pdf](https://atomgradient.github.io/apple-silicon-llm-inference/paper.pdf), read 2026-12-30
83. [https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py), read 2026-12-31
84. [Native MTP speculative decoding (Qwen3.5/3.6 reference implementation) by AirRunner · Pull Request #990 · ml-explore/mlx-lm · GitHub](https://github.com/ml-explore/mlx-lm/pull/990), read 2026-12-30
85. [fix(v1/spec-decode): apply min_p to verified target tokens by camerono · Pull Request #42802 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/42802), read 2026-12-31
86. [Qrita: High-performance Top-𝑘 and Top-𝑝 Algorithm for GPUs using Pivot-based Truncation and Selection](https://arxiv.org/html/2602.01518v4), read 2026-12-30
87. [\[2603.15854\] FlashSampling: Fast and Memory-Efficient Exact Sampling](https://arxiv.org/abs/2603.15854), read 2026-12-30
88. [Lossless but Not Free: An Empirical Anatomy of Speculative Decodingon Consumer Hardware](https://arxiv.org/html/2607.17283), read 2026-12-30
89. [Dram__bytes_read.sum is !(n/a) - Nsight Compute - NVIDIA Developer Forums](https://forums.developer.nvidia.com/t/dram-bytes-read-sum-is-n-a/326176), read 2026-12-30
90. [Hardware Overview — DGX Spark User Guide](https://docs.nvidia.com/dgx/dgx-spark/hardware.html), read 2026-12-30
91. [2. Profiling Guide — NsightCompute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html), read 2026-12-30
92. [https://developer.apple.com/tutorials/data/documentation/xcode/finding-your-metal-apps-gpu-occupancy.json](https://developer.apple.com/tutorials/data/documentation/xcode/finding-your-metal-apps-gpu-occupancy.json), read 2026-12-30
93. [Boost your graphics performance with the M5 and A19 GPUs - Tech Talks - Videos - Apple Developer](https://developer.apple.com/videos/play/tech-talks/111431/), read 2026-12-30
94. [Metal Compute on MacBook Pro - Tech Talks - Videos - Apple Developer](https://developer.apple.com/videos/play/tech-talks/10580/), read 2026-12-30
95. [Accelerate your machine learning workloads with the M5 and A19 GPUs - Tech Talks - Videos - Apple Developer](https://developer.apple.com/videos/play/tech-talks/111432/), read 2026-12-30
96. [Analyzing Apple GPU performance with performance heat maps — Apple Developer Docs](https://apple-docs.everest.mt/docs/xcode/analyzing-apple-gpu-performance-using-performance-heatmaps-a17-m3/), read 2026-12-30
97. [https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-the-performance-of-your-metal-app.json](https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-the-performance-of-your-metal-app.json), read 2026-12-30
98. [https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics.json](https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics.json), read 2026-12-30
99. [https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-draw-command-and-compute-dispatch-performance-with-gpu-counters.json](https://developer.apple.com/tutorials/data/documentation/xcode/analyzing-draw-command-and-compute-dispatch-performance-with-gpu-counters.json), read 2026-12-31
100. [https://developer.apple.com/tutorials/data/documentation/metal/mtlcommoncounterset.json](https://developer.apple.com/tutorials/data/documentation/metal/mtlcommoncounterset.json), read 2026-12-31
101. [https://developer.apple.com/tutorials/data/documentation/metal/confirming-which-counters-and-counter-sets-a-gpu-supports.json](https://developer.apple.com/tutorials/data/documentation/metal/confirming-which-counters-and-counter-sets-a-gpu-supports.json), read 2026-12-31
102. [https://developer.apple.com/tutorials/data/documentation/metal/mtlcommoncounter.json](https://developer.apple.com/tutorials/data/documentation/metal/mtlcommoncounter.json), read 2026-12-30
103. [https://developer.apple.com/tutorials/data/documentation/metal/sampling-gpu-data-into-counter-sample-buffers.json](https://developer.apple.com/tutorials/data/documentation/metal/sampling-gpu-data-into-counter-sample-buffers.json), read 2026-12-31
104. [Explore Live GPU Profiling with Metal Counters - Tech Talks - Videos - Apple Developer](https://developer.apple.com/videos/play/tech-talks/10001/), read 2026-12-30
105. [https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf), read 2026-12-31
106. [Twig: Parallel and Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs](https://arxiv.org/html/2608.01651v2), read 2026-12-30
107. [AdaTree: Serving-Aware Adaptive Tree Construction for Speculative Decoding](https://arxiv.org/html/2611.38572v1), read 2026-12-30
108. [\[2612.44947\] TreeStack: Bounded-State Tree Verification for Language Models with Recurrent Layers](https://arxiv.org/abs/2612.44947), read 2026-12-30
109. [https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf](https://sebastianhaas.dev/research/papers/paper-rsring-dflash.pdf), read 2026-12-30
110. [SpecSearch: Towards Hardware-Aware Efficient Speculative Decoding](https://arxiv.org/html/2611.22296), read 2026-12-31
111. [common : --fit grows the ubatch of MoE models into spare VRAM, for up to 2.5x faster prompt processing by LeoBorcherding · Pull Request #321 · unslothai/llama.cpp · GitHub](https://github.com/unslothai/llama.cpp/pull/321), read 2026-12-31
