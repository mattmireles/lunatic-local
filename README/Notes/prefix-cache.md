# Prefix cache debug notes

First spotted 2026-12-27 at `7caa5b0`. These are static findings, not GPU reproductions. Distinguish three questions when investigating a slow return turn: did the state survive, did the scheduler choose the arena holding it, and did the server report the restore?

## Issue: Metal Qwen3.5 loses track of the pinned bank — Fixed in Phase 1 (offline tests; GPU proof open)

**Symptom:** With banks `[A, B, C]` and `B` pinned at index 1, evicting `A` leaves `[B, C]`. The next anchor write targets `C`, not `B`.

**Root cause:** [GpuHistoryCache::make_room](../../crates/model/src/qwen35_metal.rs#L157) removes a vector element without adjusting the pin. [sync_bank_anchor](../../crates/model/src/qwen35_metal.rs#L486) clamps the old index to the new last index. That keeps it in bounds but does not preserve identity.

**Proposed fix:** Decrement the pin after each removal below it, as in the [other Qwen35 implementation](../../crates/model/src/qwen35_gpu.rs#L1297). Use the updated pin for subsequent eviction decisions and the final write.

**Verification:** Force one and then multiple earlier evictions. Check the surviving bank identities and compare restored logits against cold evaluation for each surviving conversation.

## Issue: CUDA Glimmer can bypass a warm single-stream prefix — Fixed in Phase 1 (eligibility tests; GPU proof open)

**Symptom:** A lone sampled text request with multiple slots and no drafter can enter paged prefill despite a matching single-stream anchor.

**Root cause:** The [CUDA adapter](../../crates/serve/src/lib.rs#L365) reports zero reusable tokens for Glimmer. The [scheduler](../../crates/serve/src/lib.rs#L5475) uses that answer to select the batch lane. [Single-stream generation](../../crates/cuda/src/glimmer.rs#L5065) attempts a restore; [paged admission](../../crates/cuda/src/glimmer.rs#L5954) releases the prior slot pages instead.

**Proposed fix and verification:** Share the restore eligibility check with the scheduler, including image identity. With `--slots 2 --no-draft`, warm a single-stream anchor using a greedy request, then send a lone sampled extension. Compare restored tokens and first-token latency against an unrelated prompt. Confirm a changed image cannot reuse incompatible state.

## Issue: CUDA Qwen3.5 can report zero cached tokens after reuse — Fixed in Phase 1 (reservation tests; GPU proof open)

**Symptom:** A disabled prefix report does not prove a cold prefill. The [DGX Spark recipe](../../recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md#L214) documents per-slot reuse.

**Root cause:** [Admission](../../crates/serve/src/lib.rs#L5991) publishes a disabled report before slot selection. [Qwen35 prefill](../../crates/cuda/src/qwen35.rs#L3709) can subsequently restore the slot’s recurrent state and skip the cached prompt. The [serial prefill loop](../../crates/cuda/src/qwen35.rs#L3780) overwrites the last-hit count for each row.

**Proposed fix and verification:** Return each row’s actual restored length with its first token. In one batch, send a strict extension of a cached prompt of at least 16 tokens and an unrelated prompt. Reverse the order and verify that only the extension reports a hit. An identical prompt is not a strict extension.

## Related checks

- [Fast Weight Attention for Continual Learning](../Papers/fast-weight-attention-for-continual-learning.md), Appendices C.5 and C.7: distinguish a fresh sequence from a continuation. In the paper's shifted sliding update, the same matrix without the previous key and window tail is not the same checkpoint.
- [Marconi](../Papers/marconi-prefix-caching-for-the-era-of-hybrid-llms.md) and [replicated KV](../Papers/shared-kv-caching-for-replicated-27b-inference-correctness-failures-and-performance.md): verify that the retained recurrent checkpoint, convolution history and KV describe the same token boundary.
- [Rollback after cancellation](../Papers/aborted-but-not-forgotten-kv-cache-retention-breaks-rollback-consistency-in-language.md): inspect the next request, not just the request that was aborted.
- [Cached versus cold continuations](../Papers/same-request-different-answer-quantization-amplifies-cache-induced-divergence-in-llm.md): hold the quantization and execution path fixed when attributing differences to state reuse.
