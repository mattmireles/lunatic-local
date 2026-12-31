# Inference measurement traps

For the [A–F benchmarks](../Plans/001-inference-throughput-and-latency-plan.md#success-criteria), hold model, precision, inputs and arrival schedule fixed. The cited papers describe other systems.

## A · A cache hit can consume a token twice

[GLM-5.3-Flash, paper 147](../Papers/validating-hybrid-state-cache-recovery-for-glm-5-3-flash-with-vllm-and-lmcache.md#L105) restored all `N` tokens but credited `N−1`, so the scheduler replayed the last token. For strict chat reuse, exclude the final token **before lookup**. Check that the restored length, credited rows and first suffix offset agree.

Align KV, recurrent state and convolution history at the last **consumed** input. The last emitted token may still be pending. In [GDNShift](../Papers/gdnshift-bitwise-consistency-and-performance-trade-offs-in-live-migration-of-gated.md#L147), stale convolution changed logits in all 15 trials while IDs hid six failures. After [restore](prefix-cache.md), feed identical continuation tokens to cold and warm paths and compare full logits over several steps.

## B · Faster prefill can stall an active stream

[Hydragen](../Papers/hydragen-high-throughput-llm-inference-with-shared-prefixes.md#L467) subtracts first-token time from its decode benchmark. To isolate packing, compare serial and packed suffixes after the same prefix fork. Include copies and measure when each request receives its first token.

[VelServe](../Papers/velserve-taming-decode-jitters-in-llm-inference-with-tail-calibrated-scheduling.md#L66) shows why pooling hides stalls. Even a single stream’s p99 can hide one long admission. Record **each active stream’s longest server-side token gap** against unloaded and matched serial runs. Check completion times and newcomer latency too. SSE can bundle tokens.

## C · Equal acceptance can hide different logits

[Twig](../Papers/twig-parallel-and-memory-efficient-tree-speculative-decoding-for-hybrid-attention.md#L470) matched acceptance in 64 rounds despite 0.20% top-token disagreement across 2,048 candidate rows. Replay fixed proposals, row layout and seeds. Compare valid logits and committed state. Charge deferred commits even after an early stop. Divide verification and commit time by tokens actually emitted, including bonuses. [LumoTree’s isolated TreeWY comparison](../Papers/lumotree-path-parallel-speculative-verification-for-hybrid-language-models.md#L531) measured an 11.01 ms steady step with a further 10.51 ms to publish the final state once.

### A repeatable verifier can still differ from plain decode

On an M2 Ultra with Metal 4, the [stock Qwen4 test at `bb7b9da`](https://github.com/lunaroute/lunatic-local/blob/bb7b9dad412fb4887fa9b45853baa204cb2198bb/crates/model/tests/qwen4_verify_real.rs#L23-L106) passed on 2026-12-31 with both shards of [Qwen4-35B-A3B UD-IQ1_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ1_M). The release test used a 4,096-token context, the repository license as input, an in-memory weight image and the PLE table via `pread`. It supplied the tree directly, without running a draft model.

Each shape reproduced its own logits bit for bit across six repeats. The test also compared the distributions against plain decode at positions 40, 2,037, 2,042, 2,046 and 2,100. Seven linear widths (2–8) and one tree per position gave 40 cases and 195 finite KL values. The largest printed value was **0.059** at position 2,042 on the third row of the tree’s correct path (node 3). The test requires a maximum below 0.4. Keep both checks when changing a kernel. Self-consistency alone misses the gap with plain decode. This control provides no NAX, draft acceptance or throughput result.

## D · The same top-k can yield a different sample

For probabilities `[.60, .25, .15]`, `min_p=.30` and `top_p=.70`, the [CPU sampler](../../crates/model/src/sample.rs#L170) drops the last token first. The leader then has `.60/.85 ≈ .706` and wins alone. [SonicSampler](../Papers/sonicsampler-unified-tile-aware-kernels-for-llm-sampling-and-speculative.md#L822) applies `top_p` first and keeps two.

At `k=1` on `[-0.0, +0.0]`, [strict replacement](../../crates/model/src/sample.rs#L449) keeps ID 0 while a global `total_cmp` sort picks ID 1. Time only scans of visited rows and [surviving tiles](../../crates/model/src/sample.rs#L567). Preserve absolute IDs, probability bits and final RNG state.

## E · Effective bandwidth can exceed the reference

The [GB10 recipe’s 101.6%](../../recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md#L167) divides estimated payload per second by a [streaming read rate](../../docs/BENCHMARKS.md#L729). Isolate unpack cost with matched kernels and allocations. Estimate [device-wide L2 traffic](../Papers/measuring-gpu-memory-traffic-on-the-nvidia-gb10-without-c2c-telemetry.md#L90) as `32 × (read-miss sectors + write sectors)` bytes. Keep raw and idle-adjusted counts. Totals already include copy reads and writes. Logical bytes copied equal `32 × copy-engine sectors / 2`.

[Expert Bytes](../Papers/speculative-decoding-for-mixture-of-experts-models-expert-bytes-kernel-bandwidth.md#L122) gives a check at equal fixed cost. Grouping wins when `grouped bytes / per-slot bytes < grouped bandwidth / per-slot bandwidth` using each kernel’s requested bytes and effective bandwidth. Count actual routes and [tile reloads](../Papers/speculative-decoding-for-mixture-of-experts-models-expert-bytes-kernel-bandwidth.md#L777) per layer and shape.

## F · Better calibration may barely change accepted length

[TreeSpark](../Papers/treespark-calibrated-load-adaptive-draft-trees-for-semi-autoregressive-speculative.md#L152) reduced calibration error by fitting only edges whose parents the target reached. [Reranking at fixed size](../Papers/treespark-calibrated-load-adaptive-draft-trees-for-semi-autoregressive-speculative.md#L288) added just 0.03–0.04 committed tokens per round. The [CUDA selector](../../crates/cuda/cu/dflash_ops.cu#L756) already scores each depth’s shared shortlist separately for each parent token. Tree [`p1` is zero-filled](../../crates/cuda/src/dflash.rs#L2094). Capture scores before readback and label children against the reached parent’s target prediction. On held-out prompts compare the candidate with both chain and stock tree at equal budget. Count emitted tokens per target GB and end-to-end tokens per second.
